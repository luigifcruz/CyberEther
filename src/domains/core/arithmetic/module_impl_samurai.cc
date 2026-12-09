#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kWorkgroupReduceThreshold = 64;
constexpr U64 kWorkgroupReduceMaxOutputs = 65535;
constexpr const char* kArithmeticKernelName = "arithmetic_kernel";
constexpr const char* kArithmeticReduceKernelName = "arithmetic_reduce_kernel";

constexpr const char* kArithmeticKernelSource = R"samurai(
(kernel arithmetic_kernel
  (workgroup 256 1 1)
  (spec (OUT_N U64) (RANK U64) (AXIS_LEN U64) (AXIS_STRIDE U64)
        (OP U64) (IS_COMPLEX Bool) (T Type)
        (OUT_SHAPE (Array U64)) (IN_STRIDE (Array U64)))
  (params
    (in       (Buf T))
    (out      (MutBuf T))
    (offsetIn U64))
  (let ((idx gid.x))
    (when (< idx OUT_N)
      (let ((rem idx)
            (base offsetIn))
        (unroll (axis (- RANK 1) -1 -1)
          (let ((dim (at OUT_SHAPE axis))
                (coord (% rem dim)))
            (set! rem (/ rem dim))
            (+= base (* coord (at IN_STRIDE axis)))))
        (when-const (== IS_COMPLEX 0)
          (let ((acc 0.0f))
            (for (k 0 AXIS_LEN)
              (let ((v (load in (+ base (* k AXIS_STRIDE)))))
                (when-const (== OP 0) (set! acc (+ acc v)))
                (when-const (== OP 1) (set! acc (- acc v)))
                (when-const (== OP 2) (set! acc (* acc v)))
                (when-const (== OP 3) (set! acc (/ acc v)))))
            (store out idx acc)))
        (when-const (== IS_COMPLEX 1)
          (let ((accRe 0.0f)
                (accIm 0.0f))
            (for (k 0 AXIS_LEN)
              (let ((v (load in (+ base (* k AXIS_STRIDE))))
                    (br v.re)
                    (bi v.im))
                (when-const (== OP 0)
                  (set! accRe (+ accRe br))
                  (set! accIm (+ accIm bi)))
                (when-const (== OP 1)
                  (set! accRe (- accRe br))
                  (set! accIm (- accIm bi)))
                (when-const (== OP 2)
                  (let ((nr (- (* accRe br) (* accIm bi)))
                        (ni (+ (* accRe bi) (* accIm br))))
                    (set! accRe nr)
                    (set! accIm ni)))
                (when-const (== OP 3)
                  (if (>= (abs br) (abs bi))
                    (let ((r (/ bi br))
                          (denom (+ br (* bi r)))
                          (nr (/ (+ accRe (* accIm r)) denom))
                          (ni (/ (- accIm (* accRe r)) denom)))
                      (set! accRe nr)
                      (set! accIm ni))
                    (let ((r (/ br bi))
                          (denom (+ bi (* br r)))
                          (nr (/ (+ (* accRe r) accIm) denom))
                          (ni (/ (- (* accIm r) accRe) denom)))
                      (set! accRe nr)
                      (set! accIm ni))))))
            (store out idx (cf32 accRe accIm))))))))
)samurai";

constexpr const char* kArithmeticReduceKernelSource = R"samurai(
(kernel arithmetic_reduce_kernel
  (workgroup 256 1 1)
  (spec (OUT_N U64) (RANK U64) (AXIS_LEN U64) (AXIS_STRIDE U64)
        (OP U64) (IS_COMPLEX Bool) (T Type)
        (OUT_SHAPE (Array U64)) (IN_STRIDE (Array U64)))
  (params
    (in       (Buf T))
    (out      (MutBuf T))
    (offsetIn U64))
  (shared smem (Array T 256))
  (let ((wg wid.x)
        (tid (cast U32 lid.x)))
    (when (< wg OUT_N)
      (let ((rem wg)
            (base offsetIn))
        (unroll (axis (- RANK 1) -1 -1)
          (let ((dim (at OUT_SHAPE axis))
                (coord (% rem dim)))
            (set! rem (/ rem dim))
            (+= base (* coord (at IN_STRIDE axis)))))
        (when-const (== IS_COMPLEX 0)
          (let ((acc 0.0f)
                (fullChunks (/ AXIS_LEN 256))
                (tail (% AXIS_LEN 256)))
            (for (c 0 fullChunks)
              (+= acc (load in (+ base (* (+ (* c 256) lid.x) AXIS_STRIDE)))))
            (when (< lid.x tail)
              (+= acc (load in (+ base (* (+ (* fullChunks 256) lid.x) AXIS_STRIDE)))))
            (set! (at smem tid) acc)
            (barrier)
            (unroll (s 7 -1 -1)
              (let ((stride (<< 1u32 (cast U32 s))))
                (when (< tid stride)
                  (set! (at smem tid) (+ (at smem tid) (at smem (+ tid stride)))))
                (barrier)))
            (when (== tid 0u32)
              (let ((total (at smem 0u32)))
                (when-const (== OP 0) (store out wg total))
                (when-const (== OP 1) (store out wg (- total)))))))
        (when-const (== IS_COMPLEX 1)
          (let ((acc (cf32 0.0f 0.0f))
                (fullChunks (/ AXIS_LEN 256))
                (tail (% AXIS_LEN 256)))
            (for (c 0 fullChunks)
              (set! acc (+ acc (load in (+ base (* (+ (* c 256) lid.x) AXIS_STRIDE))))))
            (when (< lid.x tail)
              (set! acc (+ acc (load in (+ base (* (+ (* fullChunks 256) lid.x) AXIS_STRIDE))))))
            (set! (at smem tid) acc)
            (barrier)
            (unroll (s 7 -1 -1)
              (let ((stride (<< 1u32 (cast U32 s))))
                (when (< tid stride)
                  (set! (at smem tid) (+ (at smem tid) (at smem (+ tid stride)))))
                (barrier)))
            (when (== tid 0u32)
              (let ((total (at smem 0u32)))
                (when-const (== OP 0) (store out wg total))
                (when-const (== OP 1) (store out wg (- total)))))))))))
)samurai";

struct ArithmeticScalars {
    U64 offsetIn;
};

U64 OperationCode(const std::string& operation) {
    if (operation == "add") {
        return 0;
    }
    if (operation == "sub") {
        return 1;
    }
    if (operation == "mul") {
        return 2;
    }
    return 3;
}

}  // namespace

template<DeviceType D>
struct ArithmeticImplSamurai : public ArithmeticImpl,
                               public SamuraiRuntimeContext<D>,
                               public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    bool useWorkgroupReduce = false;
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result ArithmeticImplSamurai<D>::validate() {
    JST_CHECK(ArithmeticImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_ARITHMETIC_SAMURAI] Unsupported data type '{}'.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const U64 outElementCount = inputTensor.size() / inputTensor.shape(resolvedAxis);
    const U64 blockCount = outElementCount / kThreadsPerBlock +
                           (outElementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_ARITHMETIC_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result ArithmeticImplSamurai<D>::create() {
    JST_CHECK(ArithmeticImpl::create());

    std::vector<U64> outShape(input.shape().begin(), input.shape().end());
    outShape[resolvedAxis] = 1;

    const U64 op = OperationCode(operation);
    const U64 axisLen = input.shape(resolvedAxis);
    useWorkgroupReduce = (op <= 1) &&
                         (axisLen >= kWorkgroupReduceThreshold) &&
                         (output.size() <= kWorkgroupReduceMaxOutputs);

    specs = {
        {"OUT_N", output.size()},
        {"RANK", static_cast<U64>(input.rank())},
        {"AXIS_LEN", axisLen},
        {"AXIS_STRIDE", input.stride(resolvedAxis)},
        {"OP", op},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"OUT_SHAPE", std::move(outShape)},
        {"IN_STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result ArithmeticImplSamurai<D>::computeInitialize() {
    if (useWorkgroupReduce) {
        JST_CHECK(this->createKernel(kArithmeticReduceKernelName, kArithmeticReduceKernelSource, specs));
    } else {
        JST_CHECK(this->createKernel(kArithmeticKernelName, kArithmeticKernelSource, specs));
    }
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result ArithmeticImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const ArithmeticScalars scalars{input.offset()};
    if (useWorkgroupReduce) {
        const Extent3D<U64> grid = {elementCount, 1, 1};
        return this->scheduleKernel(kArithmeticReduceKernelName, handle, grid, {&input, &output},
                                    &scalars, sizeof(scalars));
    }

    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kArithmeticKernelName, handle, grid, {&input, &output},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result ArithmeticImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(useWorkgroupReduce ? kArithmeticReduceKernelName : kArithmeticKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(ArithmeticImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(ArithmeticImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(ArithmeticImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
