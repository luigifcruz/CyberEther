#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kInvertKernelName = "invert_kernel";
constexpr const char* kInvertKernelSource = R"samurai(
(kernel invert_kernel
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool) (T Type)
        (AXIS_LEN U64) (AXIS_INNER U64) (IS_EVEN Bool)
        (SHAPE (Array U64)) (STRIDE (Array U64)))
  (params
    (input       (Buf T))
    (output      (MutBuf CF32))
    (inputOffset U64))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((inIdx (+ inputOffset idx)))
        (when-const (== CONTIGUOUS 0)
          (let ((rem idx)
                (acc inputOffset))
            (unroll (axis (- RANK 1) -1 -1)
              (let ((dim (at SHAPE axis))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= acc (* coord (at STRIDE axis)))))
            (set! inIdx acc)))
        (let ((v (cast CF32 (load input inIdx)))
              (axisCoord (% (/ idx AXIS_INNER) AXIS_LEN)))
          (when-const (== IS_EVEN 1)
            (let ((isOdd (!= (& axisCoord 1u64) 0u64))
                  (re (select isOdd (- v.re) v.re))
                  (im (select isOdd (- v.im) v.im)))
              (store output idx (cf32 re im))))
          (when-const (== IS_EVEN 0)
            (let ((twoN (* 2u64 AXIS_LEN))
                  (remU (% (* (- AXIS_LEN 1u64) axisCoord) twoN))
                  (numI (select (> remU AXIS_LEN)
                          (- (cast I64 remU) (cast I64 twoN))
                          (cast I64 remU)))
                  (phase (/ (* 3.14159265358979323846f (cast F32 numI))
                            (cast F32 AXIS_LEN)))
                  (quadF (rint (* phase 0.6366197723675814f)))
                  (r (- (- phase (* quadF 1.5707963705062866f))
                        (* quadF -4.3711390001862428e-8f)))
                  (r2 (* r r))
                  (s (* r (+ 1.0f (* r2 (+ -0.16666667f
                                           (* r2 (+ 0.0083333310f
                                                    (* r2 -0.00019840874f))))))))
                  (c (+ 1.0f (* r2 (+ -0.5f
                                      (* r2 (+ 0.041666664f
                                               (* r2 (+ -0.0013888839f
                                                        (* r2 2.4760495e-5f)))))))))
                  (q (& (cast I32 quadF) 3i32))
                  (pr (select (== q 0i32) c
                        (select (== q 1i32) (- s)
                          (select (== q 2i32) (- c) s))))
                  (pi (select (== q 0i32) s
                        (select (== q 1i32) c
                          (select (== q 2i32) (- s) (- c))))))
              (store output idx (* v (cf32 pr pi))))))))))
)samurai";

}  // namespace

template<DeviceType D>
struct InvertImplSamurai : public InvertImpl,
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
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result InvertImplSamurai<D>::validate() {
    JST_CHECK(InvertImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_INVERT_SAMURAI] Unsupported data type '{}'.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const U64 blockCount = inputTensor.size() / kThreadsPerBlock +
                           (inputTensor.size() % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_INVERT_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result InvertImplSamurai<D>::create() {
    JST_CHECK(InvertImpl::create());

    U64 axisInnerSize = 1;
    for (Index axisIndex = resolvedAxis + 1; axisIndex < input.rank(); ++axisIndex) {
        axisInnerSize *= input.shape(axisIndex);
    }
    if (axisInnerSize == 0) {
        axisInnerSize = 1;
    }
    const U64 axisLength = input.shape(resolvedAxis) == 0 ? 1 : input.shape(resolvedAxis);
    const bool isEven = (axisLength & 1ULL) == 0;

    specs = {
        {"N", input.size()},
        {"RANK", static_cast<U64>(input.rank())},
        {"CONTIGUOUS", input.contiguous()},
        {"T", input.dtype()},
        {"AXIS_LEN", axisLength},
        {"AXIS_INNER", axisInnerSize},
        {"IS_EVEN", isEven},
        {"SHAPE", std::vector<U64>(input.shape().begin(), input.shape().end())},
        {"STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result InvertImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kInvertKernelName, kInvertKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result InvertImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const U64 inputOffset = input.offset();
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kInvertKernelName, handle, grid, {&input, &output},
                                &inputOffset, sizeof(inputOffset));
}

template<DeviceType D>
Result InvertImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kInvertKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(InvertImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(InvertImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(InvertImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
