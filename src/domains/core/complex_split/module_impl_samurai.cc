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
constexpr const char* kComplexSplitKernelName = "complex_split_kernel";
constexpr const char* kComplexSplitKernelSource = R"samurai(
(kernel complex_split_kernel
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool) (POLAR Bool)
        (SHAPE (Array U64)) (STRIDE_IN (Array U64)))
  (params
    (in       (Buf CF32))
    (outA     (MutBuf F32))
    (outB     (MutBuf F32))
    (offsetIn U64))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((inIdx (+ offsetIn idx)))
        (when-const (== CONTIGUOUS 0)
          (let ((rem idx)
                (acc offsetIn))
            (unroll (axis (- RANK 1) -1 -1)
              (let ((dim (at SHAPE axis))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= acc (* coord (at STRIDE_IN axis)))))
            (set! inIdx acc)))
        (let ((v (load in inIdx)))
          (when-const (== POLAR 0)
            (store outA idx v.re)
            (store outB idx v.im))
          (when-const (== POLAR 1)
            (let ((x v.re)
                  (y v.im)
                  (ax (abs x))
                  (ay (abs y))
                  (mx (max ax ay))
                  (mn (min ax ay))
                  (mag 0.0f)
                  (phase 0.0f)
                  (angle 0.0f))
              (when (> mx 0.0f)
                (let ((t (/ mn mx))
                      (t2 (* t t))
                      (p (* t (+ 0.9999993f
                                 (* t2 (+ -0.33329856f
                                          (* t2 (+ 0.19946536f
                                                   (* t2 (+ -0.13908534f
                                                            (* t2 (+ 0.09642004f
                                                                     (* t2 (+ -0.05590989f
                                                                              (* t2 (+ 0.02186123f
                                                                                       (* -0.00405406f t2))))))))))))))))
                      (r (select (> ay ax) (- 1.57079632679f p) p)))
                  (set! mag (* mx (sqrt (+ 1.0f t2))))
                  (set! angle r)))
              (let ((xNeg (!= (& (bitcast U32 x) 2147483648u32) 0u32))
                    (yNeg (!= (& (bitcast U32 y) 2147483648u32) 0u32))
                    (r (select xNeg (- 3.14159265359f angle) angle)))
                (set! phase (bitcast F32 (| (bitcast U32 r) (select yNeg 2147483648u32 0u32)))))
              (when (or (!= x x) (!= y y))
                (set! mag (+ x y))
                (set! phase (+ x y)))
              (store outA idx mag)
              (store outB idx phase))))))))
)samurai";

struct ComplexSplitScalars {
    U64 offsetIn;
};

}  // namespace

template<DeviceType D>
struct ComplexSplitImplSamurai : public ComplexSplitImpl,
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
Result ComplexSplitImplSamurai<D>::validate() {
    JST_CHECK(ComplexSplitImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& candidateInput = inputs().at("buffer").tensor;
    if (!candidateInput.validShape() || candidateInput.size() == 0) {
        return Result::SUCCESS;
    }

    const U64 elementCount = candidateInput.size();
    const U64 blockCount = elementCount / kThreadsPerBlock +
                           (elementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_COMPLEX_SPLIT_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result ComplexSplitImplSamurai<D>::create() {
    JST_CHECK(ComplexSplitImpl::create());

    specs = {
        {"N", outputA.size()},
        {"RANK", static_cast<U64>(outputA.rank())},
        {"CONTIGUOUS", input.contiguous()},
        {"POLAR", polar},
        {"SHAPE", std::vector<U64>(outputA.shape().begin(), outputA.shape().end())},
        {"STRIDE_IN", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result ComplexSplitImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kComplexSplitKernelName, kComplexSplitKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result ComplexSplitImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = outputA.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const ComplexSplitScalars scalars{input.offset()};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kComplexSplitKernelName, handle, grid, {&input, &outputA, &outputB},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result ComplexSplitImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kComplexSplitKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(ComplexSplitImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(ComplexSplitImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(ComplexSplitImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
