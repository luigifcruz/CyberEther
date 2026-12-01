#include <jetstream/memory/tensor.hh>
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
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kKernelName = "filter_taps_samurai";
constexpr const char* kKernelSource = R"samurai(
(kernel filter_taps_samurai
  (workgroup 256 1 1)
  (spec (N U64) (TAPS U64))
  (params
    (offsets     (Buf CF32))
    (out         (MutBuf CF32))
    (filterWidth F32))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((c (/ idx TAPS))
            (i (% idx TAPS))
            (fi (cast F32 i))
            (halfLen (* (cast F32 (- TAPS 1)) 0.5f))
            (n (- fi halfLen))
            (sincVal (* 2.0f filterWidth))
            (windowVal 1.0f))
        (when (!= n 0.0f)
          (let ((cyc (* filterWidth n))
                (redCyc (- cyc (rint cyc)))
                (arg (* 6.283185307179586f redCyc)))
            (set! sincVal (/ (sin arg) (* 3.141592653589793f n)))))
        (when-const (> TAPS 1)
          (let ((denom (cast F32 (- TAPS 1)))
                (a1 (* 6.283185307179586f (/ fi denom)))
                (a2 (* 2.0f a1)))
            (set! windowVal (+ (- 0.42f (* 0.50f (cos a1))) (* 0.08f (cos a2))))))
        (let ((off (load offsets c))
              (hi (* n off.re))
              (lo (* n off.im))
              (redHi (- hi (rint hi)))
              (redSum (+ redHi lo))
              (redUp (- redSum (rint redSum)))
              (upArg (* 6.283185307179586f redUp))
              (scale (* sincVal windowVal)))
          (store out idx (cf32 (* scale (cos upArg)) (* scale (sin upArg)))))))))
)samurai";

struct FilterTapsScalars {
    F32 filterWidth;
};

}  // namespace

struct FilterTapsImplNativeSamurai : public FilterTapsImpl,
                                     public SamuraiRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    Result computeSubmit(void* submitContext) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Tensor offsetsTensor;
    Samurai::SpecMap specs;
};

Result FilterTapsImplNativeSamurai::validate() {
    JST_CHECK(FilterTapsImpl::validate());

    const U64 elementCount =
        validatedOutputSizeBytes / static_cast<U64>(DataTypeSize(DataType::CF32));
    const U64 blockCount = elementCount / kThreadsPerBlock +
                           (elementCount % kThreadsPerBlock != 0);
    if (blockCount > kMaxGridSizeX) {
        JST_ERROR("[MODULE_FILTER_TAPS_SAMURAI] Output size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result FilterTapsImplNativeSamurai::create() {
    JST_CHECK(FilterTapsImpl::create());

    const U64 heads = center.size();
    Tensor hostOffsets;
    JST_CHECK(hostOffsets.create(DeviceType::CPU, DataType::CF32, {heads}));
    for (U64 c = 0; c < heads; ++c) {
        const F64 ratio = center[c] / sampleRate;
        const F32 hi = static_cast<F32>(ratio);
        const F32 lo = static_cast<F32>(ratio - static_cast<F64>(hi));
        hostOffsets.at<CF32>(c) = {hi, lo};
    }

    JST_CHECK(detail::CopyTensorToDevice(offsetsTensor,
                                         device(),
                                         hostOffsets,
                                         {.residency = Residency::Shared}));

    specs = {
        {"N", coeffs.size()},
        {"TAPS", taps},
    };
    return Result::SUCCESS;
}

Result FilterTapsImplNativeSamurai::computeInitialize() {
    JST_CHECK(createKernel(kKernelName, kKernelSource, specs));
    kernelCreated = true;
    return Result::SUCCESS;
}

Result FilterTapsImplNativeSamurai::computeSubmit(void* submitContext) {
    const U64 elementCount = coeffs.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const FilterTapsScalars scalars{
        static_cast<F32>((bandwidth / sampleRate) / 2.0),
    };
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return scheduleKernel(kKernelName, submitContext, grid, {&offsetsTensor, &coeffs},
                          &scalars, sizeof(scalars));
}

Result FilterTapsImplNativeSamurai::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(destroyKernel(kKernelName));
    }
    kernelCreated = false;
    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(FilterTapsImplNativeSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(FilterTapsImplNativeSamurai, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
