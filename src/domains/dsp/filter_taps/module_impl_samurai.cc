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
constexpr const char* kFilterTapsKernelName = "filter_taps_kernel";
constexpr const char* kFilterTapsKernelSource = R"samurai(
(kernel filter_taps_kernel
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

template<DeviceType D>
struct FilterTapsImplSamurai : public FilterTapsImpl,
                               public SamuraiRuntimeContext<D>,
                               public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result reconfigure() final;
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Tensor offsetsTensor;
    Samurai::SpecMap specs;

    Result uploadOffsets();
};

template<DeviceType D>
Result FilterTapsImplSamurai<D>::validate() {
    JST_CHECK(FilterTapsImpl::validate());

    const U64 elementCount =
        validatedOutputSizeBytes / static_cast<U64>(DataTypeSize(DataType::CF32));
    const U64 blockCount = elementCount / kThreadsPerBlock +
                           (elementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_FILTER_TAPS_SAMURAI] Output size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result FilterTapsImplSamurai<D>::create() {
    JST_CHECK(FilterTapsImpl::create());

    Buffer::Config offsetsConfig{};
    offsetsConfig.residency = Residency::Shared;
    JST_CHECK(offsetsTensor.create(device(), DataType::CF32, {center.size()}, offsetsConfig));
    JST_CHECK(uploadOffsets());

    specs = {
        {"N", coeffs.size()},
        {"TAPS", taps},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result FilterTapsImplSamurai<D>::reconfigure() {
    JST_CHECK(FilterTapsImpl::reconfigure());

    return uploadOffsets();
}

template<DeviceType D>
Result FilterTapsImplSamurai<D>::uploadOffsets() {
    const U64 heads = center.size();
    Tensor hostOffsets;
    JST_CHECK(hostOffsets.create(DeviceType::CPU, DataType::CF32, {heads}));
    for (U64 c = 0; c < heads; ++c) {
        const F64 ratio = center[c] / sampleRate;
        const F32 hi = static_cast<F32>(ratio);
        const F32 lo = static_cast<F32>(ratio - static_cast<F64>(hi));
        hostOffsets.at<CF32>(c) = {hi, lo};
    }
    JST_CHECK(offsetsTensor.copyFrom(hostOffsets));

    return Result::SUCCESS;
}

template<DeviceType D>
Result FilterTapsImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kFilterTapsKernelName, kFilterTapsKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result FilterTapsImplSamurai<D>::computeSubmit(const Handle& handle) {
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
    return this->scheduleKernel(kFilterTapsKernelName, handle, grid, {&offsetsTensor, &coeffs},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result FilterTapsImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kFilterTapsKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(FilterTapsImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(FilterTapsImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(FilterTapsImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
