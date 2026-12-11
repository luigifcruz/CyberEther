#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <limits>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxIndex = std::numeric_limits<U32>::max();
constexpr const char* kOfdmSyncKernelName = "ofdm_sync_kernel";

constexpr const char* kOfdmSyncKernelSource = R"samurai(
(kernel ofdm_sync_kernel
  (workgroup 256 1 1)
  (spec (FFT_SHIFT Bool))
  (params
    (signal           (Buf CF32))
    (symbols          (MutBuf CF32))
    (sampleCount      U32)
    (fftSize          U32)
    (symbolStride     U32)
    (firstSample      U32)
    (basePhase        F64)
    (symbolPhaseStep  F64)
    (samplePhaseStep  F64))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index sampleCount)
      (let ((symbol (/ index fftSize))
            (sample (% index fftSize))
            (value (load signal (+ firstSample (+ (* symbol symbolStride) sample))))
            (twoPi 6.283185307179586)
            (phase (+ (+ basePhase (* (cast F64 symbol) symbolPhaseStep))
                      (* (cast F64 sample) samplePhaseStep)))
            (wrapped (cast F32 (- phase (* twoPi (rint (/ phase twoPi))))))
            (cosine (cos wrapped))
            (sine (sin wrapped)))
        (when-const FFT_SHIFT
          (when (!= (& sample 1u32) 0u32)
            (set! cosine (- 0.0f cosine))
            (set! sine (- 0.0f sine))))
        (store symbols index (cf32 (- (* value.re cosine) (* value.im sine))
                                   (+ (* value.re sine) (* value.im cosine))))))))
)samurai";

struct OfdmSyncScalars {
    U32 sampleCount;
    U32 fftSize;
    U32 symbolStride;
    U32 firstSample;
    F64 basePhase;
    F64 symbolPhaseStep;
    F64 samplePhaseStep;
};

}  // namespace

template<DeviceType D>
struct OfdmSyncImplSamurai : public OfdmSyncImpl,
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
Result OfdmSyncImplSamurai<D>::validate() {
    JST_CHECK(OfdmSyncImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& signalTensor = inputs().at("signal").tensor;
    if (!signalTensor.validShape() || signalTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (signalTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_OFDM_SYNC_SAMURAI] Unsupported 'signal' data type: {}.", signalTensor.dtype());
        return Result::ERROR;
    }

    if (signalTensor.offset() > kMaxIndex - signalTensor.size()) {
        JST_ERROR("[MODULE_OFDM_SYNC_SAMURAI] Input 'signal' exceeds the 32-bit index range.");
        return Result::ERROR;
    }

    const auto& config = *candidate();
    const U64 sampleCount = config.symbolCount * config.fftSize;
    if (sampleCount > kMaxIndex) {
        JST_ERROR("[MODULE_OFDM_SYNC_SAMURAI] Output size ({}) exceeds the 32-bit index range.", sampleCount);
        return Result::ERROR;
    }

    if ((sampleCount + kThreadsPerBlock - 1) / kThreadsPerBlock > this->maxGridSize().x) {
        JST_ERROR("[MODULE_OFDM_SYNC_SAMURAI] Output size ({}) exceeds the device grid limit.", sampleCount);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result OfdmSyncImplSamurai<D>::create() {
    JST_CHECK(OfdmSyncImpl::create());

    specs = {
        {"FFT_SHIFT", fftShift},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result OfdmSyncImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kOfdmSyncKernelName, kOfdmSyncKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result OfdmSyncImplSamurai<D>::computeSubmit(const Handle& handle) {
    Phases phases;
    JST_CHECK(readPhases(phases));

    const U64 sampleCount = symbolCount * fftSize;
    const OfdmSyncScalars scalars{
        static_cast<U32>(sampleCount),
        static_cast<U32>(fftSize),
        static_cast<U32>(symbolStride),
        static_cast<U32>(signal.offset() + startOffset + guardInterval),
        phases.base,
        phases.symbolStep,
        phases.sampleStep,
    };
    const Extent3D<U64> grid = {
        (sampleCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };

    return this->scheduleKernel(kOfdmSyncKernelName, handle, grid, {&signal, &symbols},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result OfdmSyncImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kOfdmSyncKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(OfdmSyncImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(OfdmSyncImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(OfdmSyncImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
