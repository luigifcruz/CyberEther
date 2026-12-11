#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <limits>
#include <string>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxIndex = std::numeric_limits<U32>::max();
constexpr const char* kPilotEqualizerKernelName = "pilot_equalizer_kernel";

constexpr const char* kPilotEqualizerKernelSource = R"samurai(
(kernel pilot_equalizer_kernel
  (workgroup 256 1 1)
  (spec (HAS_SYMBOL_CORRECTION Bool))
  (params
    (spectra                (Buf CF32))
    (channel                (Buf CF32))
    (cellMap                (Buf U32))
    (symbolCorrection       (Buf F32))
    (cells                  (MutBuf CF32))
    (reliability            (MutBuf F32))
    (cellCount              U32)
    (fftSize                U32)
    (activeStart            U32)
    (symbolCount            U32)
    (carrierCount           U32)
    (halfSpan               F32)
    (inverseCarriers        F32)
    (spectraOffset          U32)
    (channelOffset          U32)
    (cellMapOffset          U32)
    (symbolCorrectionOffset U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index cellCount)
      (let ((entry (load cellMap (+ cellMapOffset index)))
            (symbol (>> entry 16u32))
            (carrier (& entry 65535u32)))
        (if (and (< symbol symbolCount) (< carrier carrierCount))
          (let ((value (load spectra (+ spectraOffset (+ (+ (* symbol fftSize) activeStart) carrier))))
                (response (load channel (+ channelOffset carrier)))
                (divisorRe response.re)
                (divisorIm response.im)
                (gain 1.0f))
            (when-const HAS_SYMBOL_CORRECTION
              (let ((base (+ symbolCorrectionOffset (* symbol 4u32)))
                    (amplitude (load symbolCorrection base))
                    (intercept (load symbolCorrection (+ base 1u32)))
                    (slope (load symbolCorrection (+ base 2u32)))
                    (position (* (- (cast F32 carrier) halfSpan) inverseCarriers))
                    (twoPi 6.283185307179586)
                    (phase (+ (cast F64 intercept) (* (cast F64 slope) (cast F64 position))))
                    (wrapped (cast F32 (- phase (* twoPi (rint (/ phase twoPi))))))
                    (correctionRe (* amplitude (cos wrapped)))
                    (correctionIm (* amplitude (sin wrapped))))
                (set! divisorRe (- (* response.re correctionRe) (* response.im correctionIm)))
                (set! divisorIm (+ (* response.re correctionIm) (* response.im correctionRe)))
                (set! gain (load symbolCorrection (+ base 3u32)))))
            (let ((power (+ (* divisorRe divisorRe) (* divisorIm divisorIm)))
                  (weight (* (+ (* response.re response.re) (* response.im response.im)) gain)))
              (if (and (isfinite power) (and (>= power 1e-30f) (isfinite weight)))
                  (let ((inversePower (/ 1.0f power)))
                    (store cells index (cf32 (* (+ (* value.re divisorRe) (* value.im divisorIm)) inversePower)
                                             (* (- (* value.im divisorRe) (* value.re divisorIm)) inversePower)))
                    (store reliability index weight))
                  (let ()
                    (store cells index (cf32 0.0f 0.0f))
                    (store reliability index 0.0f)))))
          (let ()
            (store cells index (cf32 0.0f 0.0f))
            (store reliability index 0.0f)))))))
)samurai";

struct PilotEqualizerScalars {
    U32 cellCount;
    U32 fftSize;
    U32 activeStart;
    U32 symbolCount;
    U32 carrierCount;
    F32 halfSpan;
    F32 inverseCarriers;
    U32 spectraOffset;
    U32 channelOffset;
    U32 cellMapOffset;
    U32 symbolCorrectionOffset;
};

}  // namespace

template<DeviceType D>
struct PilotEqualizerImplSamurai : public PilotEqualizerImpl,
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
    Result validateInput(const std::string& name, DataType expected) const;

    bool kernelCreated = false;
    Tensor unusedSymbolCorrection;
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result PilotEqualizerImplSamurai<D>::validateInput(const std::string& name, const DataType expected) const {
    if (!inputs().contains(name)) {
        return Result::SUCCESS;
    }

    const Tensor& tensor = inputs().at(name).tensor;
    if (!tensor.validShape() || tensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (tensor.dtype() != expected) {
        JST_ERROR("[MODULE_PILOT_EQUALIZER_SAMURAI] Unsupported '{}' data type: {}.", name, tensor.dtype());
        return Result::ERROR;
    }

    if (tensor.offset() > kMaxIndex - tensor.size()) {
        JST_ERROR("[MODULE_PILOT_EQUALIZER_SAMURAI] Input '{}' exceeds the 32-bit index range.", name);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result PilotEqualizerImplSamurai<D>::validate() {
    JST_CHECK(PilotEqualizerImpl::validate());

    JST_CHECK(validateInput("spectra", DataType::CF32));
    JST_CHECK(validateInput("channel", DataType::CF32));
    JST_CHECK(validateInput("cellMap", DataType::U32));
    JST_CHECK(validateInput("symbolCorrection", DataType::F32));

    if (inputs().contains("cellMap")) {
        const U64 cells = inputs().at("cellMap").tensor.size();
        if ((cells + kThreadsPerBlock - 1) / kThreadsPerBlock > this->maxGridSize().x) {
            JST_ERROR("[MODULE_PILOT_EQUALIZER_SAMURAI] Cell count ({}) exceeds the device grid limit.", cells);
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result PilotEqualizerImplSamurai<D>::create() {
    JST_CHECK(PilotEqualizerImpl::create());

    if (!hasSymbolCorrection) {
        JST_CHECK(unusedSymbolCorrection.create(device(), DataType::F32, {kCorrectionFields}));
    }

    specs = {
        {"HAS_SYMBOL_CORRECTION", hasSymbolCorrection},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result PilotEqualizerImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kPilotEqualizerKernelName, kPilotEqualizerKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result PilotEqualizerImplSamurai<D>::computeSubmit(const Handle& handle) {
    const Tensor& correctionTensor = hasSymbolCorrection ? symbolCorrection : unusedSymbolCorrection;
    const PilotEqualizerScalars scalars{
        static_cast<U32>(cellCount),
        static_cast<U32>(fftSize),
        static_cast<U32>(activeStart),
        static_cast<U32>(symbolCount),
        static_cast<U32>(activeCarriers),
        0.5f * static_cast<F32>(activeCarriers - 1),
        1.0f / static_cast<F32>(activeCarriers),
        static_cast<U32>(spectra.offset()),
        static_cast<U32>(channel.offset()),
        static_cast<U32>(cellMap.offset()),
        hasSymbolCorrection ? static_cast<U32>(symbolCorrection.offset()) : 0u,
    };
    const Extent3D<U64> grid = {
        (cellCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };

    return this->scheduleKernel(kPilotEqualizerKernelName, handle, grid,
                                {&spectra, &channel, &cellMap, &correctionTensor, &cells, &reliability},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result PilotEqualizerImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kPilotEqualizerKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(PilotEqualizerImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(PilotEqualizerImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(PilotEqualizerImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
