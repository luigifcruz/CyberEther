#ifndef JETSTREAM_DOMAINS_DSP_PILOT_EQUALIZER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_PILOT_EQUALIZER_MODULE_IMPL_HH

#include <jetstream/domains/dsp/pilot_equalizer/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct PilotEqualizerImpl : public Module::Impl, public DynamicConfig<PilotEqualizer> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result reconfigure() override;

 protected:
    static constexpr U64 kCorrectionFields = 4;
    static constexpr U32 kCarrierBits = 16;
    static constexpr U32 kCarrierMask = (1u << kCarrierBits) - 1;

    Tensor spectra;
    Tensor channel;
    Tensor cellMap;
    Tensor symbolCorrection;
    Tensor cells;
    Tensor reliability;

    U64 validatedCarrierCount = 0;

    bool hasSymbolCorrection = false;
    U64 symbolCount = 0;
    U64 fftSize = 0;
    U64 activeCarriers = 0;
    U64 cellCount = 0;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_PILOT_EQUALIZER_MODULE_IMPL_HH
