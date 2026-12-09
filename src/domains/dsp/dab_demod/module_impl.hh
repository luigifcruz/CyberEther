#ifndef JETSTREAM_DOMAINS_DSP_DAB_DEMOD_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_DAB_DEMOD_MODULE_IMPL_HH

#include <jetstream/domains/dsp/dab_demod/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct DabDemodImpl : public Module::Impl, public DynamicConfig<DabDemod> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kFftSize = 2048;
    static constexpr U64 kSymbols = 76;
    static constexpr U64 kCarriers = 1536;
    static constexpr U64 kHalfCarriers = kCarriers / 2;
    static constexpr U64 kLowestBin = kFftSize / 2 - kHalfCarriers;
    static constexpr F32 kMagnitudeFloor = 1e-12f;
    static constexpr F32 kScaleFloor = 1e-6f;

    Tensor spectra;
    Tensor symbols;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DAB_DEMOD_MODULE_IMPL_HH
