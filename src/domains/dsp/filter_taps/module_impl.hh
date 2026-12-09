#ifndef JETSTREAM_DOMAINS_DSP_FILTER_TAPS_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_FILTER_TAPS_MODULE_IMPL_HH

#include <jetstream/domains/dsp/filter_taps/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct FilterTapsImpl : public Module::Impl, public DynamicConfig<FilterTaps> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;
    Result reconfigure() override;

 protected:
    Tensor coeffs;
    U64 validatedOutputSizeBytes = 0;
    F32 validatedSampleRateMetadata = 0.0f;
    F32 validatedBandwidthMetadata = 0.0f;
    std::vector<F32> validatedCenterMetadata;

    void attachMetadata();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_FILTER_TAPS_MODULE_IMPL_HH
