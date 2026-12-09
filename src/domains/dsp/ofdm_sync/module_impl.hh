#ifndef JETSTREAM_DOMAINS_DSP_OFDM_SYNC_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_OFDM_SYNC_MODULE_IMPL_HH

#include <jetstream/domains/dsp/ofdm_sync/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct OfdmSyncImpl : public Module::Impl, public DynamicConfig<OfdmSync> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result reconfigure() override;

 protected:
    struct Phases {
        F64 base = 0.0;
        F64 symbolStep = 0.0;
        F64 sampleStep = 0.0;
    };

    Result readPhases(Phases& phases) const;

    Tensor signal;
    Tensor symbols;

    U64 symbolStride = 0;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_OFDM_SYNC_MODULE_IMPL_HH
