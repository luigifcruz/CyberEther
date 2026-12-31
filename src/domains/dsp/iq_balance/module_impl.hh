#ifndef JETSTREAM_DOMAINS_DSP_IQ_BALANCE_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_IQ_BALANCE_MODULE_IMPL_HH

#include <jetstream/domains/dsp/iq_balance/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct IqBalanceImpl : public Module::Impl, public DynamicConfig<IqBalance> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr F64 kTinyPower = 1e-30;
    static constexpr F64 kMaximumCircularity = 0.5;

    Tensor input;
    Tensor output;

    Index validatedSampleAxis = 0;

    Index sampleAxis = 0;
    U64 sampleCount = 0;
    U64 laneCount = 0;
    U64 historyLimit = 0;
    F64 detectionThreshold = 0.0;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_IQ_BALANCE_MODULE_IMPL_HH
