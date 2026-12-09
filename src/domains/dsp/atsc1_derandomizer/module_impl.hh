#ifndef JETSTREAM_DOMAINS_DSP_ATSC1_DERANDOMIZER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC1_DERANDOMIZER_MODULE_IMPL_HH

#include <jetstream/domains/dsp/atsc1_derandomizer/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct Atsc1DerandomizerImpl : public Module::Impl, public DynamicConfig<Atsc1Derandomizer> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kPacketBytes = 187;
    static constexpr I64 kFieldPackets = 312;

    Tensor inputPayload;
    Tensor inputValid;
    Tensor payload;
    Tensor valid;

    U64 batchCount = 0;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC1_DERANDOMIZER_MODULE_IMPL_HH
