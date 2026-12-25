#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_ALP_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_ALP_MODULE_IMPL_HH

#include <atomic>
#include <memory>

#include <jetstream/domains/dsp/atsc3_alp/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/parser.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct Atsc3AlpState {
    std::atomic<U64> datagramCount{0};
    Tools::Snapshot<Parser::Map> serviceList{Parser::Map{}};
};

struct Atsc3AlpImpl : public Module::Impl, public DynamicConfig<Atsc3Alp> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kMaximumDatagramBytes = 65535;
    static constexpr U64 kLengthBytes = 4;

    Tensor payload;
    Tensor valid;
    Tensor corePayload;
    Tensor coreValid;
    Tensor packets;

    bool validatedHasCore = false;
    U64 validatedCapacity = 0;

    bool hasCore = false;
    U64 rowCount = 0;
    U64 rowBytes = 0;
    U64 coreRowCount = 0;
    U64 coreRowBytes = 0;

    std::shared_ptr<Atsc3AlpState> state;
    Tools::Snapshot<U64> alpPackets{0};
    Tools::Snapshot<U64> datagrams{0};
    Tools::Snapshot<U64> skippedPackets{0};
    Tools::Snapshot<Parser::Map> serviceTable{Parser::Map{}};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_ALP_MODULE_IMPL_HH
