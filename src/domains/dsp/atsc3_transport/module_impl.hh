#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_TRANSPORT_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_TRANSPORT_MODULE_IMPL_HH

#include <atomic>
#include <memory>
#include <string>
#include <string_view>

#include <jetstream/domains/dsp/atsc3_transport/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/parser.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct Atsc3TransportState {
    std::atomic<U64> byteCount{0};
};

struct Atsc3TransportSelector {
    bool automatic = true;
    bool byChannel = false;
    U64 serviceId = 0;
    U64 majorChannel = 0;
    U64 minorChannel = 0;
};

struct Atsc3TransportImpl : public Module::Impl, public DynamicConfig<Atsc3Transport> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

    static bool ParseNumber(std::string_view text, U64& value);

 protected:
    static constexpr U64 kMaximumChunkBytes = 16777216;

    Tensor packets;
    Tensor stream;

    Atsc3TransportSelector validatedSelector;

    Atsc3TransportSelector selector;

    std::shared_ptr<Atsc3TransportState> state;
    Tools::Snapshot<std::string> selectedService{std::string()};
    Tools::Snapshot<U64> segments{0};
    Tools::Snapshot<U64> droppedSegments{0};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_TRANSPORT_MODULE_IMPL_HH
