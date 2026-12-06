#include <jetstream/domains/io/tcp_transmitter/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/io/tcp_transmitter/module.hh>

namespace Jetstream::Blocks {

struct TcpTransmitterImpl : public Block::Impl,
                            public DynamicConfig<Blocks::TcpTransmitter> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::TcpTransmitter> moduleConfig =
        std::make_shared<Modules::TcpTransmitter>();
};

Result TcpTransmitterImpl::configure() {
    moduleConfig->mode = mode;
    moduleConfig->address = address;
    moduleConfig->port = port;

    return Result::SUCCESS;
}

Result TcpTransmitterImpl::define() {
    const bool client = candidate()->mode == "client";

    JST_CHECK(defineInterfaceInput("buffer",
                                   "Input",
                                   "The input buffer containing samples "
                                   "to send over TCP."));

    JST_CHECK(defineInterfaceConfig("mode",
                                    "Mode",
                                    "Serve clients or connect to a receiver.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Server"}, {"value", "server"}},
                                        Parser::Map{{"label", "Client"}, {"value", "client"}},
                                    }}}));

    JST_CHECK(defineInterfaceConfig("address",
                                    "Address",
                                    client ? "Receiver address to connect to." : "Local address to listen on.",
                                    {{"type", "text"}}));

    JST_CHECK(defineInterfaceConfig("port",
                                    "Port",
                                    client ? "Receiver port to connect to." : "Local port to listen on.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceMetric("throughput",
                                    "Throughput",
                                    "Smoothed recent send rate.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto throughput = moduleReadout<F32>("tcp_transmitter", "throughput");
            if (!throughput) {
                return std::string("N/A");
            }
            return jst::fmt::format("{:.1f} MB/s", *throughput);
        }));

    if (client) {
        JST_CHECK(defineInterfaceMetric("connection",
                                        "Connection",
                                        "Whether the receiver is connected.",
                                        {{"type", "label"}},
            [this]() -> std::any {
                const auto connected = moduleReadout<bool>("tcp_transmitter", "connected");
                if (!connected) {
                    return std::string("N/A");
                }
                return std::string(*connected ? "Connected" : "Connecting");
            }));
    } else {
        JST_CHECK(defineInterfaceMetric("clients",
                                        "Clients",
                                        "Clients connected right now.",
                                        {{"type", "label"}},
            [this]() -> std::any {
                const auto clients = moduleReadout<U64>("tcp_transmitter", "clients");
                if (!clients) {
                    return std::string("N/A");
                }
                return std::to_string(*clients);
            }));
    }

    return Result::SUCCESS;
}

Result TcpTransmitterImpl::create() {
    JST_CHECK(moduleCreate("tcp_transmitter", moduleConfig, {
        {"buffer", inputs().at("buffer")}
    }));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(TcpTransmitterImpl, {"tcp_transmitter"});

}  // namespace Jetstream::Blocks
