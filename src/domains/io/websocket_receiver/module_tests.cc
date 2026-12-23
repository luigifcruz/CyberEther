#include <catch2/catch_test_macros.hpp>

#include <any>
#include <array>
#include <chrono>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>

#include "jetstream/config.hh"
#include "jetstream/domains/io/websocket_receiver/module.hh"
#include "jetstream/domains/io/websocket_transmitter/module.hh"
#include "jetstream/module_interface.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "module_guard.hh"
#include "module_impl.hh"
#include "test_server.hh"

using namespace Jetstream;

namespace {

#ifdef JETSTREAM_LOADER_CPPHTTPLIB_AVAILABLE
constexpr bool kNativeServerAvailable = true;
#else
constexpr bool kNativeServerAvailable = false;
#endif

void RequireReceiverValidationResult(const Registry::ModuleRegistration& impl,
                                       const Modules::WebsocketReceiver& config,
                                       const Result expected) {
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("websocket_receiver", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);

    Result result = Result::SUCCESS;
    REQUIRE_NOTHROW(result = module->create("test", config, {}));
    REQUIRE(result == expected);
    REQUIRE(module->state() == (expected == Result::INCOMPLETE
                                    ? Module::State::INCOMPLETE
                                    : Module::State::ERRORED));
    REQUIRE(module->interface()->outputs().empty());
    REQUIRE(module->outputs().empty());

    const auto& retained =
        static_cast<const Modules::WebsocketReceiver&>(module->config());
    REQUIRE(retained.url == Modules::WebsocketReceiver{}.url);
    REQUIRE(retained.dataType == Modules::WebsocketReceiver{}.dataType);
    REQUIRE(retained.numberOfBatches == Modules::WebsocketReceiver{}.numberOfBatches);
    REQUIRE(retained.numberOfTimeSamples ==
            Modules::WebsocketReceiver{}.numberOfTimeSamples);
    REQUIRE(retained.bufferMultiplier == Modules::WebsocketReceiver{}.bufferMultiplier);
}

void RequireReceiverValidationSuccess(const Registry::ModuleRegistration& impl,
                                        const Modules::WebsocketReceiver& config) {
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("websocket_receiver", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);

    auto* receiver = module->getImpl<Modules::WebsocketReceiverImpl>();
    REQUIRE(receiver != nullptr);
    *receiver->candidate() = config;
    REQUIRE(receiver->validate() == Result::SUCCESS);
    REQUIRE(module->state() == Module::State::NONE);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("WebSocket Receiver module rejects invalid configuration during validation",
          "[modules][websocket_receiver][validation][phase]") {
    const auto implementations = Registry::ListAvailableModules("websocket_receiver");
    if (implementations.empty()) {
        SUCCEED("WebSocket Receiver module is unavailable in this build.");
        return;
    }

    for (const auto& impl : implementations) {
        SECTION("numberOfBatches must be > 0") {
            Modules::WebsocketReceiver config;
            config.numberOfBatches = 0;
            RequireReceiverValidationResult(impl, config, Result::ERROR);
        }

        SECTION("numberOfTimeSamples must be > 0") {
            Modules::WebsocketReceiver config;
            config.numberOfTimeSamples = 0;
            RequireReceiverValidationResult(impl, config, Result::ERROR);
        }

        SECTION("bufferMultiplier must be > 0") {
            Modules::WebsocketReceiver config;
            config.bufferMultiplier = 0;
            RequireReceiverValidationResult(impl, config, Result::ERROR);
        }

        SECTION("dataType must be valid") {
            Modules::WebsocketReceiver config;
            config.dataType = "CS8";
            RequireReceiverValidationResult(impl, config, Result::ERROR);
        }

        SECTION("url must be non-empty") {
            Modules::WebsocketReceiver config;
            config.url = "";
            RequireReceiverValidationResult(impl, config, Result::INCOMPLETE);
        }

        SECTION("url syntax must be valid") {
            for (const std::string& url : {
                     "http://localhost:8765",
                     "ws://localhost:8765/feed#fragment",
                     "ws:///feed",
                 }) {
                DYNAMIC_SECTION(url) {
                    Modules::WebsocketReceiver config;
                    config.url = url;
                    RequireReceiverValidationResult(impl, config, Result::ERROR);
                }
            }
        }

#ifndef JST_OS_BROWSER
        SECTION("native URL syntax must be valid") {
            for (const std::string& url : {
                     "ws://:8765/feed",
                     "ws://localhost:not-a-port/feed",
                     "ws://[2001:db8::1/feed",
                 }) {
                DYNAMIC_SECTION(url) {
                    Modules::WebsocketReceiver config;
                    config.url = url;
                    RequireReceiverValidationResult(impl, config, Result::ERROR);
                }
            }
        }
#endif

        SECTION("output dimensions must not overflow") {
            Modules::WebsocketReceiver config;
            config.numberOfBatches = std::numeric_limits<U64>::max();
            config.numberOfTimeSamples = 2;
            RequireReceiverValidationResult(impl, config, Result::ERROR);
        }

        SECTION("output byte size must not overflow") {
            Modules::WebsocketReceiver config;
            config.dataType = "CF32";
            config.numberOfBatches = std::numeric_limits<U64>::max() /
                                     DataTypeSize(DataType::CF32) + 1;
            config.numberOfTimeSamples = 1;
            config.bufferMultiplier = 1;
            RequireReceiverValidationResult(impl, config, Result::ERROR);
        }

        SECTION("circular buffer size must not overflow") {
            Modules::WebsocketReceiver config;
            config.dataType = "U8";
            config.numberOfBatches = std::numeric_limits<U64>::max() / 2 + 1;
            config.numberOfTimeSamples = 1;
            config.bufferMultiplier = 2;
            RequireReceiverValidationResult(impl, config, Result::ERROR);
        }

        SECTION("output allocation must be representable") {
            Modules::WebsocketReceiver config;
            config.dataType = "U8";
            config.numberOfBatches = std::numeric_limits<std::size_t>::max();
            config.numberOfTimeSamples = 1;
            config.bufferMultiplier = 1;
            RequireReceiverValidationResult(impl, config, Result::ERROR);
        }
    }
}

TEST_CASE("WebSocket Receiver supported dtypes validate without network access",
          "[modules][websocket_receiver][validation]") {
    const auto implementations = Registry::ListAvailableModules("websocket_receiver");
    if (implementations.empty()) {
        SUCCEED("WebSocket Receiver module is unavailable in this build.");
        return;
    }

    const std::array<std::string, 10> validTypes = {
        "CF32", "F32", "CI8", "I8", "CU8",
        "U8", "CI16", "I16", "CU16", "U16",
    };
    for (const auto& impl : implementations) {
        for (const auto& dataType : validTypes) {
            DYNAMIC_SECTION("type=" << dataType << " device=" << impl.device) {
                Modules::WebsocketReceiver config;
                config.dataType = dataType;
                config.numberOfBatches = 2;
                config.numberOfTimeSamples = 64;
                config.bufferMultiplier = 2;
                RequireReceiverValidationSuccess(impl, config);
            }
        }
    }
}

#ifndef JST_OS_BROWSER
TEST_CASE("WebSocket Receiver module rolls back native URL validation rejection",
          "[modules][websocket_receiver][validation][reconfigure]") {
    Tests::WebsocketTestServer server;
    REQUIRE(server.valid());

    const auto implementations = Registry::ListAvailableModules("websocket_receiver");
    REQUIRE(!implementations.empty());
    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("device=" << impl.device << " runtime=" << impl.runtime) {
            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("websocket_receiver", impl.device, impl.runtime,
                                          impl.provider, module) == Result::SUCCESS);

            Modules::WebsocketReceiver config;
            config.url = server.url();
            config.dataType = "U8";
            config.numberOfBatches = 1;
            config.numberOfTimeSamples = 1;
            config.bufferMultiplier = 1;
            REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
            const auto& output = module->outputs().at("signal").tensor;
            REQUIRE(output.hasAttribute("sampleAxis"));
            REQUIRE(output.attribute("sampleAxis").type() == typeid(Index));
            REQUIRE(std::any_cast<Index>(output.attribute("sampleAxis")) == Index{1});
            REQUIRE(output.hasAttribute("batchAxis"));
            REQUIRE(output.attribute("batchAxis").type() == typeid(Index));
            REQUIRE(std::any_cast<Index>(output.attribute("batchAxis")) == Index{0});
            REQUIRE_FALSE(output.hasAttribute("channelAxis"));
            const auto outputId = output.id();

            Parser::Map rejected;
            rejected["url"] = std::string("ws://localhost:not-a-port/feed");
            REQUIRE(module->reconfigure(rejected) == Result::ERROR);
            REQUIRE(module->state() == Module::State::CREATED);
            const auto& retained =
                static_cast<const Modules::WebsocketReceiver&>(module->config());
            REQUIRE(retained.url == config.url);
            REQUIRE(module->outputs().at("signal").tensor.id() == outputId);

            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}
#endif

TEST_CASE("WebSocket Receiver resets throughput to zero when the server disconnects",
          "[modules][websocket_receiver][throughput]") {
    if (!kNativeServerAvailable) {
        SUCCEED("Native WebSocket server is unavailable in this build.");
        return;
    }

    const auto implementations = Registry::ListAvailableModules("websocket_receiver");
    if (implementations.empty()) {
        SUCCEED("WebSocket Receiver module is unavailable in this build.");
        return;
    }

    const auto transmitterImplementations = Registry::ListAvailableModules("websocket_transmitter");
    if (transmitterImplementations.empty()) {
        SUCCEED("WebSocket Transmitter module is unavailable in this build.");
        return;
    }

    constexpr U64 kSamples = 4096;
    constexpr U64 kBufferMultiplier = 4;
    constexpr U16 kMinPort = 30000;
    constexpr U16 kMaxPort = 60000;
    constexpr U64 kPortAttempts = 32;
    constexpr U64 kMaxWaitIterations = 500;
    constexpr U64 kDisconnectWaitIterations = 40;
    constexpr auto kPollStep = std::chrono::milliseconds(10);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto& transmitterImpl = transmitterImplementations.front();
            Tensor input;
            REQUIRE(input.create(transmitterImpl.device, DataType::U8, {1, kSamples}) == Result::SUCCESS);

            TensorMap inputs;
            inputs["buffer"].requested("source", "buffer");
            inputs["buffer"].tensor = input;

            std::random_device entropy;
            std::uniform_int_distribution<U16> distribution(kMinPort, kMaxPort);
            TestSupport::ModuleGuard transmitter;
            U16 port = 0;
            for (U64 attempt = 0; attempt < kPortAttempts; ++attempt) {
                const U16 candidatePort = distribution(entropy);
                REQUIRE(Registry::BuildModule("websocket_transmitter",
                                              transmitterImpl.device,
                                              transmitterImpl.runtime,
                                              transmitterImpl.provider,
                                              transmitter.module) == Result::SUCCESS);

                Modules::WebsocketTransmitter transmitterConfig;
                transmitterConfig.mode = "server";
                transmitterConfig.address = "127.0.0.1";
                transmitterConfig.port = candidatePort;
                if (transmitter.module->create("transmitter", transmitterConfig, inputs) == Result::SUCCESS) {
                    port = candidatePort;
                    break;
                }
                transmitter.module.reset();
            }
            REQUIRE(port != 0);

            transmitter.runtime = std::make_unique<Runtime>("transmitter_runtime",
                                                            transmitterImpl.device,
                                                            transmitterImpl.runtime);
            REQUIRE(transmitter.runtime->create({{"transmitter", transmitter.module}}) == Result::SUCCESS);

            TestSupport::ModuleGuard receiver;
            REQUIRE(Registry::BuildModule("websocket_receiver",
                                          impl.device,
                                          impl.runtime,
                                          impl.provider,
                                          receiver.module) == Result::SUCCESS);

            Modules::WebsocketReceiver receiverConfig;
            receiverConfig.url = "ws://127.0.0.1:" + std::to_string(port);
            receiverConfig.dataType = "U8";
            receiverConfig.numberOfBatches = 1;
            receiverConfig.numberOfTimeSamples = kSamples;
            receiverConfig.bufferMultiplier = kBufferMultiplier;
            REQUIRE(receiver.module->create("receiver", receiverConfig, {}) == Result::SUCCESS);

            receiver.runtime = std::make_unique<Runtime>("receiver_runtime", impl.device, impl.runtime);
            REQUIRE(receiver.runtime->create({{"receiver", receiver.module}}) == Result::SUCCESS);

            U64 clients = 0;
            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
                REQUIRE(transmitter.module->readout<U64>("clients", clients) == Result::SUCCESS);
                if (clients > 0) {
                    break;
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(clients > 0);

            F32 throughput = 0.0f;
            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
                TestSupport::StepRuntime(*transmitter.runtime, "transmitter");
                TestSupport::StepRuntime(*receiver.runtime, "receiver");
                REQUIRE(receiver.module->readout<F32>("throughput", throughput) == Result::SUCCESS);
                if (throughput > 0.0f) {
                    break;
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(throughput > 0.0f);

            REQUIRE(transmitter.destroy() == Result::SUCCESS);

            for (U64 iteration = 0; iteration < kDisconnectWaitIterations; ++iteration) {
                REQUIRE(receiver.module->readout<F32>("throughput", throughput) == Result::SUCCESS);
                if (throughput == 0.0f) {
                    break;
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(throughput == 0.0f);

            REQUIRE(receiver.destroy() == Result::SUCCESS);
        }
    }
}
