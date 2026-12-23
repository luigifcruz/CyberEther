#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <memory>
#include <random>
#include <string>
#include <thread>

#include "jetstream/domains/io/tcp_receiver/module.hh"
#include "jetstream/domains/io/tcp_transmitter/module.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "module_guard.hh"

using namespace Jetstream;

namespace {

constexpr U64 kSamples = 4096;
constexpr U64 kBufferMultiplier = 4;
constexpr U16 kMinPort = 30000;
constexpr U16 kMaxPort = 60000;
constexpr U64 kPortAttempts = 32;
constexpr U64 kMaxWaitIterations = 500;
constexpr U64 kDisconnectWaitIterations = 40;
constexpr auto kPollStep = std::chrono::milliseconds(10);

U16 BindTransmitter(const Registry::ModuleRegistration& impl,
                    const TensorMap& inputs,
                    TestSupport::ModuleGuard& guard) {
    std::random_device entropy;
    std::uniform_int_distribution<U16> distribution(kMinPort, kMaxPort);

    for (U64 attempt = 0; attempt < kPortAttempts; ++attempt) {
        const U16 port = distribution(entropy);
        REQUIRE(Registry::BuildModule("tcp_transmitter",
                                      impl.device,
                                      impl.runtime,
                                      impl.provider,
                                      guard.module) == Result::SUCCESS);

        Modules::TcpTransmitter config;
        config.mode = "server";
        config.address = "127.0.0.1";
        config.port = port;

        if (guard.module->create("transmitter", config, inputs) == Result::SUCCESS) {
            return port;
        }
        guard.module.reset();
    }

    return 0;
}

}  // namespace

TEST_CASE("TCP Receiver resets throughput to zero when the server disconnects",
          "[modules][tcp_receiver][throughput]") {
    const auto implementations = Registry::ListAvailableModules("tcp_receiver");
    if (implementations.empty()) {
        SUCCEED("TCP Receiver module is unavailable in this build.");
        return;
    }

    const auto transmitterImplementations = Registry::ListAvailableModules("tcp_transmitter");
    if (transmitterImplementations.empty()) {
        SUCCEED("TCP Transmitter module is unavailable in this build.");
        return;
    }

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

            TestSupport::ModuleGuard transmitter;
            const U16 port = BindTransmitter(transmitterImpl, inputs, transmitter);
            REQUIRE(port != 0);

            transmitter.runtime = std::make_unique<Runtime>("transmitter_runtime",
                                                            transmitterImpl.device,
                                                            transmitterImpl.runtime);
            REQUIRE(transmitter.runtime->create({{"transmitter", transmitter.module}}) == Result::SUCCESS);

            TestSupport::ModuleGuard receiver;
            REQUIRE(Registry::BuildModule("tcp_receiver",
                                          impl.device,
                                          impl.runtime,
                                          impl.provider,
                                          receiver.module) == Result::SUCCESS);

            Modules::TcpReceiver config;
            config.mode = "client";
            config.address = "127.0.0.1";
            config.port = port;
            config.dataType = "U8";
            config.numberOfBatches = 1;
            config.numberOfTimeSamples = kSamples;
            config.bufferMultiplier = kBufferMultiplier;
            REQUIRE(receiver.module->create("receiver", config, {}) == Result::SUCCESS);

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
