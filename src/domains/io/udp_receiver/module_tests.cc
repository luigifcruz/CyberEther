#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <memory>
#include <random>
#include <thread>

#include "jetstream/domains/io/udp_receiver/module.hh"
#include "jetstream/domains/io/udp_transmitter/module.hh"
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
constexpr auto kPollStep = std::chrono::milliseconds(10);

U16 BindReceiver(const Registry::ModuleRegistration& impl,
                 TestSupport::ModuleGuard& guard) {
    std::random_device entropy;
    std::uniform_int_distribution<U16> distribution(kMinPort, kMaxPort);

    for (U64 attempt = 0; attempt < kPortAttempts; ++attempt) {
        const U16 port = distribution(entropy);
        REQUIRE(Registry::BuildModule("udp_receiver",
                                      impl.device,
                                      impl.runtime,
                                      impl.provider,
                                      guard.module) == Result::SUCCESS);

        Modules::UdpReceiver config;
        config.address = "127.0.0.1";
        config.port = port;
        config.dataType = "U8";
        config.numberOfBatches = 1;
        config.numberOfTimeSamples = kSamples;
        config.bufferMultiplier = kBufferMultiplier;

        if (guard.module->create("receiver", config, {}) == Result::SUCCESS) {
            return port;
        }
        guard.module.reset();
    }

    return 0;
}

}  // namespace

TEST_CASE("UDP Receiver resets throughput to zero after datagrams stop arriving",
          "[modules][udp_receiver][throughput]") {
    const auto implementations = Registry::ListAvailableModules("udp_receiver");
    if (implementations.empty()) {
        SUCCEED("UDP Receiver module is unavailable in this build.");
        return;
    }

    const auto transmitterImplementations = Registry::ListAvailableModules("udp_transmitter");
    if (transmitterImplementations.empty()) {
        SUCCEED("UDP Transmitter module is unavailable in this build.");
        return;
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestSupport::ModuleGuard receiver;
            const U16 port = BindReceiver(impl, receiver);
            REQUIRE(port != 0);

            receiver.runtime = std::make_unique<Runtime>("receiver_runtime", impl.device, impl.runtime);
            REQUIRE(receiver.runtime->create({{"receiver", receiver.module}}) == Result::SUCCESS);

            const auto& transmitterImpl = transmitterImplementations.front();
            Tensor input;
            REQUIRE(input.create(transmitterImpl.device, DataType::U8, {1, kSamples}) == Result::SUCCESS);

            TensorMap inputs;
            inputs["buffer"].requested("source", "buffer");
            inputs["buffer"].tensor = input;

            TestSupport::ModuleGuard transmitter;
            REQUIRE(Registry::BuildModule("udp_transmitter",
                                          transmitterImpl.device,
                                          transmitterImpl.runtime,
                                          transmitterImpl.provider,
                                          transmitter.module) == Result::SUCCESS);

            Modules::UdpTransmitter transmitterConfig;
            transmitterConfig.address = "127.0.0.1";
            transmitterConfig.port = port;
            REQUIRE(transmitter.module->create("transmitter", transmitterConfig, inputs) == Result::SUCCESS);

            transmitter.runtime = std::make_unique<Runtime>("transmitter_runtime",
                                                            transmitterImpl.device,
                                                            transmitterImpl.runtime);
            REQUIRE(transmitter.runtime->create({{"transmitter", transmitter.module}}) == Result::SUCCESS);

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

            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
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
