#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <memory>
#include <thread>

#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "zeromq_fixture.hh"

using namespace Jetstream;

namespace {

constexpr U64 kSamples = 4096;
constexpr U64 kBufferMultiplier = 4;
constexpr U64 kMaxWaitIterations = 500;
constexpr auto kPollStep = std::chrono::milliseconds(10);
constexpr F32 kDecayThreshold = 0.85f;

}  // namespace

TEST_CASE("ZeroMQ Transmitter decays throughput while dropping buffers after disconnect",
          "[modules][zeromq_transmitter][throughput]") {
    const auto implementations = Registry::ListAvailableModules("zeromq_transmitter");
    if (implementations.empty()) {
        SUCCEED("ZeroMQ Transmitter module is unavailable in this build.");
        return;
    }

    const auto receiverImplementations = Registry::ListAvailableModules("zeromq_receiver");
    if (receiverImplementations.empty()) {
        SUCCEED("ZeroMQ Receiver module is unavailable in this build.");
        return;
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto& receiverImpl = receiverImplementations.front();
            TestSupport::ModuleGuard receiver;
            const U16 port = TestSupport::BindZeromqReceiver(receiverImpl, kSamples, kBufferMultiplier, receiver);
            REQUIRE(port != 0);

            receiver.runtime = std::make_unique<Runtime>("receiver_runtime",
                                                         receiverImpl.device,
                                                         receiverImpl.runtime);
            REQUIRE(receiver.runtime->create({{"receiver", receiver.module}}) == Result::SUCCESS);

            Tensor input;
            REQUIRE(input.create(impl.device, DataType::U8, {1, kSamples}) == Result::SUCCESS);

            TensorMap inputs;
            inputs["buffer"].requested("source", "buffer");
            inputs["buffer"].tensor = input;

            TestSupport::ModuleGuard transmitter;
            TestSupport::ConnectZeromqTransmitter(impl, port, inputs, transmitter);

            U64 peers = 0;
            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
                REQUIRE(transmitter.module->readout<U64>("peers", peers) == Result::SUCCESS);
                if (peers > 0) {
                    break;
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(peers > 0);

            F32 peakThroughput = 0.0f;
            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
                TestSupport::StepRuntime(*transmitter.runtime, "transmitter");
                TestSupport::StepRuntime(*receiver.runtime, "receiver");
                REQUIRE(transmitter.module->readout<F32>("throughput", peakThroughput) == Result::SUCCESS);
                if (peakThroughput > 0.0f) {
                    break;
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(peakThroughput > 0.0f);

            U64 droppedBeforeDisconnect = 0;
            REQUIRE(transmitter.module->readout<U64>("droppedBuffers", droppedBeforeDisconnect) == Result::SUCCESS);

            REQUIRE(receiver.destroy() == Result::SUCCESS);

            U64 droppedBuffers = droppedBeforeDisconnect;
            F32 decayedThroughput = peakThroughput;
            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
                TestSupport::StepRuntime(*transmitter.runtime, "transmitter");
                REQUIRE(transmitter.module->readout<U64>("droppedBuffers", droppedBuffers) == Result::SUCCESS);
                REQUIRE(transmitter.module->readout<F32>("throughput", decayedThroughput) == Result::SUCCESS);
                if (decayedThroughput > peakThroughput) {
                    peakThroughput = decayedThroughput;
                }
                if (droppedBuffers > droppedBeforeDisconnect &&
                    decayedThroughput > 0.0f &&
                    decayedThroughput < peakThroughput * kDecayThreshold) {
                    break;
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(droppedBuffers > droppedBeforeDisconnect);
            REQUIRE(decayedThroughput > 0.0f);
            REQUIRE(decayedThroughput < peakThroughput * kDecayThreshold);

            REQUIRE(transmitter.destroy() == Result::SUCCESS);
        }
    }
}
