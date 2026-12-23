#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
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
constexpr U64 kDisconnectWaitIterations = 40;
constexpr U64 kRequiredFillTransitions = 2;
constexpr U8 kStreamMarker = 0x11;
constexpr U8 kBacklogMarker = 0x5A;
constexpr auto kPollStep = std::chrono::milliseconds(10);
constexpr auto kThroughputWindow = std::chrono::milliseconds(550);

}  // namespace

TEST_CASE("ZeroMQ Receiver resets throughput on disconnect, preserves backlog, and stays zero on reconnect",
          "[modules][zeromq_receiver][throughput]") {
    const auto implementations = Registry::ListAvailableModules("zeromq_receiver");
    if (implementations.empty()) {
        SUCCEED("ZeroMQ Receiver module is unavailable in this build.");
        return;
    }

    const auto transmitterImplementations = Registry::ListAvailableModules("zeromq_transmitter");
    if (transmitterImplementations.empty()) {
        SUCCEED("ZeroMQ Transmitter module is unavailable in this build.");
        return;
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestSupport::ModuleGuard receiver;
            const U16 port = TestSupport::BindZeromqReceiver(impl, kSamples, kBufferMultiplier, receiver);
            REQUIRE(port != 0);

            receiver.runtime = std::make_unique<Runtime>("receiver_runtime", impl.device, impl.runtime);
            REQUIRE(receiver.runtime->create({{"receiver", receiver.module}}) == Result::SUCCESS);

            const auto& transmitterImpl = transmitterImplementations.front();
            Tensor input;
            REQUIRE(input.create(transmitterImpl.device, DataType::U8, {1, kSamples}) == Result::SUCCESS);
            std::memset(input.data(), kStreamMarker, input.sizeBytes());

            TensorMap inputs;
            inputs["buffer"].requested("source", "buffer");
            inputs["buffer"].tensor = input;

            TestSupport::ModuleGuard transmitter;
            TestSupport::ConnectZeromqTransmitter(transmitterImpl, port, inputs, transmitter);

            U64 peers = 0;
            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
                REQUIRE(receiver.module->readout<U64>("peers", peers) == Result::SUCCESS);
                if (peers > 0) {
                    break;
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(peers > 0);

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

            std::memset(input.data(), kBacklogMarker, input.sizeBytes());
            F32 backlogFill = 0.0f;
            REQUIRE(receiver.module->readout<F32>("bufferFill", backlogFill) == Result::SUCCESS);
            U64 backlogTransitions = 0;
            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
                TestSupport::StepRuntime(*transmitter.runtime, "transmitter");
                F32 currentFill = backlogFill;
                REQUIRE(receiver.module->readout<F32>("bufferFill", currentFill) == Result::SUCCESS);
                if (currentFill != backlogFill) {
                    backlogFill = currentFill;
                    ++backlogTransitions;
                    if (backlogTransitions >= kRequiredFillTransitions) {
                        break;
                    }
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(backlogTransitions >= kRequiredFillTransitions);

            REQUIRE(transmitter.destroy() == Result::SUCCESS);

            for (U64 iteration = 0; iteration < kDisconnectWaitIterations; ++iteration) {
                REQUIRE(receiver.module->readout<U64>("peers", peers) == Result::SUCCESS);
                REQUIRE(receiver.module->readout<F32>("throughput", throughput) == Result::SUCCESS);
                if (peers == 0 && throughput == 0.0f) {
                    break;
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(peers == 0);
            REQUIRE(throughput == 0.0f);

            std::this_thread::sleep_for(kThroughputWindow);
            const auto& output = receiver.module->outputs().at("signal").tensor;
            const auto* outputBytes = static_cast<const U8*>(output.data());
            U64 poppedBuffers = 0;
            bool sawBacklogMarker = false;
            while (TestSupport::StepRuntime(*receiver.runtime, "receiver")) {
                ++poppedBuffers;
                if (std::all_of(outputBytes, outputBytes + output.sizeBytes(), [](const U8 byte) {
                        return byte == kBacklogMarker;
                    })) {
                    sawBacklogMarker = true;
                }
            }
            REQUIRE(poppedBuffers > 0);
            REQUIRE(sawBacklogMarker);

            TestSupport::ConnectZeromqTransmitter(transmitterImpl, port, inputs, transmitter);
            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
                REQUIRE(receiver.module->readout<U64>("peers", peers) == Result::SUCCESS);
                if (peers > 0) {
                    break;
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(peers > 0);

            F32 lastFill = 0.0f;
            REQUIRE(receiver.module->readout<F32>("bufferFill", lastFill) == Result::SUCCESS);
            U64 fillTransitions = 0;
            for (U64 iteration = 0; iteration < kMaxWaitIterations; ++iteration) {
                TestSupport::StepRuntime(*transmitter.runtime, "transmitter");
                F32 currentFill = lastFill;
                REQUIRE(receiver.module->readout<F32>("bufferFill", currentFill) == Result::SUCCESS);
                if (currentFill != lastFill) {
                    lastFill = currentFill;
                    ++fillTransitions;
                    if (fillTransitions >= kRequiredFillTransitions) {
                        break;
                    }
                }
                std::this_thread::sleep_for(kPollStep);
            }
            REQUIRE(fillTransitions >= kRequiredFillTransitions);
            REQUIRE(receiver.module->readout<F32>("throughput", throughput) == Result::SUCCESS);
            CHECK(throughput == 0.0f);

            REQUIRE(transmitter.destroy() == Result::SUCCESS);
            REQUIRE(receiver.destroy() == Result::SUCCESS);
        }
    }
}
