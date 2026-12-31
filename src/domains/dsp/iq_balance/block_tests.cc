#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <complex>
#include <filesystem>
#include <fstream>
#include <vector>

#include "flowgraph_fixture.hh"
#include "iq_balance.hh"
#include "jetstream/domains/core/duplicate/block.hh"
#include "jetstream/domains/dsp/iq_balance/block.hh"
#include "jetstream/domains/dsp/signal_generator/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"
#include "jetstream/domains/io/sdr/block.hh"
#include "jetstream/platform.hh"
#include "jetstream/registry.hh"
#include "scripted_radio.hh"

using namespace Jetstream;

namespace {

struct ScriptedFlowgraph : TestRadio::ScriptedDrivers, FlowgraphFixture {};

}  // namespace

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "I/Q Balance suppresses the mirror tone in each SDR batch and channel",
                 "[modules][dsp][iq_balance][block][sdr]") {
    constexpr F64 kImage = 0.125;
    constexpr F32 kTolerance = 1e-6f;
    constexpr std::array<CF32, 4> kCycle = {{{1.0f, 0.0f}, {0.0f, 1.0f}, {-1.0f, 0.0f}, {0.0f, -1.0f}}};

    Blocks::Sdr radioConfig;
    radioConfig.deviceString = TestRadio::Selector;
    radioConfig.channels = 2;
    radioConfig.numberOfBatches = 2;
    radioConfig.numberOfTimeSamples = 2048;

    const F64 offset = radioConfig.sampleRate / kCycle.size();
    auto& script = TestRadio::TestScript();
    script.receiveChannels = radioConfig.channels;
    script.budget = radioConfig.numberOfBatches * radioConfig.numberOfTimeSamples;
    script.tones = {{radioConfig.frequency + offset, 1.0}, {radioConfig.frequency - offset, kImage}};

    REQUIRE(flowgraph->blockCreate("radio", radioConfig, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);

    TensorMap inputs;
    inputs["signal"].requested("radio", "signal");

    REQUIRE(flowgraph->blockCreate("balance", Blocks::IqBalance{}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("balance").state == Block::State::Created);

    const Tensor output = viewBlock("balance").outputs.at("signal").tensor;
    REQUIRE(output.shape() == Shape{radioConfig.channels, radioConfig.numberOfBatches, radioConfig.numberOfTimeSamples});

    const bool received = TestRadio::WaitFor([&] {
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
        return output.at<CF32>(0, 0, 0) != CF32{};
    });
    REQUIRE(received);

    REQUIRE(std::any_cast<F32>(output.attribute("sampleRate")) == radioConfig.sampleRate);
    REQUIRE(std::any_cast<F32>(output.attribute("frequency")) == static_cast<F32>(radioConfig.frequency));
    for (U64 batch = 0; batch < radioConfig.numberOfBatches; ++batch) {
        for (U64 index = 0; index < radioConfig.numberOfTimeSamples; ++index) {
            const CF32 expected = kCycle[index % kCycle.size()];
            REQUIRE(std::abs(output.at<CF32>(0, batch, index) - expected) < kTolerance);
            REQUIRE(std::abs(output.at<CF32>(1, batch, index) + expected) < kTolerance);
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "I/Q Balance corrects a strong image and passes the next weak image unchanged",
                 "[modules][dsp][iq_balance][block][file_reader]") {
    constexpr U64 kSampleCount = 8192;
    constexpr F32 kTolerance = 1e-6f;
    constexpr std::array<CF32, 4> kCycle = {{{1.0f, 1.0f}, {-1.0f, 1.0f}, {-1.0f, -1.0f}, {1.0f, -1.0f}}};
    constexpr F32 kStrongImage = 0.125f;
    constexpr F32 kWeakImage = 0.01f;
    std::vector<CF32> samples(2 * kSampleCount);
    for (U64 index = 0; index < kSampleCount; ++index) {
        const CF32 sample = kCycle[index % kCycle.size()];
        samples[index] = sample + kStrongImage * std::conj(sample);
        samples[kSampleCount + index] = sample + kWeakImage * std::conj(sample);
    }
    const auto path = std::filesystem::temp_directory_path() / "jst_test_iq_balance.raw";
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(samples.data()),
                   static_cast<std::streamsize>(samples.size() * sizeof(CF32)));
        REQUIRE(file.good());
    }

    Blocks::FileReader readerConfig;
    readerConfig.filepath = Platform::PathToUtf8(path);
    readerConfig.fileFormat = "raw";
    readerConfig.batchSize = kSampleCount;
    REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

    const auto targets = Registry::ListAvailableBlockTargets("iq_balance");
    REQUIRE(!targets.empty());
    for (const auto& target : targets) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::Duplicate uploadConfig;
            uploadConfig.residency = "shared";
            uploadConfig.outputDevice = GetDeviceName(target.device);

            TensorMap uploadInputs;
            uploadInputs["buffer"].requested("reader", "signal");
            REQUIRE(flowgraph->blockCreate("upload", uploadConfig, uploadInputs) == Result::SUCCESS);

            TensorMap inputs;
            inputs["signal"].requested("upload", "buffer");
            REQUIRE(flowgraph->blockCreate("balance", Blocks::IqBalance{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            const auto balance = viewBlock("balance");
            if (!TestSupport::SupportsIqBalance(target)) {
                REQUIRE(balance.state == Block::State::Errored);
                REQUIRE(flowgraph->blockDestroy("balance", false) == Result::SUCCESS);
                REQUIRE(flowgraph->blockDestroy("upload", false) == Result::SUCCESS);
                continue;
            }

            REQUIRE(balance.state == Block::State::Created);
            REQUIRE(balance.interfaceConfigs.empty());
            REQUIRE(balance.device == target.device);
            REQUIRE(balance.runtime == target.runtime);
            REQUIRE(balance.provider == target.provider);

            const Tensor& output = balance.outputs.at("signal").tensor;
            REQUIRE(output.device() == target.device);
            REQUIRE(output.nativeDevice() == target.device);
            REQUIRE(output.shape() == Shape{kSampleCount});
            REQUIRE(output.dtype() == DataType::CF32);

            TensorMap readbackInputs;
            readbackInputs["buffer"].requested("balance", "signal");
            REQUIRE(flowgraph->blockCreate("readback", Blocks::Duplicate{}, readbackInputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);

            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            const Tensor corrected = viewBlock("readback").outputs.at("buffer").tensor;
            REQUIRE(corrected.device() == DeviceType::CPU);
            for (U64 index = 0; index < kSampleCount; ++index) {
                REQUIRE(std::abs(corrected.at<CF32>(index) - kCycle[index % kCycle.size()]) < kTolerance);
            }

            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            REQUIRE(viewBlock("balance").outputs.at("signal").tensor.nativeDevice() == target.device);
            const Tensor unchanged = viewBlock("readback").outputs.at("buffer").tensor;
            REQUIRE(std::equal(samples.begin() + kSampleCount, samples.end(), unchanged.data<CF32>()));

            REQUIRE(flowgraph->blockDestroy("readback", false) == Result::SUCCESS);
            REQUIRE(flowgraph->blockDestroy("balance", false) == Result::SUCCESS);
            REQUIRE(flowgraph->blockDestroy("upload", false) == Result::SUCCESS);
        }
    }

    REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);
    std::filesystem::remove(path);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "I/Q Balance recovers when a real source switches to complex samples",
                 "[modules][dsp][iq_balance][block][validation]") {
    Blocks::SignalGenerator sourceConfig;
    REQUIRE(flowgraph->blockCreate("source", sourceConfig, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("source", "signal");

    REQUIRE(flowgraph->blockCreate("balance", "iq_balance", {}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("balance").state == Block::State::Errored);

    Parser::Map complexSource;
    complexSource["signalDataType"] = std::string("CF32");
    REQUIRE(flowgraph->blockReconfigure("source", complexSource) == Result::SUCCESS);
    REQUIRE(viewBlock("balance").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    const Tensor output = viewBlock("balance").outputs.at("signal").tensor;
    REQUIRE(std::any_cast<F32>(output.attribute("sampleRate")) == sourceConfig.sampleRate);
}
