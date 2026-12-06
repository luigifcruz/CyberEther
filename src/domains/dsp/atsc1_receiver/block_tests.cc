#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <string>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/duplicate/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/atsc1_receiver/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"
#include "jetstream/registry.hh"

using namespace Jetstream;

namespace {

constexpr U64 kRecordingBatch = 262144;
constexpr U64 kRecordingBuffers = 360;
constexpr F32 kMinimumValidPercent = 90.0f;

std::any MetricValue(const std::vector<Flowgraph::View::MetricEntry>& metrics, const std::string& name) {
    const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                     [&name](const auto& entry) { return entry.name == name; });
    REQUIRE(metric != metrics.end());
    return metric->value;
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 1.0 receiver block searches without a signal on every target",
                 "[modules][dsp][atsc1_receiver][block]") {
    for (const auto& target : Registry::ListAvailableBlockTargets("atsc1_receiver")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::OnesTensor sourceConfig;
            sourceConfig.shape = {kRecordingBatch};
            sourceConfig.dataType = "CF32";
            REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}, target.device, target.runtime, target.provider) ==
                Result::SUCCESS);

            TensorMap inputs;
            inputs["signal"].requested("src", "buffer");

            Blocks::Atsc1Receiver atsc1ReceiverConfig;
            REQUIRE(flowgraph->blockCreate("receiver", atsc1ReceiverConfig, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            REQUIRE(flowgraph->compute() == Result::SUCCESS);

            REQUIRE(viewBlock("receiver").outputs.at("stream").tensor.shape() == Shape{384 * 188});
            REQUIRE(viewBlock("receiver").outputs.at("constellation").tensor.shape() == Shape{4096});

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            const std::vector<std::pair<std::string, Parser::Map>> formats{
                {"locked", {{"type", "label"}}},
                {"snr", {{"type", "label"}}},
                {"validPackets", {{"type", "label"}}},
                {"droppedPackets", {{"type", "label"}}},
                {"programTable", {{"type", "table"}}},
            };
            for (const auto& [name, format] : formats) {
                INFO(name);
                const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                                 [name = name](const auto& entry) { return entry.name == name; });
                REQUIRE(metric != metrics.end());
                REQUIRE(metric->format == format);
            }
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Searching");
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "snr")) == "N/A");
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 1.0 receiver block recovers after an invalid sample rate",
                 "[modules][dsp][atsc1_receiver][block][reconfigure]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {kRecordingBatch};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("src", "buffer");

    Blocks::Atsc1Receiver atsc1ReceiverConfig;
    REQUIRE(flowgraph->blockCreate("receiver", atsc1ReceiverConfig, inputs) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["sampleRate"] = std::string("1000000");
    REQUIRE(flowgraph->blockReconfigure("receiver", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["sampleRate"] = std::string("20000000");
    REQUIRE(flowgraph->blockReconfigure("receiver", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Created);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 1.0 receiver block locks and finds programs in a recording on every target",
                 "[modules][dsp][atsc1_receiver][block][recording]") {
    const char* recording = std::getenv("JETSTREAM_TEST_ATSC1_RECORDING");
    if (recording == nullptr) {
        SKIP("Set JETSTREAM_TEST_ATSC1_RECORDING to a 10 MS/s CS8 ATSC 1.0 capture.");
    }

    for (const auto& target : Registry::ListAvailableBlockTargets("atsc1_receiver")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = recording;
            readerConfig.fileFormat = "raw";
            readerConfig.dataType = "CI8";
            readerConfig.batchSize = kRecordingBatch;
            readerConfig.loop = false;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            TensorMap castInputs;
            castInputs["buffer"].requested("reader", "signal");

            Blocks::Cast castConfig;
            castConfig.outputType = "CF32";
            REQUIRE(flowgraph->blockCreate("cast", castConfig, castInputs) == Result::SUCCESS);

            TensorMap duplicateInputs;
            duplicateInputs["buffer"].requested("cast", "buffer");

            Blocks::Duplicate duplicateConfig;
            duplicateConfig.residency = "shared";
            duplicateConfig.outputDevice = GetDeviceName(target.device);
            REQUIRE(flowgraph->blockCreate("duplicate", duplicateConfig, duplicateInputs) == Result::SUCCESS);

            TensorMap inputs;
            inputs["signal"].requested("duplicate", "buffer");

            Blocks::Atsc1Receiver atsc1ReceiverConfig;
            REQUIRE(flowgraph->blockCreate("receiver", atsc1ReceiverConfig, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            for (U64 buffer = 0; buffer < kRecordingBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            INFO("SNR " << std::any_cast<std::string>(MetricValue(metrics, "snr")));
            INFO("Valid " << std::any_cast<std::string>(MetricValue(metrics, "validPackets")));
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
            const auto validPackets = std::any_cast<std::string>(MetricValue(metrics, "validPackets"));
            F32 validPercent = 0.0f;
            std::from_chars(validPackets.data(), validPackets.data() + validPackets.size(), validPercent);
            REQUIRE(validPercent >= kMinimumValidPercent);

            const auto table = std::any_cast<Parser::Map>(MetricValue(metrics, "programTable"));
            REQUIRE(!Parser::Get<std::vector<std::vector<std::string>>>(table, "rows").empty());
        }
    }
}
