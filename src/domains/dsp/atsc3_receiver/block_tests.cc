#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/core/signal_attributes/block.hh"
#include "jetstream/domains/dsp/atsc3_receiver/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"
#include "jetstream/registry.hh"

using namespace Jetstream;

namespace {

constexpr U64 kBatch = 131072;
constexpr U64 kRecordingBuffers = 300;
constexpr U64 kTimingBuffers = 32;
constexpr U64 kReconfiguredBuffers = 80;
constexpr U64 kLayoutBuffers = 600;
constexpr U64 kConstellationCells = 4096;
constexpr U64 kKronServices = 7;
constexpr F32 kSampleRate = 6.912e6f;

bool HasConfig(const Flowgraph::View::BlockData& block, const std::string& name) {
    return std::any_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                       [&name](const auto& entry) { return entry.name == name; });
}

std::any MetricValue(const std::vector<Flowgraph::View::MetricEntry>& metrics, const std::string& name) {
    const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                     [&name](const auto& entry) { return entry.name == name; });
    REQUIRE(metric != metrics.end());
    return metric->value;
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block searches without a signal on every target",
                 "[modules][dsp][atsc3_receiver][block]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {kBatch};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap tagInputs;
    tagInputs["buffer"].requested("src", "buffer");

    Blocks::SignalAttributes tagConfig;
    tagConfig.sampleRate = kSampleRate;
    REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

    for (const auto& target : Registry::ListAvailableBlockTargets("atsc3_receiver")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            TensorMap inputs;
            inputs["signal"].requested("tag", "buffer");

            Blocks::Atsc3Receiver atsc3ReceiverConfig;
            REQUIRE(flowgraph->blockCreate("receiver", atsc3ReceiverConfig, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            REQUIRE(flowgraph->compute() == Result::SUCCESS);

            REQUIRE(viewBlock("receiver").outputs.at("constellation").tensor.shape() == Shape{kConstellationCells});

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            const std::vector<std::pair<std::string, Parser::Map>> formats{
                {"locked", {{"type", "label"}}},
                {"plpTable", {{"type", "table"}}},
                {"services", {{"type", "table"}}},
            };
            for (const auto& [name, format] : formats) {
                INFO(name);
                const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                                 [name = name](const auto& entry) { return entry.name == name; });
                REQUIRE(metric != metrics.end());
                REQUIRE(metric->format == format);
            }
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Searching");
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block recovers after an invalid pipe",
                 "[modules][dsp][atsc3_receiver][block][reconfigure]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {kBatch};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap tagInputs;
    tagInputs["buffer"].requested("src", "buffer");

    Blocks::SignalAttributes tagConfig;
    tagConfig.sampleRate = kSampleRate;
    REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("tag", "buffer");

    Blocks::Atsc3Receiver atsc3ReceiverConfig;
    REQUIRE(flowgraph->blockCreate("receiver", atsc3ReceiverConfig, inputs) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["plp"] = std::string("64");
    REQUIRE(flowgraph->blockReconfigure("receiver", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["plp"] = std::string("1");
    REQUIRE(flowgraph->blockReconfigure("receiver", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Created);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block takes its sample rate from the input",
                 "[modules][dsp][atsc3_receiver][block][reconfigure]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {kBatch};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap tagInputs;
    tagInputs["buffer"].requested("src", "buffer");

    Blocks::SignalAttributes tagConfig;
    REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("tag", "buffer");

    Blocks::Atsc3Receiver atsc3ReceiverConfig;
    REQUIRE(flowgraph->blockCreate("receiver", atsc3ReceiverConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Created);
    REQUIRE(HasConfig(viewBlock("receiver"), "sampleRate"));

    Parser::Map tagged;
    tagged["sampleRate"] = std::string("6912000");
    REQUIRE(flowgraph->blockReconfigure("tag", tagged) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Created);
    REQUIRE_FALSE(HasConfig(viewBlock("receiver"), "sampleRate"));
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block detects the layout of a recording",
                 "[modules][dsp][atsc3_receiver][block][layout][recording]") {
    const char* recording = std::getenv("JETSTREAM_TEST_ATSC3_RECORDING");
    if (recording == nullptr) {
        SKIP("Set JETSTREAM_TEST_ATSC3_RECORDING to a 6.912 MS/s CF32 capture of KRON-TV.");
    }

    Blocks::FileReader readerConfig;
    readerConfig.filepath = recording;
    readerConfig.fileFormat = "raw";
    readerConfig.dataType = "CF32";
    readerConfig.batchSize = kBatch;
    readerConfig.loop = true;
    REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

    TensorMap tagInputs;
    tagInputs["buffer"].requested("reader", "signal");

    Blocks::SignalAttributes tagConfig;
    tagConfig.sampleRate = kSampleRate;
    REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("tag", "buffer");
    REQUIRE(flowgraph->blockCreate("receiver", Blocks::Atsc3Receiver{}, inputs) == Result::SUCCESS);

    for (U64 buffer = 0; buffer < kLayoutBuffers; ++buffer) {
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
    }

    const auto receiver = viewBlock("receiver");
    REQUIRE(receiver.state == Block::State::Created);
    REQUIRE(flowgraph->notifyRecreates() == 1);
    const auto& notices = receiver.notices;
    REQUIRE(std::any_cast<U64>(notices.at("preambleFftSize")) == 32768);
    REQUIRE(std::any_cast<U64>(notices.at("preambleGuardInterval")) == 1024);
    REQUIRE(std::any_cast<U64>(notices.at("preamblePilotSpacing")) == 12);
    REQUIRE(std::any_cast<U64>(notices.at("l1BasicMode")) == 1);
    REQUIRE(std::any_cast<U64>(notices.at("subframeFftSize")) == 32768);
    REQUIRE(std::any_cast<U64>(notices.at("subframeGuardInterval")) == 1024);
    REQUIRE(std::any_cast<std::string>(notices.at("pilotPattern")) == "SP12_2");
    REQUIRE(std::any_cast<U64>(notices.at("preambleSymbols")) == 1);
    REQUIRE(std::any_cast<U64>(notices.at("payloadSymbols")) == 49);
    REQUIRE(std::any_cast<std::string>(notices.at("plpModulation")) == "256-QAM");
    REQUIRE(std::any_cast<std::string>(notices.at("plpCodeRate")) == "10/15");
    REQUIRE(std::any_cast<std::string>(notices.at("plpFecType")) == "BCH 64K");
    REQUIRE(std::any_cast<std::string>(notices.at("plpInterleaving")) == "CTI");
    for (const auto& [key, value] : notices) {
        INFO(key);
        REQUIRE_FALSE(receiver.config.contains(key));
    }

    for (U64 buffer = 0; buffer < kReconfiguredBuffers; ++buffer) {
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
    }
    REQUIRE(flowgraph->notifyRecreates() == 1);

    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
    REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
    const auto services = std::any_cast<Parser::Map>(MetricValue(metrics, "services"));
    REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(services, "rows").size() == kKronServices);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block decodes the pipe of a recording on every target",
                 "[modules][dsp][atsc3_receiver][block][recording]") {
    const char* recording = std::getenv("JETSTREAM_TEST_ATSC3_RECORDING");
    if (recording == nullptr) {
        SKIP("Set JETSTREAM_TEST_ATSC3_RECORDING to a 6.912 MS/s CF32 ATSC 3.0 capture.");
    }

    for (const auto& target : Registry::ListAvailableBlockTargets("atsc3_receiver")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = recording;
            readerConfig.fileFormat = "raw";
            readerConfig.dataType = "CF32";
            readerConfig.batchSize = kBatch;
            readerConfig.loop = true;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            TensorMap tagInputs;
            tagInputs["buffer"].requested("reader", "signal");

            Blocks::SignalAttributes tagConfig;
            tagConfig.sampleRate = kSampleRate;
            REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

            TensorMap inputs;
            inputs["signal"].requested("tag", "buffer");

            Blocks::Atsc3Receiver atsc3ReceiverConfig;
            REQUIRE(flowgraph->blockCreate("receiver", atsc3ReceiverConfig, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            for (U64 buffer = 0; buffer < kRecordingBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
            const auto table = std::any_cast<Parser::Map>(MetricValue(metrics, "plpTable"));
            REQUIRE(!Parser::Get<std::vector<std::vector<std::string>>>(table, "rows").empty());
            const auto services = std::any_cast<Parser::Map>(MetricValue(metrics, "services"));
            REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(services, "rows").size() == kKronServices);

            const auto configs = viewBlock("receiver").interfaceConfigs;
            const auto plpConfig = std::find_if(configs.begin(), configs.end(),
                                                [](const auto& entry) { return entry.name == "plp"; });
            REQUIRE(plpConfig != configs.end());
            const auto options = Parser::Get<Parser::Sequence>(plpConfig->format, "options");
            REQUIRE(options.size() >= 2);
            const auto& first = std::any_cast<const Parser::Map&>(options[0]);
            REQUIRE(Parser::Get<std::string>(first, "value") == "auto");
            const auto& second = std::any_cast<const Parser::Map&>(options[1]);
            REQUIRE(Parser::Get<std::string>(second, "value") == "0");
            REQUIRE(Parser::Get<std::string>(second, "label") == "PLP 0 (256-QAM 10/15, service list)");

            const auto recreates = flowgraph->notifyRecreates();
            auto request = flowgraph->requestTiming();
            for (U64 buffer = 0; buffer < kTimingBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
            const auto timing = flowgraph->view().timing("receiver");
            U64 calls = 0;
            U64 skipped = 0;
            for (const auto& entry : timing.entries) {
                if (entry.stages.front().module == "atsc3_frame_sync") {
                    calls += entry.calls;
                    skipped += entry.skipped;
                }
            }
            CHECK(calls > skipped);
            CHECK(skipped > 0);
            CHECK(calls == kTimingBuffers);
            request.reset();
            CHECK(flowgraph->view().timing().session == 0);
            for (U64 buffer = 0; buffer < kTimingBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            CHECK(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
            CHECK(std::none_of(metrics.begin(), metrics.end(), [](const auto& metric) {
                return metric.name.starts_with("runtime:");
            }));
            CHECK(flowgraph->notifyRecreates() == recreates);

            Parser::Map missing;
            missing["plp"] = std::string("1");
            REQUIRE(flowgraph->blockReconfigure("receiver", missing) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            for (U64 buffer = 0; buffer < kReconfiguredBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }

            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Unsupported: no PLP 1");
        }
    }
}
