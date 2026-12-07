#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <charconv>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/dab_receiver/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"
#include "jetstream/registry.hh"

using namespace Jetstream;

namespace {

constexpr U64 kBatch = 131072;
constexpr U64 kRecordingBuffers = 160;
constexpr U64 kMinimumServices = 10;
constexpr F32 kMinimumValidPercent = 90.0f;

std::any MetricValue(const std::vector<Flowgraph::View::MetricEntry>& metrics, const std::string& name) {
    const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                     [&name](const auto& entry) { return entry.name == name; });
    REQUIRE(metric != metrics.end());
    return metric->value;
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "DAB receiver block searches without a signal on every target",
                 "[modules][dsp][dab_receiver][block]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {kBatch};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    for (const auto& target : Registry::ListAvailableBlockTargets("dab_receiver")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            TensorMap inputs;
            inputs["signal"].requested("src", "buffer");
            REQUIRE(flowgraph->blockCreate("receiver", Blocks::DabReceiver{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            REQUIRE(flowgraph->compute() == Result::SUCCESS);

            REQUIRE(viewBlock("receiver").outputs.at("multiplex").tensor.shape() == Shape{72, 3072});
            REQUIRE(viewBlock("receiver").outputs.at("constellation").tensor.shape() == Shape{3, 1536});

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            const std::vector<std::pair<std::string, Parser::Map>> formats{
                {"locked", {{"type", "label"}}},
                {"carrierOffset", {{"type", "label"}}},
                {"ensemble", {{"type", "label"}}},
                {"services", {{"type", "table"}}},
                {"validFibs", {{"type", "label"}}},
            };
            for (const auto& [name, format] : formats) {
                INFO(name);
                const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                                 [name = name](const auto& entry) { return entry.name == name; });
                REQUIRE(metric != metrics.end());
                REQUIRE(metric->format == format);
            }
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Searching");
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "ensemble")) == "N/A");
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "DAB receiver block lists the ensemble of a recording on every target",
                 "[modules][dsp][dab_receiver][block][recording]") {
    const char* recording = std::getenv("JETSTREAM_TEST_DAB_RECORDING");
    if (recording == nullptr) {
        SKIP("Set JETSTREAM_TEST_DAB_RECORDING to a 2.048 MS/s capture of BBC National DAB.");
    }

    for (const auto& target : Registry::ListAvailableBlockTargets("dab_receiver")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = recording;
            readerConfig.dataType = "CI16";
            readerConfig.batchSize = kBatch;
            readerConfig.loop = false;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            TensorMap castInputs;
            castInputs["buffer"].requested("reader", "signal");
            Blocks::Cast castConfig;
            castConfig.outputType = "CF32";
            REQUIRE(flowgraph->blockCreate("cast", castConfig, castInputs) == Result::SUCCESS);

            TensorMap inputs;
            inputs["signal"].requested("cast", "buffer");
            REQUIRE(flowgraph->blockCreate("receiver", Blocks::DabReceiver{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            for (U64 buffer = 0; buffer < kRecordingBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            const auto validFibs = std::any_cast<std::string>(MetricValue(metrics, "validFibs"));
            INFO("Valid FIBs " << validFibs);
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "ensemble")) == "BBC National DAB");
            F32 validPercent = 0.0f;
            std::from_chars(validFibs.data(), validFibs.data() + validFibs.size(), validPercent);
            REQUIRE(validPercent >= kMinimumValidPercent);

            const auto table = std::any_cast<Parser::Map>(MetricValue(metrics, "services"));
            REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(table, "rows").size() >= kMinimumServices);
            const Tensor multiplex = viewBlock("receiver").outputs.at("multiplex").tensor;
            const auto ensemble = std::any_cast<Parser::Map>(multiplex.attribute("ensemble"));
            REQUIRE(std::any_cast<Parser::Sequence>(ensemble.at("services")).size() >= kMinimumServices);
        }
    }
}
