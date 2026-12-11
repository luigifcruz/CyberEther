#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <string>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"

using namespace Jetstream;

namespace {

bool HasConfig(const Flowgraph::View::BlockData& block, const std::string& name) {
    return std::any_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                       [&name](const auto& entry) { return entry.name == name; });
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "AIS block creates with CF32 signal input",
                 "[modules][dsp][ais][block]") {
    Parser::Map sourceConfig;
    sourceConfig["signalDataType"] = std::string("CF32");
    sourceConfig["bufferSize"] = std::string("8192");
    sourceConfig["sampleRate"] = std::string("2000000");

    REQUIRE(flowgraph->blockCreate("src", "signal_generator", sourceConfig, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("src", "signal");

    REQUIRE(flowgraph->blockCreate("ais", "ais", {}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("ais").state == Block::State::Created);
    REQUIRE(viewBlock("ais").outputs.empty());

    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph->view().metrics("ais", metrics) == Result::SUCCESS);
    const auto shipTable = std::find_if(metrics.begin(), metrics.end(),
                                        [](const auto& entry) { return entry.name == "shipTable"; });
    REQUIRE(shipTable != metrics.end());
    REQUIRE(shipTable->format == Parser::Map{{"type", "table"}});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "AIS block takes its sample rate from the input",
                 "[modules][dsp][ais][block]") {
    Blocks::OnesTensor untaggedSource;
    untaggedSource.shape = {8192};
    untaggedSource.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("untagged_src", untaggedSource, {}) == Result::SUCCESS);

    TensorMap untaggedInputs;
    untaggedInputs["signal"].requested("untagged_src", "buffer");
    REQUIRE(flowgraph->blockCreate("untagged", "ais", {}, untaggedInputs) == Result::SUCCESS);
    REQUIRE(viewBlock("untagged").state == Block::State::Created);
    REQUIRE(HasConfig(viewBlock("untagged"), "sampleRate"));

    Parser::Map taggedSource;
    taggedSource["signalDataType"] = std::string("CF32");
    taggedSource["bufferSize"] = std::string("8192");
    taggedSource["sampleRate"] = std::string("288000");
    REQUIRE(flowgraph->blockCreate("tagged_src", "signal_generator", taggedSource, {}) ==
            Result::SUCCESS);

    TensorMap taggedInputs;
    taggedInputs["signal"].requested("tagged_src", "signal");
    REQUIRE(flowgraph->blockCreate("tagged", "ais", {}, taggedInputs) == Result::SUCCESS);
    REQUIRE(viewBlock("tagged").state == Block::State::Created);
    REQUIRE_FALSE(HasConfig(viewBlock("tagged"), "sampleRate"));
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "AIS block requires signal input",
                 "[modules][dsp][ais][block][validation]") {
    auto result = flowgraph->blockCreate("ais_incomplete", "ais", {}, {});
    REQUIRE((result == Result::SUCCESS || result == Result::INCOMPLETE));
    REQUIRE(viewBlock("ais_incomplete").state == Block::State::Incomplete);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "AIS block delegates signal validation to its modules",
                 "[modules][dsp][ais][block][validation]") {
    SECTION("dtype") {
        Blocks::OnesTensor source;
        source.shape = {8192};
        source.dataType = "F64";

        REQUIRE(flowgraph->blockCreate("ais_dtype_src", source, {}) == Result::SUCCESS);

        TensorMap inputs;
        inputs["signal"].requested("ais_dtype_src", "buffer");
        REQUIRE(flowgraph->blockCreate("ais_dtype_bad", "ais", {}, inputs) == Result::SUCCESS);
        REQUIRE(viewBlock("ais_dtype_bad").state == Block::State::Errored);
    }

    SECTION("sample rate") {
        Parser::Map sourceConfig;
        sourceConfig["signalDataType"] = std::string("CF32");
        sourceConfig["bufferSize"] = std::string("8192");
        sourceConfig["sampleRate"] = std::string("30000");

        REQUIRE(flowgraph->blockCreate("ais_rate_src", "signal_generator",
                                       sourceConfig, {}) == Result::SUCCESS);

        TensorMap inputs;
        inputs["signal"].requested("ais_rate_src", "signal");
        REQUIRE(flowgraph->blockCreate("ais_rate_bad", "ais", {}, inputs) == Result::SUCCESS);
        REQUIRE(viewBlock("ais_rate_bad").state == Block::State::Errored);
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "AIS block delegates slot validation to its module",
                 "[modules][dsp][ais][block][validation]") {
    Parser::Map sourceConfig;
    sourceConfig["signalDataType"] = std::string("CF32");
    sourceConfig["bufferSize"] = std::string("8192");
    sourceConfig["sampleRate"] = std::string("2000000");

    REQUIRE(flowgraph->blockCreate("ais_slot_src", "signal_generator",
                                   sourceConfig, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("ais_slot_src", "signal");

    Parser::Map goodConfig;
    goodConfig["slot"] = std::string("D");
    REQUIRE(flowgraph->blockCreate("ais_slot_good", "ais", goodConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("ais_slot_good").state == Block::State::Created);

    Parser::Map badConfig;
    badConfig["slot"] = std::string("E");
    REQUIRE(flowgraph->blockCreate("ais_slot_bad", "ais", badConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("ais_slot_bad").state == Block::State::Errored);
}
