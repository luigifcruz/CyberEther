#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <string>
#include <vector>

#include "flowgraph_fixture.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture,
                 "AIS block creates with CF32 signal input",
                 "[modules][dsp][ais][block]") {
    Parser::Map sourceConfig;
    sourceConfig["signalDataType"] = std::string("CF32");
    sourceConfig["bufferSize"] = std::string("8192");
    sourceConfig["sampleRate"] = std::string("48000");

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
        Parser::Map sourceConfig;
        sourceConfig["signalDataType"] = std::string("F32");
        sourceConfig["bufferSize"] = std::string("8192");
        sourceConfig["sampleRate"] = std::string("48000");

        REQUIRE(flowgraph->blockCreate("ais_dtype_src", "signal_generator",
                                       sourceConfig, {}) == Result::SUCCESS);

        TensorMap inputs;
        inputs["signal"].requested("ais_dtype_src", "signal");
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
    sourceConfig["sampleRate"] = std::string("48000");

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
