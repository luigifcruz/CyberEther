#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <string>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/deinterleaver/block.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture,
                 "Deinterleaver block reorders a DAB symbol row",
                 "[modules][dsp][deinterleaver][block]") {
    Blocks::OnesTensor source;
    source.shape = {2, 1536};
    source.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("src", "buffer");

    Blocks::Deinterleaver deinterleaverConfig;
    REQUIRE(flowgraph->blockCreate("deinterleaver", deinterleaverConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("deinterleaver").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor output = viewBlock("deinterleaver").outputs.at("buffer").tensor;
    REQUIRE(output.shape() == Shape{2, 1536});
    REQUIRE(output.at<CF32>(1, 7) == CF32(1.0f, 0.0f));
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Deinterleaver block recovers after a row length mismatch",
                 "[modules][dsp][deinterleaver][block][reconfigure]") {
    Blocks::OnesTensor source;
    source.shape = {64};
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("src", "buffer");

    Blocks::Deinterleaver deinterleaverConfig;
    REQUIRE(flowgraph->blockCreate("deinterleaver", deinterleaverConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("deinterleaver").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["mode"] = std::string("passthrough");
    REQUIRE(flowgraph->blockReconfigure("deinterleaver", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("deinterleaver").state == Block::State::Created);
    REQUIRE(viewBlock("deinterleaver").outputs.at("buffer").tensor.shape() == Shape{64});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Deinterleaver block collects ATSC 3 time blocks with a block length setting",
                 "[modules][dsp][deinterleaver][block][atsc3]") {
    Blocks::OnesTensor source;
    source.shape = {1000};
    source.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("src", "buffer");

    Blocks::Deinterleaver deinterleaverConfig;
    deinterleaverConfig.mode = "atsc3_time";
    deinterleaverConfig.blockLength = 100;
    REQUIRE(flowgraph->blockCreate("deinterleaver", deinterleaverConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("deinterleaver").state == Block::State::Created);

    const auto block = viewBlock("deinterleaver");
    REQUIRE(std::any_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                        [](const auto& entry) { return entry.name == "blockLength"; }));

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor output = viewBlock("deinterleaver").outputs.at("buffer").tensor;
    REQUIRE(output.shape() == Shape{12, 100});
    REQUIRE(std::any_cast<U64>(output.attribute("packetCount")) == 0);
}
