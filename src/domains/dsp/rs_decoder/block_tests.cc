#include <catch2/catch_test_macros.hpp>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/rs_decoder/block.hh"

using namespace Jetstream;

namespace {

void CreateByteSource(Flowgraph& flowgraph) {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {4, 207};
    sourceConfig.dataType = "F32";
    REQUIRE(flowgraph.blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap castInputs;
    castInputs["buffer"].requested("src", "buffer");

    Blocks::Cast castConfig;
    castConfig.outputType = "U8";
    REQUIRE(flowgraph.blockCreate("cast", castConfig, castInputs) == Result::SUCCESS);
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "Reed-Solomon decoder block strips the parity bytes",
                 "[modules][dsp][rs_decoder][block]") {
    CreateByteSource(*flowgraph);

    TensorMap inputs;
    inputs["codewords"].requested("cast", "buffer");

    REQUIRE(flowgraph->blockCreate("rs", Blocks::RsDecoder{}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("rs").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    REQUIRE(viewBlock("rs").outputs.at("payload").tensor.shape() == Shape{4, 187});
    REQUIRE(viewBlock("rs").outputs.at("valid").tensor.shape() == Shape{4});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Reed-Solomon decoder block recovers after invalid parity bytes",
                 "[modules][dsp][rs_decoder][block][reconfigure]") {
    CreateByteSource(*flowgraph);

    TensorMap inputs;
    inputs["codewords"].requested("cast", "buffer");

    REQUIRE(flowgraph->blockCreate("rs", Blocks::RsDecoder{}, inputs) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["parityBytes"] = U64{7};
    REQUIRE(flowgraph->blockReconfigure("rs", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("rs").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["parityBytes"] = U64{10};
    REQUIRE(flowgraph->blockReconfigure("rs", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("rs").state == Block::State::Created);
    REQUIRE(viewBlock("rs").outputs.at("payload").tensor.shape() == Shape{4, 197});
}
