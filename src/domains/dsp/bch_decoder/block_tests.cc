#include <catch2/catch_test_macros.hpp>

#include <string>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/bch_decoder/block.hh"

using namespace Jetstream;

namespace {

void CreateByteSource(Flowgraph& flowgraph) {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {405};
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
                 "BCH decoder block strips the check bytes",
                 "[modules][dsp][bch_decoder][block]") {
    CreateByteSource(*flowgraph);

    TensorMap inputs;
    inputs["bits"].requested("cast", "buffer");

    Blocks::BchDecoder bchConfig;
    bchConfig.profile = "atsc3_16k";
    REQUIRE(flowgraph->blockCreate("bch", bchConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("bch").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    REQUIRE(viewBlock("bch").outputs.at("payload").tensor.shape() == Shape{384});
    REQUIRE(viewBlock("bch").outputs.at("valid").tensor.shape() == Shape{1});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "BCH decoder block recovers after an invalid profile",
                 "[modules][dsp][bch_decoder][block][reconfigure]") {
    CreateByteSource(*flowgraph);

    TensorMap inputs;
    inputs["bits"].requested("cast", "buffer");

    Blocks::BchDecoder bchConfig;
    bchConfig.profile = "atsc3_16k";
    REQUIRE(flowgraph->blockCreate("bch", bchConfig, inputs) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["profile"] = std::string("dvbs2_64k");
    REQUIRE(flowgraph->blockReconfigure("bch", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("bch").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["profile"] = std::string("atsc3_16k");
    REQUIRE(flowgraph->blockReconfigure("bch", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("bch").state == Block::State::Created);
    REQUIRE(viewBlock("bch").outputs.at("payload").tensor.shape() == Shape{384});
}
