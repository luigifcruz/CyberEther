#include <catch2/catch_test_macros.hpp>

#include <string>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/viterbi_decoder/block.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture,
                 "Viterbi decoder block decodes all-zero soft bits",
                 "[modules][dsp][viterbi_decoder][block]") {
    Blocks::OnesTensor source;
    source.shape = {64};
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["llrs"].requested("src", "buffer");

    Blocks::ViterbiDecoder viterbiConfig;
    REQUIRE(flowgraph->blockCreate("viterbi", viterbiConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("viterbi").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor output = viewBlock("viterbi").outputs.at("bits").tensor;
    REQUIRE(output.size() == 2);
    REQUIRE(output.at<U8>(0) == 0);
    REQUIRE(output.at<U8>(1) == 0);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Viterbi decoder block recovers after an invalid mode",
                 "[modules][dsp][viterbi_decoder][block][reconfigure]") {
    Blocks::OnesTensor source;
    source.shape = {64};
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["llrs"].requested("src", "buffer");

    Blocks::ViterbiDecoder viterbiConfig;
    REQUIRE(flowgraph->blockCreate("viterbi", viterbiConfig, inputs) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["mode"] = std::string("r1_5");
    REQUIRE(flowgraph->blockReconfigure("viterbi", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("viterbi").state == Block::State::Errored);
    REQUIRE(viewBlock("viterbi").outputs.empty());

    Parser::Map recovery;
    recovery["mode"] = std::string("r1_2");
    REQUIRE(flowgraph->blockReconfigure("viterbi", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("viterbi").state == Block::State::Created);
    REQUIRE(viewBlock("viterbi").outputs.at("bits").tensor.size() == 4);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Viterbi decoder block rejects a length that is not a multiple of the rate",
                 "[modules][dsp][viterbi_decoder][block][validation]") {
    Blocks::OnesTensor source;
    source.shape = {66};
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["llrs"].requested("src", "buffer");

    Blocks::ViterbiDecoder viterbiConfig;
    REQUIRE(flowgraph->blockCreate("viterbi", viterbiConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("viterbi").state == Block::State::Errored);
}
