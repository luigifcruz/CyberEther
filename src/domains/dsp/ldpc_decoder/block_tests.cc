#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <string>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/ldpc_decoder/block.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture,
                 "LDPC decoder block decodes a clean all-zero codeword",
                 "[modules][dsp][ldpc_decoder][block]") {
    Blocks::OnesTensor source;
    source.shape = {16200};
    source.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["llrs"].requested("src", "buffer");

    Blocks::LdpcDecoder ldpcDecoderConfig;
    ldpcDecoderConfig.profile = "atsc3_16k_3_15";
    REQUIRE(flowgraph->blockCreate("decoder", ldpcDecoderConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("decoder").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor bits = viewBlock("decoder").outputs.at("bits").tensor;
    const Tensor failedChecks = viewBlock("decoder").outputs.at("failedChecks").tensor;
    REQUIRE(bits.shape() == Shape{405});
    REQUIRE(bits.at<U8>(0) == 0);
    REQUIRE(failedChecks.at<U32>(0) == 0);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "LDPC decoder block recovers after an invalid profile",
                 "[modules][dsp][ldpc_decoder][block][reconfigure]") {
    Blocks::OnesTensor source;
    source.shape = {16200};
    source.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["llrs"].requested("src", "buffer");

    Blocks::LdpcDecoder ldpcDecoderConfig;
    ldpcDecoderConfig.profile = "atsc3_16k_3_15";
    REQUIRE(flowgraph->blockCreate("decoder", ldpcDecoderConfig, inputs) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["profile"] = std::string("atsc3_64k_10_15");
    REQUIRE(flowgraph->blockReconfigure("decoder", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("decoder").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["profile"] = std::string("atsc3_16k_3_15");
    REQUIRE(flowgraph->blockReconfigure("decoder", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("decoder").state == Block::State::Created);
    REQUIRE(viewBlock("decoder").outputs.at("bits").tensor.shape() == Shape{405});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "LDPC decoder block decodes L1-Basic and shows its signaling mode",
                 "[modules][dsp][ldpc_decoder][block][signaling]") {
    Blocks::OnesTensor source;
    source.shape = {7640};
    source.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["llrs"].requested("src", "buffer");

    const auto hasConfig = [&](const std::string& name) {
        const auto block = viewBlock("decoder");
        return std::any_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                           [&](const auto& entry) { return entry.name == name; });
    };

    Blocks::LdpcDecoder ldpcDecoderConfig;
    ldpcDecoderConfig.profile = "atsc3_l1_basic";
    REQUIRE(flowgraph->blockCreate("decoder", ldpcDecoderConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("decoder").state == Block::State::Created);
    REQUIRE(hasConfig("signalingMode"));

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor bits = viewBlock("decoder").outputs.at("bits").tensor;
    REQUIRE(bits.shape() == Shape{46});
    REQUIRE(bits.at<U8>(0) == 0);
    REQUIRE(viewBlock("decoder").outputs.at("failedChecks").tensor.at<U32>(0) == 0);

    Parser::Map invalid;
    invalid["signalingMode"] = std::string("2");
    REQUIRE(flowgraph->blockReconfigure("decoder", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("decoder").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["signalingMode"] = std::string("1");
    REQUIRE(flowgraph->blockReconfigure("decoder", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("decoder").state == Block::State::Created);

    Parser::Map code;
    code["profile"] = std::string("atsc3_16k_3_15");
    REQUIRE(flowgraph->blockReconfigure("decoder", code) == Result::SUCCESS);
    REQUIRE_FALSE(hasConfig("signalingMode"));
}
