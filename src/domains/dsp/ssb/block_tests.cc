#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <string>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/ssb/block.hh"

using namespace Jetstream;

namespace {

bool HasConfig(const Flowgraph::View::BlockData& block, const std::string& name) {
    return std::any_of(block.interfaceConfigs.begin(),
                       block.interfaceConfigs.end(),
                       [&name](const auto& entry) { return entry.name == name; });
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "SSB block creates and outputs demodulated stream",
                 "[modules][dsp][ssb][block]") {
    Parser::Map sourceConfig;
    sourceConfig["signalDataType"] = std::string("CF32");
    sourceConfig["sampleRate"] = std::string("48000");
    sourceConfig["bufferSize"] = std::string("256");

    REQUIRE(flowgraph->blockCreate("src", "signal_generator", sourceConfig, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("src", "signal");

    REQUIRE(flowgraph->blockCreate("ssb", "ssb", {}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("ssb").state == Block::State::Created);

    const Tensor output = viewBlock("ssb").outputs.at("signal").tensor;
    REQUIRE(output.dtype() == DataType::F32);
    REQUIRE(output.shape() == Shape{256});
    REQUIRE(std::any_cast<F32>(output.attribute("frequency")) == 0.0f);
    REQUIRE(std::any_cast<F32>(output.attribute("sampleRate")) == 48000.0f);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "SSB block delegates input type validation to its module",
                 "[modules][dsp][ssb][block][validation]") {
    REQUIRE(flowgraph->blockCreate("ssb_bad_src", "signal_generator", {}, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("ssb_bad_src", "signal");

    REQUIRE(flowgraph->blockCreate("ssb_bad", "ssb", {}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("ssb_bad").state == Block::State::Errored);
    REQUIRE(viewBlock("ssb_bad").outputs.empty());
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "SSB block takes its sample rate from the input",
                 "[modules][dsp][ssb][block]") {
    Blocks::OnesTensor untaggedSource;
    untaggedSource.shape = {1024};
    untaggedSource.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("untagged_src", untaggedSource, {}) == Result::SUCCESS);

    TensorMap untaggedInputs;
    untaggedInputs["signal"].requested("untagged_src", "buffer");
    REQUIRE(flowgraph->blockCreate("untagged", "ssb", {}, untaggedInputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("untagged").state == Block::State::Created);
    REQUIRE(HasConfig(viewBlock("untagged"), "sampleRate"));

    Parser::Map taggedSource;
    taggedSource["signalDataType"] = std::string("CF32");
    taggedSource["bufferSize"] = std::string("1024");
    taggedSource["sampleRate"] = std::string("240000");
    REQUIRE(flowgraph->blockCreate("tagged_src", "signal_generator", taggedSource, {}) ==
            Result::SUCCESS);

    TensorMap taggedInputs;
    taggedInputs["signal"].requested("tagged_src", "signal");
    REQUIRE(flowgraph->blockCreate("tagged", "ssb", {}, taggedInputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("tagged").state == Block::State::Created);
    REQUIRE_FALSE(HasConfig(viewBlock("tagged"), "sampleRate"));
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "SSB block reconfigures sideband, passband, and offset in place",
                 "[modules][dsp][ssb][block][reconfigure]") {
    Parser::Map sourceConfig;
    sourceConfig["signalDataType"] = std::string("CF32");
    sourceConfig["sampleRate"] = std::string("48000");
    sourceConfig["bufferSize"] = std::string("256");
    REQUIRE(flowgraph->blockCreate("src", "signal_generator", sourceConfig, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("src", "signal");
    REQUIRE(flowgraph->blockCreate("ssb", "ssb", {}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("ssb").state == Block::State::Created);

    Parser::Map reconfig;
    reconfig["mode"] = std::string("lsb");
    reconfig["lowCut"] = 500.0f;
    reconfig["highCut"] = 900.0f;
    reconfig["frequencyOffset"] = -250.0f;
    REQUIRE(flowgraph->blockReconfigure("ssb", reconfig) == Result::SUCCESS);
    REQUIRE(viewBlock("ssb").state == Block::State::Created);
    REQUIRE_FALSE(HasConfig(viewBlock("ssb"), "sampleRate"));
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "SSB block accepts an uncopied slice without a contiguity error",
                 "[modules][dsp][ssb][block][discontiguous]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {2, 256};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap sliceInputs;
    sliceInputs["buffer"].requested("src", "buffer");
    Parser::Map sliceConfig;
    sliceConfig["slice"] = std::string("[1, 16:144]");
    sliceConfig["contiguous"] = false;
    REQUIRE(flowgraph->blockCreate("slice", "slice", sliceConfig, sliceInputs) ==
            Result::SUCCESS);

    TensorMap ssbInputs;
    ssbInputs["signal"].requested("slice", "buffer");
    REQUIRE(flowgraph->blockCreate("ssb", "ssb", {}, ssbInputs) == Result::SUCCESS);
    REQUIRE(viewBlock("ssb").state == Block::State::Created);
    REQUIRE(viewBlock("ssb").outputs.at("signal").tensor.shape() == Shape{128});
}
