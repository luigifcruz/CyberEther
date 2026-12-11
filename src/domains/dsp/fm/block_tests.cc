#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <string>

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
                 "FM block creates and outputs demodulated stream",
                 "[modules][dsp][fm][block]") {
    Parser::Map sourceConfig;
    sourceConfig["signalDataType"] = std::string("CF32");
    sourceConfig["bufferSize"] = std::string("128");

    REQUIRE(flowgraph->blockCreate("src", "signal_generator", sourceConfig, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("src", "signal");

    REQUIRE(flowgraph->blockCreate("fm", "fm", {}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("fm").state == Block::State::Created);

    const Tensor out = viewBlock("fm").outputs.at("signal").tensor;
    REQUIRE(out.dtype() == DataType::F32);
    REQUIRE(out.shape(0) == 128);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "FM block delegates input type validation to its module",
                 "[modules][dsp][fm][block][validation]") {
    REQUIRE(flowgraph->blockCreate("fm_bad_src", "signal_generator", {}, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("fm_bad_src", "signal");

    REQUIRE(flowgraph->blockCreate("fm_bad", "fm", {}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("fm_bad").state == Block::State::Errored);
    REQUIRE(viewBlock("fm_bad").outputs.empty());
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "FM block exposes wideband stereo output",
                 "[modules][dsp][fm][block][stereo]") {
    Parser::Map sourceConfig;
    sourceConfig["signalDataType"] = std::string("CF32");
    sourceConfig["bufferSize"] = std::string("128");
    REQUIRE(flowgraph->blockCreate("src", "signal_generator", sourceConfig, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("src", "signal");
    Parser::Map config;
    config["mode"] = std::string("wide");
    config["deemphasis"] = std::string("50us");
    REQUIRE(flowgraph->blockCreate("fm_wide", "fm", config, inputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("fm_wide").state == Block::State::Created);

    const Tensor output = viewBlock("fm_wide").outputs.at("signal").tensor;
    REQUIRE(output.shape() == Shape{128, 2});
    REQUIRE(std::any_cast<Index>(output.attribute("sampleAxis")) == Index{0});
    REQUIRE(std::any_cast<Index>(output.attribute("channelAxis")) == Index{1});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "FM block takes its sample rate from the input",
                 "[modules][dsp][fm][block]") {
    Blocks::OnesTensor untaggedSource;
    untaggedSource.shape = {1024};
    untaggedSource.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("untagged_src", untaggedSource, {}) == Result::SUCCESS);

    Parser::Map blockConfig;

    TensorMap untaggedInputs;
    untaggedInputs["signal"].requested("untagged_src", "buffer");
    REQUIRE(flowgraph->blockCreate("untagged", "fm", blockConfig, untaggedInputs) ==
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
    REQUIRE(flowgraph->blockCreate("tagged", "fm", blockConfig, taggedInputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("tagged").state == Block::State::Created);
    REQUIRE_FALSE(HasConfig(viewBlock("tagged"), "sampleRate"));
}
