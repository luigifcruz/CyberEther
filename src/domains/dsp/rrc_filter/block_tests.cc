#include <catch2/catch_test_macros.hpp>

#include <algorithm>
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
                 "RRC filter block creates with valid defaults",
                 "[modules][dsp][rrc_filter][block]") {
    Parser::Map sourceConfig;
    sourceConfig["signalDataType"] = std::string("CF32");
    sourceConfig["sampleRate"] = std::string("2000000");
    sourceConfig["bufferSize"] = std::string("256");

    REQUIRE(flowgraph->blockCreate("src", "signal_generator", sourceConfig, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("src", "signal");

    REQUIRE(flowgraph->blockCreate("rrc", "rrc_filter", {}, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("rrc").state == Block::State::Created);

    const Tensor out = viewBlock("rrc").outputs.at("buffer").tensor;
    REQUIRE(out.dtype() == DataType::CF32);
    REQUIRE(out.shape(0) == 256);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "RRC filter block delegates config validation to its module",
                 "[modules][dsp][rrc_filter][block][validation]") {
    Parser::Map sourceConfig;
    sourceConfig["signalDataType"] = std::string("CF32");
    sourceConfig["sampleRate"] = std::string("2000000");
    REQUIRE(flowgraph->blockCreate("rrc_bad_src", "signal_generator", sourceConfig, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("rrc_bad_src", "signal");

    Parser::Map config;
    config["taps"] = U64{10};
    REQUIRE(flowgraph->blockCreate("rrc_bad", "rrc_filter", config, inputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("rrc_bad").state == Block::State::Errored);
    REQUIRE(viewBlock("rrc_bad").outputs.empty());
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "RRC filter block takes its sample rate from the input",
                 "[modules][dsp][rrc_filter][block]") {
    Blocks::OnesTensor untaggedSource;
    untaggedSource.shape = {1024};
    untaggedSource.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("untagged_src", untaggedSource, {}) == Result::SUCCESS);

    Parser::Map blockConfig;

    TensorMap untaggedInputs;
    untaggedInputs["buffer"].requested("untagged_src", "buffer");
    REQUIRE(flowgraph->blockCreate("untagged", "rrc_filter", blockConfig, untaggedInputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("untagged").state == Block::State::Created);
    REQUIRE(HasConfig(viewBlock("untagged"), "sampleRate"));

    Parser::Map taggedSource;
    taggedSource["signalDataType"] = std::string("CF32");
    taggedSource["bufferSize"] = std::string("1024");
    taggedSource["sampleRate"] = std::string("2000000");
    REQUIRE(flowgraph->blockCreate("tagged_src", "signal_generator", taggedSource, {}) ==
            Result::SUCCESS);

    TensorMap taggedInputs;
    taggedInputs["buffer"].requested("tagged_src", "signal");
    REQUIRE(flowgraph->blockCreate("tagged", "rrc_filter", blockConfig, taggedInputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("tagged").state == Block::State::Created);
    REQUIRE_FALSE(HasConfig(viewBlock("tagged"), "sampleRate"));
}
