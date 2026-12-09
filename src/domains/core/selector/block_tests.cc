#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <string>
#include <vector>

#include "jetstream/domains/core/selector/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/signal_generator/block.hh"
#include "jetstream/domains/dsp/window/block.hh"
#include "jetstream/logger.hh"
#include "flowgraph_fixture.hh"

using namespace Jetstream;

namespace {

Parser::Map ExpectedChannelFormat(const std::vector<std::string>& labels) {
    Parser::Sequence options;
    for (U64 i = 0; i < labels.size(); ++i) {
        std::string value;
        REQUIRE(Parser::TypedToString(i, value) == Result::SUCCESS);
        options.emplace_back(Parser::Map{{"label", labels[i]}, {"value", value}});
    }
    return {{"type", "channel"}, {"options", options}};
}

std::vector<std::string> ConfigNames(const Flowgraph::View::BlockData& block) {
    std::vector<std::string> names;
    for (const auto& config : block.interfaceConfigs) {
        names.push_back(config.name);
    }
    return names;
}

const Flowgraph::View::InterfaceEntry& ChannelConfig(const Flowgraph::View::BlockData& block) {
    for (const auto& config : block.interfaceConfigs) {
        if (config.name == "channel") {
            return config;
        }
    }
    FAIL("Channel config is missing.");
    return block.interfaceConfigs.front();
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "Selector block publishes input channel options",
                 "[modules][core][selector][block][format]") {
    Blocks::Window source;
    source.size = 16;
    REQUIRE(flowgraph->blockCreate("mux_src_a", source, {}) == Result::SUCCESS);
    REQUIRE(flowgraph->blockCreate("mux_src_b", source, {}) == Result::SUCCESS);
    REQUIRE(flowgraph->blockCreate("mux_src_c", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["input0"].requested("mux_src_a", "window");
    inputs["input1"].requested("mux_src_b", "window");
    inputs["input2"].requested("mux_src_c", "window");

    Blocks::Selector selectorConfig;
    selectorConfig.inputCount = 3;
    REQUIRE(flowgraph->blockCreate("mux", selectorConfig, inputs) == Result::SUCCESS);

    const auto block = viewBlock("mux");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(block.interfaceInputs.size() == 3);
    REQUIRE(block.outputs.contains("buffer"));
    REQUIRE(ConfigNames(block) == std::vector<std::string>{"mode", "inputCount", "channel", "contiguous"});
    REQUIRE(ChannelConfig(block).format ==
            ExpectedChannelFormat({"Input 0", "Input 1", "Input 2"}));
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Selector block publishes axis channel options",
                 "[modules][core][selector][block][format]") {
    Blocks::Selector selectorConfig;
    selectorConfig.mode = "axis";
    selectorConfig.axis = 1;
    REQUIRE(flowgraph->blockCreate("mux_axis", selectorConfig, {}) == Result::SUCCESS);

    auto block = viewBlock("mux_axis");
    REQUIRE(block.state == Block::State::Incomplete);
    REQUIRE(block.interfaceInputs.size() == 1);
    REQUIRE(block.interfaceInputs.front().name == "buffer");
    REQUIRE(ConfigNames(block) == std::vector<std::string>{"mode", "axis", "channel", "contiguous"});
    REQUIRE(ChannelConfig(block).format == ExpectedChannelFormat({"0"}));

    Blocks::OnesTensor source;
    source.shape = {3, 4};
    REQUIRE(flowgraph->blockCreate("mux_axis_src", source, {}) == Result::SUCCESS);
    REQUIRE(flowgraph->blockConnect("mux_axis", "buffer", "mux_axis_src", "buffer") ==
            Result::SUCCESS);

    block = viewBlock("mux_axis");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(ChannelConfig(block).format == ExpectedChannelFormat({"0", "1", "2", "3"}));
    REQUIRE(block.outputs.at("buffer").tensor.shape() == Shape{3});

    Parser::Map update;
    update["axis"] = U64{0};
    REQUIRE(flowgraph->blockReconfigure("mux_axis", update) == Result::SUCCESS);

    block = viewBlock("mux_axis");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(ChannelConfig(block).format == ExpectedChannelFormat({"0", "1", "2"}));
    REQUIRE(block.outputs.at("buffer").tensor.shape() == Shape{4});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Selector block switches channel by recreating onto the new input",
                 "[modules][core][selector][block][reconfigure]") {
    Blocks::SignalGenerator sourceA;
    sourceA.signalType = "dc";
    sourceA.amplitude = 0.25f;
    sourceA.bufferSize = 4;
    REQUIRE(flowgraph->blockCreate("mux_live_a", sourceA, {}) == Result::SUCCESS);

    Blocks::SignalGenerator sourceB = sourceA;
    sourceB.amplitude = 0.75f;
    REQUIRE(flowgraph->blockCreate("mux_live_b", sourceB, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["input0"].requested("mux_live_a", "signal");
    inputs["input1"].requested("mux_live_b", "signal");

    Blocks::Selector selectorConfig;
    REQUIRE(flowgraph->blockCreate("mux_live", selectorConfig, inputs) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor before = viewBlock("mux_live").outputs.at("buffer").tensor;
    for (U64 i = 0; i < before.size(); ++i) {
        REQUIRE_THAT(before.at<F32>(i), Catch::Matchers::WithinAbs(0.25f, 1e-6f));
    }

    Parser::Map update;
    update["channel"] = U64{1};
    bool recreated = false;
    REQUIRE(flowgraph->blockReconfigure("mux_live", update, recreated) == Result::SUCCESS);
    REQUIRE(recreated);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor after = viewBlock("mux_live").outputs.at("buffer").tensor;
    for (U64 i = 0; i < after.size(); ++i) {
        REQUIRE_THAT(after.at<F32>(i), Catch::Matchers::WithinAbs(0.75f, 1e-6f));
    }

    Parser::Map rejected;
    rejected["channel"] = U64{2};
    REQUIRE(flowgraph->blockReconfigure("mux_live", rejected) == Result::SUCCESS);
    const auto block = viewBlock("mux_live");
    REQUIRE(block.state == Block::State::Errored);
    REQUIRE(block.diagnostic.find("Channel must be below 2 (got 2)") != std::string::npos);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Selector block recreates on input count and checks disconnects",
                 "[modules][core][selector][block][topology]") {
    Blocks::Window source;
    source.size = 16;
    REQUIRE(flowgraph->blockCreate("mux_count_a", source, {}) == Result::SUCCESS);
    REQUIRE(flowgraph->blockCreate("mux_count_b", source, {}) == Result::SUCCESS);
    REQUIRE(flowgraph->blockCreate("mux_count_c", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["input0"].requested("mux_count_a", "window");
    inputs["input1"].requested("mux_count_b", "window");
    inputs["input2"].requested("mux_count_c", "window");

    Blocks::Selector selectorConfig;
    selectorConfig.inputCount = 3;
    REQUIRE(flowgraph->blockCreate("mux_count", selectorConfig, inputs) == Result::SUCCESS);

    Parser::Map grow;
    grow["inputCount"] = U64{4};
    bool recreated = false;
    REQUIRE(flowgraph->blockReconfigure("mux_count", grow, recreated) == Result::SUCCESS);
    REQUIRE(recreated);

    auto block = viewBlock("mux_count");
    REQUIRE(block.state == Block::State::Incomplete);
    REQUIRE(block.interfaceInputs.size() == 4);
    REQUIRE(ChannelConfig(block).format ==
            ExpectedChannelFormat({"Input 0", "Input 1", "Input 2", "Input 3"}));

    Parser::Map shrink;
    shrink["inputCount"] = U64{2};
    REQUIRE(flowgraph->blockReconfigure("mux_count", shrink) == Result::SUCCESS);

    block = viewBlock("mux_count");
    REQUIRE(block.state == Block::State::Errored);
    REQUIRE(block.diagnostic.find("Disconnect 'input2' before reducing input count") !=
            std::string::npos);
    REQUIRE(block.interfaceInputs.size() == 3);
    REQUIRE(block.interfaceInputs.back().name == "input2");

    REQUIRE(flowgraph->blockDisconnect("mux_count", "input2") == Result::SUCCESS);

    block = viewBlock("mux_count");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(block.interfaceInputs.size() == 2);
    REQUIRE(block.outputs.contains("buffer"));
    REQUIRE(ChannelConfig(block).format == ExpectedChannelFormat({"Input 0", "Input 1"}));
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Selector block switches between input and axis modes",
                 "[modules][core][selector][block][mode]") {
    Blocks::Window source;
    source.size = 16;
    REQUIRE(flowgraph->blockCreate("mux_mode_a", source, {}) == Result::SUCCESS);
    REQUIRE(flowgraph->blockCreate("mux_mode_b", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["input0"].requested("mux_mode_a", "window");
    inputs["input1"].requested("mux_mode_b", "window");

    Blocks::Selector selectorConfig;
    REQUIRE(flowgraph->blockCreate("mux_mode", selectorConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("mux_mode").state == Block::State::Created);

    Parser::Map toAxis;
    toAxis["mode"] = std::string("axis");
    REQUIRE(flowgraph->blockReconfigure("mux_mode", toAxis) == Result::SUCCESS);

    auto block = viewBlock("mux_mode");
    REQUIRE(block.state == Block::State::Errored);
    REQUIRE(block.diagnostic.find("[BLOCK_SELECTOR] Disconnect 'input0' before switching to axis mode") !=
            std::string::npos);

    REQUIRE(flowgraph->blockDisconnect("mux_mode", "input0") == Result::SUCCESS);
    REQUIRE(flowgraph->blockDisconnect("mux_mode", "input1") == Result::SUCCESS);

    block = viewBlock("mux_mode");
    REQUIRE(block.state == Block::State::Incomplete);
    REQUIRE(block.interfaceInputs.size() == 1);
    REQUIRE(block.interfaceInputs.front().name == "buffer");
    REQUIRE(ConfigNames(block) == std::vector<std::string>{"mode", "axis", "channel", "contiguous"});

    REQUIRE(flowgraph->blockConnect("mux_mode", "buffer", "mux_mode_a", "window") ==
            Result::SUCCESS);

    block = viewBlock("mux_mode");
    REQUIRE(block.state == Block::State::Errored);
    REQUIRE(block.diagnostic.find("Axis mode needs an input with at least 2 axes") != std::string::npos);

    Parser::Map toInput;
    toInput["mode"] = std::string("input");
    REQUIRE(flowgraph->blockReconfigure("mux_mode", toInput) == Result::SUCCESS);

    block = viewBlock("mux_mode");
    REQUIRE(block.state == Block::State::Errored);
    REQUIRE(block.diagnostic.find("Disconnect 'buffer' before switching to input mode") !=
            std::string::npos);

    REQUIRE(flowgraph->blockDisconnect("mux_mode", "buffer") == Result::SUCCESS);

    block = viewBlock("mux_mode");
    REQUIRE(block.state == Block::State::Incomplete);
    REQUIRE(block.interfaceInputs.size() == 2);
    REQUIRE(ConfigNames(block) == std::vector<std::string>{"mode", "inputCount", "channel", "contiguous"});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Selector block copies a strided axis slice when contiguous",
                 "[modules][core][selector][block][contiguous]") {
    Blocks::OnesTensor source;
    source.shape = {3, 4};
    REQUIRE(flowgraph->blockCreate("mux_contiguous_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("mux_contiguous_src", "buffer");

    Blocks::Selector selectorConfig;
    selectorConfig.mode = "axis";
    selectorConfig.axis = 1;
    selectorConfig.channel = 2;
    REQUIRE(flowgraph->blockCreate("mux_contiguous", selectorConfig, inputs) == Result::SUCCESS);

    auto block = viewBlock("mux_contiguous");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE_FALSE(block.outputs.at("buffer").tensor.contiguous());

    Parser::Map update;
    update["contiguous"] = true;
    REQUIRE(flowgraph->blockReconfigure("mux_contiguous", update) == Result::SUCCESS);

    block = viewBlock("mux_contiguous");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(block.outputs.at("buffer").tensor.contiguous());
    REQUIRE(block.outputs.at("buffer").tensor.shape() == Shape{3});
}
