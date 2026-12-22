#include <catch2/catch_test_macros.hpp>

#include "jetstream/config.hh"
#include "jetstream/domains/core/reshape/block.hh"
#include "jetstream/domains/dsp/window/block.hh"
#include "jetstream/registry.hh"
#include "flowgraph_fixture.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture, "Reshape block creates with target shape",
                 "[modules][reshape][block]") {
    Blocks::Window source;
    source.size = 8;
    REQUIRE(flowgraph->blockCreate("reshape_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("reshape_src", "window");

    Blocks::Reshape config;
    config.shape = "[2, 4]";
    config.contiguous = true;
    REQUIRE(flowgraph->blockCreate("reshape_block", config, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("reshape_block").state == Block::State::Created);
    REQUIRE(viewBlock("reshape_block").outputs.count("buffer") == 1);
}

TEST_CASE_METHOD(FlowgraphFixture, "Reshape block passes data through with default settings",
                 "[modules][reshape][block]") {
    Blocks::Window source;
    source.size = 8;
    REQUIRE(flowgraph->blockCreate("reshape_default_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("reshape_default_src", "window");

    REQUIRE(flowgraph->blockCreate("reshape_default", Blocks::Reshape{}, inputs) ==
            Result::SUCCESS);
    const auto block = viewBlock("reshape_default");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(block.outputs.at("buffer").tensor.shape() ==
            viewBlock("reshape_default_src").outputs.at("window").tensor.shape());
}

TEST_CASE_METHOD(FlowgraphFixture, "Reshape block keeps contiguous copies on CUDA",
                 "[modules][reshape][block][CUDA]") {
    if (Registry::ListAvailableModules("window", DeviceType::CUDA).empty() ||
        Registry::ListAvailableModules("duplicate", DeviceType::CUDA).empty() ||
        Registry::ListAvailableModules("reshape", DeviceType::CUDA).empty()) {
        SUCCEED("Required CUDA modules are unavailable in this build.");
        return;
    }

    Blocks::Window source;
    source.size = 8;
    REQUIRE(flowgraph->blockCreate("reshape_cuda_src", source, {}, DeviceType::CUDA) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("reshape_cuda_src", "window");

    Blocks::Reshape config;
    config.shape = "[2, 4]";
    config.contiguous = true;
    REQUIRE(flowgraph->blockCreate("reshape_cuda", config, inputs, DeviceType::CUDA) ==
            Result::SUCCESS);

    const auto block = viewBlock("reshape_cuda");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(block.outputs.at("buffer").tensor.device() == DeviceType::CUDA);
}

TEST_CASE_METHOD(FlowgraphFixture, "Reshape block keeps contiguous copies on Vulkan",
                 "[modules][reshape][block][Vulkan]") {
    if (Registry::ListAvailableModules("window", DeviceType::Vulkan).empty() ||
        Registry::ListAvailableModules("duplicate", DeviceType::Vulkan).empty() ||
        Registry::ListAvailableModules("reshape", DeviceType::Vulkan).empty()) {
        SUCCEED("Required Vulkan modules are unavailable in this build.");
        return;
    }

    Blocks::Window source;
    source.size = 8;
    REQUIRE(flowgraph->blockCreate("reshape_vk_src", source, {}, DeviceType::Vulkan,
                                   RuntimeType::NATIVE, "samurai") == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("reshape_vk_src", "window");

    Blocks::Reshape config;
    config.shape = "[2, 4]";
    config.contiguous = true;
    REQUIRE(flowgraph->blockCreate("reshape_vk", config, inputs, DeviceType::Vulkan,
                                   RuntimeType::NATIVE, "samurai") == Result::SUCCESS);

    const auto block = viewBlock("reshape_vk");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(block.outputs.at("buffer").tensor.device() == DeviceType::Vulkan);
}

TEST_CASE_METHOD(FlowgraphFixture, "Reshape block recovers from invalid target shape",
                  "[modules][reshape][block][validation]") {
    Blocks::Window source;
    source.size = 8;
    REQUIRE(flowgraph->blockCreate("reshape_bad_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("reshape_bad_src", "window");

    Blocks::Reshape config;
    config.shape = "[7]";
    REQUIRE(flowgraph->blockCreate("reshape_bad", config, inputs) == Result::SUCCESS);
    const auto invalidBlock = viewBlock("reshape_bad");
    REQUIRE(invalidBlock.state == Block::State::Errored);
    REQUIRE(invalidBlock.outputs.empty());
    REQUIRE(invalidBlock.diagnostic.find("[MODULE_RESHAPE]") != std::string::npos);

    config.shape = "[8]";
    Parser::Map updated;
    REQUIRE(config.serialize(updated) == Result::SUCCESS);
    REQUIRE(flowgraph->blockReconfigure("reshape_bad", updated) == Result::SUCCESS);
    REQUIRE(viewBlock("reshape_bad").state == Block::State::Created);
    REQUIRE(viewBlock("reshape_bad").outputs.count("buffer") == 1);
}

TEST_CASE_METHOD(FlowgraphFixture,
                  "Reshape block preserves invalid shape for recovery",
                 "[modules][reshape][block][reconfigure][validation]") {
    Blocks::Window source;
    source.size = 8;
    REQUIRE(flowgraph->blockCreate("reshape_update_src", source, {}) ==
            Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("reshape_update_src", "window");

    Blocks::Reshape config;
    config.shape = "[2, 4]";
    REQUIRE(flowgraph->blockCreate("reshape_update", config, inputs) ==
            Result::SUCCESS);
    Parser::Map update;
    update["shape"] = std::string("[7]");
    REQUIRE(flowgraph->blockReconfigure("reshape_update", update) == Result::SUCCESS);
    REQUIRE(viewBlock("reshape_update").state == Block::State::Errored);
    REQUIRE(viewBlock("reshape_update").outputs.empty());

    Parser::Map saved;
    REQUIRE(flowgraph->blockConfig("reshape_update", saved) == Result::SUCCESS);
    REQUIRE(std::any_cast<std::string>(saved.at("shape")) == "[7]");

    Parser::Map recovery;
    recovery["shape"] = config.shape;
    REQUIRE(flowgraph->blockReconfigure("reshape_update", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("reshape_update").state == Block::State::Created);

    const Tensor output = viewBlock("reshape_update").outputs.at("buffer").tensor;
    REQUIRE(output.shape() == Shape{2, 4});
}

TEST_CASE_METHOD(FlowgraphFixture, "Reshape settles when its input is static",
                 "[modules][reshape][block][static]") {
    Blocks::Window source;
    source.size = 8;
    REQUIRE(flowgraph->blockCreate("reshape_static_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("reshape_static_src", "window");

    Blocks::Reshape config;
    config.shape = "[2, 4]";
    config.contiguous = false;
    REQUIRE(flowgraph->blockCreate("reshape_static", config, inputs) == Result::SUCCESS);
    const auto timing = flowgraph->requestTiming();

    for (U64 cycle = 0; cycle < 3; ++cycle) {
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
    }

    const auto graph = flowgraph->view().timing();
    CHECK(graph.settled == 2);
    CHECK(graph.calls == 2);
    CHECK(graph.skipped == 0);
    const auto sourceTiming = flowgraph->view().timing("reshape_static_src");
    CHECK(sourceTiming.settled == 1);
    CHECK(sourceTiming.calls == 1);
    const auto reshapeTiming = flowgraph->view().timing("reshape_static");
    CHECK(reshapeTiming.settled == 1);
    CHECK(reshapeTiming.calls == 1);
    REQUIRE(reshapeTiming.entries.size() == 1);
    CHECK(reshapeTiming.entries.front().stages.front().module == "reshape");
    CHECK(graph.totalMs == sourceTiming.totalMs + reshapeTiming.totalMs);
}
