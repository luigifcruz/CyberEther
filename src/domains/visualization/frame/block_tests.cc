#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <string>

#include "jetstream/block_context.hh"
#include "jetstream/block_interface.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/visualization/frame/block.hh"
#include "jetstream/registry.hh"
#include "jetstream/scheduler.hh"
#include "flowgraph_fixture.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture,
                 "Frame block create and lifecycle",
                 "[modules][frame][block]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {16, 32};
    sourceConfig.dataType = "F32";

    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["frame"].requested("src", "buffer");

    Blocks::Frame config;
    config.colormap = "turbo";

    REQUIRE(flowgraph->blockCreate("frame", config, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("frame").state == Block::State::Created);
    REQUIRE(viewBlock("frame").outputs.empty());

    auto result = flowgraph->blockDisconnect("frame", "frame");
    REQUIRE((result == Result::SUCCESS || result == Result::INCOMPLETE));
    REQUIRE(viewBlock("frame").state == Block::State::Incomplete);

    REQUIRE(flowgraph->blockConnect("frame", "frame", "src", "buffer") ==
            Result::SUCCESS);
    REQUIRE(viewBlock("frame").state == Block::State::Created);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Frame block reconfigure and validation",
                 "[modules][frame][block][validation]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {16, 32};
    sourceConfig.dataType = "F32";

    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["frame"].requested("src", "buffer");

    REQUIRE(flowgraph->blockCreate("frame", Blocks::Frame(), inputs) ==
            Result::SUCCESS);

    Parser::Map config;
    config["colormap"] = std::string("turbo");
    REQUIRE(flowgraph->blockReconfigure("frame", config) == Result::SUCCESS);
    REQUIRE(viewBlock("frame").state == Block::State::Created);

    Blocks::OnesTensor invalidSource;
    invalidSource.shape = {32};
    invalidSource.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("invalid_src", invalidSource, {}) ==
            Result::SUCCESS);

    TensorMap invalidInputs;
    invalidInputs["frame"].requested("invalid_src", "buffer");

    REQUIRE(flowgraph->blockCreate("frame_invalid", Blocks::Frame(), invalidInputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("frame_invalid").state == Block::State::Errored);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Frame block delegates dtype validation to its module",
                 "[modules][frame][block][validation]") {
    Blocks::OnesTensor source;
    source.shape = {16, 32};
    source.dataType = "F64";
    REQUIRE(flowgraph->blockCreate("frame_dtype_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["frame"].requested("frame_dtype_src", "buffer");

    REQUIRE(flowgraph->blockCreate("frame_dtype", Blocks::Frame{}, inputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("frame_dtype").state == Block::State::Errored);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Frame block exposes colormap configuration only for scalar frames",
                 "[modules][frame][block][interface]") {
    Blocks::OnesTensor scalarSource;
    scalarSource.shape = {16, 32};
    scalarSource.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("frame_scalar_src", scalarSource, {}) ==
            Result::SUCCESS);

    TensorMap scalarInputs;
    scalarInputs["frame"].requested("frame_scalar_src", "buffer");
    REQUIRE(flowgraph->blockCreate("frame_scalar", Blocks::Frame{}, scalarInputs) ==
            Result::SUCCESS);

    const auto scalar = viewBlock("frame_scalar");
    const auto scalarColormap = std::find_if(
        scalar.interfaceConfigs.begin(),
        scalar.interfaceConfigs.end(),
        [](const auto& field) { return field.name == "colormap"; });
    REQUIRE(scalarColormap != scalar.interfaceConfigs.end());

    Blocks::OnesTensor colorSource;
    colorSource.shape = {16, 32, 3};
    colorSource.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("frame_color_src", colorSource, {}) ==
            Result::SUCCESS);

    TensorMap colorInputs;
    colorInputs["frame"].requested("frame_color_src", "buffer");
    REQUIRE(flowgraph->blockCreate("frame_color", Blocks::Frame{}, colorInputs) ==
            Result::SUCCESS);

    const auto color = viewBlock("frame_color");
    const auto colorColormap = std::find_if(
        color.interfaceConfigs.begin(),
        color.interfaceConfigs.end(),
        [](const auto& field) { return field.name == "colormap"; });
    REQUIRE(colorColormap == color.interfaceConfigs.end());
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Frame block exposes display controls",
                 "[modules][frame][block][interface]") {
    Blocks::OnesTensor source;
    source.shape = {16, 32};
    source.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("frame_controls_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["frame"].requested("frame_controls_src", "buffer");
    REQUIRE(flowgraph->blockCreate("frame_controls", Blocks::Frame{}, inputs) ==
            Result::SUCCESS);

    const auto hasField = [this](const std::string& name) {
        const auto block = viewBlock("frame_controls");
        return std::any_of(block.interfaceConfigs.begin(),
                           block.interfaceConfigs.end(),
                           [&](const auto& field) { return field.name == name; });
    };

    REQUIRE(hasField("fit"));
    REQUIRE(hasField("autoRange"));
    REQUIRE(hasField("interpolation"));
    REQUIRE(hasField("overlay"));
    REQUIRE(hasField("overlayCount"));
    REQUIRE(!hasField("rangeMin"));
    REQUIRE(!hasField("rangeMax"));

    Parser::Map config;
    config["autoRange"] = std::string("false");
    REQUIRE(flowgraph->blockReconfigure("frame_controls", config) == Result::SUCCESS);
    REQUIRE(viewBlock("frame_controls").state == Block::State::Created);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Frame block rejects unknown fit, colormap, and interpolation values",
                 "[modules][frame][block][validation]") {
    Blocks::OnesTensor source;
    source.shape = {16, 32};
    source.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("frame_enum_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["frame"].requested("frame_enum_src", "buffer");

    Blocks::Frame badFit;
    badFit.fit = "tile";
    REQUIRE(flowgraph->blockCreate("frame_bad_fit", badFit, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("frame_bad_fit").state == Block::State::Errored);

    Blocks::Frame badColormap;
    badColormap.colormap = "rainbow";
    REQUIRE(flowgraph->blockCreate("frame_bad_colormap", badColormap, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("frame_bad_colormap").state == Block::State::Errored);

    Blocks::Frame badInterpolation;
    badInterpolation.interpolation = "lanczos";
    REQUIRE(flowgraph->blockCreate("frame_bad_interpolation", badInterpolation, inputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("frame_bad_interpolation").state == Block::State::Errored);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Frame keeps its original input when adding and removing overlays",
                 "[modules][visualization][frame][block][layers]") {
    Blocks::OnesTensor source;
    source.shape = {4, 8};
    source.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("base", source, {}) == Result::SUCCESS);
    source.shape = {4, 8, 4};
    REQUIRE(flowgraph->blockCreate("field", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["frame"].requested("base", "buffer");
    Parser::Map legacy;
    legacy["colormap"] = std::string("viridis");
    legacy["overlay"] = false;
    REQUIRE(flowgraph->blockCreate("view", "frame", legacy, inputs) == Result::SUCCESS);
    const auto original = viewBlock("view");
    REQUIRE(original.state == Block::State::Created);
    REQUIRE(original.interfaceInputs.size() == 1);
    REQUIRE(original.interfaceInputs.front().name == "frame");
    REQUIRE(Parser::Get<U64>(original.config, "overlayCount") == 0);

    Parser::Map edit;
    edit["overlayCount"] = U64{1};
    REQUIRE(flowgraph->blockReconfigure("view", edit) == Result::SUCCESS);
    const auto pending = viewBlock("view");
    REQUIRE(pending.state == Block::State::Incomplete);
    REQUIRE(pending.interfaceInputs.size() == 2);
    REQUIRE(pending.interfaceInputs.back().name == "overlay1");
    REQUIRE(flowgraph->blockConnect("view", "overlay1", "field", "buffer") == Result::SUCCESS);
    const auto layered = viewBlock("view");
    REQUIRE(layered.state == Block::State::Created);
    REQUIRE(Parser::Get<U64>(layered.config, "overlayCount") == 1);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    edit["overlayCount"] = U64{0};
    REQUIRE(flowgraph->blockReconfigure("view", edit) == Result::SUCCESS);
    const auto shrinking = viewBlock("view");
    REQUIRE(shrinking.state == Block::State::Errored);
    CHECK(shrinking.diagnostic.find("Disconnect 'overlay1' before reducing overlay count") !=
          std::string::npos);
    REQUIRE(shrinking.interfaceInputs.size() == 2);
    REQUIRE(shrinking.interfaceInputs.back().name == "overlay1");
    REQUIRE(flowgraph->blockDisconnect("view", "overlay1") == Result::SUCCESS);
    const auto single = viewBlock("view");
    REQUIRE(single.state == Block::State::Created);
    REQUIRE(single.inputs.contains("frame"));
    REQUIRE(single.interfaceInputs.size() == 1);
    REQUIRE(Parser::Get<std::string>(single.config, "colormap") == "viridis");
    REQUIRE_FALSE(Parser::Get<bool>(single.config, "overlay"));
    REQUIRE(Parser::Get<U64>(single.config, "overlayCount") == 0);
}

TEST_CASE("Frame resets pending and applied overlay counts when a block is reused",
          "[modules][visualization][frame][block][layers]") {
    const auto scheduler = std::make_shared<Scheduler>(SchedulerType::SYNCHRONOUS);
    REQUIRE(scheduler->create(nullptr) == Result::SUCCESS);
    const auto context = std::make_shared<Block::Context>(nullptr, nullptr, scheduler, nullptr, nullptr);
    std::shared_ptr<Block> block;
    REQUIRE(Registry::BuildBlock("frame", block) == Result::SUCCESS);

    TensorMap inputs;
    inputs["frame"].produced("source", "base", Tensor(DeviceType::CPU, DataType::F32, {2, 2}));
    Parser::Map config;
    SECTION("Pending overlay") {
        REQUIRE(block->create("view", DeviceType::CPU, RuntimeType::NATIVE, "generic",
                              config, inputs, context) == Result::SUCCESS);
        REQUIRE(block->reconfigure({{"overlayCount", U64{1}}}) == Result::RECREATE);
    }
    SECTION("Applied overlay") {
        config["overlayCount"] = U64{1};
        inputs["overlay1"].produced("source", "rgba", Tensor(DeviceType::CPU, DataType::F32, {2, 2, 4}));
        REQUIRE(block->create("view", DeviceType::CPU, RuntimeType::NATIVE, "generic",
                              config, inputs, context) == Result::SUCCESS);
        inputs.erase("overlay1");
    }
    REQUIRE(block->destroy() == Result::SUCCESS);

    const auto result = block->create("view", DeviceType::CPU, RuntimeType::NATIVE, "generic",
                                      {}, inputs, context);
    CHECK(result == Result::SUCCESS);
    CHECK(block->interface()->inputs().size() == 1);
    Parser::Map applied;
    REQUIRE(block->config(applied) == Result::SUCCESS);
    CHECK(Parser::Get<U64>(applied, "overlayCount") == 0);
    REQUIRE(block->destroy() == Result::SUCCESS);
    REQUIRE(scheduler->destroy() == Result::SUCCESS);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Frame recovers from an invalid overlay count",
                 "[modules][visualization][frame][block][validation]") {
    Blocks::OnesTensor source;
    source.shape = {4, 8};
    source.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("base", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["frame"].requested("base", "buffer");
    Blocks::Frame config;
    config.overlayCount = std::numeric_limits<U64>::max();
    REQUIRE(flowgraph->blockCreate("view", config, inputs) == Result::SUCCESS);
    const auto invalid = viewBlock("view");
    REQUIRE(invalid.state == Block::State::Errored);
    REQUIRE(invalid.diagnostic.find("[BLOCK_FRAME]") != std::string::npos);

    Parser::Map edit;
    edit["overlayCount"] = U64{0};
    REQUIRE(flowgraph->blockReconfigure("view", edit) == Result::SUCCESS);
    REQUIRE(viewBlock("view").state == Block::State::Created);
}
