#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "compositor/default/actions/base.hh"
#include "compositor/default/actions/layout.hh"
#include "compositor/default/presenters/flowgraph/editor/surface.hh"
#include "compositor/default/presenters/flowgraph/surface.hh"
#include "compositor/default/support/agent/tiles.hh"
#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/reshape/module.hh"
#include "jetstream/domains/dsp/signal_generator/module.hh"
#include "jetstream/domains/visualization/frame/module.hh"
#include "jetstream/domains/visualization/signal_view/module.hh"
#include "jetstream/instance.hh"

using namespace Jetstream;

namespace {

constexpr U64 kSamples = 4096;
constexpr F64 kStartFrequency = 2.0;
constexpr F64 kEndFrequency = 18.0;
constexpr F32 kAmplitudeLimit = 1.2f;
constexpr Extent2D<U64> kTraceSize{640, 200};
constexpr Extent2D<U64> kFrameSize{640, 320};

struct Observatory : Block::Config {
    bool showFrame = true;

    JST_BLOCK_TYPE(test_observatory);
    JST_BLOCK_DOMAIN("Test");
    JST_BLOCK_PARAMS(showFrame);
    JST_BLOCK_DESCRIPTION("Observatory", "Displays a chirp.", "Displays a waveform and a frame.");
};

struct ObservatoryImpl : Block::Impl, DynamicConfig<Observatory> {
    Result validate() override {
        if (showFrame != candidate()->showFrame) {
            return Result::RECREATE;
        }

        return Result::SUCCESS;
    }

    Result define() override {
        return defineInterfaceConfig("showFrame",
                                     "Show Frame",
                                     "Display the frame alongside the waveform.",
                                     {{"type", "bool"}});
    }

    Result configure() override {
        signalGeneratorConfig->signalType = "chirp";
        signalGeneratorConfig->bufferSize = kSamples;
        signalGeneratorConfig->sampleRate = kSamples;
        signalGeneratorConfig->chirpStartFreq = kStartFrequency;
        signalGeneratorConfig->chirpEndFreq = kEndFrequency;

        signalViewConfig->rangeMin = -kAmplitudeLimit;
        signalViewConfig->rangeMax = kAmplitudeLimit;
        signalViewConfig->amplitudeLabel = "Amplitude";

        reshapeConfig->shape = "[32, 128]";
        frameConfig->fit = "stretch";
        frameConfig->colormap = "turbo";

        return Result::SUCCESS;
    }

    Result create() override {
        JST_CHECK(moduleCreate("signal_generator", signalGeneratorConfig, {}));
        const auto signal = moduleGetOutput({"signal_generator", "signal"});
        JST_CHECK(moduleCreate("signal_view", signalViewConfig, {{"signal", signal}}));
        if (showFrame) {
            JST_CHECK(moduleCreate("reshape", reshapeConfig, {{"buffer", signal}}));
            JST_CHECK(moduleCreate("frame", frameConfig, {
                {"frame", moduleGetOutput({"reshape", "buffer"})}
            }));
        }

        return Result::SUCCESS;
    }

 protected:
    std::shared_ptr<Modules::SignalGenerator> signalGeneratorConfig = std::make_shared<Modules::SignalGenerator>();
    std::shared_ptr<Modules::SignalView> signalViewConfig = std::make_shared<Modules::SignalView>();
    std::shared_ptr<Modules::Reshape> reshapeConfig = std::make_shared<Modules::Reshape>();
    std::shared_ptr<Modules::Frame> frameConfig = std::make_shared<Modules::Frame>();
};

JST_REGISTER_BLOCK(ObservatoryImpl,
                   {"signal_generator"},
                   {"signal_view"},
                   {"reshape", true},
                   {"frame", true});

struct CaptureHost : Agent::Tools::Host {
    bool has(const std::string&) override {
        return false;
    }

    Result create(const std::string&, std::shared_ptr<Flowgraph>&) override {
        return Result::ERROR;
    }
};

struct SurfaceFixture {
    std::shared_ptr<Instance> instance = std::make_shared<Instance>();
    std::shared_ptr<Flowgraph> graph;
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    AgentRuntime runtime{state, callbacks};
    DefaultActions actions{state, callbacks, runtime};
    PresenterContext context{state, callbacks};

    SurfaceFixture() {
        if (!std::getenv("JETSTREAM_TEST_NATIVE_COMPONENTS")) {
            SKIP("Set JETSTREAM_TEST_NATIVE_COMPONENTS=1 to run headless GPU regressions.");
        }
        REQUIRE(instance->create({.headless = true}) == Result::SUCCESS);
        REQUIRE(instance->flowgraphCreate("graph", {}, graph) == Result::SUCCESS);
        state.flowgraph.items["graph"] = graph;
        callbacks.enqueueMail = [this](Mail&& mail) {
            REQUIRE(actions.handle(mail) == Result::SUCCESS);
        };
    }

    ~SurfaceFixture() {
        CHECK(instance->destroy() == Result::SUCCESS);
    }

    FlowgraphNode::BlockData create(bool showFrame) {
        Observatory config;
        config.showFrame = showFrame;
        REQUIRE(graph->blockCreate("scope", config, {}) == Result::SUCCESS);
        REQUIRE(instance->start() == Result::SUCCESS);
        REQUIRE(instance->compute() == Result::SUCCESS);
        REQUIRE(instance->present() == Result::SUCCESS);

        const auto data = ViewBlock(*graph, "scope");
        REQUIRE(data.state == Block::State::Created);
        state.flowgraph.blocks["graph"] = {{.name = "scope", .data = data}};
        FlowgraphNode::BlockData block;
        FlowgraphSurfacePresenter(context).buildSurfaces(block, graph, "graph", "scope", "node", data);
        return block;
    }

    auto tiles() {
        return FlowgraphDetachedSurfacePresenter(context).build("graph", graph);
    }

    SurfaceMeta metadata(const std::string& key) {
        SurfaceMeta meta;
        REQUIRE(graph->metadata().tryGet(key, meta, "scope"));
        return meta;
    }
};

}  // namespace

TEST_CASE_METHOD(SurfaceFixture, "A single plot keeps its saved identity and title",
                 "[core][compositor][surfaces]") {
    const auto block = create(false);
    REQUIRE(block.surfaces.size() == 1);
    CHECK(block.surfaces.front().id == "node:surface:default");
    block.surfaces.front().onDetach(true);
    CHECK(metadata("surface_default").detached);
    const auto detached = tiles();
    REQUIRE(detached.size() == 1);
    CHECK(detached.front().id == "surface:scope:default");
    CHECK(detached.front().title == "Observatory (scope)");

    REQUIRE(graph->blockReconfigure("scope", {{"showFrame", true}}) == Result::SUCCESS);
    const auto expanded = ViewBlock(*graph, "scope");
    REQUIRE(expanded.surfaces.size() == 2);
    REQUIRE(expanded.surfaces[0]->manifests().at(0).id == "signal_view");
    REQUIRE(expanded.surfaces[1]->manifests().at(0).id == "frame");
    REQUIRE(graph->blockReconfigure("scope", {{"showFrame", false}}) == Result::SUCCESS);
    const auto restored = ViewBlock(*graph, "scope");
    REQUIRE(restored.surfaces.size() == 1);
    REQUIRE(restored.surfaces.front()->manifests().at(0).id == "default");
    CHECK(metadata("surface_default").detached);
}

TEST_CASE_METHOD(SurfaceFixture, "Composite plots retain separate sizes, tiles, controls, and captures",
                 "[core][compositor][surfaces]") {
    const auto block = create(true);
    REQUIRE(block.surfaces.size() == 2);
    const auto& trace = block.surfaces.front();
    const auto& frame = block.surfaces.back();
    CHECK(trace.id == "node:surface:signal_view");
    CHECK(frame.id == "node:surface:frame");
    CHECK(trace.texture != frame.texture);
    CHECK(trace.label == "Signal View");
    CHECK(frame.label == "Frame");
    trace.onAttachedSize({.logicalSize = kTraceSize, .framebufferSize = kTraceSize});
    frame.onAttachedSize({.logicalSize = kFrameSize, .framebufferSize = kFrameSize});
    REQUIRE(instance->compute() == Result::SUCCESS);
    REQUIRE(instance->present() == Result::SUCCESS);
    CHECK(metadata("surface_signal_view").attachedHeight == kTraceSize.y);
    CHECK(metadata("surface_frame").attachedHeight == kFrameSize.y);
    CHECK_FALSE(graph->metadata().has("surface_default", "scope"));

    CaptureHost host;
    Agent::Tools tools(host);
    const auto inspect = tools.execute(graph, "inspect_block", R"({"name":"scope"})");
    REQUIRE(nlohmann::json::parse(inspect.content).at("surfaces") == std::vector<std::string>{"signal_view", "frame"});
    const auto capture = [&](const std::string& id, Extent2D<U64> size) {
        const nlohmann::json args = {{"name", "scope"}, {"surface", id}};
        const auto output = tools.execute(graph, "inspect_block_view", args.dump());
        INFO(output.content);
        REQUIRE_FALSE(output.error);
        const auto result = nlohmann::json::parse(output.content);
        CHECK(result.at("surface") == id);
        CHECK(result.at("width") == size.x);
        CHECK(result.at("height") == size.y);
        REQUIRE(output.images.size() == 1);
        CHECK(output.images.front().starts_with("data:image/jpeg;base64,"));
        return output.images.front();
    };
    const auto waveform = capture("signal_view", kTraceSize);
    const auto first = tools.execute(graph, "inspect_block_view", R"({"name":"scope"})");
    REQUIRE_FALSE(first.error);
    CHECK(nlohmann::json::parse(first.content).at("surface") == "signal_view");
    CHECK(capture("frame", kFrameSize) != waveform);
    CHECK(tools.execute(graph, "inspect_block_view", R"({"name":"scope","surface":"default"})").error);

    frame.onDetach(true);
    REQUIRE(tiles().size() == 1);
    CHECK_FALSE(metadata("surface_signal_view").detached);
    trace.onDetach(true);
    const auto detached = tiles();
    REQUIRE(detached.size() == 2);
    CHECK(detached[0].id == "surface:scope:signal_view");
    CHECK(detached[1].id == "surface:scope:frame");
    CHECK(detached[0].title == "Observatory / Signal View (scope)");
    CHECK(detached[1].title == "Observatory / Frame (scope)");
    detached[0].onToggleConfigOpen(true);
    detached[1].onSize({.logicalSize = kTraceSize, .framebufferSize = kTraceSize});
    CHECK_FALSE(metadata("surface_signal_view").configCollapsed);
    CHECK(metadata("surface_frame").configCollapsed);
    CHECK(metadata("surface_frame").attachedHeight == kFrameSize.y);

    const TileMeta layout{
        .split = "row",
        .children = std::vector<TileMeta>{
            {.size = 0.0f, .pane = "flowgraph"},
            {.size = 300.0f, .pane = detached[0].id},
            {.size = 420.0f, .pane = detached[1].id},
        },
    };
    REQUIRE(actions.handle(MailSetFlowgraphLayout{"graph", layout}) == Result::SUCCESS);
    const auto catalog = AgentTiles(state, callbacks).execute(graph, "inspect_tiles", "{}");
    const auto children = nlohmann::json::parse(catalog.content).at("layout").at("children");
    CHECK(children.at(1).at("title") == detached[0].title);
    CHECK(children.at(2).at("title") == detached[1].title);

    std::vector<char> yaml;
    REQUIRE(graph->exportToBlob(yaml) == Result::SUCCESS);
    std::shared_ptr<Flowgraph> restored;
    REQUIRE(instance->flowgraphCreate("restored", {}, restored) == Result::SUCCESS);
    REQUIRE(restored->importFromBlob(yaml) == Result::SUCCESS);
    state.flowgraph.items["restored"] = restored;
    state.flowgraph.blocks["restored"] = {{.name = "scope", .data = ViewBlock(*restored, "scope")}};
    LayoutActions(state.flowgraph).restoreFromMetadata();
    REQUIRE(state.flowgraph.layouts.contains("restored"));
    CHECK(Parser::Hash(state.flowgraph.layouts.at("restored")) == Parser::Hash(layout));
    const auto reopened = FlowgraphDetachedSurfacePresenter(context).build("restored", restored);
    REQUIRE(reopened.size() == 2);
    CHECK(reopened[0].id == detached[0].id);
    CHECK(reopened[1].id == detached[1].id);
    CHECK(reopened[0].configOpen);
    CHECK_FALSE(reopened[1].configOpen);
    TileMeta saved;
    REQUIRE(restored->metadata().tryGet("layout", saved));
    CHECK(Parser::Hash(saved) == Parser::Hash(layout));
    for (const auto& key : {"surface_signal_view", "surface_frame"}) {
        SurfaceMeta meta;
        REQUIRE(restored->metadata().tryGet(key, meta, "scope"));
        CHECK(Parser::Hash(meta) == Parser::Hash(metadata(key)));
    }
    REQUIRE(instance->flowgraphDestroy("restored") == Result::SUCCESS);

    detached[0].onClose();
    CHECK_FALSE(metadata("surface_signal_view").detached);
    CHECK(metadata("surface_frame").detached);
    REQUIRE(tiles().size() == 1);
    CHECK(tiles().front().id == detached[1].id);
    REQUIRE(graph->metadata().tryGet("layout", saved));
    CHECK_FALSE(ContainsTilePane(saved, detached[0].id));
    CHECK(ContainsTilePane(saved, detached[1].id));
}
