#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fonts.hh"
#include "component_harness.hh"

#include "compositor/default/actions/layout.hh"
#include "compositor/default/actions/flowgraph.hh"
#include "compositor/default/actions/workbench.hh"
#include "compositor/default/presenters/flowgraph/pane.hh"
#include "compositor/default/views/flowgraph/pane.hh"
#include "compositor/default/views/terminal.hh"
#include "environment.hh"
#include "flowgraph_fixture.hh"
#include "jetstream/render/tools/icons_lucide.hh"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace Jetstream;
using namespace SakuraTest;

namespace {

using DockTiles = Sakura::DockTiles;

constexpr F32 kBar = 32.0f;
constexpr const char* kGraph = "graph";
constexpr Jetstream::Rect kWideScreen = {0.0f, 0.0f, 1200.0f, 600.0f};

class SurfaceTexture final : public Render::Texture {
 public:
    SurfaceTexture() : Texture(Config{.size = {64, 64}}) {}

    Result create() override {
        return Result::SUCCESS;
    }

    Result destroy() override {
        return Result::SUCCESS;
    }

    uint64_t raw() const override {
        return 1;
    }
};

std::vector<Jetstream::Rect> HeaderLabels(Sakura::Component& dock) {
    std::vector<Jetstream::Rect> labels;
    for (auto* text : Direct<Sakura::Text>(dock)) {
        const auto& str = text->config().str;
        if (str != ICON_LC_X && str != ICON_LC_MAXIMIZE_2 && str != ICON_LC_MINIMIZE_2 && str != ICON_LC_MINUS) {
            labels.push_back(Peek::Frame(*text));
        }
    }
    std::sort(labels.begin(), labels.end(), [](const auto& a, const auto& b) {
        return a.y == b.y ? a.x < b.x : a.y < b.y;
    });
    return labels;
}

constexpr F32 kHeader = 20.0f;

Jetstream::Rect Body(const Jetstream::Rect& card) {
    return {card.x, card.y + kHeader, card.width, card.height - kHeader};
}

Jetstream::Rect Padded(const Jetstream::Rect& rect, F32 padding) {
    return {rect.x + padding, rect.y + padding, rect.width - 2.0f * padding, rect.height - 2.0f * padding};
}

Extent2D<F32> CloseOf(const Jetstream::Rect& card) {
    return {card.right() - 15.0f, card.y + 15.0f};
}

TileMeta LayoutLeaf(const std::string& pane, std::optional<F32> size = 0.0f) {
    return TileMeta{.size = size, .pane = pane};
}

TileMeta LayoutSplit(const std::string& split, std::vector<TileMeta> children, std::optional<F32> size = 0.0f) {
    return TileMeta{.split = split, .size = size, .children = std::move(children)};
}

std::vector<std::string> LayoutPanes(const TileMeta& tiles) {
    std::vector<std::string> panes;
    CollectTilePanes(tiles, panes);
    return panes;
}

struct PaneRig : FlowgraphFixture {
    MonoFontWindow window;
    Sakura::Context ctx = MakeContext();
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    PresenterContext context{state, callbacks};
    FlowgraphPanePresenter presenter{context};
    std::vector<Mail> mails;
    std::function<void(FlowgraphPane::Config&)> tweak;
    FlowgraphPane pane;
    std::vector<Sakura::Dock::Pane> panes;
    Sakura::Dock workspace;
    Sakura::Layer content;
    Sakura::FloatingLayer floating;
    LayerHost host;
    Jetstream::Rect screen = kScreen;
    TerminalView terminalView;
    std::optional<TerminalView::Config> terminal;
    Sakura::Terminal::Screen terminalScreen;
    U64 terminalCloses = 0;
    std::vector<bool> terminalSplits;

    PaneRig() {
        ctx.render = &window;
        state.flowgraph.items[kGraph] = std::shared_ptr<Flowgraph>(flowgraph.get(), [](Flowgraph*) {});
        callbacks.enqueueMail = [this](Mail&& mail) {
            mails.push_back(std::move(mail));
        };
        content.update({.content = &workspace});
        host.setLayers({&content, &floating});
    }

    FlowgraphPane::Config build() {
        auto config = presenter.build(kGraph, state.flowgraph.items.at(kGraph));
        if (tweak) {
            tweak(config);
        }
        return config;
    }

    void update() {
        auto config = build();
        if (terminal.has_value()) {
            terminalView.update(*terminal);
            config.terminals.push_back(terminalView.pane());
            config.adopts = {TerminalView::Group};
        }
        pane.update(std::move(config));
        panes.clear();
        pane.appendPanes(panes);
        std::vector<Sakura::FloatingLayer::Window> windows;
        pane.appendWindows(windows);
        workspace.update({.tabs = true, .accepts = "main", .panes = panes});
        floating.update({.windows = std::move(windows)});
    }

    void place(std::optional<Extent2D<F32>> mouse = std::nullopt) {
        auto next = ctx;
        next.mouse = mouse;
        host.place(next, screen);
    }

    void frame() {
        LayoutActions(state.flowgraph).restoreFromMetadata();
        update();
        place();
    }

    void deliver() {
        auto snapshots = std::exchange(state.flowgraph.blocks, {});
        LayoutActions actions(state.flowgraph);
        for (const auto& mail : mails) {
            if (const auto* layout = mail.getIf<MailSetFlowgraphLayout>()) {
                CHECK(actions.handle(*layout) == Result::SUCCESS);
            }
            if (const auto* open = mail.getIf<MailOpenDocumentation>()) {
                CHECK(actions.handle(*open) == Result::SUCCESS);
            }
            if (const auto* close = mail.getIf<MailCloseDocumentation>()) {
                CHECK(actions.handle(*close) == Result::SUCCESS);
            }
            if (const auto* environment = mail.getIf<MailSetFlowgraphEnvironmentVisible>()) {
                CHECK(actions.handle(*environment) == Result::SUCCESS);
            }
            if (const auto* close = mail.getIf<MailCloseFlowgraphDescription>()) {
                CHECK(actions.handle(*close) == Result::SUCCESS);
            }
            if (const auto* editor = mail.getIf<MailSetEditorMeta>()) {
                CHECK(FlowgraphActions(state, callbacks).handle(*editor) == Result::SUCCESS);
            }
        }
        mails.clear();
        state.flowgraph.blocks = std::move(snapshots);
    }

    void documentedBlocks() {
        REQUIRE(graph().blockCreate("a", TestFlowgraph::kSyntheticIsolatedType, {}, {}) == Result::SUCCESS);
        REQUIRE(graph().blockCreate("b", TestFlowgraph::kSyntheticSourceType, {}, {}) == Result::SUCCESS);
        auto& blocks = state.flowgraph.blocks[kGraph];
        blocks.clear();
        for (const auto& name : {"a", "b"}) {
            auto data = ViewBlock(graph(), name);
            data.state = Block::State::Creating;
            blocks.push_back({.name = name, .data = data});
        }
    }

    void openDocumentation(const std::string& block) {
        const auto config = build();
        REQUIRE(config.editor.onOpenDocumentation);
        config.editor.onOpenDocumentation(block);
        REQUIRE(count<MailOpenDocumentation>() == 1);
        CHECK(last<MailOpenDocumentation>()->flowgraph == kGraph);
        CHECK(last<MailOpenDocumentation>()->block == block);
        deliver();
        frame();
    }

    void showTerminal(std::string title) {
        terminal = TerminalView::Config{
            .id = MakeTerminalPaneKey(1),
            .title = std::move(title),
            .flowgraph = std::string(kGraph),
            .terminal = {.id = MakeTerminalPaneKey(1), .screen = &terminalScreen, .revision = 1},
            .onClose = [this] {
                ++terminalCloses;
            },
            .onSplit = [this](bool stacked) {
                terminalSplits.push_back(stacked);
            },
        };
    }

    Sakura::Text* headerGlyph(const std::string& glyph) {
        for (auto* text : Direct<Sakura::Text>(layoutDock())) {
            if (text->config().str == glyph && text->visible()) {
                return text;
            }
        }
        return nullptr;
    }

    std::vector<Sakura::Terminal*> terminals() {
        return Find<Sakura::Terminal>(layoutDock());
    }

    std::vector<Sakura::Markdown*> documentation() {
        return Find<Sakura::Markdown>(layoutDock());
    }

    std::string documentationText() {
        std::string text;
        for (auto* markdown : documentation()) {
            for (auto* label : Find<Sakura::Label>(*markdown)) {
                for (const auto& instance : label->config().instances) {
                    if (instance.visible) {
                        text += instance.str + "\n";
                    }
                }
            }
        }
        return text;
    }

    bool header(const std::string& title) {
        for (auto* text : Direct<Sakura::Text>(layoutDock())) {
            if (text->config().str == title) {
                return true;
            }
        }
        return false;
    }

    Flowgraph& graph() {
        return *flowgraph;
    }

    void detachConfigs(std::vector<std::string> ids, std::vector<std::string>* closed = nullptr) {
        tweak = [ids = std::move(ids), closed](FlowgraphPane::Config& config) {
            for (const auto& id : ids) {
                config.detachedConfigs.push_back({
                    .id = "config:" + id,
                    .title = id,
                    .onClose = [closed, id] {
                        if (closed) {
                            closed->push_back(id);
                        }
                    },
                });
            }
        };
    }

    Sakura::Component& layoutDock() {
        return *panes.front().content;
    }

    std::vector<Sakura::Overlay*> tiles() {
        return Direct<Sakura::Overlay>(layoutDock());
    }

    std::vector<Jetstream::Rect> configFrames() {
        std::vector<Jetstream::Rect> frames;
        for (auto* panel : Direct<Sakura::NodeFieldPanel>(layoutDock())) {
            frames.push_back(Peek::Frame(*panel));
        }
        std::sort(frames.begin(), frames.end(), [](const auto& a, const auto& b) {
            return a.x == b.x ? a.y < b.y : a.x < b.x;
        });
        return frames;
    }

    template<typename T>
    U64 count() const {
        U64 total = 0;
        for (const auto& mail : mails) {
            total += mail.is<T>() ? 1 : 0;
        }
        return total;
    }

    template<typename T>
    const T* last() const {
        for (auto it = mails.rbegin(); it != mails.rend(); ++it) {
            if (const auto* mail = it->getIf<T>()) {
                return mail;
            }
        }
        return nullptr;
    }

    void drag(Extent2D<F32> from, Extent2D<F32> to) {
        host.send(Mouse(MouseEventType::Click, from.x, from.y));
        host.send(Mouse(MouseEventType::Move, from.x + 10.0f, from.y));
        host.send(Mouse(MouseEventType::Move, to.x, to.y));
        update();
        place(to);
    }
};

template<typename Update>
bool Settles(Frames& frames, Update update) {
    if (!frames.settle(update)) {
        return false;
    }
    for (U64 frame = 0; frame < 3; ++frame) {
        if (!frames.run(update).clean()) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST_CASE("Each flowgraph contributes one main tab whose content is its layout dock",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.state.interface.focusedFlowgraph = kGraph;

    const auto config = rig.build();
    CHECK(config.id == kGraph);
    CHECK(config.layoutGroup == "layout:graph");
    CHECK(config.editorPane == "editor:graph");
    CHECK_FALSE(config.layout.has_value());
    REQUIRE(config.describe);
    CHECK(config.describe("config:fft") == "fft Controls");

    rig.frame();
    REQUIRE(rig.panes.size() == 1);
    const auto& main = rig.panes.front();
    CHECK(main.id == kGraph);
    CHECK(main.title == "graph");
    CHECK(main.group == "main");
    CHECK(main.icon == ICON_LC_WORKFLOW);
    CHECK(main.closable);
    REQUIRE(main.content != nullptr);
    CHECK(dynamic_cast<Sakura::Dock*>(main.content) != nullptr);

    REQUIRE(main.onClose);
    REQUIRE(main.onFocus);
    rig.mails.clear();
    main.onClose();
    main.onFocus();
    REQUIRE(rig.mails.size() == 2);
    REQUIRE(rig.mails[0].is<MailCloseFlowgraph>());
    CHECK(rig.mails[0].get<MailCloseFlowgraph>().flowgraph == kGraph);
    REQUIRE(rig.mails[1].is<MailFocusFlowgraph>());
    CHECK(rig.mails[1].get<MailFocusFlowgraph>().flowgraph == kGraph);

    FlowgraphPane other;
    other.update({.id = "other", .layoutGroup = "layout:other", .editorPane = "editor:other"});
    std::vector<Sakura::Dock::Pane> panes;
    rig.pane.appendPanes(panes);
    other.appendPanes(panes);
    REQUIRE(panes.size() == 2);
    CHECK(panes[1].id == "other");
    CHECK(panes[1].title == "other");
    CHECK(panes[1].group == "main");
    CHECK(panes[1].content != panes[0].content);
}

TEST_CASE("A flowgraph without detached views fills its tab with the editor and shows no tile header",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.frame();

    CHECK(Peek::Frame(rig.layoutDock()) == Jetstream::Rect{0.0f, kBar, 800.0f, 600.0f - kBar});
    CHECK(HeaderLabels(rig.layoutDock()).empty());
    const auto tiles = rig.tiles();
    REQUIRE(tiles.size() == 1);
    CHECK(Peek::Frame(*tiles[0]) == Padded({6.0f, kBar + 6.0f, 788.0f, 556.0f}, Sakura::Dock::ContentPadding));
    REQUIRE(rig.count<MailSetFlowgraphLayout>() == 1);
    const auto* layout = rig.last<MailSetFlowgraphLayout>();
    REQUIRE(layout->tiles.has_value());
    CHECK(layout->tiles->pane == std::optional<std::string>("flowgraph"));
    CHECK_FALSE(layout->tiles->children.has_value());
}

TEST_CASE("File descriptions appear as a collapsed leftmost tile",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    CHECK_FALSE(rig.build().description.has_value());

    REQUIRE(rig.graph().setDescription("## Overview\n\nRead [Simple FM](/gallery/flowgraphs/simple-fm) next.") == Result::SUCCESS);
    const auto config = rig.build();
    REQUIRE(config.description.has_value());
    CHECK(config.description->id == kLayoutDescriptionPane);
    CHECK(config.description->markdown == rig.graph().description());
    rig.frame();

    CHECK(rig.documentation().empty());
    std::optional<Sakura::Label::Instance> spine;
    for (auto* label : Find<Sakura::Label>(rig.layoutDock())) {
        for (const auto& instance : label->config().instances) {
            if (instance.visible && instance.rotation != 0.0f && instance.str == "Description") {
                spine = instance;
            }
        }
    }
    REQUIRE(spine.has_value());
    CHECK(spine->rect.x + spine->rect.width * 0.5f < 40.0f);
    const auto tiles = rig.tiles();
    REQUIRE_FALSE(tiles.empty());
    CHECK(Peek::Frame(*tiles.front()).x > spine->rect.x + spine->rect.width);

    const F32 x = spine->rect.x + spine->rect.width * 0.5f;
    const F32 y = spine->rect.y + spine->rect.height * 0.5f;
    rig.host.send(Mouse(MouseEventType::Click, x, y));
    rig.host.send(Mouse(MouseEventType::Release, x, y));
    rig.frame();
    REQUIRE(rig.documentation().size() == 1);
    CHECK(rig.documentationText().find("Overview") != std::string::npos);

    REQUIRE(rig.graph().setDescription("") == Result::SUCCESS);
    CHECK_FALSE(rig.build().description.has_value());
}

TEST_CASE("The collapsed file description closes from its strip", "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    REQUIRE(rig.graph().setDescription("## Overview") == Result::SUCCESS);
    rig.frame();

    std::optional<Rect> strip;
    for (auto* label : Find<Sakura::Label>(rig.layoutDock())) {
        for (const auto& instance : label->config().instances) {
            if (instance.visible && instance.rotation != 0.0f && instance.str == "Description") {
                strip = instance.rect;
            }
        }
    }
    REQUIRE(strip.has_value());
    const Sakura::Text* close = nullptr;
    for (auto* text : Find<Sakura::Text>(rig.layoutDock())) {
        const auto frame = Peek::Frame(*text);
        if (text->config().str == ICON_LC_X && text->visible() && frame.x >= strip->x &&
            frame.right() <= strip->right()) {
            close = text;
        }
    }
    REQUIRE(close != nullptr);
    const auto frame = Peek::Frame(*close);
    rig.mails.clear();
    rig.host.send(Mouse(MouseEventType::Click, frame.x + frame.width * 0.5f, frame.y + frame.height * 0.5f));
    rig.host.send(Mouse(MouseEventType::Release, frame.x + frame.width * 0.5f, frame.y + frame.height * 0.5f));
    rig.frame();
    const auto closed = std::find_if(rig.mails.begin(), rig.mails.end(), [](const Mail& mail) {
        const auto* close = mail.getIf<MailCloseFlowgraphDescription>();
        return close && close->flowgraph == kGraph;
    });
    CHECK(closed != rig.mails.end());
}

TEST_CASE("The description tile follows edits to the file description", "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    REQUIRE(rig.graph().setDescription("First") == Result::SUCCESS);
    REQUIRE(rig.build().description.has_value());
    CHECK(rig.build().description->markdown == "First");
    FlowgraphActions actions(rig.state, rig.callbacks);
    REQUIRE(actions.handle(MailSetFlowgraphInfo{.flowgraph = kGraph, .description = "Updated"}) == Result::SUCCESS);
    CHECK(rig.build().description->markdown == "Updated");
}

TEST_CASE("A detached view joins as a column beside the editor and the layout is reported once",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    rig.frame();
    rig.deliver();
    for (int frame = 0; frame < 3; ++frame) {
        rig.frame();
    }
    CHECK(rig.count<MailSetFlowgraphLayout>() == 0);

    rig.detachConfigs({"a"});
    rig.frame();
    REQUIRE(rig.count<MailSetFlowgraphLayout>() == 1);
    const auto* layout = rig.last<MailSetFlowgraphLayout>();
    CHECK(layout->flowgraph == kGraph);
    REQUIRE(layout->tiles.has_value());
    CHECK(layout->tiles->split == std::optional<std::string>("row"));
    CHECK(LayoutPanes(*layout->tiles) == std::vector<std::string>{"flowgraph", "config:a"});
    CHECK(layout->tiles->children->at(0).size == std::optional<F32>(0.0f));
    CHECK(layout->tiles->children->at(1).size == std::optional<F32>(0.0f));

    rig.deliver();
    for (int frame = 0; frame < 3; ++frame) {
        rig.frame();
    }
    CHECK(rig.mails.empty());

    const auto tiles = rig.tiles();
    REQUIRE(tiles.size() == 1);
    CHECK(Peek::Frame(*tiles[0]) == Padded(Body({6.0f, 38.0f, 762.0f, 556.0f}), Sakura::Dock::ContentPadding));
    CHECK(rig.configFrames() == std::vector<Jetstream::Rect>{
        Padded(Body({774.0f, 38.0f, 420.0f, 556.0f}), Sakura::Dock::ContentPadding)});
    CHECK(HeaderLabels(rig.layoutDock()).size() == 2);
}

TEST_CASE("Saved layouts are adopted through the presenter with their column widths and unknown panes dropped",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    rig.detachConfigs({"a"});
    rig.state.flowgraph.layouts[kGraph] = LayoutSplit("row", {
        LayoutLeaf("flowgraph", 700.0f),
        LayoutLeaf("config:a", 300.0f),
        LayoutLeaf("stack_0", 400.0f),
    });

    const auto config = rig.build();
    REQUIRE(config.layout.has_value());
    CHECK(config.layout->children == std::vector<DockTiles>{Leaf("editor:graph"), Leaf("config:a")});
    CHECK(config.layout->sizes == std::vector<F32>{700.0f, 300.0f});

    rig.frame();
    rig.frame();
    CHECK(rig.mails.empty());

    const auto tiles = rig.tiles();
    REQUIRE(tiles.size() == 1);
    CHECK(Peek::Frame(*tiles[0]) == Padded(Body({6.0f, 38.0f, 882.0f, 556.0f}), Sakura::Dock::ContentPadding));
    CHECK(rig.configFrames() == std::vector<Jetstream::Rect>{
        Padded(Body({894.0f, 38.0f, 300.0f, 556.0f}), Sakura::Dock::ContentPadding)});
}

TEST_CASE("The editor tile only maximizes while detached view headers close their view",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    std::vector<std::string> closed;
    rig.detachConfigs({"a"}, &closed);
    rig.state.flowgraph.layouts[kGraph] = LayoutSplit("row", {LayoutLeaf("flowgraph"), LayoutLeaf("config:a")});
    rig.frame();
    REQUIRE(rig.mails.empty());

    const auto labels = HeaderLabels(rig.layoutDock());
    REQUIRE(labels.size() == 2);
    CHECK(labels[0].x == 18.0f);
    CHECK(labels[1].x == 786.0f);

    const auto editorButton = CloseOf({6.0f, 38.0f, 762.0f, 556.0f});
    rig.host.click(editorButton.x, editorButton.y);
    REQUIRE(rig.count<MailSetFlowgraphLayout>() == 1);
    rig.deliver();
    rig.frame();
    CHECK(rig.configFrames().empty());
    const auto restore = CloseOf({6.0f, 38.0f, 1188.0f, 556.0f});
    rig.host.click(restore.x, restore.y);
    REQUIRE(rig.count<MailSetFlowgraphLayout>() == 1);
    rig.deliver();
    rig.frame();
    CHECK(rig.configFrames().size() == 1);
    CHECK(closed.empty());

    rig.mails.clear();
    const auto close = CloseOf({774.0f, 38.0f, 420.0f, 556.0f});
    rig.host.click(close.x, close.y);
    CHECK(closed == std::vector<std::string>{"a"});
    REQUIRE(rig.count<MailSetFlowgraphLayout>() == 1);
    const auto* layout = rig.last<MailSetFlowgraphLayout>();
    REQUIRE(layout->tiles.has_value());
    CHECK(LayoutPanes(*layout->tiles) == std::vector<std::string>{"flowgraph"});
}

TEST_CASE("Detached configs from the presenter carry their tile title and reattach on close",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    REQUIRE(rig.graph().blockCreate("gain", TestFlowgraph::kSyntheticIsolatedType, {}, {}) == Result::SUCCESS);
    REQUIRE(rig.graph().metadata().set("config", ConfigMeta{.detached = true}, "gain") == Result::SUCCESS);
    auto data = ViewBlock(rig.graph(), "gain");
    data.state = Block::State::Creating;
    rig.state.flowgraph.blocks[kGraph] = {{.name = "gain", .data = data}};
    rig.state.flowgraph.layouts[kGraph] = LayoutSplit("row", {LayoutLeaf("flowgraph"), LayoutLeaf("config:gain")});

    const auto config = rig.build();
    REQUIRE(config.detachedConfigs.size() == 1);
    const auto& detached = config.detachedConfigs.front();
    CHECK(detached.id == "config:gain");
    CHECK(detached.title == MakeConfigTileTitle("gain", data.title));
    CHECK(detached.configFields.empty());
    CHECK(config.detachedSurfaces.empty());

    rig.frame();
    rig.mails.clear();
    REQUIRE(rig.configFrames().size() == 1);
    const auto close = CloseOf({774.0f, 38.0f, 420.0f, 556.0f});
    rig.host.click(close.x, close.y);
    REQUIRE(rig.count<MailSetConfigDetached>() == 1);
    CHECK(rig.last<MailSetConfigDetached>()->flowgraph == kGraph);
    CHECK(rig.last<MailSetConfigDetached>()->block == "gain");
    CHECK_FALSE(rig.last<MailSetConfigDetached>()->detached);
}

TEST_CASE("Detached surfaces become columns with their image and close callback",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    std::vector<std::string> closed;
    const auto texture = std::make_shared<SurfaceTexture>();
    rig.tweak = [&](FlowgraphPane::Config& config) {
        config.detachedSurfaces = {{
            .id = "surface:a:default",
            .title = "A",
            .texture = texture,
            .onClose = [&] { closed.push_back("surface"); },
        }};
    };
    rig.state.flowgraph.layouts[kGraph] = LayoutSplit("row", {LayoutLeaf("flowgraph"), LayoutLeaf("surface:a:default")});
    rig.frame();
    REQUIRE(rig.mails.empty());

    const auto surfaces = Direct<Sakura::Stack>(rig.layoutDock());
    REQUIRE(surfaces.size() == 1);
    CHECK(Peek::Frame(*surfaces[0]) == Padded(Body({774.0f, 38.0f, 420.0f, 556.0f}), Sakura::Dock::ContentPadding));
    CHECK(Find<Sakura::SurfaceImage>(rig.layoutDock()).size() == 1);
    for (auto* text : Direct<Sakura::Text>(rig.layoutDock())) {
        CHECK(text->config().str != ICON_LC_CHART_AREA);
    }

    const auto close = CloseOf({774.0f, 38.0f, 420.0f, 556.0f});
    rig.host.click(close.x, close.y);
    CHECK(closed == std::vector<std::string>{"surface"});
}

TEST_CASE("Dragging a view onto the bottom of another stacks them in one column of the layout dock",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    rig.detachConfigs({"a", "b"});
    rig.state.flowgraph.layouts[kGraph] = LayoutSplit("row", {
        LayoutLeaf("flowgraph"),
        LayoutLeaf("config:a", 300.0f),
        LayoutLeaf("config:b", 300.0f),
    });
    rig.frame();
    REQUIRE(rig.mails.empty());
    CHECK(rig.configFrames() == std::vector<Jetstream::Rect>{
        Padded(Body({588.0f, 38.0f, 300.0f, 556.0f}), Sakura::Dock::ContentPadding),
        Padded(Body({894.0f, 38.0f, 300.0f, 556.0f}), Sakura::Dock::ContentPadding)});

    rig.drag({1000.0f, 40.0f}, {738.0f, 500.0f});
    REQUIRE(rig.host.drag.active);
    CHECK(rig.host.drag.pane == "config:b");
    CHECK(rig.host.drag.group == "layout:graph");
    REQUIRE(rig.host.drag.target.has_value());
    CHECK(rig.host.drag.target->owner == static_cast<const void*>(&rig.layoutDock()));
    CHECK(rig.host.drag.target->preview == Jetstream::Rect{588.0f, 319.0f, 300.0f, 275.0f});

    rig.host.send(Mouse(MouseEventType::Release, 738.0f, 500.0f));
    REQUIRE(rig.count<MailSetFlowgraphLayout>() == 1);
    const auto* layout = rig.last<MailSetFlowgraphLayout>();
    REQUIRE(layout->tiles.has_value());
    REQUIRE(layout->tiles->children->size() == 2);
    CHECK(layout->tiles->children->at(0).pane == std::optional<std::string>("flowgraph"));
    const auto& column = layout->tiles->children->at(1);
    CHECK(column.split == std::optional<std::string>("column"));
    CHECK(column.size == std::optional<F32>(300.0f));
    CHECK(LayoutPanes(column) == std::vector<std::string>{"config:a", "config:b"});

    rig.deliver();
    rig.frame();
    CHECK(rig.mails.empty());
    const auto frames = rig.configFrames();
    REQUIRE(frames.size() == 2);
    CHECK(frames[0].x == frames[1].x);
    CHECK(frames[0].y < frames[1].y);
}

TEST_CASE("Identical per-frame flowgraph pane updates settle and stay clean",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    const auto texture = std::make_shared<SurfaceTexture>();
    rig.tweak = [&](FlowgraphPane::Config& config) {
        config.detachedSurfaces = {{.id = "surface:a:default", .title = "A", .texture = texture}};
        config.detachedConfigs = {{.id = "config:b", .title = "B"}};
    };
    Frames frames(rig.host, kScreen, rig.ctx);
    const auto update = [&] {
        rig.update();
        rig.deliver();
    };
    REQUIRE(Settles(frames, update));
    CHECK(rig.state.flowgraph.layouts.contains(kGraph));
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) ==
          std::vector<std::string>{"flowgraph", "surface:a:default", "config:b"});
}

TEST_CASE("Clicks and drags inside a detached surface column reach the surface and keep its focus",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    std::vector<MouseEventType> received;
    U64 focusLost = 0;
    const auto texture = std::make_shared<SurfaceTexture>();
    rig.tweak = [&](FlowgraphPane::Config& config) {
        config.detachedSurfaces = {{
            .id = "surface:a:default",
            .title = "A",
            .texture = texture,
            .onInput = [&](InputEvent event) {
                if (const auto* mouse = std::get_if<MouseEvent>(&event)) {
                    received.push_back(mouse->type);
                }
                if (const auto* focus = std::get_if<FocusEvent>(&event); focus && !focus->focused) {
                    ++focusLost;
                }
            },
        }};
    };
    rig.state.flowgraph.layouts[kGraph] = LayoutSplit("row", {LayoutLeaf("flowgraph"), LayoutLeaf("surface:a:default")});
    rig.frame();
    rig.frame();
    const auto images = Find<Sakura::SurfaceImage>(rig.layoutDock());
    REQUIRE(images.size() == 1);
    const auto image = Peek::Frame(*images[0]);
    const F32 x = image.x + image.width * 0.5f;
    const F32 y = image.y + image.height * 0.5f;

    rig.host.send(Wheel(x, y, 0.0f, 1.0f));
    rig.host.send(Mouse(MouseEventType::Click, x, y));
    ClickFocus(rig.host, Extent2D<F32>{x, y});
    CHECK(focusLost == 0);
    CHECK(Peek::CursorAt(*images[0], {x, y}) == SurfaceCursor::Default);
    rig.host.send(Mouse(MouseEventType::Move, x + 20.0f, y + 10.0f));
    rig.host.send(Mouse(MouseEventType::Release, x + 20.0f, y + 10.0f));
    CHECK(std::find(received.begin(), received.end(), MouseEventType::Scroll) != received.end());
    CHECK(std::find(received.begin(), received.end(), MouseEventType::Click) != received.end());
    CHECK(std::find(received.begin(), received.end(), MouseEventType::Move) != received.end());
    CHECK(std::find(received.begin(), received.end(), MouseEventType::Release) != received.end());
    CHECK(std::find(received.begin(), received.end(), MouseEventType::Leave) == received.end());

    ClickFocus(rig.host, Extent2D<F32>{20.0f, 20.0f});
    CHECK(focusLost == 1);
}

TEST_CASE("The editor's bottom right holds the toolbar row and a dependency pill sits top right when review is needed",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    U64 reviews = 0;
    bool review = false;
    rig.tweak = [&](FlowgraphPane::Config& config) {
        config.dependencyReviewAvailable = review;
        config.dependencyReviewTone = Callout::Tone::Warning;
        config.dependencyReviewMessage = "Python dependencies need approval.";
        config.dependencyReviewAction = "Review";
        config.onReviewDependencies = [&] {
            ++reviews;
        };
    };
    rig.frame();
    CHECK(Pill(rig.layoutDock(), "Review") == nullptr);
    std::vector<Jetstream::Rect> buttons;
    for (auto* button : Find<Sakura::PillIconButton>(rig.layoutDock())) {
        buttons.push_back(Peek::Frame(*button));
    }
    std::sort(buttons.begin(), buttons.end(), [](const auto& a, const auto& b) {
        return a.x < b.x;
    });
    REQUIRE(buttons.size() == 5u);
    const F32 top = 38.0f + Sakura::Dock::ContentPadding + FlowgraphEditor::PillMargin;
    const F32 row = 38.0f + 556.0f - Sakura::Dock::ContentPadding - FlowgraphEditor::PillMargin - FlowgraphEditor::PillHeight;
    for (const auto& button : buttons) {
        CHECK(button.width == FlowgraphEditor::PillHeight);
        CHECK(button.height == FlowgraphEditor::PillHeight);
        CHECK(button.y == row);
    }
    for (U64 index = 1; index < buttons.size(); ++index) {
        CHECK(buttons[index].x == buttons[index - 1].right() + FlowgraphEditor::PillGap);
    }

    const auto steppers = Find<Sakura::PillStepper>(rig.layoutDock());
    REQUIRE(steppers.size() == 1);
    const auto zoom = Peek::Frame(*steppers[0]);
    CHECK(zoom.width == FlowgraphEditor::ZoomPillWidth);
    CHECK(zoom.right() == 1188.0f - FlowgraphEditor::PillMargin);
    CHECK(zoom.x == buttons.back().right() + FlowgraphEditor::PillGap);
    CHECK(zoom.y == row);
    const auto label = [&] {
        for (auto* text : Find<Sakura::Text>(*steppers[0])) {
            if (text->config().str.ends_with("%")) {
                return text->config().str;
            }
        }
        return std::string();
    };
    CHECK(label() == "100%");
    rig.host.click(zoom.right() - 10.0f, zoom.y + 17.0f);
    rig.frame();
    CHECK(label() == "105%");
    rig.host.click(zoom.x + zoom.width * 0.5f, zoom.y + 17.0f);
    rig.frame();
    CHECK(label() == "100%");

    review = true;
    rig.frame();
    const auto* pill = Pill(rig.layoutDock(), "Review");
    REQUIRE(pill != nullptr);
    const auto dependency = Peek::Frame(*pill);
    CHECK(dependency.right() == 1188.0f - FlowgraphEditor::PillMargin - FlowgraphPane::DependencyNoticeInset);
    CHECK(dependency.y == top + FlowgraphPane::DependencyNoticeInset);
    CHECK(Labeled(rig.layoutDock(), "Python dependencies need approval."));
    rig.host.click(dependency.x + 20.0f, dependency.y + 10.0f);
    CHECK(reviews == 1);
    const auto* message = ShownText(rig.layoutDock(), "Python dependencies need approval.");
    REQUIRE(message != nullptr);
    const auto text = Peek::Frame(*message);
    rig.host.click(text.x + 10.0f, text.y + text.height * 0.5f);
    CHECK(reviews == 2);
}


TEST_CASE("A narrow pane shortens the dependency message and keeps its button inside the pane",
          "[core][sakura][flowgraph][pane]") {
    PaneRig rig;
    rig.screen = {0.0f, 0.0f, 300.0f, 600.0f};
    rig.tweak = [&](FlowgraphPane::Config& config) {
        config.dependencyReviewAvailable = true;
        config.dependencyReviewMessage = "Python dependencies need approval.";
        config.dependencyReviewAction = "Review";
    };
    rig.frame();
    const auto* pill = Pill(rig.layoutDock(), "Review");
    REQUIRE(pill != nullptr);
    const auto button = Peek::Frame(*pill);
    CHECK(button.x >= 0.0f);
    CHECK(button.right() <= 300.0f);
    CHECK(button.width > 0.0f);
}

TEST_CASE("Show Timing docks beside the editor and closing the tile releases the graph",
          "[core][sakura][flowgraph][pane][timing]") {
    TestSupport::SettingsSandbox sandbox("sakura-timing");
    sandbox.require();
    PaneRig rig;
    rig.screen = kWideScreen;
    WorkbenchActions workbench(rig.state, rig.callbacks);
    SettingsActions settings(rig.state, rig.callbacks);
    rig.frame();
    rig.deliver();
    CHECK_FALSE(rig.header("Execution"));

    REQUIRE(settings.handle(MailSetDebugTimingEnabled{.value = true}) == Result::SUCCESS);
    workbench.reconcileFlowgraphs();
    rig.frame();
    rig.deliver();
    REQUIRE(rig.header("Execution"));
    REQUIRE(rig.graph().view().timing().session != 0);
    REQUIRE(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph", "timing"});
    REQUIRE(rig.tiles().size() == 1);
    const auto editors = Find<Sakura::NodeEditor>(rig.layoutDock());
    REQUIRE(editors.size() == 2);
    CHECK(Peek::Frame(*editors.back()).x > Peek::Frame(*rig.tiles().front()).right());
    REQUIRE(LayoutActions(rig.state.flowgraph).prepareSave(kGraph) == Result::SUCCESS);
    TileMeta saved;
    REQUIRE(rig.graph().metadata().get("layout", saved) == Result::SUCCESS);
    CHECK(LayoutPanes(saved) == std::vector<std::string>{"flowgraph"});

    const auto close = CloseOf({rig.screen.width - FlowgraphTiming::Width - 6.0f, 38.0f, FlowgraphTiming::Width, 556.0f});
    rig.host.click(close.x, close.y);
    REQUIRE(rig.count<MailSetDebugTimingEnabled>() == 1);
    REQUIRE(settings.handle(*rig.last<MailSetDebugTimingEnabled>()) == Result::SUCCESS);
    workbench.reconcileFlowgraphs();
    rig.deliver();
    rig.frame();
    rig.deliver();
    CHECK_FALSE(rig.state.debug.timingEnabled);
    CHECK(rig.graph().view().timing().session == 0);
    CHECK_FALSE(rig.header("Execution"));
    CHECK(Find<Sakura::NodeEditor>(rig.layoutDock()).size() == 1);
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph"});
}

TEST_CASE("Documentation from a node opens one tile beside the editor with that block's markdown",
          "[core][sakura][flowgraph][pane][documentation]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    rig.documentedBlocks();
    rig.frame();
    rig.deliver();
    CHECK(rig.documentation().empty());

    rig.openDocumentation("a");
    CHECK(rig.count<MailSetFlowgraphLayout>() == 1);
    REQUIRE(rig.state.flowgraph.documentation.contains(kGraph));
    CHECK(rig.state.flowgraph.documentation.at(kGraph).block == "a");
    rig.deliver();
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph", "documentation"});

    const auto docs = rig.documentation();
    REQUIRE(docs.size() == 1);
    CHECK(Peek::Frame(*docs[0]) == Padded(Body({774.0f, 38.0f, 420.0f, 556.0f}), Sakura::Dock::ContentPadding));
    CHECK(rig.documentationText().find("Flowgraph fixture block without") != std::string::npos);
    CHECK(rig.header("Synthetic Isolated Documentation (a)"));
    CHECK(rig.tiles().size() == 1);
    CHECK(Peek::Frame(*rig.tiles()[0]) == Padded(Body({6.0f, 38.0f, 762.0f, 556.0f}), Sakura::Dock::ContentPadding));
}

TEST_CASE("Documentation from another node swaps the content of the same single tile",
          "[core][sakura][flowgraph][pane][documentation]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    rig.documentedBlocks();
    rig.frame();
    rig.deliver();
    rig.openDocumentation("a");
    const auto first = rig.documentation();
    REQUIRE(first.size() == 1);
    const auto frame = Peek::Frame(*first[0]);

    rig.openDocumentation("b");
    CHECK(rig.count<MailSetFlowgraphLayout>() == 0);
    CHECK(rig.state.flowgraph.documentation.at(kGraph).block == "b");
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph", "documentation"});
    const auto second = rig.documentation();
    REQUIRE(second.size() == 1);
    CHECK(second[0] == first[0]);
    CHECK(Peek::Frame(*second[0]) == frame);
    const auto text = rig.documentationText();
    CHECK(text.find("Flowgraph fixture source block.") != std::string::npos);
    CHECK(text.find("Flowgraph fixture block without") == std::string::npos);
    CHECK(rig.header("Synthetic Source Documentation (b)"));
    CHECK_FALSE(rig.header("Synthetic Isolated Documentation (a)"));

    rig.openDocumentation("b");
    CHECK(rig.documentation().size() == 1);
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph", "documentation"});
}

TEST_CASE("Closing the documentation tile removes it from the dock and the layout",
          "[core][sakura][flowgraph][pane][documentation]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    rig.documentedBlocks();
    rig.frame();
    rig.deliver();
    rig.openDocumentation("a");
    REQUIRE(rig.documentation().size() == 1);

    const auto close = CloseOf({774.0f, 38.0f, 420.0f, 556.0f});
    rig.host.click(close.x, close.y);
    REQUIRE(rig.count<MailCloseDocumentation>() == 1);
    CHECK(rig.last<MailCloseDocumentation>()->flowgraph == kGraph);
    rig.deliver();
    rig.frame();
    rig.deliver();
    rig.frame();
    CHECK(rig.count<MailSetFlowgraphLayout>() == 0);
    CHECK_FALSE(rig.state.flowgraph.documentation.contains(kGraph));
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph"});
    CHECK(rig.documentation().empty());
    CHECK(HeaderLabels(rig.layoutDock()).empty());
    CHECK(Peek::Frame(*rig.tiles()[0]) == Padded({6.0f, kBar + 6.0f, 1188.0f, 556.0f}, Sakura::Dock::ContentPadding));
}

TEST_CASE("A documentation tile settles under identical updates and swapping its block only repaints",
          "[core][sakura][flowgraph][pane][documentation][retention]") {
    PaneRig rig;
    rig.documentedBlocks();
    Frames frames(rig.host, kScreen, rig.ctx);
    const auto update = [&] {
        rig.update();
        rig.deliver();
    };
    REQUIRE(Settles(frames, update));
    rig.build().editor.onOpenDocumentation("a");
    rig.deliver();
    REQUIRE(Settles(frames, update));

    const U64 restructures = frames.restructures;
    rig.build().editor.onOpenDocumentation("b");
    rig.deliver();
    CHECK(Kept(frames.run(update)));
    REQUIRE(Settles(frames, update));
    CHECK(frames.restructures == restructures);
}

TEST_CASE("Rename completion and late dock reports preserve detached pane order and widths through save and reload",
          "[core][sakura][flowgraph][pane][layout-rename]") {
    const int detached = GENERATE(0, 1, 2);
    const bool late = GENERATE(false, true);
    const bool configDetached = detached != 1;
    const bool surfaceDetached = detached != 0;
    PaneRig rig;
    rig.screen = kWideScreen;
    REQUIRE(rig.graph().blockCreate("old", TestFlowgraph::kSyntheticSourceType, {}, {}) == Result::SUCCESS);
    REQUIRE(rig.graph().metadata().set("config", ConfigMeta{.detached = configDetached}, "old") == Result::SUCCESS);
    REQUIRE(rig.graph().metadata().set("surface_default", SurfaceMeta{.detached = surfaceDetached}, "old") == Result::SUCCESS);
    TileMeta initial{.split = "row", .children = std::vector<TileMeta>{{.size = 600, .pane = "flowgraph"}}};
    if (configDetached) initial.children->push_back({.size = 210, .pane = "config:old"});
    if (surfaceDetached) initial.children->push_back({.size = 310, .pane = "surface:old:default"});
    rig.state.flowgraph.layouts[kGraph] = initial;
    rig.state.flowgraph.restoredLayouts.insert(kGraph);
    REQUIRE(rig.graph().metadata().set("layout", initial) == Result::SUCCESS);

    const auto snapshot = [](PaneRig& target) {
        auto& blocks = target.state.flowgraph.blocks[kGraph];
        blocks.clear();
        std::vector<std::string> names;
        REQUIRE(target.graph().view().keys(names) == Result::SUCCESS);
        for (const auto& name : names) blocks.push_back({.name = name, .data = ViewBlock(target.graph(), name)});
    };
    const auto surfaces = [](PaneRig& target) {
        target.tweak = [&target](FlowgraphPane::Config& config) {
            for (const auto& [name, _] : target.state.flowgraph.blocks.at(kGraph)) {
                SurfaceMeta meta;
                if (target.graph().metadata().get("surface_default", meta, name) == Result::SUCCESS && meta.detached) {
                    config.detachedSurfaces.push_back({.id = MakeSurfaceTileKey(name, "default"), .title = name,
                                                       .texture = std::make_shared<SurfaceTexture>()});
                }
            }
        };
    };
    const auto drain = [](PaneRig& target) {
        LayoutActions layouts(target.state.flowgraph);
        auto pending = std::exchange(target.mails, {});
        for (const auto& mail : pending) {
            if (const auto* layout = mail.getIf<MailSetFlowgraphLayout>()) REQUIRE(layouts.handle(*layout) == Result::SUCCESS);
            if (const auto* rename = mail.getIf<MailRenameLayoutBlock>()) REQUIRE(layouts.handle(*rename) == Result::SUCCESS);
        }
    };
    surfaces(rig);
    snapshot(rig);
    for (U64 frame = 0; frame < 3; ++frame) { rig.frame(); drain(rig); }
    const TileMeta before = rig.state.flowgraph.layouts.at(kGraph);
    const auto configFrames = rig.configFrames();
    const auto images = Find<Sakura::SurfaceImage>(rig.layoutDock());
    const std::optional<Jetstream::Rect> surfaceFrame = images.empty() ? std::nullopt : std::optional(Peek::Frame(*images.front()));
    std::function<Result()> command;
    std::function<void(Result)> complete;
    rig.callbacks.enqueueFlowgraphEdit = [&](FlowgraphEdit edit) {
        command = std::move(edit.command);
        complete = std::move(edit.onComplete);
    };
    FlowgraphActions flowgraphs(rig.state, rig.callbacks);
    REQUIRE(flowgraphs.handle(MailRenameBlock{.flowgraph = kGraph, .oldId = "old", .newId = "new"}) == Result::SUCCESS);
    rig.mails.clear();
    REQUIRE(command);
    REQUIRE(complete);
    REQUIRE(command() == Result::SUCCESS);
    if (late) {
        snapshot(rig);
        rig.frame();
        REQUIRE(rig.count<MailSetFlowgraphLayout>() > 0);
        drain(rig);
    }
    complete(Result::SUCCESS);
    REQUIRE(rig.count<MailRenameLayoutBlock>() == 1);
    drain(rig);
    snapshot(rig);
    for (U64 frame = 0; frame < 3; ++frame) { rig.frame(); drain(rig); }
    const auto expected = MapTiles(before, [](const std::string& pane) -> std::optional<std::string> {
        if (pane == "config:old") return "config:new";
        if (pane == "surface:old:default") return "surface:new:default";
        return pane;
    });
    REQUIRE(expected.has_value());
    CHECK(Parser::Hash(rig.state.flowgraph.layouts.at(kGraph)) == Parser::Hash(*expected));
    CHECK(rig.configFrames() == configFrames);
    if (surfaceFrame) {
        const auto renamedImages = Find<Sakura::SurfaceImage>(rig.layoutDock());
        REQUIRE(renamedImages.size() == 1);
        CHECK(Peek::Frame(*renamedImages.front()) == *surfaceFrame);
    }
    std::vector<char> saved;
    REQUIRE(rig.graph().exportToBlob(saved) == Result::SUCCESS);
    REQUIRE(rig.graph().blockDestroy("new") == Result::SUCCESS);
    rig.state.flowgraph.layouts.clear();
    rig.state.flowgraph.restoredLayouts.clear();
    rig.state.flowgraph.blocks.clear();
    REQUIRE(rig.graph().importFromBlob(saved) == Result::SUCCESS);
    LayoutActions layouts(rig.state.flowgraph);
    layouts.restoreFromMetadata();
    CHECK(Parser::Hash(rig.state.flowgraph.layouts.at(kGraph)) == Parser::Hash(*expected));
    snapshot(rig);
    rig.frame();
    CHECK(rig.configFrames() == configFrames);
    const auto panes = LayoutPanes(rig.state.flowgraph.layouts.at(kGraph));
    CHECK(std::count(panes.begin(), panes.end(), "config:new") == (configDetached ? 1 : 0));
    CHECK(std::count(panes.begin(), panes.end(), "surface:new:default") == (surfaceDetached ? 1 : 0));
    CHECK(std::none_of(panes.begin(), panes.end(), [](const auto& pane) { return pane.find(":old") != std::string::npos; }));
}

TEST_CASE("The environment button opens a closable Environment tile that is saved in the layout",
          "[core][sakura][flowgraph][pane][environment]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    rig.frame();
    rig.deliver();
    CHECK_FALSE(rig.build().environment.has_value());

    const auto config = rig.build();
    REQUIRE(config.editor.onToggleEnvironment);
    config.editor.onToggleEnvironment();
    REQUIRE(rig.count<MailSetFlowgraphEnvironmentVisible>() == 1);
    CHECK(rig.last<MailSetFlowgraphEnvironmentVisible>()->flowgraph == kGraph);
    CHECK(rig.last<MailSetFlowgraphEnvironmentVisible>()->value);
    rig.deliver();
    rig.frame();
    REQUIRE(rig.count<MailSetFlowgraphLayout>() == 1);
    rig.deliver();

    CHECK(rig.state.flowgraph.environment.contains(kGraph));
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph", "environment"});
    CHECK(rig.header("Environment"));
    TileMeta saved;
    REQUIRE(rig.graph().metadata().get("layout", saved) == Result::SUCCESS);
    CHECK(LayoutPanes(saved) == std::vector<std::string>{"flowgraph", "environment"});

    const auto open = rig.build();
    REQUIRE(open.environment.has_value());
    CHECK(open.environment->title == "Environment");
    REQUIRE(open.environment->onClose);
    open.environment->onClose();
    rig.deliver();
    rig.frame();
    CHECK_FALSE(rig.state.flowgraph.environment.contains(kGraph));
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph"});
    CHECK_FALSE(rig.header("Environment"));

    LayoutActions actions(rig.state.flowgraph);
    CHECK(actions.handle(MailSetFlowgraphLayout{
              .flowgraph = kGraph,
              .tiles = TileMeta{.split = "row",
                                .children = std::vector<TileMeta>{{.pane = "flowgraph"}, {.pane = "environment"}}},
          }) == Result::SUCCESS);
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph"});
}

TEST_CASE("A terminal pane handed to the flowgraph joins its layout dock as a titled tile beside the editor",
          "[core][sakura][flowgraph][pane][terminal]") {
    PaneRig rig;
    rig.screen = kWideScreen;
    rig.frame();
    rig.deliver();
    CHECK(rig.terminals().empty());

    rig.showTerminal("Terminal (zsh)");
    rig.frame();
    CHECK(rig.terminalView.flowgraph() == std::optional<std::string>(kGraph));
    const auto pane = rig.terminalView.pane();
    CHECK(pane.id == "terminal:1");
    CHECK(pane.group == TerminalView::Group);
    CHECK(pane.icon == ICON_LC_SQUARE_TERMINAL);
    REQUIRE(pane.actions.size() == 2);
    CHECK(pane.actions[0].icon == ICON_LC_COLUMNS_2);
    CHECK(pane.actions[1].icon == ICON_LC_ROWS_2);

    const auto terminals = rig.terminals();
    REQUIRE(terminals.size() == 1);
    CHECK(pane.content == terminals.front());
    CHECK(rig.header("Terminal (zsh)"));
    REQUIRE(rig.tiles().size() == 1);
    const auto editor = Peek::Frame(*rig.tiles()[0]);
    const auto terminal = Peek::Frame(*terminals[0]);
    CHECK(terminal.x > editor.right());
    CHECK(terminal.y == editor.y - Sakura::Dock::ContentPadding);
    CHECK(terminal.height == editor.height + 2.0f * Sakura::Dock::ContentPadding);

    rig.deliver();
    CHECK(LayoutPanes(rig.state.flowgraph.layouts.at(kGraph)) == std::vector<std::string>{"flowgraph", "terminal:1"});

    auto* beside = rig.headerGlyph(ICON_LC_COLUMNS_2);
    auto* below = rig.headerGlyph(ICON_LC_ROWS_2);
    REQUIRE(beside != nullptr);
    REQUIRE(below != nullptr);
    const auto besideFrame = Peek::Frame(*beside);
    const auto belowFrame = Peek::Frame(*below);
    CHECK(besideFrame.x > terminal.x);
    CHECK(besideFrame.y == belowFrame.y);
    CHECK(besideFrame.x != belowFrame.x);
    CHECK(besideFrame.y < terminal.y);
    rig.host.click(besideFrame.x + besideFrame.width * 0.5f, besideFrame.y + besideFrame.height * 0.5f);
    rig.frame();
    rig.host.click(belowFrame.x + belowFrame.width * 0.5f, belowFrame.y + belowFrame.height * 0.5f);
    CHECK(rig.terminalSplits == std::vector<bool>{false, true});
    CHECK(rig.terminalCloses == 0);

    rig.terminal->title = "Terminal (vim)";
    rig.frame();
    CHECK(rig.header("Terminal (vim)"));
    CHECK_FALSE(rig.header("Terminal (zsh)"));
    CHECK(rig.terminals().size() == 1);

    const auto close = CloseOf({terminal.x, terminal.y - kHeader, terminal.width, terminal.height + kHeader});
    rig.host.click(close.x, close.y);
    CHECK(rig.terminalCloses == 1);

    rig.terminal.reset();
    rig.frame();
    CHECK(rig.terminals().empty());
    CHECK_FALSE(rig.header("Terminal (vim)"));
}

TEST_CASE("A terminal tile settles under identical updates and new screens only repaint",
          "[core][sakura][flowgraph][pane][terminal][retention]") {
    PaneRig rig;
    Frames frames(rig.host, kScreen, rig.ctx);
    const auto update = [&] {
        rig.update();
        rig.deliver();
    };
    REQUIRE(Settles(frames, update));
    rig.showTerminal("Terminal");
    REQUIRE(Settles(frames, update));

    rig.terminalScreen.columns = 20;
    rig.terminalScreen.rows = 4;
    rig.terminalScreen.lines.resize(4);
    rig.terminalScreen.lines[0].spans = {{.column = 0, .width = 5, .text = "hello"}};
    rig.terminal->terminal.revision += 1;
    const U64 restructures = frames.restructures;
    CHECK(Kept(frames.run(update)));
    REQUIRE(Settles(frames, update));
    CHECK(frames.restructures == restructures);
}

TEST_CASE("A terminal whose screen has a predominant background tints its whole tile",
          "[core][sakura][flowgraph][pane][terminal]") {
    constexpr ColorRGBA<F32> kTint = {0.05f, 0.1f, 0.4f, 1.0f};
    PaneRig rig;
    rig.screen = kWideScreen;
    rig.frame();
    rig.deliver();
    rig.showTerminal("Terminal");
    rig.frame();
    const auto tints = [&] {
        U64 count = 0;
        for (const auto* box : Find<Sakura::Box>(rig.layoutDock())) {
            for (const auto& instance : box->config().instances) {
                count += instance.visible && instance.backgroundColor == kTint ? 1 : 0;
            }
        }
        return count;
    };
    CHECK(tints() == 0);

    rig.terminalScreen.base = {0.0f, 0.0f, 0.0f, 1.0f};
    rig.terminalScreen.background = rig.terminalScreen.base;
    rig.terminalScreen.fill = kTint;
    rig.terminal->terminal.revision += 1;
    rig.frame();
    CHECK(tints() == 2);

    rig.terminalScreen.fill = rig.terminalScreen.background;
    rig.terminal->terminal.revision += 1;
    rig.frame();
    CHECK(tints() == 0);
}

namespace {

struct SavedPaneFile {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("cyberether-pane-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".yaml");

    ~SavedPaneFile() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    void save(PaneRig& rig) const {
        rig.callbacks.enqueueCommandWithCompletion = [](Sakura::Callback<Result()> command, bool,
                                                        Sakura::Callback<void(Result)>) {
            REQUIRE(command() == Result::SUCCESS);
        };
        REQUIRE(FlowgraphActions(rig.state, rig.callbacks).handle(
            MailSaveFlowgraph{.flowgraph = kGraph, .path = Platform::PathToUtf8(path)}) == Result::SUCCESS);
    }

    void load(PaneRig& rig) const {
        REQUIRE(rig.graph().importFromFile(Platform::PathToUtf8(path)) == Result::SUCCESS);
    }
};

void RefreshSavedPane(PaneRig& rig) {
    rig.screen = kWideScreen;
    auto& blocks = rig.state.flowgraph.blocks[kGraph];
    blocks.clear();
    std::vector<std::string> names;
    REQUIRE(rig.graph().view().keys(names) == Result::SUCCESS);
    for (const auto& name : names) {
        blocks.push_back({.name = name, .data = ViewBlock(rig.graph(), name)});
    }
    for (int frame = 0; frame < 3; ++frame) {
        rig.frame();
        rig.deliver();
    }
}

void CreateSavedPane(PaneRig& rig) {
    REQUIRE(rig.graph().blockCreate("a", TestFlowgraph::kSyntheticSourceType, {}, {}) == Result::SUCCESS);
    REQUIRE(rig.graph().metadata().set("node", NodeMeta{132.5f, -54.25f, 320.0f, 440.0f}, "a") == Result::SUCCESS);
    REQUIRE(rig.graph().metadata().set("config", ConfigMeta{.collapsed = true, .detached = true}, "a") == Result::SUCCESS);
    REQUIRE(rig.graph().metadata().set("layout", LayoutSplit("row", {
        LayoutLeaf("flowgraph", 600.0f), LayoutLeaf("config:a", 310.0f),
    })) == Result::SUCCESS);
    RefreshSavedPane(rig);
}

}  // namespace

TEST_CASE("Fresh UI instances restore saved tile navigation and editor view from a file",
          "[core][sakura][flowgraph][pane][recovery]") {
    PaneRig original;
    CreateSavedPane(original);
    const auto normal = original.configFrames();
    REQUIRE(normal.size() == 1);
    const auto frame = normal.front();
    const Rect card{frame.x - Sakura::Dock::ContentPadding, frame.y - Sakura::Dock::ContentPadding - kHeader,
                    frame.width + 2 * Sakura::Dock::ContentPadding,
                    frame.height + 2 * Sakura::Dock::ContentPadding + kHeader};

    SECTION("normal") {}
    SECTION("minimized") {
        original.host.click(card.right() - 59, card.y + 15);
        original.deliver(); original.frame(); original.deliver();
        REQUIRE(original.configFrames().empty());
    }
    SECTION("maximized") {
        original.host.click(card.right() - 37, card.y + 15);
        original.deliver(); original.frame(); original.deliver();
        REQUIRE(original.configFrames().front().width > normal.front().width);
    }
    SECTION("panned and zoomed") {
        REQUIRE(FlowgraphActions(original.state, original.callbacks).handle(
            MailSetEditorMeta{kGraph, EditorMeta{-145.5f, 78.25f, 1.75f}}) == Result::SUCCESS);
        original.frame(); original.deliver();
        const auto editors = Find<Sakura::NodeEditor>(original.layoutDock());
        REQUIRE(editors.size() == 1);
        REQUIRE(editors.front()->zoom() == 1.75f);
        editors.front()->zoomStep(1);
        original.frame(); original.deliver();
    }
    SECTION("paused processing") {
        REQUIRE(original.graph().pause() == Result::SUCCESS);
        REQUIRE(original.graph().paused());
    }

    const auto expectedLayout = original.build().layout;
    const auto expectedFrames = original.configFrames();
    const auto expectedView = original.build().editor.view;
    SavedPaneFile file;
    file.save(original);
    PaneRig loaded;
    file.load(loaded);
    RefreshSavedPane(loaded);
    CHECK(loaded.build().layout == expectedLayout);
    CHECK(loaded.configFrames() == expectedFrames);
    CHECK(loaded.build().editor.view == expectedView);
    CHECK_FALSE(loaded.graph().paused());
    NodeMeta node;
    REQUIRE(loaded.graph().metadata().get("node", node, "a") == Result::SUCCESS);
    CHECK(node.x == 132.5f);
    CHECK(node.y == -54.25f);
    CHECK(node.width == 320.0f);
    CHECK(node.height == 440.0f);
    ConfigMeta config;
    REQUIRE(loaded.graph().metadata().get("config", config, "a") == Result::SUCCESS);
    CHECK(config.collapsed);
    CHECK(config.detached);
}

TEST_CASE("Explicit saves capture layouts from older files without layout metadata",
          "[core][sakura][flowgraph][pane][recovery]") {
    PaneRig original;
    REQUIRE(original.graph().blockCreate("a", TestFlowgraph::kSyntheticSourceType, {}, {}) == Result::SUCCESS);
    REQUIRE(original.graph().metadata().set("config", ConfigMeta{.detached = true}, "a") == Result::SUCCESS);
    RefreshSavedPane(original);
    REQUIRE_FALSE(original.graph().metadata().has("layout"));
    auto layout = original.state.flowgraph.layouts.at(kGraph);
    REQUIRE(layout.children.has_value());
    layout.children->back().minimized = true;
    REQUIRE(LayoutActions(original.state.flowgraph).handle(MailSetFlowgraphLayout{kGraph, layout}) == Result::SUCCESS);
    original.frame(); original.deliver();
    REQUIRE(original.configFrames().empty());
    REQUIRE_FALSE(original.graph().metadata().has("layout"));
    SavedPaneFile file;
    file.save(original);
    REQUIRE(original.graph().metadata().has("layout"));
    PaneRig loaded;
    file.load(loaded);
    RefreshSavedPane(loaded);
    CHECK(loaded.build().layout == original.build().layout);
    CHECK(loaded.configFrames().empty());
}

TEST_CASE("File descriptions retain placement and expansion but saved closes reset them on the next load",
          "[core][sakura][flowgraph][pane][recovery][description]") {
    PaneRig original;
    CreateSavedPane(original);
    REQUIRE(original.graph().setDescription("# File description\n\nSaved markdown.") == Result::SUCCESS);
    const auto moved = LayoutSplit("row", {
        LayoutLeaf("flowgraph", 500.0f),
        LayoutSplit("column", {LayoutLeaf("config:a", 0.35f), LayoutLeaf("description", 0.65f)}, 370.0f),
    });
    REQUIRE(LayoutActions(original.state.flowgraph).handle(MailSetFlowgraphLayout{kGraph, moved}) == Result::SUCCESS);
    RefreshSavedPane(original);
    REQUIRE(original.documentation().size() == 1);
    const auto expectedLayout = original.build().layout;
    const auto expectedFrame = Peek::Frame(*original.documentation().front());
    SavedPaneFile file;
    file.save(original);

    SECTION("open tiles retain their geometry and expansion") {
        PaneRig loaded;
        file.load(loaded);
        RefreshSavedPane(loaded);
        CHECK(loaded.build().layout == expectedLayout);
        REQUIRE(loaded.documentation().size() == 1);
        CHECK(Peek::Frame(*loaded.documentation().front()) == expectedFrame);
        CHECK(loaded.documentationText().find("Saved markdown.") != std::string::npos);
    }
    SECTION("an unsaved close leaves the file alone") {
        REQUIRE(LayoutActions(original.state.flowgraph).handle(MailCloseFlowgraphDescription{kGraph}) == Result::SUCCESS);
        original.frame(); original.deliver();
        REQUIRE_FALSE(original.build().description.has_value());
        PaneRig loaded;
        file.load(loaded);
        RefreshSavedPane(loaded);
        CHECK(loaded.build().layout == expectedLayout);
        REQUIRE(loaded.documentation().size() == 1);
    }
    SECTION("a saved close returns leftmost and minimized without losing text") {
        REQUIRE(LayoutActions(original.state.flowgraph).handle(MailCloseFlowgraphDescription{kGraph}) == Result::SUCCESS);
        original.frame(); original.deliver();
        REQUIRE_FALSE(original.build().description.has_value());
        SECTION("normal layout") {}
        SECTION("another pane is maximized") {
            auto tiles = original.state.flowgraph.layouts.at(kGraph);
            REQUIRE(tiles.children.has_value());
            REQUIRE(tiles.children->back().pane == "config:a");
            tiles.children->back().maximized = true;
            REQUIRE(LayoutActions(original.state.flowgraph).handle(MailSetFlowgraphLayout{kGraph, tiles}) == Result::SUCCESS);
            original.frame(); original.deliver();
        }
        const auto expectedFrames = original.configFrames();
        const auto expectedMaximized = original.build().layout->children.back().maximized;
        file.save(original);
        PaneRig loaded;
        file.load(loaded);
        RefreshSavedPane(loaded);
        REQUIRE(loaded.build().description.has_value());
        CHECK(loaded.graph().description() == original.graph().description());
        CHECK(loaded.documentation().empty());
        const auto layout = loaded.build().layout;
        REQUIRE(layout.has_value());
        REQUIRE_FALSE(layout->children.empty());
        CHECK(layout->children.front().pane == "description");
        CHECK(layout->children.front().minimized);
        CHECK(layout->sizes.front() == FlowgraphPane::DescriptionWidth);
        CHECK(layout->children.back().maximized == expectedMaximized);
        CHECK(loaded.configFrames() == expectedFrames);
    }
}

TEST_CASE("Environment visibility restores while excluded panes stay out of saved layouts",
          "[core][sakura][flowgraph][pane][recovery]") {
    PaneRig original;
    CreateSavedPane(original);
    LayoutActions actions(original.state.flowgraph);
    REQUIRE(actions.handle(MailSetFlowgraphEnvironmentVisible{kGraph, true}) == Result::SUCCESS);
    REQUIRE(actions.handle(MailOpenDocumentation{kGraph, "a"}) == Result::SUCCESS);
    original.frame();
    original.deliver();
    auto tiles = original.state.flowgraph.layouts.at(kGraph);
    REQUIRE(tiles.split == "row");
    tiles.children->push_back(TileMeta{.size = 420.0f, .pane = "terminal:1"});
    REQUIRE(actions.handle(MailSetFlowgraphLayout{kGraph, tiles}) == Result::SUCCESS);
    SavedPaneFile file;
    file.save(original);
    PaneRig loaded;
    file.load(loaded);
    RefreshSavedPane(loaded);
    CHECK(loaded.build().environment.has_value());
    const auto panes = LayoutPanes(loaded.state.flowgraph.layouts.at(kGraph));
    CHECK(std::find(panes.begin(), panes.end(), "environment") != panes.end());
    CHECK(std::find(panes.begin(), panes.end(), "documentation") == panes.end());
    CHECK(std::find(panes.begin(), panes.end(), "terminal:1") == panes.end());
}
