#include <catch2/catch_test_macros.hpp>

#include "fonts.hh"
#include "component_harness.hh"
#include "scene.hh"

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/node/tree.hh>
#include <jetstream/render/sakura/components/text.hh>
#include <jetstream/render/tools/icons_lucide.hh>

#include <memory>
#include <string>
#include <vector>

using namespace Jetstream;
using namespace SakuraTest;

TEST_CASE("Node tree draws connected branches, retains disclosure and locates each module separately",
          "[core][sakura][tree][retention]") {
    using Tree = Sakura::NodeTree;
    Scene scene;
    Sakura::NodeTree tree;
    Place place(tree, {10.0f, 20.0f, 178.0f, 180.0f});
    auto ctx = scene.context();
    ctx.fontSize = 13.5f;
    Frames frames(place, kScreen, ctx);
    std::string selected;
    Tree::Config config{
        .rows = std::make_shared<const Tree::Rows>(Tree::Rows{
            {.label = "module", .prefix = "a_very_long_prefix:", .target = "block"},
            {.depth = 1, .label = "Sequence", .value = "x6", .collapsed = true},
            {.depth = 2, .label = "Load"},
            {.depth = 2, .label = "Sequence", .value = "x50", .collapsed = true},
            {.depth = 3, .label = "Check"},
            {.depth = 3, .label = "Variable"},
            {.depth = 2, .label = "Pack"},
        }),
        .onLocate = [&](const std::string&) { selected = "old"; },
    };
    const auto update = [&] { tree.update(config); };
    const auto row = [&](const std::string& label) {
        const auto found = Texts(tree, label);
        REQUIRE(found.size() == 1);
        return found.front();
    };
    const auto click = [&](const std::string& label) {
        const auto center = row(label).rect.center();
        REQUIRE(place.send(Mouse(MouseEventType::Click, center.x, center.y)));
        REQUIRE(place.send(Mouse(MouseEventType::Release, center.x, center.y)));
        REQUIRE(frames.settle(update));
    };
    REQUIRE(frames.settle(update));
    const auto rebuilds = frames.rebuilds;
    const auto restructures = frames.restructures;
    const auto module = row("module").rect;
    const auto sequence = row("Sequence").rect;
    CHECK(module.height >= 18.0f);
    CHECK(module.height <= 20.0f);
    CHECK(sequence.y == module.bottom());
    CHECK(sequence.x > module.x);
    CHECK(row("x6").rect.x > sequence.right());
    CHECK(row(ICON_LC_CHEVRON_RIGHT).rect.center().y == sequence.center().y);
    CHECK(row(ICON_LC_CHEVRON_DOWN).rect.center().y == module.center().y);
    CHECK(Texts(tree, "Load").empty());
    const auto guides = Direct<Sakura::Box>(tree);
    REQUIRE(guides.size() == 2);
    const auto lines = guides.back()->config().instances;
    REQUIRE(lines.size() == 2);
    CHECK(lines[0].rect.height > lines[0].rect.width);
    CHECK(lines[1].rect.width > lines[1].rect.height);
    CHECK(lines[0].rect.right() == lines[1].rect.x);
    CHECK(lines[0].rect.bottom() == lines[1].rect.bottom());
    CheckHoverRepaintsOnce(frames, place, update, sequence.center(), {500.0f, 500.0f});
    CheckLeaveRepaintsOnce(frames, place, update, sequence.center());
    config.onLocate = [&](const std::string& target) { selected = target; };
    CHECK(frames.run(update).clean());
    click(ICON_LC_LOCATE);
    CHECK(selected == "block");
    CHECK(Texts(tree, "Load").empty());
    const auto point = sequence.center();
    REQUIRE(place.send(Mouse(MouseEventType::Click, point.x, point.y)));
    place.send(Mouse(MouseEventType::Cancel, point.x, point.y));
    place.send(Mouse(MouseEventType::Release, point.x, point.y));
    REQUIRE(frames.settle(update));
    CHECK(Texts(tree, "Load").empty());
    click("x6");
    CHECK(row("Load").rect.x == row("Pack").rect.x);
    CHECK(row("x6").rect.right() == row("x50").rect.right());
    CHECK(Texts(tree, "Check").empty());
    click("x50");
    CHECK(row("Check").rect.x > row("Load").rect.x);
    CHECK(row("Check").rect.x == row("Variable").rect.x);
    CHECK(row("Variable").rect.y < row("Pack").rect.y);
    const auto kernel = row("Variable").rect.center();
    CHECK_FALSE(place.send(Mouse(MouseEventType::Click, kernel.x, kernel.y)));
    CHECK_FALSE(place.send(Mouse(MouseEventType::Release, kernel.x, kernel.y)));
    CHECK_FALSE(Peek::CursorAt(tree, kernel));
    CHECK(Peek::CursorAt(tree, row("x50").rect.center()) == SurfaceCursor::Hand);
    REQUIRE(frames.settle(update));
    CHECK(row("Variable").color == ctx.color("text_primary"));
    CHECK(Direct<Sakura::Box>(tree).front()->config().instances.empty());
    click("x6");
    CHECK(Texts(tree, "Variable").empty());
    click("x6");
    CHECK(Texts(tree, "Variable").size() == 1);
    CHECK(frames.rebuilds == rebuilds);
    CHECK(frames.restructures == restructures);
    CHECK(Retains(frames, update));
}

TEST_CASE("Node tree highlights hidden matches on their closest visible row", "[core][sakura][tree]") {
    using Tree = Sakura::NodeTree;
    Scene scene;
    Tree tree;
    Host host(tree);
    auto ctx = scene.context();
    ctx.fontSize = 13.5f;
    Tree::Config config{.rows = std::make_shared<const Tree::Rows>(Tree::Rows{
        {.label = "root", .collapsed = true},
        {.depth = 1, .label = "first", .collapsed = true},
        {.depth = 2, .label = "unused"},
        {.depth = 1, .label = "second", .collapsed = true},
        {.depth = 2, .label = "needle"},
    })};
    const auto update = [&] {
        tree.update(config);
        const auto size = host.measureOf(ctx, {180.0f * ctx.pixelRatio, kInfinite});
        host.place(ctx, {0.0f, 0.0f, size.x, size.y});
        return size.y;
    };
    const auto height = update();
    config.matches = {4};
    CHECK(update() == height);
    REQUIRE(Texts(tree, "root").size() == 1);
    CHECK(Texts(tree, "root").front().color == ctx.color("banner_info_text"));
    CHECK(Texts(tree, "needle").empty());
    const auto open = [&](const std::string& label) {
        REQUIRE(Texts(tree, label).size() == 1);
        const auto point = Texts(tree, label).front().rect.center();
        host.click(point.x, point.y);
        update();
    };
    open("root");
    CHECK(Texts(tree, "root").front().color != ctx.color("banner_info_text"));
    CHECK(Texts(tree, "first").front().color == ctx.color("text_primary"));
    CHECK(Texts(tree, "second").front().color == ctx.color("banner_info_text"));
    open("second");
    CHECK(update() == 4.0f * height);
    CHECK(Texts(tree, "unused").empty());
    REQUIRE(Texts(tree, "needle").size() == 1);
    const auto needle = Texts(tree, "needle").front();
    CHECK(needle.color == ctx.color("banner_info_text"));
    config.matches.clear();
    ctx.pixelRatio = 2.0f;
    CHECK(update() == 8.0f * height);
    REQUIRE(Texts(tree, "needle").size() == 1);
    CHECK(Texts(tree, "needle").front().rect.x == 2.0f * needle.rect.x);
    CHECK(Texts(tree, "needle").front().color == ctx.color("text_primary"));
}

TEST_CASE("Node tree tooltips list the details of a row and skip rows without any",
          "[core][sakura][tree]") {
    Scene scene;
    Sakura::NodeTree tree;
    LayerSlot slot;
    LayerHost host({&slot});
    slot.hold(tree, {550.0f, 40.0f, 120.0f, 60.0f});
    Frames frames(host, kScreen, scene.context());
    frames.timeStep = 0.1;
    frames.ctx.hoverDelay = 0.25f;
    const std::string detail = "very_long_module_name_that_is_cut";
    const std::string kernel = "module_load_kernel";
    const auto rows = std::make_shared<const Sakura::NodeTree::Rows>(Sakura::NodeTree::Rows{
        {.label = "very_long_module_name_that_is_cut", .prefix = "block:",
         .details = {{"Block", "block"}, {"Module", detail}}, .target = "block"},
        {.depth = 1, .label = "Sequence", .value = "x6"},
        {.depth = 1, .label = "Load", .details = {{"Block", "block"}, {"Module", detail}, {"Kernel", kernel}}},
    });
    const auto update = [&] { tree.update({.rows = rows, .onLocate = [](const auto&) {}}); };
    REQUIRE(frames.settle(update));
    Hover(host, frames, 635.0f, 50.0f);
    frames.run(update);
    CHECK_FALSE(ShownText(host.popups, detail));
    for (U64 i = 0; i < 6; ++i) {
        frames.run(update);
    }
    const auto* tooltip = ShownText(host.popups, detail);
    REQUIRE(tooltip);
    CHECK(Peek::Frame(*tooltip).width < kScreen.width / 2);
    CHECK(Peek::Frame(*tooltip).right() <= kScreen.right());
    CHECK(Peek::Frame(*tooltip).y > 50.0f);
    const auto* block = ShownText(host.popups, "block");
    REQUIRE(block);
    CHECK(Peek::Frame(*block).x == Peek::Frame(*tooltip).x);
    CHECK(Peek::Frame(*block).bottom() <= Peek::Frame(*tooltip).y);
    CHECK(Peek::Frame(*ShownText(host.popups, "Module")).right() < Peek::Frame(*tooltip).x);
    CHECK(Retains(frames, update));
    Hover(host, frames, 635.0f, 70.0f);
    REQUIRE(frames.settle(update));
    CHECK(Find<Sakura::Text>(host.popups).empty());
    Hover(host, frames, 610.0f, 50.0f);
    for (U64 i = 0; i < 6; ++i) {
        frames.run(update);
    }
    CHECK(ShownText(host.popups, detail));
    Hover(host, frames, 662.0f, 50.0f);
    REQUIRE(frames.settle(update));
    CHECK(Find<Sakura::Text>(host.popups).empty());
    Hover(host, frames, 635.0f, 90.0f);
    for (U64 i = 0; i < 6; ++i) {
        frames.run(update);
    }
    CHECK(ShownText(host.popups, kernel));
    Hover(host, frames, 50.0f, 50.0f);
    REQUIRE(frames.settle(update));
    CHECK(Find<Sakura::Text>(host.popups).empty());
}

TEST_CASE("Node tree tooltips wait again when the pointer moves to another row", "[core][sakura][tree]") {
    Scene scene;
    Sakura::NodeTree tree;
    LayerSlot slot;
    LayerHost host({&slot});
    slot.hold(tree, {550.0f, 40.0f, 120.0f, 40.0f});
    Frames frames(host, kScreen, scene.context());
    frames.timeStep = 0.1;
    frames.ctx.hoverDelay = 0.25f;
    const auto rows = std::make_shared<const Sakura::NodeTree::Rows>(Sakura::NodeTree::Rows{
        {.label = "Load", .details = {{"Kernel", "first"}}},
        {.label = "Pack", .details = {{"Kernel", "second"}}},
    });
    const auto update = [&] { tree.update({.rows = rows}); };
    const auto wait = [&] {
        for (U64 i = 0; i < 6; ++i) {
            frames.run(update);
        }
    };
    REQUIRE(frames.settle(update));
    Hover(host, frames, 610.0f, 50.0f);
    wait();
    REQUIRE(ShownText(host.popups, "first"));
    Hover(host, frames, 615.0f, 50.0f);
    frames.run(update);
    CHECK(ShownText(host.popups, "first"));
    Hover(host, frames, 615.0f, 70.0f);
    frames.run(update);
    CHECK_FALSE(ShownText(host.popups, "first"));
    CHECK_FALSE(ShownText(host.popups, "second"));
    wait();
    CHECK(ShownText(host.popups, "second"));
    CHECK(Retains(frames, update));
}
