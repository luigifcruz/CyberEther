#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/button.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/pill_button.hh>
#include <jetstream/render/sakura/components/pill_input.hh>
#include <jetstream/render/sakura/components/text.hh>

#include "component_harness.hh"
#include "harness.hh"
#include "scene.hh"

#include "compositor/default/views/agent/schedule.hh"
#include "compositor/default/views/components/card_button.hh"
#include "compositor/default/views/components/compact_button.hh"
#include "compositor/default/views/components/file_field.hh"
#include "compositor/default/views/components/option_stepper.hh"
#include "compositor/default/views/components/flowgraph_cell.hh"
#include "compositor/default/views/components/pagination.hh"
#include "compositor/default/views/components/sidebar_heading.hh"
#include "compositor/default/views/components/sidebar_navigation.hh"
#include "compositor/default/views/components/sidebar_tiles.hh"
#include "compositor/default/views/components/status_badge.hh"
#include "compositor/default/views/flowgraph/timing.hh"

#include "jetstream/render/tools/icons_fa.hh"
#include "jetstream/render/tools/icons_lucide.hh"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace Jetstream;
using namespace SakuraTest;

namespace {

using Catch::Approx;

constexpr Rect kSlot = {20.0f, 20.0f, 240.0f, 60.0f};

Sakura::Context Doubled(const Sakura::Context& ctx) {
    auto next = ctx;
    next.pixelRatio = 2.0f;
    return next;
}

template<typename T>
void CheckFirstMeasure(T& component, const Sakura::Context& ctx, Extent2D<F32> available, Rect bounds) {
    Host host(component);
    const auto first = host.measureOf(ctx, available);
    CHECK(first.x > 0.0f);
    CHECK(first.y > 0.0f);
    host.place(ctx, bounds);
    CHECK(host.measureOf(ctx, available) == first);
    const auto doubled = host.measureOf(Doubled(ctx), {available.x * 2.0f, available.y * 2.0f});
    CHECK(doubled.y == Approx(first.y * 2.0f).margin(2.0f));
    CHECK(doubled.x >= first.x);
}

bool ClickAt(auto& place, Extent2D<F32> point, U8 clicks = 1) {
    const bool pressed = place.send(Mouse(MouseEventType::Click, point.x, point.y, MouseButton::Left, clicks));
    const bool released = place.send(Mouse(MouseEventType::Release, point.x, point.y));
    return pressed || released;
}

Extent2D<F32> Middle(const Sakura::Component& component) {
    const Rect frame = Peek::Frame(component);
    return {frame.x + frame.width * 0.5f, frame.y + frame.height * 0.5f};
}

Rect LabelBounds(Sakura::Component& graph, const std::string& name) {
    for (const auto* label : Find<Sakura::Label>(graph)) {
        for (const auto& item : label->config().instances) {
            if (item.str == name) {
                const auto shift = Peek::Translation(*label);
                return {item.rect.x + shift.x, item.rect.y + shift.y, item.rect.width, item.rect.height};
            }
        }
    }
    FAIL("Missing label " << name);
    return {};
}

}  // namespace

TEST_CASE("Compact buttons measure before placement, scale, repaint on tone changes and fire the newest callback",
          "[core][sakura][view-components]") {
    Scene scene;
    {
        CompactButton button;
        button.update({.str = "Check", .tone = CompactButton::Tone::Primary});
        CheckFirstMeasure(button, scene.ctx, {kInfinite, kInfinite}, {0.0f, 0.0f, 120.0f, 40.0f});
    }

    CompactButton button;
    Place place(button, kSlot);
    Frames frames(place, kScreen, scene.context());
    frames.verify = false;
    CompactButton::Tone tone = CompactButton::Tone::Default;
    std::vector<std::string> calls;
    std::string tag = "a";
    const auto update = [&] {
        button.update({.str = "Check", .tone = tone, .onClick = [&calls, tag] { calls.push_back(tag); }});
    };
    REQUIRE(frames.settle(update));
    for (const auto next : {CompactButton::Tone::Primary, CompactButton::Tone::Warning, CompactButton::Tone::Danger,
                            CompactButton::Tone::Default}) {
        CAPTURE(static_cast<int>(next));
        tone = next;
        CHECK(RepaintOnly(frames.run(update)));
        CHECK(Retains(frames, update));
    }

    tag = "b";
    CHECK(frames.run(update).clean());
    CHECK(ClickAt(place, Middle(button)));
    CHECK(calls == std::vector<std::string>{"b"});
}

TEST_CASE("Status badges measure before placement, scale and repaint on tone changes",
          "[core][sakura][view-components]") {
    Scene scene;
    {
        StatusBadge badge;
        badge.update({.label = "Loaded", .tone = StatusBadge::Tone::Success});
        CheckFirstMeasure(badge, scene.ctx, {kInfinite, kInfinite}, {0.0f, 0.0f, 120.0f, 30.0f});
    }

    StatusBadge badge;
    Place place(badge, kSlot);
    Frames frames(place, kScreen, scene.context());
    StatusBadge::Tone tone = StatusBadge::Tone::Neutral;
    const auto update = [&] {
        badge.update({.label = "Loaded", .tone = tone});
    };
    REQUIRE(frames.settle(update));
    for (const auto next : {StatusBadge::Tone::Success, StatusBadge::Tone::Warning, StatusBadge::Tone::Error,
                            StatusBadge::Tone::Neutral}) {
        CAPTURE(static_cast<int>(next));
        tone = next;
        CHECK(RepaintOnly(frames.run(update)));
        CHECK(Retains(frames, update));
    }
}

TEST_CASE("Card buttons round into a pill and keep their padding at natural and filling sizes",
          "[core][sakura][view-components]") {
    Scene scene;
    {
        CardButton button;
        button.update({.str = "New Flowgraph", .tone = CardButton::Tone::Primary});
        CheckFirstMeasure(button, scene.ctx, {300.0f, kInfinite}, {0.0f, 0.0f, 300.0f, 40.0f});
    }

    for (const F32 height : {0.0f, Sakura::Fill, 40.0f}) {
        for (const F32 width : {0.0f, Sakura::Fill}) {
            CAPTURE(height, width);
            CardButton button;
            button.update({.str = "Open", .width = width, .height = height});
            Host host(button);
            const auto natural = host.measureOf(scene.ctx, {kInfinite, kInfinite});
            CHECK(natural.y > 0.0f);
            CHECK(std::isfinite(natural.x));
            const auto bounded = host.measureOf(scene.ctx, {300.0f, 120.0f});
            CHECK(bounded.x <= 300.0f);
            CHECK(bounded.y <= 120.0f);
            if (height == Sakura::Fill) {
                CHECK(bounded.y == 120.0f);
            }
            host.place(scene.ctx, {0.0f, 0.0f, bounded.x, bounded.y});
            const auto texts = Find<Sakura::Text>(button);
            REQUIRE(texts.size() == 1);
            CHECK(Peek::Frame(*texts.front()).x >= 12.0f);
            const auto boxes = Find<Sakura::Box>(button);
            REQUIRE_FALSE(boxes.empty());
            for (const auto* box : boxes) {
                const auto& instances = box->config().instances;
                if (std::any_of(instances.begin(), instances.end(), [](const auto& instance) {
                        return instance.visible;
                    })) {
                    CHECK(box->config().cornerRadius >= bounded.y * 0.5f);
                }
            }
        }
    }
}

TEST_CASE("Card buttons repaint on tone changes and fire the newest callback", "[core][sakura][view-components]") {
    Scene scene;
    CardButton button;
    Place place(button, kSlot);
    Frames frames(place, kScreen, scene.context());
    frames.verify = false;
    CardButton::Tone tone = CardButton::Tone::Card;
    std::string tint;
    std::vector<std::string> calls;
    std::string tag = "a";
    const auto update = [&] {
        button.update({.str = "Open", .tone = tone, .hoverTint = tint, .onClick = [&calls, tag] { calls.push_back(tag); }});
    };
    REQUIRE(frames.settle(update));
    for (const auto next : {CardButton::Tone::Primary, CardButton::Tone::Action, CardButton::Tone::Card}) {
        CAPTURE(static_cast<int>(next));
        tone = next;
        CHECK(RepaintOnly(frames.run(update)));
        CHECK(Retains(frames, update));
    }
    tint = "blue";
    CHECK(Kept(frames.run(update)));
    CHECK(Retains(frames, update));

    tag = "b";
    CHECK(frames.run(update).clean());
    CHECK(ClickAt(place, Middle(button)));
    CHECK(calls == std::vector<std::string>{"b"});
}

TEST_CASE("Card buttons keep their hover tint text color at rest only when asked to", "[core][sakura][view-components]") {
    Scene scene;
    CardButton button;
    Place place(button, kSlot);
    const auto text = [&](bool tintText) {
        button.update({.str = "Approve", .hoverTint = "red", .tintText = tintText});
        place.place(scene.ctx, kScreen);
        const auto texts = Find<Sakura::Text>(button);
        REQUIRE(texts.size() == 1);
        return texts.front()->config().colorKey;
    };
    CHECK(text(false) == "text_primary");
    CHECK(text(true) == "tint_red_text");

    place.send(Mouse(MouseEventType::Move, Middle(button).x, Middle(button).y));
    CHECK(text(false) == "tint_red_text");
    CHECK(text(true) == "tint_red_text");

    button.update({.str = "Approve", .tone = CardButton::Tone::Action, .tintText = true});
    place.send(Mouse(MouseEventType::Move, 600.0f, 500.0f));
    place.place(scene.ctx, kScreen);
    REQUIRE(Find<Sakura::Text>(button).size() == 1);
    CHECK(Find<Sakura::Text>(button).front()->config().colorKey == "action_btn_text");
}

TEST_CASE("Pagination measures before placement, scales exactly, repaints on page changes and fires the newest callback",
          "[core][sakura][view-components]") {
    Scene scene;
    {
        Pagination pager;
        pager.update({.page = 1, .pages = 5});
        Host host(pager);
        const auto first = host.measureOf(scene.ctx, {kInfinite, kInfinite});
        CHECK(first == Extent2D<F32>{7.0f * Pagination::ButtonSize + 6.0f * Pagination::Spacing, Pagination::ButtonSize});
        host.place(scene.ctx, {0.0f, 0.0f, first.x, first.y});
        CHECK(host.measureOf(scene.ctx, {kInfinite, kInfinite}) == first);
        CHECK(host.measureOf(Doubled(scene.ctx), {kInfinite, kInfinite}) == Extent2D<F32>{first.x * 2.0f, first.y * 2.0f});
    }

    Pagination pager;
    Place place(pager, {20.0f, 20.0f, 400.0f, 40.0f});
    Frames frames(place, kScreen, scene.context());
    frames.verify = false;
    U64 page = 1;
    std::vector<std::string> calls;
    std::string tag = "a";
    const auto update = [&] {
        pager.update({.page = page, .pages = 5, .onSelect = [&calls, tag](U64 target) {
                           calls.push_back(tag + std::to_string(target));
                       }});
    };
    REQUIRE(frames.settle(update));
    page = 2;
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));

    tag = "b";
    CHECK(frames.run(update).clean());
    const auto buttons = Find<Sakura::Button>(pager);
    REQUIRE(buttons.size() == 7);
    CHECK(ClickAt(place, Middle(*buttons[4])));
    CHECK(ClickAt(place, Middle(*buttons[3])));
    CHECK(calls == std::vector<std::string>{"b3"});
}

TEST_CASE("Sidebar helpers measure before placement and scale their insets with the pixel ratio",
          "[core][sakura][view-components]") {
    Scene scene;
    {
        SidebarHeading heading;
        heading.update({.label = "General", .title = true});
        CheckFirstMeasure(heading, scene.ctx, {kInfinite, kInfinite}, {0.0f, 0.0f, 300.0f, 60.0f});
    }

    Probe item({200.0f, 30.0f});
    item.prepare();
    SidebarNavigation navigation;
    navigation.update({.title = "Settings", .sections = {{.heading = "Basics", .items = {&item}}}});
    Host host(navigation);
    const auto first = host.measureOf(scene.ctx, {300.0f, 600.0f});
    host.place(scene.ctx, {0.0f, 0.0f, 300.0f, 600.0f});
    CHECK(host.measureOf(scene.ctx, {300.0f, 600.0f}) == first);
    const F32 inset = item.laidFrame.x;
    CHECK(inset == SidebarNavigation::Padding);
    const auto doubled = Doubled(scene.ctx);
    host.place(doubled, {0.0f, 0.0f, 600.0f, 1200.0f});
    CHECK(item.laidFrame.x == inset * 2.0f);

    Probe sidebar;
    Probe page;
    SidebarTiles tiles;
    tiles.update({.sidebar = &sidebar, .page = &page});
    Host tileHost(tiles);
    tileHost.place(scene.ctx, {0.0f, 0.0f, 1200.0f, 800.0f});
    const F32 width = sidebar.laidFrame.width;
    CHECK(width > SidebarTiles::SidebarWidth * 0.8f);
    CHECK(width < SidebarTiles::SidebarWidth * 1.2f);
    tileHost.place(doubled, {0.0f, 0.0f, 2400.0f, 1600.0f});
    CHECK(sidebar.laidFrame.width == Approx(width * 2.0f).margin(2.0f));
}

TEST_CASE("SidebarTiles auto-collapses when narrow, reverts when wide, and respects manual overrides",
          "[core][sakura][view-components]") {
    Scene scene;
    Probe sidebar;
    Probe page;
    SidebarTiles tiles;
    Host host(tiles);
    bool open = true;
    const auto sync = [&] {
        tiles.update({
            .sidebar = &sidebar,
            .page = &page,
            .sidebarOpen = open,
            .autoCollapseWidth = 960.0f,
            .onSidebarOpen = [&](bool next) { open = next; },
        });
    };

    // Zero width does not auto-collapse.
    sync();
    host.place(scene.ctx, {0.0f, 0.0f, 0.0f, 800.0f});
    CHECK(open);

    // Wide -> narrow auto-collapses; narrow -> wide reverts.
    host.place(scene.ctx, {0.0f, 0.0f, 1200.0f, 800.0f});
    CHECK(open);

    host.place(scene.ctx, {0.0f, 0.0f, 800.0f, 800.0f});
    CHECK_FALSE(open);
    sync();

    // Respects HiDPI pixelRatio (1600px at 2x = 800 logical -> still narrow).
    const auto doubled = Doubled(scene.ctx);
    host.place(doubled, {0.0f, 0.0f, 1600.0f, 1600.0f});
    CHECK_FALSE(open);

    // Growing to >= 960 logical reverts open.
    host.place(doubled, {0.0f, 0.0f, 2000.0f, 1600.0f});
    CHECK(open);
    sync();

    // Manually closing while wide stays closed across narrow -> wide.
    open = false;
    sync();
    host.place(scene.ctx, {0.0f, 0.0f, 800.0f, 800.0f});
    CHECK_FALSE(open);
    host.place(scene.ctx, {0.0f, 0.0f, 1200.0f, 800.0f});
    CHECK_FALSE(open);

    // Manually opening while narrow stays open while narrow, then auto-collapses on next wide -> narrow cycle.
    open = true;
    sync();
    host.place(scene.ctx, {0.0f, 0.0f, 800.0f, 800.0f});
    CHECK_FALSE(open);
    sync();

    open = true;
    sync();
    host.place(scene.ctx, {0.0f, 0.0f, 760.0f, 800.0f});
    CHECK(open);

    host.place(scene.ctx, {0.0f, 0.0f, 1200.0f, 800.0f});
    CHECK(open);
    host.place(scene.ctx, {0.0f, 0.0f, 800.0f, 800.0f});
    CHECK_FALSE(open);
    sync();
    host.place(scene.ctx, {0.0f, 0.0f, 1200.0f, 800.0f});
    CHECK(open);
    sync();

    // Rapid narrow -> wide layout before update() still reverts open instead of getting stuck closed.
    host.place(scene.ctx, {0.0f, 0.0f, 800.0f, 800.0f});
    CHECK_FALSE(open);
    host.place(scene.ctx, {0.0f, 0.0f, 1200.0f, 800.0f});
    CHECK(open);
    sync();

    // Round-tripping through tabbed mode (no toggle callback, forced open) preserves auto-collapse state.
    host.place(scene.ctx, {0.0f, 0.0f, 800.0f, 800.0f});
    CHECK_FALSE(open);
    sync();
    tiles.update({.sidebar = &sidebar, .page = &page, .sidebarOpen = true, .autoCollapseWidth = 960.0f});
    host.place(scene.ctx, {0.0f, 0.0f, 800.0f, 800.0f});
    sync();
    host.place(scene.ctx, {0.0f, 0.0f, 1200.0f, 800.0f});
    CHECK(open);
}

TEST_CASE("Flowgraph cells measure before placement, scale, repaint on favorite changes and fire the newest callbacks",
          "[core][sakura][view-components]") {
    Scene scene;
    {
        FlowgraphCell cell;
        cell.update({.title = "First Steps"});
        CheckFirstMeasure(cell, scene.ctx, {320.0f, kInfinite}, {0.0f, 0.0f, 320.0f, 80.0f});
    }

    FlowgraphCell cell;
    Place place(cell, {20.0f, 20.0f, 320.0f, 80.0f});
    Frames frames(place, kScreen, scene.context());
    frames.verify = false;
    bool favorite = false;
    std::vector<std::string> calls;
    std::string tag = "a";
    const auto update = [&] {
        cell.update({
            .title = "First Steps",
            .favorite = favorite,
            .onOpen = [&calls, tag] { calls.push_back(tag + "open"); },
            .onToggleFavorite = [&calls, tag] { calls.push_back(tag + "star"); },
        });
    };
    REQUIRE(frames.settle(update));
    favorite = true;
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));

    tag = "b";
    CHECK(frames.run(update).clean());
    const auto buttons = Find<Sakura::Button>(cell);
    REQUIRE(buttons.size() == 1);
    CHECK(ClickAt(place, Middle(*buttons.front())));
    CHECK(ClickAt(place, {60.0f, 60.0f}));
    CHECK(calls == std::vector<std::string>{"bstar", "bopen"});
}

TEST_CASE("Flowgraph cells keep long titles on one elided line", "[core][sakura][view-components]") {
    Scene scene;
    const auto layout = [&](const std::string& title) {
        FlowgraphCell cell;
        cell.update({.title = title});
        Host host(cell);
        const auto size = host.measureOf(scene.ctx, {240.0f, kInfinite});
        host.place(scene.ctx, {0.0f, 0.0f, size.x, size.y});
        std::vector<std::string> strs;
        for (auto* text : Find<Sakura::Text>(cell)) {
            if (text->config().str != title) {
                continue;
            }
            CHECK_FALSE(text->config().wrapped);
            CHECK(text->config().ellipsis);
            for (auto* label : Find<Sakura::Label>(*text)) {
                for (const auto& instance : label->config().instances) {
                    strs.push_back(instance.str);
                }
            }
        }
        return std::make_pair(size, strs);
    };
    const auto [short_, shortStrs] = layout("Radio");
    const std::string longTitle = "A flowgraph title that is far too long to fit in a single sidebar row";
    const auto [long_, longStrs] = layout(longTitle);
    CHECK(shortStrs == std::vector<std::string>{"Radio"});
    REQUIRE(longStrs.size() == 1);
    const std::string& line = longStrs.front();
    REQUIRE(line.size() > 3);
    CHECK(line.substr(line.size() - 3) == "...");
    CHECK(longTitle.starts_with(line.substr(0, line.size() - 3)));
    CHECK(long_ == short_);
    CHECK(long_.x == 240.0f);
}

TEST_CASE("Flowgraph cells open their context menu on a right click and stay inert while empty",
          "[core][sakura][view-components]") {
    Scene scene;
    FlowgraphCell cell;
    Place place(cell, {20.0f, 20.0f, 320.0f, 60.0f});
    std::vector<std::string> calls;
    const auto configure = [&](const std::string& empty) {
        cell.update({
            .title = "First Steps",
            .empty = empty,
            .onOpen = [&calls] { calls.push_back("open"); },
            .onContextMenu = [&calls] { calls.push_back("menu"); },
        });
        place.place(scene.ctx, kScreen);
    };
    configure("");

    CHECK(place.send(Mouse(MouseEventType::Click, 60.0f, 50.0f, MouseButton::Right)));
    place.send(Mouse(MouseEventType::Release, 60.0f, 50.0f, MouseButton::Right));
    CHECK(calls == std::vector<std::string>{"menu"});
    CHECK(ClickAt(place, {60.0f, 50.0f}));
    CHECK(calls == std::vector<std::string>{"menu", "open"});
    CHECK_FALSE(place.send(Mouse(MouseEventType::Click, 600.0f, 500.0f, MouseButton::Right)));
    CHECK(calls.size() == 2);

    configure("Nothing here yet.");
    CHECK_FALSE(place.send(Mouse(MouseEventType::Click, 60.0f, 50.0f, MouseButton::Right)));
    CHECK_FALSE(ClickAt(place, {60.0f, 50.0f}));
    CHECK(calls.size() == 2);
}

TEST_CASE("Option steppers step within their options, reset to the fallback and disable the ends",
          "[core][sakura][view-components]") {
    const Scene scene;
    std::vector<U64> picks;
    OptionStepper stepper;
    U64 selected = 0;
    const auto update = [&] {
        stepper.update({.options = {"15 fps", "30 fps", "60 fps"}, .selected = selected, .fallback = 1,
                        .onSelect = [&](U64 index) { picks.push_back(index); }});
    };
    update();
    Host host(stepper);
    CHECK(host.measureOf(scene.ctx, {kInfinite, kInfinite}) == Extent2D<F32>{132.0f, 34.0f});
    const Rect bounds = {0.0f, 0.0f, 132.0f, 34.0f};
    host.place(scene.ctx, bounds);
    CHECK(ShownText(stepper, "15 fps") != nullptr);

    host.click(17.0f, 17.0f);
    CHECK(picks.empty());
    host.click(bounds.right() - 17.0f, 17.0f);
    host.click(66.0f, 17.0f);
    CHECK(picks == std::vector<U64>{1, 1});

    picks.clear();
    selected = 2;
    update();
    host.place(scene.ctx, bounds);
    host.click(bounds.right() - 17.0f, 17.0f);
    host.click(17.0f, 17.0f);
    CHECK(picks == std::vector<U64>{1});

    picks.clear();
    selected = 9;
    update();
    host.place(scene.ctx, bounds);
    CHECK(ShownText(stepper, "60 fps") != nullptr);
}

TEST_CASE("File fields edit the path and browse from an icon button beside it", "[core][sakura][view-components]") {
    const Scene scene;
    std::vector<std::string> calls;
    FileField field;
    field.update({.value = "/etc/cert.pem", .hint = "None",
                  .onChange = [&](const std::string& value) { calls.push_back("change:" + value); },
                  .onBrowse = [&] { calls.push_back("browse"); }});
    Host host(field);
    const auto size = host.measureOf(scene.ctx, {kInfinite, kInfinite});
    CHECK(size == Extent2D<F32>{260.0f, 34.0f});
    host.place(scene.ctx, {0.0f, 0.0f, size.x, size.y});

    auto inputs = Find<Sakura::PillInput>(field);
    auto pills = Find<Sakura::PillButton>(field);
    REQUIRE(inputs.size() == 1);
    REQUIRE(pills.size() == 1);
    CHECK(Peek::Frame(*inputs[0]).width == 218.0f);
    CHECK(Peek::Frame(*pills[0]).width == 34.0f);
    CHECK(Peek::Frame(*pills[0]).right() == size.x);
    CHECK(ShownText(*pills[0], ICON_LC_FOLDER_OPEN) != nullptr);
    const auto browse = Middle(*pills[0]);
    CHECK(host.click(browse.x, browse.y));
    CHECK(calls == std::vector<std::string>{"browse"});
}

TEST_CASE("Danger compact buttons are outlined red pills", "[core][sakura][view-components]") {
    const Scene scene;
    auto ctx = scene.context();
    ctx.palette = DistinctPalette();
    CompactButton button;
    button.update({.str = "Remove", .icon = ICON_LC_TRASH_2, .tone = CompactButton::Tone::Danger});
    Host host(button);
    const auto size = host.measureOf(ctx, {kInfinite, kInfinite});
    CHECK(size.y == 34.0f);
    host.place(ctx, {0.0f, 0.0f, size.x, size.y});
    const auto boxes = Direct<Sakura::Box>(button);
    REQUIRE(boxes.size() == 4);
    CHECK(boxes[0]->config().instances.front().visible);
    CHECK(boxes[2]->config().instances.front().backgroundColor == ctx.color("tint_red_bg"));
    CHECK(boxes[3]->config().borderColor == ctx.color("tint_red_border"));
    auto* label = ShownText(button, "Remove");
    REQUIRE(label != nullptr);
    CHECK(label->config().colorKey == "tint_red_text");
}

TEST_CASE("Execution shows one name and cost per stage until the user opens it",
          "[core][sakura][view-components][timing]") {
    Scene scene;
    FlowgraphTiming tile;
    bool selected = false;
    FlowgraphTiming::Config config{
        .id = "timing",
        .session = 1,
        .cycle = "200.0 us",
        .unit = "per cycle",
        .segments = {{.title = "CUDA", .subtitle = "Thread 2", .value = "17.5 us", .colorKey = "gallery_green"}},
        .nodes = {{.id = "group:2", .title = "fft +1", .value = "15.0 us", .meter = 0.5f,
                   .tree = {.rows = std::make_shared<const Sakura::NodeTree::Rows>(Sakura::NodeTree::Rows{
                                {.label = "spectrum:fft"}, {.label = "receiver:gain", .target = "receiver", .collapsed = true},
                                {.depth = 1, .label = "multiply"}}),
                            .onLocate = [&](const auto& target) { selected = target == "receiver"; }}},
                  {.id = "group:3", .title = "invert", .value = "Idle"}},
    };
    config.onSearchChange = [&](const std::string& value) { config.search = value; };
    config.onToggle = [&](const std::string& id) {
        CHECK(id == "group:2");
        auto& node = config.nodes.front();
        node.expanded = !node.expanded;
        node.readings.clear();
        if (node.expanded) {
            node.readings = {{"Per call", "126.7 us"}, {"Launches/call", "1"}, {"Peak", "2.00 ms"}};
        }
    };
    const auto update = [&] { tile.update(config); };
    Place place(tile.component(), {20.0f, 20.0f, FlowgraphTiming::Width, 560.0f});
    Frames frames(place, kScreen, scene.context());
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));
    REQUIRE(ShownText(tile.component(), config.cycle));
    const auto editors = Find<Sakura::NodeEditor>(tile.component());
    REQUIRE(editors.size() == 1);
    auto& editor = *editors.front();
    CHECK(Find<Sakura::PillStepper>(tile.component()).size() == 1);
    CHECK(Find<Sakura::Grid>(editor).empty());
    CHECK(Find<Sakura::NodeTree>(editor).empty());
    const auto title = LabelBounds(editor, "fft +1");
    const auto cost = LabelBounds(editor, "15.0 us");
    REQUIRE(Texts(editor, ICON_FA_CHEVRON_RIGHT).size() == 2);
    const auto chevron = LabelBounds(editor, ICON_FA_CHEVRON_RIGHT);
    CHECK(cost.center().y == Approx(title.center().y).margin(1.0f));
    CHECK(chevron.center().y == Approx(title.center().y).margin(1.0f));
    CHECK(title.x < cost.x);
    const auto total = LabelBounds(editor, "17.5 us");
    CHECK(total.center().y == Approx(LabelBounds(editor, "CUDA").center().y).margin(1.0f));
    CHECK(total.bottom() < title.y);
    CHECK(total.right() > cost.right());
    CHECK(total.right() > chevron.center().x);
    CHECK(total.right() < chevron.right());
    CHECK(LabelBounds(editor, "CUDA").x == Approx(title.x).margin(1.0f));
    CHECK(LabelBounds(editor, "Thread 2").x > LabelBounds(editor, "CUDA").x);
    CHECK(cost.right() < chevron.x);
    CHECK(LabelBounds(editor, "invert").x == title.x);
    CHECK(LabelBounds(editor, "Idle").right() == Approx(cost.right()).margin(1.0f));
    CHECK(LabelBounds(editor, "invert").y > title.bottom());
    const auto meters = [&] {
        std::vector<Rect> found;
        for (const auto* box : Find<Sakura::Box>(editor)) {
            for (const auto& layer : box->config().instances) {
                const auto green = frames.ctx.color("gallery_green");
                if (layer.visible && layer.backgroundColor == ColorRGBA<F32>{green.r, green.g, green.b, layer.backgroundColor.a} &&
                    layer.backgroundColor.a > 0.2f && box->config().cornerRadius > 0.0f) {
                    auto area = *box->config().clip;
                    area.x += Peek::Translation(*box).x;
                    area.y += Peek::Translation(*box).y;
                    found.push_back(area);
                }
            }
        }
        return found;
    };
    REQUIRE(meters().size() == 1);
    const auto half = meters().front();
    CHECK(half.y < title.y);
    CHECK(half.bottom() > title.bottom());
    CHECK(half.x < title.x);
    config.nodes[0].meter = 1.0f;
    REQUIRE(frames.settle(update));
    REQUIRE(meters().size() == 1);
    CHECK(meters().front().width == Approx(2.0f * half.width).margin(1.0f));

    CHECK(ClickAt(place, chevron.center()));
    REQUIRE(config.nodes[0].expanded);
    REQUIRE(frames.settle(update));
    CHECK(ClickAt(place, title.center()));
    CHECK_FALSE(config.nodes[0].expanded);
    REQUIRE(frames.settle(update));
    CHECK(ClickAt(place, title.center()));
    REQUIRE(config.nodes[0].expanded);
    REQUIRE(frames.settle(update));
    REQUIRE(Texts(editor, ICON_FA_CHEVRON_DOWN).size() == 1);
    CHECK(Texts(editor, "fft +1").size() == 1);
    CHECK(Texts(editor, "15.0 us").size() == 1);
    const auto call = LabelBounds(editor, "Per call");
    CHECK(call.y > meters().front().bottom());
    CHECK(LabelBounds(editor, "126.7 us").right() == Approx(LabelBounds(editor, "2.00 ms").right()).margin(1.0f));
    CHECK(LabelBounds(editor, "126.7 us").center().y == Approx(call.center().y).margin(1.0f));
    CHECK(ClickAt(place, call.center()));
    CHECK(config.nodes[0].expanded);
    CHECK(call.bottom() < LabelBounds(editor, "Launches/call").center().y);
    const auto trees = Find<Sakura::NodeTree>(editor);
    REQUIRE(trees.size() == 1);
    auto* stage = trees.front();
    CHECK(LabelBounds(editor, "Peak").bottom() < Peek::Frame(*stage).y + 1.0f);
    CHECK(Peek::Frame(*stage).bottom() < LabelBounds(editor, "invert").y);
    CHECK(Texts(*stage, "multiply").empty());
    CHECK(ClickAt(place, LabelBounds(*stage, ICON_LC_LOCATE).center()));
    CHECK(selected);
    REQUIRE(frames.settle(update));
    CHECK(Texts(*stage, "multiply").empty());
    CHECK(ClickAt(place, LabelBounds(*stage, "receiver:gain").center()));
    REQUIRE(frames.settle(update));
    CHECK(Texts(*stage, "multiply").size() == 1);
    CHECK(Peek::Frame(*stage).bottom() < LabelBounds(editor, "invert").y);
    const auto inputs = Find<Sakura::PillInput>(tile.component());
    REQUIRE(inputs.size() == 1);
    REQUIRE(ClickAt(place, Middle(*inputs.front())));
    Type(place, "fft");
    CHECK(config.search == "fft");
    config.matches = {"group:2"};
    REQUIRE(frames.settle(update));
    CHECK(Texts(*stage, "multiply").size() == 1);
    CHECK(ClickAt(place, LabelBounds(editor, ICON_FA_CHEVRON_DOWN).center()));
    REQUIRE(frames.settle(update));
    CHECK(Find<Sakura::NodeTree>(editor).empty());
    CHECK_FALSE(ShownText(editor, "126.7 us"));
    const auto closed = LabelBounds(editor, "fft +1");
    const auto next = LabelBounds(editor, "invert");
    config.nodes[0].value = "987.65 ms";
    REQUIRE(frames.settle(update));
    CHECK(LabelBounds(editor, "fft +1") == closed);
    CHECK(LabelBounds(editor, "invert") == next);
    CHECK(Retains(frames, update));
}

TEST_CASE("Long kernel lists scroll without a visible bar or changes to the execution node",
          "[core][sakura][view-components][timing]") {
    const Rect screen{0, 0, FlowgraphTiming::Width, 720};
    Scene scene(screen);
    FlowgraphTiming tile;
    auto& graph = tile.component();
    Place place(graph, screen);
    Frames frames(place, screen, scene.context());
    FlowgraphTiming::Config config{
        .session = 1,
        .segments = {{.title = "Compute", .colorKey = "gallery_green"}},
        .nodes = {{.id = "group:27", .title = "ldpc", .value = "250.0 us", .expanded = true,
                   .readings = {{"Per call", "4.39 ms"}, {"Launches/call", "624"}, {"Calls/s", "100"}}}},
    };
    auto& node = config.nodes.front();
    const auto populate = [&](U64 count) {
        Sakura::NodeTree::Rows rows{{.label = "receiver:ldpc"}};
        for (U64 i = 0; i < count; ++i) {
            rows.push_back({.depth = 1, .label = "kernel_" + std::to_string(i)});
        }
        node.tree.rows = std::make_shared<const Sakura::NodeTree::Rows>(std::move(rows));
    };
    const auto update = [&] { tile.update(config); };
    populate(2);
    REQUIRE(frames.settle(update));
    const auto first = LabelBounds(graph, "kernel_0").center();
    CHECK_FALSE(place.send(Wheel(first.x, first.y, -1.0f)));
    const auto stacks = Find<Sakura::NodeContentStack>(graph);
    REQUIRE(stacks.size() == 1);
    const auto shortHeight = Peek::Frame(*stacks.front()).height;
    populate(16);
    REQUIRE(frames.settle(update));
    const auto bounds = Peek::Frame(*stacks.front());
    CHECK(bounds.height > shortHeight);
    CHECK(bounds.height < screen.height / 2);
    populate(624);
    REQUIRE(frames.settle(update));
    CHECK(Peek::Frame(*stacks.front()) == bounds);
    const auto lists = Direct<Sakura::NodeTree>(*stacks.front());
    REQUIRE(lists.size() == 1);
    const auto scrollers = Direct<Sakura::Scroller>(*lists.front());
    REQUIRE(scrollers.size() == 1);
    const auto list = Peek::Frame(*scrollers.front());
    CHECK(list.width == bounds.width);
    for (const auto* box : Direct<Sakura::Box>(*scrollers.front())) {
        CHECK(std::ranges::none_of(box->config().instances, &Sakura::Box::Instance::visible));
    }
    const auto title = LabelBounds(graph, node.title);
    const auto cost = LabelBounds(graph, "250.0 us");
    const auto calls = LabelBounds(graph, "Calls/s");
    CHECK(cost.bottom() < calls.y);
    CHECK(calls.bottom() < list.y);
    const auto point = list.center();
    REQUIRE(place.send(Wheel(point.x, point.y, -2.0f)));
    REQUIRE(frames.settle(update));
    CHECK(Texts(graph, "kernel_0").empty());
    const auto scrolled = LabelBounds(graph, "kernel_6");
    CHECK(list.contains(scrolled.center()));
    CHECK(LabelBounds(graph, node.title) == title);
    CHECK(LabelBounds(graph, "250.0 us") == cost);
    CHECK(LabelBounds(graph, "Calls/s") == calls);
    CHECK(Peek::Frame(*stacks.front()) == bounds);
    node.readings.back().value = "101";
    REQUIRE(frames.settle(update));
    CHECK(LabelBounds(graph, "kernel_6") == scrolled);
    CHECK(Retains(frames, update));
}

TEST_CASE("Execution keeps its total at the top left and its controls at the lower right at every dock width",
          "[core][sakura][view-components][timing]") {
    const F32 width = GENERATE(280.0f, 360.0f, 448.0f, FlowgraphTiming::Width, 720.0f, 1240.0f);
    const F32 scale = GENERATE(1.0f, 2.0f);
    const Rect screen{0, 0, width * scale, 720.0f * scale};
    Scene scene(screen);
    FlowgraphTiming tile;
    Place place(tile.component(), screen);
    Frames frames(place, screen, scene.context());
    frames.ctx.pixelRatio = scale;
    frames.timeStep = 0.1;
    FlowgraphTiming::Config config{
        .session = 1,
        .cycle = "200.0 us",
        .unit = "per cycle",
        .segments = {{.title = "Compute", .colorKey = "gallery_green"}},
        .nodes = {{.id = "first", .title = "First"}, {.id = "last", .title = "Last"}},
        .links = {{.id = "wire", .from = 0, .to = 1, .label = "50/s"}},
    };
    config.onToggle = [&](const std::string& id) {
        REQUIRE(id == "session");
        if (config.totals.empty()) {
            config.totals = {{"Window", "2.10 s"}, {"Elapsed", "18.02 s"}, {"Work", "1.14 s"}};
        } else {
            config.totals.clear();
        }
    };
    config.onSearchChange = [&](const std::string& value) { config.search = value; };
    U64 copies = 0;
    config.onCopy = [&] { ++copies; };
    const auto update = [&] { tile.update(config); };
    REQUIRE(frames.settle(update));
    auto& root = tile.component();
    const auto editors = Find<Sakura::NodeEditor>(root);
    REQUIRE(editors.size() == 1);
    auto& editor = *editors.front();
    CHECK(Peek::Frame(editor) == screen);
    const auto inputs = Find<Sakura::PillInput>(root);
    const auto zoom = Find<Sakura::PillStepper>(root);
    REQUIRE(inputs.size() == 1);
    REQUIRE(zoom.size() == 1);
    const auto buttons = Find<Sakura::PillIconButton>(root);
    REQUIRE(buttons.size() == 1);
    CHECK(Find<Sakura::PillButton>(root).empty());
    const auto card = [&] {
        Rect bounds;
        for (auto* div : Find<Sakura::Div>(root)) {
            if (Labeled(*div, config.cycle) && Peek::Frame(*div).height > bounds.height) {
                bounds = Peek::Frame(*div);
            }
        }
        return bounds;
    };
    const auto bounds = card();
    const auto input = Peek::Frame(*inputs.front());
    const auto controls = Peek::Frame(*zoom.front());
    const F32 margin = screen.right() - controls.right();
    CHECK(margin > 0.0f);
    CHECK(bounds.x == screen.x + margin);
    CHECK(bounds.y == screen.y + margin);
    CHECK(bounds.right() < screen.right());
    CHECK(bounds.bottom() < LabelBounds(editor, "Compute").y);
    CHECK(screen.bottom() - controls.bottom() == margin);
    CHECK(input.x > screen.x);
    const auto button = Peek::Frame(*buttons.front());
    CHECK(input.right() < button.x);
    CHECK(button.right() < controls.x);
    CHECK(button.y == controls.y);
    CHECK(button.bottom() == controls.bottom());
    CHECK(button.width == Approx(button.height));
    REQUIRE(ClickAt(place, Middle(*buttons.front())));
    CHECK(copies == 1);
    CHECK(input.y == controls.y);
    CHECK(input.bottom() == controls.bottom());
    CHECK(input.y > LabelBounds(editor, "Last").bottom());
    CHECK_FALSE(ShownText(root, config.unit));
    for (const auto& value : {"1.11 ms", "88.88 ms", "9 ns", "200.0 us"}) {
        config.cycle = value;
        REQUIRE(frames.settle(update));
        const auto pill = card();
        const auto reading = LabelBounds(root, config.cycle);
        CHECK(pill.height == bounds.height);
        CHECK(reading.x > pill.x);
        CHECK(reading.center().x == Approx(pill.center().x).margin(scale));
    }
    CHECK(card() == bounds);
    const auto reading = LabelBounds(root, config.cycle);
    CHECK_FALSE(Labeled(root, "Window"));
    const auto first = LabelBounds(editor, "First");
    REQUIRE(ClickAt(place, bounds.center()));
    frames.run(update);
    frames.run(update);
    const auto opening = card();
    REQUIRE(frames.settle(update));
    REQUIRE(ShownText(root, "Window"));
    CHECK(ShownText(root, "2.10 s"));
    const auto open = card();
    CHECK(open.x == bounds.x);
    CHECK(open.y == bounds.y);
    CHECK(open.width > bounds.width);
    CHECK(open.right() < screen.right());
    CHECK(open.height > bounds.height);
    CHECK(opening.width > bounds.width);
    CHECK(opening.width < open.width);
    CHECK(opening.height > bounds.height);
    CHECK(opening.height < open.height);
    CHECK(LabelBounds(root, config.cycle).x == Approx(reading.x).margin(1.0f));
    CHECK(LabelBounds(root, config.unit).x > LabelBounds(root, config.cycle).right());
    CHECK(LabelBounds(root, "Window").x == Approx(LabelBounds(root, config.cycle).x).margin(1.0f));
    CHECK(LabelBounds(root, "Window").y > LabelBounds(root, config.cycle).bottom());
    CHECK(LabelBounds(root, "Work").y > LabelBounds(root, "Elapsed").bottom());
    CHECK(LabelBounds(root, "2.10 s").right() == Approx(LabelBounds(root, "1.14 s").right()).margin(1.0f));
    CHECK(Peek::Frame(editor) == screen);
    CHECK(LabelBounds(editor, "First") == first);
    REQUIRE(ClickAt(place, bounds.center()));
    REQUIRE(frames.settle(update));
    CHECK_FALSE(Labeled(root, "Window"));

    REQUIRE(ClickAt(place, Middle(*inputs.front())));
    Type(place, "group");
    CHECK(config.search == "group");
    config.matches = {"first", "last"};
    REQUIRE(frames.settle(update));
    CHECK(Find<Sakura::PillButton>(root).empty());
    CHECK(LabelBounds(editor, "First") == first);
    CHECK(Peek::Frame(*inputs.front()) == input);
    CHECK(card() == bounds);
    CHECK(Peek::Frame(*zoom.front()) == controls);
    frames.timeStep = 0.0;
    CHECK(Retains(frames, update));
}

TEST_CASE("Execution keeps the search focused as the dock changes width",
          "[core][sakura][view-components][timing]") {
    const Rect screen{0, 0, 660, 390};
    Scene scene(screen);
    FlowgraphTiming tile;
    Place place(tile.component(), screen);
    Frames frames(place, screen, scene.context());
    FlowgraphTiming::Config config{
        .session = 1,
        .cycle = "10.00 ms",
        .unit = "per cycle",
        .segments = {{.title = "Compute", .colorKey = "gallery_green"}},
        .nodes = {{.id = "first", .title = "First"}},
    };
    config.onSearchChange = [&](const std::string& value) { config.search = value; };
    const auto update = [&] { tile.update(config); };
    REQUIRE(frames.settle(update));
    const auto inputs = Find<Sakura::PillInput>(tile.component());
    REQUIRE(inputs.size() == 1);
    REQUIRE(ClickAt(place, Middle(*inputs.front())));
    Type(place, "fi");
    REQUIRE(frames.settle(update));
    const auto* focused = FocusOwner(place);
    REQUIRE(focused);
    place.move({0, 0, 280, 290});
    REQUIRE(frames.settle(update));
    CHECK(FocusOwner(place) == focused);
    Type(place, "rs");
    CHECK(config.search == "firs");
    place.move(screen);
    REQUIRE(frames.settle(update));
    CHECK(FocusOwner(place) == focused);
    Type(place, "t");
    CHECK(config.search == "first");
}

TEST_CASE("Execution search highlights matches and never moves the camera",
          "[core][sakura][view-components][timing]") {
    const Rect screen{0, 0, 1260, 720};
    Scene scene(screen);
    FlowgraphTiming tile;
    auto& graph = tile.component();
    Place place(graph, screen);
    Frames frames(place, screen, scene.context());
    FlowgraphTiming::Config config{
        .session = 1,
        .segments = {{.title = "Compute", .colorKey = "gallery_green"}},
        .nodes = {{.id = "a", .title = "Source", .expanded = true,
                   .tree = {.rows = std::make_shared<const Sakura::NodeTree::Rows>(Sakura::NodeTree::Rows{{.label = "reader"}})}},
                  {.id = "b", .title = "Filter"}, {.id = "c", .title = "Sink"}},
        .links = {{.id = "a:b", .from = 0, .to = 1, .label = "11/s"},
                  {.id = "b:c", .from = 1, .to = 2, .label = "12/s"}},
    };
    config.onSearchChange = [&](const std::string& value) {
        config.search = value;
        config.nodes[0].tree.matches.clear();
        config.matches.clear();
        if (value == "read") {
            config.nodes[0].tree.matches = {0};
            config.matches = {"a"};
        }
    };
    const auto update = [&] { tile.update(config); };
    REQUIRE(frames.settle(update));
    const auto inputs = Find<Sakura::PillInput>(graph);
    const auto editors = Find<Sakura::NodeEditor>(graph);
    REQUIRE(inputs.size() == 1);
    REQUIRE(editors.size() == 1);
    auto& editor = *editors.front();
    const auto curves = Find<Sakura::Curves>(graph);
    REQUIRE_FALSE(curves.empty());
    const auto& links = curves.front()->config();
    REQUIRE(links.instances.size() == 2);
    const auto wire = links.instances[1].color;
    const auto origin = links.origin;
    const auto zoom = editor.zoom();
    const auto source = LabelBounds(graph, "Source");
    const auto sink = LabelBounds(graph, "Sink");
    const auto stage = LabelBounds(graph, "reader");
    const auto color = [&](const std::string& label) {
        const auto labels = Texts(graph, label);
        REQUIRE(labels.size() == 1);
        return labels.front().color;
    };
    const auto titleColor = color("Source");
    const auto stageColor = color("reader");
    REQUIRE(ClickAt(place, Middle(*inputs.front())));
    Type(place, "read");
    REQUIRE(frames.settle(update));
    const auto* focus = FocusOwner(place);
    REQUIRE(focus);
    CHECK(LabelBounds(graph, "Source") == source);
    CHECK(LabelBounds(graph, "Sink") == sink);
    CHECK(LabelBounds(graph, "reader") == stage);
    CHECK(color("Source") == titleColor);
    CHECK(color("reader") == frames.ctx.color("banner_info_text"));
    CHECK(links.instances[0].color == wire);
    CHECK(links.instances[1].color.a < wire.a);
    CHECK(color("12/s").a < color("11/s").a);
    config.matches = {"a", "c"};
    REQUIRE(frames.settle(update));
    CHECK(LabelBounds(graph, "Sink") == sink);
    CHECK(links.origin == origin);
    CHECK(links.instances[1].color == wire);
    CHECK(editor.zoom() == zoom);
    CHECK(FocusOwner(place) == focus);
    Tap(place, KeyCode::Enter);
    REQUIRE(frames.settle(update));
    CHECK(config.search == "read");
    CHECK(links.origin == origin);
    ClickFocus(place, std::nullopt);
    REQUIRE(frames.settle(update));
    REQUIRE(ClickAt(place, Middle(*inputs.front())));
    Type(place, "x");
    REQUIRE(frames.settle(update));
    CHECK(config.matches.empty());
    CHECK(links.origin == origin);
    REQUIRE(Tap(place, KeyCode::Escape));
    REQUIRE(frames.settle(update));
    CHECK(config.search.empty());
    CHECK(color("Source") == titleColor);
    CHECK(color("reader") == stageColor);
    CHECK(links.instances[1].color == wire);
    CHECK(links.origin == origin);
    CHECK(editor.zoom() == zoom);
    config.onSearchChange("read");
    REQUIRE(frames.settle(update));
    ClickFocus(place, LabelBounds(graph, "Source").center());
    REQUIRE(FocusOwner(place) == &editor);
    REQUIRE(Tap(place, KeyCode::Escape));
    REQUIRE(frames.settle(update));
    CHECK(config.search.empty());
    CHECK(links.origin == origin);
    CHECK(Retains(frames, update));
}

TEST_CASE("Execution keeps session readings accessible above the controls in a short dock",
          "[core][sakura][view-components][timing]") {
    const Rect screen{0, 0, 280, 240};
    Scene scene(screen);
    FlowgraphTiming tile;
    Place place(tile.component(), screen);
    Frames frames(place, screen, scene.context());
    frames.timeStep = 0.1;
    FlowgraphTiming::Config config{
        .session = 1,
        .cycle = "10.00 ms",
        .unit = "per cycle",
        .segments = {{.title = "Compute", .colorKey = "gallery_green"}},
        .nodes = {{.id = "first", .title = "First"}},
        .totals = {{"Window", "2.10 s"}, {"Elapsed", "18.02 s"}, {"Work", "1.14 s"},
                   {"Cycles", "100"}, {"Calls", "300"}, {"Skipped", "50"},
                   {"Settled", "0"}, {"Launches", "200"}, {"Saved", "100"}},
    };
    const auto update = [&] { tile.update(config); };
    REQUIRE(frames.settle(update));
    auto& root = tile.component();
    const auto inputs = Find<Sakura::PillInput>(root);
    REQUIRE(inputs.size() == 1);
    const auto input = Peek::Frame(*inputs.front());
    const auto window = LabelBounds(root, "Window");
    CHECK(window.y > LabelBounds(root, config.cycle).bottom());
    const auto first = LabelBounds(root, "First");
    const auto point = window.center();
    REQUIRE(place.send(Wheel(point.x, point.y, -4.0f)));
    REQUIRE(frames.settle(update));
    CHECK(LabelBounds(root, "Window").y < window.y);
    CHECK(LabelBounds(root, "Saved").bottom() < input.y);
    CHECK(LabelBounds(root, "First") == first);
    CHECK(Peek::Frame(*inputs.front()) == input);
}

TEST_CASE("Execution explains a wire in its popover and stays quiet on hover",
          "[core][sakura][view-components][timing]") {
    const Rect screen{0, 0, FlowgraphTiming::Width, 800};
    Scene scene(screen);
    FlowgraphTiming tile;
    LayerSlot slot;
    slot.hold(tile.component(), screen);
    LayerHost host({&slot});
    Frames frames(host, screen, scene.context());
    frames.timeStep = 0.1;
    frames.ctx.hoverDelay = 0.25f;
    std::string selected;
    std::string accepted = "419";
    U64 requests = 0;
    FlowgraphTiming::Config config{
        .session = 1,
        .segments = {{.title = "Compute", .colorKey = "gallery_blue"},
                     {.title = "Worker  CPU  /  Buffered", .colorKey = "gallery_blue"}},
        .nodes = {{.id = "a", .title = "Source"}, {.id = "b", .segment = 1, .title = "Transport"}},
        .links = {{.id = "packets", .from = 0, .to = 1, .label = "7/s", .icon = ICON_LC_TIMER,
                   .note = "The worker accepts buffered inputs from another thread.",
                   .readings = [&] {
                       ++requests;
                       return std::vector<FlowgraphTiming::Reading>{{"Accepted", accepted}};
                   }}},
        .onToggle = [&](const std::string& id) { selected = id; },
    };
    const auto update = [&] { tile.update(config); };
    const auto linger = [&] {
        for (U64 i = 0; i < 6; ++i) {
            frames.run(update);
        }
    };
    REQUIRE(frames.settle(update));
    auto& link = config.links.front();
    const auto icon = LabelBounds(tile.component(), link.icon);
    const auto rate = LabelBounds(tile.component(), link.label);
    CHECK(icon.right() < rate.x);
    CHECK(Texts(tile.component(), link.icon).front().color == frames.ctx.color("banner_warning_text"));
    CHECK(Texts(tile.component(), link.label).front().color == frames.ctx.color("pill_text"));
    const auto x = icon.x + icon.width / 2;
    const auto y = icon.y + icon.height / 2;
    Hover(host, frames, x, y);
    linger();
    CHECK_FALSE(ShownText(host, link.note));
    CHECK(Retains(frames, update));
    CHECK(requests == 0);
    CHECK(host.click(x, y));
    linger();
    CHECK(selected.empty());
    REQUIRE(ShownText(host, "419"));
    const auto* explanation = ShownText(host, link.note);
    REQUIRE(explanation);
    CHECK(Peek::Frame(*explanation).y > LabelBounds(host, "419").y);
    link.label = "9/s";
    accepted = "420";
    REQUIRE(frames.settle(update));
    REQUIRE(ShownText(host, "420"));
    CHECK(ShownText(host, link.note) == explanation);
    CHECK_FALSE(Texts(tile.component(), link.label).empty());
    const auto previous = link.note;
    link.note = "The receiver read no data during this window.";
    REQUIRE(frames.settle(update));
    CHECK_FALSE(ShownText(host, previous));
    CHECK(ShownText(host, link.note));
    CHECK(Retains(frames, update));
    const auto badgePopup = LabelBounds(host, "420");
    CHECK(badgePopup.y > rate.bottom());
    Hover(host, frames, screen.width - 1, y);
    CHECK(host.click(screen.width - 1, y));
    REQUIRE(frames.settle(update));
    CHECK_FALSE(ShownText(host, link.note));
    CHECK_FALSE(ShownText(host, "420"));

    const auto wire = Middle(tile.component()).x;
    const auto title = LabelBounds(tile.component(), config.segments.back().title);
    Hover(host, frames, wire, title.y + title.height / 2);
    linger();
    CHECK_FALSE(ShownText(host, link.note));
    const F32 above = icon.y - 6.0f;
    Hover(host, frames, wire, above);
    linger();
    CHECK_FALSE(ShownText(host, link.note));
    REQUIRE(host.click(wire, above));
    REQUIRE(frames.settle(update));
    REQUIRE(ShownText(host, "420"));
    const auto current = link.note;
    SECTION("The wire goes away") {
        config.links.clear();
    }
    SECTION("A new session starts") {
        ++config.session;
    }
    REQUIRE(frames.settle(update));
    CHECK_FALSE(ShownText(host, current));
    CHECK_FALSE(ShownText(host, "420"));
}

TEST_CASE("Execution pans from a stage and keeps its nodes in place across live samples",
          "[core][sakura][view-components][timing]") {
    Scene scene;
    FlowgraphTiming tile;
    const Rect screen{0, 0, 1200, 820};
    LayerSlot slot;
    slot.hold(tile.component(), screen);
    LayerHost place({&slot});
    Frames frames(place, screen, scene.context());
    FlowgraphTiming::Config config{
        .session = 1,
        .segments = {{.title = "Compute", .colorKey = "gallery_coral"},
                     {.title = "Buffered", .colorKey = "gallery_blue"}},
        .nodes = {{.id = "b", .title = "FFT", .value = "650.0 us"},
                  {.id = "a", .title = "Source", .value = "250.0 us"},
                  {.id = "c", .segment = 1, .title = "Buffer", .value = "100.0 us"}},
        .links = {{.id = "edge", .from = 1, .to = 0}, {.id = "cross", .from = 0, .to = 2}},
        .onToggle = [](const std::string&) {},
    };
    const auto update = [&] { tile.update(config); };
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));
    const auto editors = Find<Sakura::NodeEditor>(tile.component());
    REQUIRE(editors.size() == 1);
    auto& graph = *editors.front();
    const auto position = [&](const std::string& name) {
        const auto rect = LabelBounds(graph, name);
        return Extent2D<F32>{rect.x + rect.width / 2, rect.y + rect.height / 2};
    };
    const auto source = position("Source");
    const auto fft = position("FFT");
    CHECK(source.y > fft.y);
    CHECK(position("Buffer").y > source.y);
    CHECK(Find<Sakura::NodeContentStack>(graph).size() == 3);
    const auto buffer = position("Buffer");
    REQUIRE(place.send(Mouse(MouseEventType::Click, fft.x, fft.y)));
    frames.run(update);
    REQUIRE(place.send(Mouse(MouseEventType::Move, fft.x + 40, fft.y + 18)));
    frames.run(update);
    REQUIRE(place.send(Mouse(MouseEventType::Release, fft.x + 40, fft.y + 18)));
    config.nodes[0].value = "640.0 us";
    REQUIRE(frames.settle(update));
    CHECK(position("Source").x == Approx(source.x + 40).margin(1.0f));
    CHECK(position("FFT").y == Approx(fft.y + 18).margin(1.0f));
    CHECK(position("Buffer").x == Approx(buffer.x + 40).margin(1.0f));
    CHECK(position("Buffer").y == Approx(buffer.y + 18).margin(1.0f));
    CHECK(Texts(graph, "640.0 us").size() == 1);
    auto zoom = Mouse(MouseEventType::Zoom, fft.x, fft.y);
    zoom.zoom = 1.2f;
    REQUIRE(place.send(zoom));
    REQUIRE(frames.settle(update));
    CHECK(graph.zoom() == Approx(1.2f));
    config.search = "buffer";
    config.matches = {"c"};
    slot.hold(graph, {0, 0, 280, 580});
    REQUIRE(frames.settle(update));
    CHECK(graph.zoom() == Approx(1.2f));
    config.search = "source";
    config.matches = {"a"};
    REQUIRE(frames.settle(update));
    CHECK(graph.zoom() == Approx(1.2f));
    CHECK(Retains(frames, update));
    ++config.session;
    config.search.clear();
    config.matches.clear();
    slot.hold(graph, {0, 0, FlowgraphTiming::Width, screen.height});
    REQUIRE(frames.settle(update));
    CHECK(graph.zoom() == Approx(1.0f));
    CHECK(position("Source").x == Approx(position("FFT").x).margin(20.0f));
    CHECK(position("Source").y > position("FFT").y);
    slot.hold(graph, {0, 0, FlowgraphTiming::Width, 480.0f});
    REQUIRE(frames.settle(update));
    CHECK(position("Buffer").y < 480.0f);
    CHECK(Retains(frames, update));
}

TEST_CASE("Execution stacks stages in run order and fills columns only when the dock is wide",
          "[core][sakura][view-components][timing]") {
    const bool wide = GENERATE(false, true);
    const Rect screen{0, 0, wide ? 1240.0f : 480.0f, 720};
    Scene scene(screen);
    FlowgraphTiming tile;
    auto& graph = tile.component();
    Place place(graph, screen);
    Frames frames(place, screen, scene.context());
    FlowgraphTiming::Config config{
        .session = 1,
        .segments = {{.title = "CPU", .colorKey = "gallery_blue"}, {.title = "CUDA", .colorKey = "gallery_green"}},
    };
    constexpr U64 count = 14;
    for (U64 i = 0; i < count; ++i) {
        config.nodes.push_back({.id = std::to_string(i), .segment = i / (count / 2), .title = "stage " + std::to_string(i),
                                .value = "1 us"});
        if (i) {
            config.links.push_back({.id = "link " + std::to_string(i), .from = i - 1, .to = i});
        }
    }
    const auto update = [&] { tile.update(config); };
    REQUIRE(frames.settle(update));
    const auto title = [&](U64 index) { return LabelBounds(graph, config.nodes[index].title); };
    for (U64 i = 1; i < count; ++i) {
        const bool wraps = wide && i == count / 2;
        CHECK((title(i).y > title(i - 1).bottom()) == !wraps);
        CHECK((title(i).x > title(i - 1).right()) == wraps);
    }
    const auto first = title(0);
    const auto third = title(2);
    const auto other = title(count / 2);
    const auto editors = Find<Sakura::NodeEditor>(graph);
    REQUIRE(editors.size() == 1);
    editors.front()->stopFraming();
    config.nodes[1].expanded = true;
    config.nodes[1].readings = {{"Per call", "2 us"}, {"Peak", "3 us"}};
    REQUIRE(frames.settle(update));
    CHECK(title(0) == first);
    CHECK(title(2).y > third.y);
    CHECK(title(2).y > LabelBounds(graph, "Peak").bottom());
    CHECK((title(count / 2) == other) == wide);
    config.nodes[1].expanded = false;
    config.nodes[1].readings.clear();
    REQUIRE(frames.settle(update));
    CHECK(title(2) == third);
    config.links[1].icon = ICON_LC_SKIP_FORWARD;
    config.links[1].label = "290/s";
    REQUIRE(frames.settle(update));
    const auto spaced = title(2);
    CHECK(title(1).y - first.y == Approx(third.y - title(1).y).margin(1.0f));
    CHECK(spaced.y > third.y);
    CHECK(LabelBounds(graph, "290/s").y > title(1).bottom());
    CHECK(LabelBounds(graph, "290/s").bottom() < spaced.y);
    config.links[1].icon.clear();
    config.links[1].label.clear();
    REQUIRE(frames.settle(update));
    CHECK(title(2) == spaced);
    CHECK(Retains(frames, update));
}

TEST_CASE("Execution keeps a transfer badge clear of an expanded stage in a narrow dock",
          "[core][sakura][view-components][timing]") {
    Scene scene;
    FlowgraphTiming tile;
    const Rect screen{0, 0, 280, 710};
    LayerSlot slot;
    slot.hold(tile.component(), screen);
    LayerHost place({&slot});
    Frames frames(place, screen, scene.context());
    std::string selected;
    FlowgraphTiming::Config config{
        .session = 1,
        .segments = {{.title = "Compute", .colorKey = "gallery_coral"}, {.title = "CPU", .colorKey = "gallery_blue"}},
        .nodes = {{.id = "a", .title = "Source", .value = "2 us"}, {.id = "b", .segment = 1, .title = "Sink"}},
        .links = {{.id = "a:b", .from = 0, .to = 1, .label = "320/s"}},
        .onToggle = [&](const std::string& id) { selected = id; },
    };
    const auto update = [&] { tile.update(config); };
    REQUIRE(frames.settle(update));
    auto& graph = tile.component();
    REQUIRE(ClickAt(place, LabelBounds(graph, ICON_FA_CHEVRON_RIGHT).center()));
    REQUIRE(selected == "a");
    config.nodes[0].expanded = true;
    config.nodes[0].readings = {{"Per call", "1 s"}, {"Peak", "55 us"}, {"Calls/s", "853"}, {"Last seen", "3 s"}};
    REQUIRE(frames.settle(update));
    const auto* total = ShownText(graph, "3 s");
    REQUIRE(total);
    const auto badge = LabelBounds(graph, config.links.front().label);
    CHECK(badge.y > Peek::Frame(*total).bottom());
    CHECK(badge.bottom() < LabelBounds(graph, "CPU").y);
    CHECK(Retains(frames, update));
}

TEST_CASE("Execution routes independent sources around intervening nodes in a narrow dock",
          "[core][sakura][view-components][timing]") {
    Scene scene;
    FlowgraphTiming tile;
    const Rect screen{0, 0, 280, 800};
    LayerSlot slot;
    slot.hold(tile.component(), screen);
    LayerHost place({&slot});
    Frames frames(place, screen, scene.context());
    FlowgraphTiming::Config config{
        .session = 1,
        .segments = {{.title = "Compute", .colorKey = "gallery_coral"}},
        .nodes = {{.id = "a", .title = "Source"}, {.id = "b", .title = "Noise"},
                  {.id = "c", .title = "Window", .settled = true}, {.id = "d", .title = "Mix"}},
        .links = {{.id = "a:d", .from = 0, .to = 3, .label = "38/s"},
                  {.id = "b:d", .from = 1, .to = 3, .label = "30/s"},
                  {.id = "c:d", .from = 2, .to = 3, .icon = ICON_LC_SNOWFLAKE}},
    };
    const auto update = [&] { tile.update(config); };
    REQUIRE(frames.settle(update));
    const auto curves = Find<Sakura::Curves>(tile.component());
    REQUIRE_FALSE(curves.empty());
    const auto& wires = curves.front()->config().instances;
    REQUIRE(wires.size() == 3);
    CHECK(wires[0].p1.x < wires[0].p0.x);
    CHECK(wires[1].p1.x > wires[1].p0.x);
    CHECK(wires[2].p0.x == wires[2].p3.x);
    CHECK(wires[2].p1.y > wires[2].p0.y);
    for (U64 i = 0; i < wires.size(); ++i) {
        const auto& wire = wires[i];
        const auto& links = curves.front()->config();
        const auto path = Sakura::Polyline::Bezier(wire.p0, wire.p1, wire.p2, wire.p3, 2);
        REQUIRE(path.size() == 3);
        const auto& link = config.links[i];
        const auto rect = LabelBounds(tile.component(), link.icon.empty() ? link.label : link.icon);
        CHECK(rect.x >= 0);
        CHECK(rect.right() <= screen.width);
        CHECK(rect.x + rect.width / 2 == Approx(links.origin.x + path[1].x * links.scale).margin(1.0f));
        CHECK(rect.y + rect.height / 2 == Approx(links.origin.y + path[1].y * links.scale).margin(1.0f));
        if (wire.p1.x < wire.p0.x) {
            CHECK(rect.right() < links.origin.x + wire.p0.x * links.scale);
        } else if (wire.p1.x > wire.p0.x) {
            CHECK(rect.x > links.origin.x + wire.p0.x * links.scale);
        }
    }
    CHECK(Retains(frames, update));
}

TEST_CASE("Scheduled prompt rows keep a held cancel press on their own prompt when the order changes",
          "[core][sakura][view-components]") {
    Scene scene;
    AgentChatSchedule schedule;
    std::vector<U64> cancelled;
    std::vector<AgentChatSchedule::Prompt> prompts = {
        {.id = 1, .text = "read the power", .timing = "Runs in 1s", .repeats = true},
        {.id = 2, .text = "check the spectrum", .timing = "Runs in 5s"},
    };
    const auto update = [&] {
        schedule.update({.prompts = prompts, .onCancel = [&](U64 id) { cancelled.push_back(id); }});
    };
    update();
    Place place(schedule.component(), {20.0f, 20.0f, 360.0f, 120.0f});
    Frames frames(place, kScreen, scene.context());
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));

    const auto first = [&] {
        const auto buttons = Find<CardButton>(schedule.component());
        REQUIRE(!buttons.empty());
        return Middle(**std::min_element(buttons.begin(), buttons.end(), [](const auto* a, const auto* b) {
            return Peek::Frame(*a).y < Peek::Frame(*b).y;
        }));
    };
    const auto point = first();
    place.send(Mouse(MouseEventType::Click, point.x, point.y));
    std::swap(prompts[0], prompts[1]);
    frames.run(update);
    place.send(Mouse(MouseEventType::Release, point.x, point.y));
    CHECK(cancelled.empty());

    REQUIRE(frames.settle(update));
    place.send(Mouse(MouseEventType::Click, point.x, point.y));
    prompts.erase(prompts.begin());
    frames.run(update);
    place.send(Mouse(MouseEventType::Release, point.x, point.y));
    CHECK(cancelled.empty());

    REQUIRE(frames.settle(update));
    CHECK(ClickAt(place, first()));
    CHECK(cancelled == std::vector<U64>{1});
}

TEST_CASE("Scheduled prompt lists stop growing at their height limit and scroll to the last row",
          "[core][sakura][view-components]") {
    Scene scene;
    AgentChatSchedule schedule;
    std::vector<AgentChatSchedule::Prompt> prompts;
    for (U64 id = 1; id <= 8; ++id) {
        prompts.push_back({.id = id, .text = "check the spectrum", .timing = "Runs in 5s"});
    }
    std::vector<U64> cancelled;
    const auto update = [&] {
        schedule.update({.prompts = prompts, .onCancel = [&](U64 id) { cancelled.push_back(id); }});
    };
    update();
    {
        Host host(schedule.component());
        CHECK(host.measureOf(scene.ctx, {360.0f, kInfinite}).y ==
              AgentChatSchedule::MaxListHeight + 2.0f * Sakura::Spacing::Small);
    }

    const Rect bounds = {20.0f, 20.0f, 360.0f, 120.0f};
    Place place(schedule.component(), bounds);
    Frames frames(place, kScreen, scene.context());
    REQUIRE(frames.settle(update));
    const auto buttons = Find<CardButton>(schedule.component());
    REQUIRE(!buttons.empty());
    const F32 x = Middle(*buttons.front()).x;
    for (U64 i = 0; i < 20; ++i) {
        place.send(Wheel(x, bounds.y + 60.0f, -5.0f));
        frames.run(update);
    }
    REQUIRE(frames.settle(update, 200));

    CHECK(ClickAt(place, {x, bounds.bottom() - Sakura::Spacing::Small - AgentChatSchedule::CancelSize * 0.5f}));
    CHECK(cancelled == std::vector<U64>{8});
}
