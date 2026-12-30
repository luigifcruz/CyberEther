#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fonts.hh"
#include "component_harness.hh"

#include <jetstream/render/sakura/clipboard.hh>
#include <jetstream/render/sakura/components/assistant_pill.hh>
#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/button.hh>
#include <jetstream/render/sakura/components/code_editor.hh>
#include <jetstream/render/sakura/components/combo.hh>
#include <jetstream/render/sakura/components/progress_bar.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/pill_button.hh>
#include <jetstream/render/sakura/components/qr_code.hh>
#include <jetstream/render/sakura/components/spinner.hh>
#include <jetstream/render/sakura/components/polyline.hh>
#include <jetstream/render/sakura/components/status_bar.hh>
#include <jetstream/render/sakura/components/table.hh>
#include <jetstream/render/sakura/components/text.hh>
#include <jetstream/render/sakura/components/text_grid.hh>
#include <jetstream/render/sakura/components/text_input.hh>
#include <jetstream/render/sakura/components/text_view.hh>
#include <jetstream/render/sakura/typography.hh>
#include <jetstream/render/tools/icons_lucide.hh>

#include "compositor/default/views/plugin_details.hh"
#include "harness.hh"
#include "scene.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace Jetstream;
using namespace SakuraTest;

namespace {


Extent2D<F32> TextSize(const Sakura::Context& ctx, Sakura::Text::Config config,
                       Extent2D<F32> available = {kInfinite, kInfinite}) {
    Sakura::Text text;
    text.update(std::move(config));
    Host host(text);
    return host.measureOf(ctx, available);
}

F32 TextWidth(const Sakura::Context& ctx, const std::string& str) {
    return TextSize(ctx, {.str = str}).x;
}

struct Pair : Sakura::Component {
    Pair(Sakura::Component& first, Sakura::Component& second) : first(first), second(second) {
        addChild(first);
        addChild(second);
    }

    void place(const Sakura::Context& ctx, Rect bounds) {
        layoutRoot(ctx, bounds);
        Sakura::Access::settleFocus(*this);
    }

    bool send(const MouseEvent& event) {
        return mouseEventChildren(event);
    }

    bool click(F32 x, F32 y) {
        const bool pressed = send(Mouse(MouseEventType::Click, x, y));
        send(Mouse(MouseEventType::Release, x, y));
        return pressed;
    }

 protected:
    void layout(const Sakura::Context& ctx) override {
        const Rect bounds = frame();
        layoutChild(ctx, first, {bounds.x, bounds.y, bounds.width, kRowHeight});
        layoutChild(ctx, second, {bounds.x, bounds.y + kRowStride, bounds.width, kRowHeight});
    }

 private:
    static constexpr F32 kRowHeight = 25.0f;
    static constexpr F32 kRowStride = 40.0f;

    Sakura::Component& first;
    Sakura::Component& second;
};

}  // namespace

TEST_CASE("Buttons click on press and release inside", "[core][sakura][controls]") {
    const Scene scene;
    U64 clicked = 0;
    Sakura::Button button;
    button.update({.str = "Run", .onClick = [&] { ++clicked; }});
    Host host(button);
    host.place(scene.ctx, {10.0f, 10.0f, 100.0f, 30.0f});

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 20.0f)));
    CHECK(clicked == 0);
    CHECK(host.send(Mouse(MouseEventType::Release, 60.0f, 25.0f)));
    CHECK(clicked == 1);

    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 60.0f, 25.0f)));
    CHECK(clicked == 1);
}

TEST_CASE("Buttons do not click when released outside", "[core][sakura][controls]") {
    const Scene scene;
    U64 clicked = 0;
    Sakura::Button button;
    button.update({.str = "Run", .onClick = [&] { ++clicked; }});
    Host host(button);
    host.place(scene.ctx, {10.0f, 10.0f, 100.0f, 30.0f});

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 20.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, 300.0f, 300.0f)));
    CHECK(clicked == 0);

    CHECK_FALSE(host.send(Mouse(MouseEventType::Click, 50.0f, 20.0f, MouseButton::Right)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 50.0f, 20.0f, MouseButton::Right)));
    CHECK(clicked == 0);
}

TEST_CASE("Disabled buttons ignore clicks", "[core][sakura][controls]") {
    const Scene scene;
    U64 clicked = 0;
    Sakura::Button button;
    button.update({.str = "Run", .disabled = true, .onClick = [&] { ++clicked; }});
    Host host(button);
    host.place(scene.ctx, {10.0f, 10.0f, 100.0f, 30.0f});

    CHECK_FALSE(host.click(50.0f, 20.0f));
    CHECK(clicked == 0);

    button.update({.str = "Run", .onClick = [&] { ++clicked; }});
    CHECK(host.click(50.0f, 20.0f));
    CHECK(clicked == 1);
}

TEST_CASE("Buttons route double clicks to onDoubleClick instead of onClick",
          "[core][sakura][controls]") {
    const Scene scene;
    U64 clicked = 0;
    U64 doubled = 0;
    Sakura::Button button;
    button.update({.str = "Open", .onClick = [&] { ++clicked; }, .onDoubleClick = [&] { ++doubled; }});
    Host host(button);
    host.place(scene.ctx, {10.0f, 10.0f, 100.0f, 30.0f});

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 20.0f, MouseButton::Left, 2)));
    CHECK(doubled == 1);
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 50.0f, 20.0f)));
    CHECK(clicked == 0);

    Sakura::Button single;
    single.update({.str = "Open", .onClick = [&] { ++clicked; }});
    Host other(single);
    other.place(scene.ctx, {10.0f, 10.0f, 100.0f, 30.0f});
    CHECK(other.send(Mouse(MouseEventType::Click, 50.0f, 20.0f, MouseButton::Left, 2)));
    CHECK(other.send(Mouse(MouseEventType::Release, 50.0f, 20.0f)));
    CHECK(clicked == 1);
}

TEST_CASE("Button measure wraps the label in padding unless a size is given",
          "[core][sakura][controls]") {
    Scene scene;
    const F32 label = TextWidth(scene.ctx, "Connect");
    REQUIRE(label > 0.0f);

    const auto measure = [&](Sakura::Button::Config config, Extent2D<F32> available = {500.0f, 500.0f}) {
        Sakura::Button button;
        config.str = "Connect";
        button.update(std::move(config));
        Host host(button);
        return host.measureOf(scene.ctx, available);
    };

    CHECK(measure({}) == Extent2D<F32>{label + 24.0f, 25.0f});
    CHECK(measure({.padding = Extent2D<F32>{4.0f, 2.0f}}) == Extent2D<F32>{label + 8.0f, 19.0f});
    CHECK(measure({.variant = Sakura::Button::Variant::Text}) == Extent2D<F32>{label, 15.0f});
    CHECK(measure({.size = {120.0f, 40.0f}}) == Extent2D<F32>{120.0f, 40.0f});
    CHECK(measure({.size = {Sakura::Fill, 0.0f}}, {300.0f, 500.0f}) == Extent2D<F32>{300.0f, 25.0f});
    CHECK(measure({.size = {Sakura::Fill, 0.0f}}, {kInfinite, 500.0f}) == Extent2D<F32>{label + 24.0f, 25.0f});

    scene.ctx.pixelRatio = 2.0f;
    const F32 doubled = TextWidth(scene.ctx, "Connect");
    CHECK(measure({}) == Extent2D<F32>{doubled + 48.0f, 50.0f});
    CHECK(measure({.size = {120.0f, 40.0f}}) == Extent2D<F32>{240.0f, 80.0f});
}

TEST_CASE("Button background insets scale without shrinking the click target", "[core][sakura][controls]") {
    Scene scene;
    scene.ctx.pixelRatio = 2.0f;
    Sakura::Button button;
    bool clicked = false;
    button.update({.str = "Copy", .backgroundInset = 1.5f, .onClick = [&] { clicked = true; }});
    Host host(button);
    host.place(scene.ctx, {10.0f, 20.0f, 100.0f, 50.0f});

    const auto& surface = Direct<Sakura::Box>(button).at(0)->config().instances.at(0);
    CHECK(surface.rect == Rect{13.0f, 23.0f, 94.0f, 44.0f});
    CHECK(host.click(11.0f, 21.0f));
    CHECK(clicked);
}

TEST_CASE("Squeezed buttons clip their caption and disabled buttons fade it", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::Button button;
    button.update({.str = "A caption far wider than the button"});
    Host host(button);
    host.place(scene.ctx, {0.0f, 0.0f, 40.0f, 25.0f});

    std::vector<DrawnLeaf> drawn;
    CollectDrawn(button, drawn);
    const auto caption = std::find_if(drawn.begin(), drawn.end(), [](const DrawnLeaf& leaf) {
        return std::holds_alternative<Sakura::Label::Config>(leaf.config);
    });
    REQUIRE(caption != drawn.end());
    REQUIRE(caption->clip.has_value());
    CHECK(caption->clip->right() <= 40.0f);

    CHECK(Find<Sakura::Text>(button).at(0)->config().opacity == 1.0f);
    button.update({.str = "Open", .disabled = true});
    CHECK(Find<Sakura::Text>(button).at(0)->config().opacity == 0.6f);
    button.update({.str = "Open", .variant = Sakura::Button::Variant::Text, .disabled = true});
    CHECK(Find<Sakura::Text>(button).at(0)->config().opacity == 1.0f);
}

TEST_CASE("The status menu and console remain usable alongside a long diagnostic", "[core][sakura][controls]") {
    Scene scene;
    auto ctx = scene.context();
    ctx.pixelRatio = 2.0f;
    Sakura::StatusBar bar;
    bool toggled = false;
    bar.update({
        .status = "Line 2:3: Unknown form. Check the kernel before submitting again.",
        .tone = Sakura::StatusTone::Error,
        .toggleText = "Console",
        .menuText = "Templates",
        .menuOptions = {"Gain"},
        .fontSize = Sakura::Typography::FontSize * ctx.pixelRatio,
        .onToggle = [&] { toggled = true; },
    });
    LayerSlot slot;
    slot.hold(bar, {0.0f, 300.0f, 760.0f, 56.0f});
    LayerHost host({&slot});
    host.place(ctx, kScreen);
    const auto& message = Find<Sakura::Label>(bar).at(0)->config().instances.at(0);
    REQUIRE(message.visible);
    CHECK(message.str.starts_with("Line 2:3:"));
    CHECK(message.str.ends_with("..."));
    CHECK(message.color == ctx.color("callout_error"));
    CHECK(Texts(bar, ICON_LC_CIRCLE_ALERT).at(0).color == message.color);
    CHECK(Texts(bar, ICON_LC_CHEVRON_UP).size() == 2);
    const auto console = Texts(bar, "Console").at(0).rect;
    const auto menu = Texts(bar, "Templates").at(0).rect;
    CHECK(message.rect.right() < console.x);
    CHECK(console.right() < menu.x);
    REQUIRE(host.click(console.x, console.y));
    CHECK(toggled);
    CHECK(Texts(host.popups, "Gain").empty());

    slot.hold(bar, {0.0f, 300.0f, 460.0f, 56.0f});
    host.place(ctx, kScreen);
    CHECK(Texts(bar, "Templates").empty());
    CHECK(Texts(bar, "Console").size() == 1);
    CHECK(Texts(bar, ICON_LC_LAYOUT_TEMPLATE).size() == 1);

    slot.hold(bar, {0.0f, 300.0f, 320.0f, 56.0f});
    host.place(ctx, kScreen);
    CHECK(Texts(bar, "Console").empty());
    CHECK(Texts(bar, "Templates").empty());
    const auto terminal = Texts(bar, ICON_LC_SQUARE_TERMINAL).at(0).rect;
    const auto templates = Texts(bar, ICON_LC_LAYOUT_TEMPLATE).at(0).rect;
    const auto& compact = Find<Sakura::Label>(bar).at(0)->config().instances.at(0);
    REQUIRE(compact.visible);
    CHECK(compact.str.starts_with("Line"));
    CHECK(compact.rect.right() < terminal.x);
    CHECK(terminal.right() < templates.x);
    toggled = false;
    REQUIRE(host.click(terminal.x + terminal.width * 0.5f, terminal.y + terminal.height * 0.5f));
    CHECK(toggled);
    REQUIRE(host.click(templates.x + templates.width * 0.5f, templates.y + templates.height * 0.5f));
    host.place(ctx, kScreen);
    CHECK(Texts(host.popups, "Gain").size() == 1);
}

TEST_CASE("A narrowed status bar keeps the console accessible before hiding the message", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::StatusBar bar;
    const std::string status = "Invalid YAML. Fix the document before applying changes.";
    bar.update({.id = "status", .status = status, .toggleText = "Console", .onToggle = [] {}});
    Host host(bar);
    host.place(scene.ctx, {0.0f, 0.0f, 200.0f, 28.0f});

    const auto& message = Find<Sakura::Label>(bar).at(0)->config().instances.at(0);
    CHECK(message.str != status);
    CHECK(message.str.ends_with("..."));

    host.place(scene.ctx, {0.0f, 0.0f, 90.0f, 28.0f});
    CHECK(Texts(bar, "Console").empty());
    CHECK(Find<Sakura::Label>(bar).at(0)->config().instances.at(0).visible);

    host.place(scene.ctx, {0.0f, 0.0f, 54.0f, 28.0f});
    CHECK_FALSE(Find<Sakura::Label>(bar).at(0)->config().instances.at(0).visible);
    CHECK(Texts(bar, ICON_LC_SQUARE_TERMINAL).size() == 1);
}

TEST_CASE("Console header actions copy the full output and restore the split", "[core][sakura][controls][code-editor]") {
    Scene scene;
    const auto ctx = scene.context();
    Sakura::CodeEditor editor;
    const std::string line(120, 'x');
    Sakura::CodeEditor::Config config{
        .value = "print('hello')",
        .consoleOutput = {line, "  indented", "", "done"},
        .consoleVisible = true,
    };
    editor.update(config);
    Host host(editor);
    const auto layout = [&] { host.place(ctx, {10.0f, 20.0f, 320.0f, 300.0f}); };
    layout();
    const auto toggle = Texts(editor, "Console").at(0).rect.center();
    REQUIRE(host.click(toggle.x, toggle.y));
    layout();
    auto& console = *Find<Sakura::TextView>(editor).at(0);
    const auto panel = Peek::Frame(console);
    const auto& metrics = Find<Sakura::TextGrid>(console).at(0)->metrics();
    CHECK(metrics.padding.left == metrics.padding.right);
    CHECK(metrics.padding.top > 0.0f);
    CHECK(metrics.padding.top == metrics.padding.bottom);
    const auto icon = Texts(editor, ICON_LC_TERMINAL).at(0).rect;
    CHECK(icon.bottom() <= panel.y);
    const auto button = [&](const char* glyph) {
        const auto* action = LabeledButton(editor, glyph);
        REQUIRE(action);
        const auto center = Peek::Frame(*action).center();
        CHECK(Sakura::Access::cursor(host, center) == SurfaceCursor::Hand);
        return center;
    };
    const auto copy = button(ICON_LC_COPY);
    const auto maximize = button(ICON_LC_MAXIMIZE_2);
    CHECK(copy.x < maximize.x);
    CHECK(copy.y == icon.center().y);
    CHECK(icon.center().x - panel.x == panel.right() - maximize.x);
    CHECK(Sakura::Access::cursor(host, {panel.center().x, copy.y}) == SurfaceCursor::ResizeNS);
    auto& copyButton = *LabeledButton(editor, ICON_LC_COPY);
    const auto target = Peek::Frame(copyButton);
    host.send(Mouse(MouseEventType::Move, copy.x, target.y));
    layout();
    const auto& hover = Direct<Sakura::Box>(copyButton).at(0)->config().instances.at(0);
    CHECK(hover.backgroundColor == ctx.color("chrome_button_hover"));
    CHECK(Find<Sakura::Text>(copyButton).at(0)->config().colorKey == "tile_button_hover");
    CHECK(hover.rect.y > target.y);
    CHECK(hover.rect.bottom() < target.bottom());
    CHECK(hover.rect.center() == copy);
    REQUIRE(host.click(copy.x, target.y));
    layout();
    CHECK(Sakura::GetClipboardText(&scene.window) == line + "\n  indented\n\ndone");
    CHECK(LabeledButton(editor, ICON_LC_CHECK));
    config.consoleOutput.back() = "updated";
    editor.update(config);
    layout();
    CHECK(LabeledButton(editor, ICON_LC_COPY));
    CHECK(Sakura::GetClipboardText(&scene.window) == line + "\n  indented\n\ndone");
    REQUIRE(host.click(copy.x, copy.y));
    layout();
    CHECK(LabeledButton(editor, ICON_LC_CHECK));
    host.send(Mouse(MouseEventType::Move, maximize.x, maximize.y));
    layout();
    CHECK(LabeledButton(editor, ICON_LC_COPY));
    REQUIRE(host.click(maximize.x, maximize.y));
    layout();
    CHECK(Peek::Frame(console).height > panel.height);
    CHECK(Texts(editor, "Console").at(0).rect.center() == toggle);
    const auto restore = button(ICON_LC_MINIMIZE_2);
    REQUIRE(host.click(restore.x, restore.y));
    layout();
    CHECK(Peek::Frame(console) == panel);
    CHECK(LabeledButton(editor, ICON_LC_MAXIMIZE_2));
}

TEST_CASE("Restoring a live console follows new output and remeasures the editor",
          "[core][sakura][controls][code-editor]") {
    const Scene scene;
    Sakura::CodeEditor editor;
    Extent2D<F32> overflow{};
    Sakura::CodeEditor::Config config{
        .value = std::string(120, 'x'),
        .consoleOutput = std::vector<std::string>(50, "output"),
        .consoleVisible = true,
        .onContentOverflow = [&](Extent2D<F32> value) { overflow = value; },
    };
    editor.update(config);
    Host host(editor);
    const auto layout = [&](F32 width) { host.place(scene.ctx, {0.0f, 0.0f, width, 300.0f}); };
    layout(320.0f);
    const auto toggle = Texts(editor, "Console").at(0).rect.center();
    REQUIRE(host.click(toggle.x, toggle.y));
    layout(320.0f);
    auto& console = *Find<Sakura::TextView>(editor).at(0);
    const auto& metrics = Find<Sakura::TextGrid>(console).at(0)->metrics();
    REQUIRE(metrics.scrollY > 0.0f);
    const F32 original = overflow.x;
    REQUIRE(original > 0.0f);

    const auto click = [&](const char* glyph) {
        const auto* button = LabeledButton(editor, glyph);
        REQUIRE(button);
        const auto center = Peek::Frame(*button).center();
        REQUIRE(host.click(center.x, center.y));
    };
    click(ICON_LC_MAXIMIZE_2);
    layout(320.0f);
    CHECK(overflow == Extent2D<F32>{0.0f, 0.0f});
    layout(260.0f);
    CHECK(overflow == Extent2D<F32>{0.0f, 0.0f});
    click(ICON_LC_MINIMIZE_2);
    layout(260.0f);
    CHECK(overflow.x > original);
    CHECK(metrics.scrollY == Catch::Approx(metrics.contentHeight - metrics.viewportHeight));

    config.consoleOutput.push_back("latest");
    editor.update(config);
    layout(260.0f);
    CHECK(metrics.scrollY == Catch::Approx(metrics.contentHeight - metrics.viewportHeight));
}

TEST_CASE("Navigation items fill the width and select on click", "[core][sakura][controls]") {
    const Scene scene;
    U64 selected = 0;
    Sakura::NavigationItem item;
    item.update({.label = "General", .onSelect = [&] { ++selected; }});
    Host host(item);

    CHECK(host.measureOf(scene.ctx, {240.0f, 500.0f}) == Extent2D<F32>{240.0f, 35.0f});

    host.place(scene.ctx, {0.0f, 0.0f, 240.0f, 35.0f});
    CHECK(host.click(200.0f, 20.0f));
    CHECK(selected == 1);
}

TEST_CASE("Buttons drop a held press on cancel so a later release inside does not click",
          "[core][sakura][controls]") {
    const Scene scene;
    U64 clicked = 0;
    Sakura::Button button;
    button.update({.str = "Run", .onClick = [&] { ++clicked; }});
    Host host(button);
    host.place(scene.ctx, {10.0f, 10.0f, 100.0f, 30.0f});

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 20.0f)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Cancel, 50.0f, 20.0f)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 50.0f, 20.0f)));
    CHECK(clicked == 0);

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 20.0f)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Leave, 50.0f, 20.0f)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 50.0f, 20.0f)));
    CHECK(clicked == 0);

    CHECK(host.click(50.0f, 20.0f));
    CHECK(clicked == 1);
}

TEST_CASE("Navigation items select on a single click and route double clicks to onDoubleClick",
          "[core][sakura][controls]") {
    const Scene scene;
    U64 selected = 0;
    U64 opened = 0;
    Sakura::NavigationItem item;
    item.update({.label = "General", .onSelect = [&] { ++selected; }, .onDoubleClick = [&] { ++opened; }});
    Host host(item);
    host.place(scene.ctx, {0.0f, 0.0f, 240.0f, 35.0f});

    CHECK(host.click(120.0f, 18.0f));
    CHECK(selected == 1);
    CHECK(opened == 0);

    CHECK(host.send(Mouse(MouseEventType::Click, 120.0f, 18.0f, MouseButton::Left, 2)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 120.0f, 18.0f)));
    CHECK(selected == 1);
    CHECK(opened == 1);

    CHECK(host.send(Mouse(MouseEventType::Click, 120.0f, 18.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, 400.0f, 18.0f)));
    CHECK(selected == 1);

    CHECK_FALSE(host.click(120.0f, 18.0f, MouseButton::Right));
    CHECK(selected == 1);
    CHECK(opened == 1);
}

TEST_CASE("Combo opens a dropdown below itself and reports the chosen option", "[core][sakura][controls]") {
    const Scene scene;
    std::vector<std::string> events;
    Sakura::Combo combo;
    combo.update({
        .id = "mode",
        .options = {"alpha", "beta", "gamma"},
        .value = "alpha",
        .onChange = [&](const std::string& value) { events.push_back("change:" + value); },
        .onSelect = [&](U64 index) { events.push_back("select:" + std::to_string(index)); },
    });
    LayerSlot mount;
    mount.hold(combo, {100.0f, 100.0f, 200.0f, 25.0f});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.interactiveAt({150.0f, 150.0f}));

    using Queue = Render::InputQueue;
    InputDriver driver;
    CHECK(driver.run(host, scene.ctx, kScreen, {
        Queue::Pointer{Extent2D<F32>{150.0f, 112.0f}},
        Queue::Button{MouseButton::Left, true},
        Queue::Button{MouseButton::Left, false},
    }) > 1);
    CHECK(host.popups.interactiveAt({100.0f, 125.0f}));
    CHECK(host.popups.interactiveAt({299.0f, 209.0f}));
    CHECK_FALSE(host.popups.interactiveAt({150.0f, 210.0f}));
    host.place(scene.ctx, kScreen);
    CHECK(events.empty());

    driver.run(host, scene.ctx, kScreen, {
        Queue::Pointer{Extent2D<F32>{150.0f, 167.0f}},
        Queue::Button{MouseButton::Left, true},
        Queue::Button{MouseButton::Left, false},
    });
    CHECK(events == std::vector<std::string>{"select:1", "change:beta"});
    CHECK_FALSE(host.popups.interactiveAt({150.0f, 150.0f}));
    events.clear();

    Sakura::Combo second;
    second.update({
        .id = "batched",
        .options = {"alpha", "beta", "gamma"},
        .value = "alpha",
        .onChange = [&](const std::string& value) { events.push_back("change:" + value); },
        .onSelect = [&](U64 index) { events.push_back("select:" + std::to_string(index)); },
    });
    LayerSlot batchedMount;
    batchedMount.hold(second, {100.0f, 100.0f, 200.0f, 25.0f});
    LayerHost batchedHost({&batchedMount});
    batchedHost.place(scene.ctx, kScreen);
    InputDriver batched;
    batched.run(batchedHost, scene.ctx, kScreen, {
        Queue::Pointer{Extent2D<F32>{150.0f, 112.0f}},
        Queue::Button{MouseButton::Left, true},
        Queue::Button{MouseButton::Left, false},
        Queue::Pointer{Extent2D<F32>{150.0f, 167.0f}},
        Queue::Button{MouseButton::Left, true},
        Queue::Button{MouseButton::Left, false},
    });
    CHECK(events == std::vector<std::string>{"select:1", "change:beta"});
    CHECK_FALSE(batchedHost.popups.interactiveAt({150.0f, 150.0f}));
}

TEST_CASE("Combo dropdowns cast a soft shadow past the bottom of their panel", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::Combo combo;
    combo.update({.id = "shadow", .options = {"alpha", "beta", "gamma"}, .value = "alpha"});
    LayerSlot mount;
    mount.hold(combo, {100.0f, 100.0f, 200.0f, 25.0f});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);
    host.click(150.0f, 112.0f);
    host.place(scene.ctx, kScreen);
    REQUIRE(host.popups.interactiveAt({299.0f, 209.0f}));

    std::optional<Rect> shadow;
    std::optional<Rect> visible;
    for (auto* box : Find<Sakura::Box>(host.popups)) {
        if (box->config().softness > 0.0f && !box->config().instances.empty()) {
            shadow = box->config().instances.front().rect;
            visible = Peek::Clip(*box);
            if (const auto own = box->config().clip) {
                visible = Sakura::Intersect(*visible, *own);
            }
        }
    }
    REQUIRE(shadow.has_value());
    CHECK(shadow->bottom() > 210.0f);
    CHECK(shadow->x < 100.0f);
    CHECK(visible->bottom() > 210.0f);
    CHECK(visible->x < 100.0f);
}

TEST_CASE("Combo closes its dropdown on a second click and stays shut while disabled",
          "[core][sakura][controls]") {
    const Scene scene;
    U64 changes = 0;
    Sakura::Combo combo;
    Sakura::Combo::Config config{
        .options = {"alpha", "beta"},
        .onChange = [&](const std::string&) { ++changes; },
    };
    combo.update(config);
    LayerSlot mount;
    mount.hold(combo, {100.0f, 100.0f, 200.0f, 25.0f});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);

    host.click(150.0f, 112.0f);
    host.place(scene.ctx, kScreen);
    REQUIRE(host.popups.interactiveAt({150.0f, 150.0f}));
    host.click(150.0f, 112.0f);
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.interactiveAt({150.0f, 150.0f}));

    config.disabled = true;
    combo.update(config);
    CHECK_FALSE(host.click(150.0f, 112.0f));
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.interactiveAt({150.0f, 150.0f}));
    CHECK(changes == 0);
}

TEST_CASE("Combo measure uses its configured width or the available width", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::Combo combo;
    combo.update({.options = {"alpha"}});
    Host host(combo);

    CHECK(host.measureOf(scene.ctx, {320.0f, 500.0f}) == Extent2D<F32>{320.0f, 34.0f});
    CHECK(host.measureOf(scene.ctx, {kInfinite, 500.0f}) == Extent2D<F32>{200.0f, 34.0f});
    combo.update({.options = {"alpha"}, .width = 150.0f});
    CHECK(host.measureOf(scene.ctx, {320.0f, 500.0f}) == Extent2D<F32>{150.0f, 34.0f});
}

TEST_CASE("QR codes size from the viewport height ratio and center the code", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::QrCode code;
    code.update({.data = {1, 0, 0, 1}, .width = 2, .heightRatio = 0.1f});
    Host host(code);

    CHECK(host.measureOf(scene.ctx, {100.0f, 500.0f}) == Extent2D<F32>{100.0f, 60.0f});
    CHECK(host.measureOf(scene.ctx, {kInfinite, 500.0f}) == Extent2D<F32>{60.0f, 60.0f});
    CHECK(host.measureOf(scene.ctx, {40.0f, 30.0f}) == Extent2D<F32>{40.0f, 30.0f});

    auto tall = scene.ctx;
    tall.framebufferSize.y = 1200;
    CHECK(host.measureOf(tall, {kInfinite, kInfinite}) == Extent2D<F32>{120.0f, 120.0f});

    auto dense = scene.ctx;
    dense.pixelRatio = 2.0f;
    CHECK(host.measureOf(dense, {kInfinite, kInfinite}) == Extent2D<F32>{120.0f, 120.0f});

    host.place(scene.ctx, {0.0f, 0.0f, 100.0f, 60.0f});
    const auto boxes = Find<Sakura::Box>(code);
    REQUIRE(boxes.size() == 2);
    const auto& tile = boxes[0]->config().instances;
    const auto& instances = boxes[1]->config().instances;
    REQUIRE(tile.size() == 1);
    REQUIRE(instances.size() == 2);
    CHECK(tile[0].rect == Rect{20.0f, 0.0f, 60.0f, 60.0f});
    CHECK(instances[0].rect == Rect{40.0f, 20.0f, 10.0f, 10.0f});
    CHECK(instances[1].rect == Rect{50.0f, 30.0f, 10.0f, 10.0f});
    CHECK_FALSE(host.send(Mouse(MouseEventType::Click, 50.0f, 30.0f)));
    CHECK_FALSE(Peek::CursorAt(code, {50.0f, 30.0f}).has_value());

    host.place(scene.ctx, {0.0f, 0.0f, 32.0f, 60.0f});
    const auto fittedBoxes = Find<Sakura::Box>(code);
    REQUIRE(fittedBoxes.size() == 2);
    const auto& fittedTile = fittedBoxes[0]->config().instances;
    const auto& fitted = fittedBoxes[1]->config().instances;
    REQUIRE(fittedTile.size() == 1);
    REQUIRE(fitted.size() == 2);
    CHECK(fittedTile[0].rect == Rect{1.0f, 0.0f, 30.0f, 30.0f});
    CHECK(fitted[1].rect.right() <= 31.0f);

    code.update({.data = {1, 0, 0, 1}, .width = 2, .heightRatio = 0.0f});
    CHECK(host.measureOf(scene.ctx, {kInfinite, 500.0f}) == Extent2D<F32>{0.0f, 0.0f});
}

TEST_CASE("QR codes draw their white tile with the configured rounding", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::QrCode code;
    code.update({.data = {1, 0, 0, 1}, .width = 2, .heightRatio = 0.1f});
    Host host(code);
    host.place(scene.ctx, {0.0f, 0.0f, 100.0f, 60.0f});
    auto boxes = Find<Sakura::Box>(code);
    REQUIRE(boxes.size() == 2);
    CHECK(boxes[0]->config().cornerRadius == 0.0f);
    CHECK(boxes[0]->config().instances[0].backgroundColor == ColorRGBA<F32>{1.0f, 1.0f, 1.0f, 1.0f});
    CHECK(boxes[1]->config().cornerRadius == 0.0f);

    code.update({.data = {1, 0, 0, 1}, .width = 2, .heightRatio = 0.1f, .rounding = 6.0f});
    host.place(scene.ctx, {0.0f, 0.0f, 100.0f, 60.0f});
    boxes = Find<Sakura::Box>(code);
    REQUIRE(boxes.size() == 2);
    CHECK(boxes[0]->config().cornerRadius == 6.0f);
    CHECK(boxes[0]->config().instances[0].rect == Rect{20.0f, 0.0f, 60.0f, 60.0f});
    CHECK(boxes[1]->config().cornerRadius == 0.0f);

    auto dense = scene.ctx;
    dense.pixelRatio = 2.0f;
    host.place(dense, {0.0f, 0.0f, 200.0f, 120.0f});
    CHECK(Find<Sakura::Box>(code)[0]->config().cornerRadius == 12.0f);
}

TEST_CASE("Progress bars fill the available width by default", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::ProgressBar bar;
    bar.update({.value = 0.5f, .overlay = "50%"});
    Host host(bar);

    CHECK(host.measureOf(scene.ctx, {300.0f, 500.0f}) == Extent2D<F32>{300.0f, 20.0f});
    CHECK(host.measureOf(scene.ctx, {kInfinite, 500.0f}) == Extent2D<F32>{200.0f, 20.0f});

    bar.update({.size = {150.0f, 0.0f}});
    CHECK(host.measureOf(scene.ctx, {300.0f, 500.0f}) == Extent2D<F32>{150.0f, 25.0f});
}

TEST_CASE("Unwrapped text measures to its longest line", "[core][sakura][controls]") {
    const Scene scene;
    const F32 shortLine = TextWidth(scene.ctx, "ab");
    const F32 longLine = TextWidth(scene.ctx, "abcdef");
    REQUIRE(shortLine > 0.0f);
    REQUIRE(longLine > shortLine);

    CHECK(TextSize(scene.ctx, {.str = "ab\nabcdef"}) == Extent2D<F32>{longLine, 30.0f});
    CHECK(TextSize(scene.ctx, {.str = "ab\nabcdef"}, {500.0f, kInfinite}) == Extent2D<F32>{longLine, 30.0f});
    CHECK(TextSize(scene.ctx, {.str = "ab", .scale = 2.0f}).y == 30.0f);
}

TEST_CASE("Text measures to the available width and never past it", "[core][sakura][controls]") {
    const Scene scene;
    const F32 natural = TextWidth(scene.ctx, "alpha beta gamma");
    REQUIRE(natural > 0.0f);

    CHECK(TextSize(scene.ctx, {.str = "ab", .wrapped = true}, {500.0f, kInfinite}) == Extent2D<F32>{500.0f, 15.0f});
    CHECK(TextSize(scene.ctx, {.str = "alpha beta gamma", .wrapped = true}) == Extent2D<F32>{natural, 15.0f});
    CHECK(TextSize(scene.ctx, {.str = "ab", .align = Sakura::Text::Align::Center}, {500.0f, kInfinite}).x == 500.0f);

    const F32 width = TextWidth(scene.ctx, "alpha beta") + 1.0f;
    CHECK(TextSize(scene.ctx, {.str = "alpha beta gamma", .wrapped = true}, {width, kInfinite}) ==
          Extent2D<F32>{width, 30.0f});
    CHECK(TextSize(scene.ctx, {.str = "alpha beta gamma"}, {width, kInfinite}) == Extent2D<F32>{width, 15.0f});
}

TEST_CASE("Text with ellipsis elides a line that does not fit and keeps it on one line",
          "[core][sakura][controls]") {
    const Scene scene;
    const std::string str = "alpha beta gamma delta";
    const F32 natural = TextWidth(scene.ctx, str);
    REQUIRE(natural > 0.0f);
    const F32 width = std::floor(natural * 0.5f);
    const auto drawn = [&](Sakura::Text::Config config) {
        Sakura::Text text;
        text.update(std::move(config));
        Host host(text);
        const auto size = host.measureOf(scene.ctx, {width, kInfinite});
        host.place(scene.ctx, {0.0f, 0.0f, size.x, size.y});
        std::vector<std::string> strs;
        for (auto* label : Find<Sakura::Label>(text)) {
            for (const auto& instance : label->config().instances) {
                strs.push_back(instance.str);
            }
        }
        return std::make_pair(size, strs);
    };

    const auto [elided, elidedStrs] = drawn({.str = str, .ellipsis = true});
    CHECK(elided.y == 15.0f);
    CHECK(elided.x <= width);
    REQUIRE(elidedStrs.size() == 1);
    const std::string& line = elidedStrs.front();
    REQUIRE(line.size() > 3);
    CHECK(line.substr(line.size() - 3) == "...");
    CHECK(str.starts_with(line.substr(0, line.size() - 3)));
    CHECK(TextWidth(scene.ctx, line) <= width);

    const auto [plain, plainStrs] = drawn({.str = str});
    CHECK(plain == Extent2D<F32>{width, 15.0f});
    CHECK(plainStrs == std::vector<std::string>{str});

    const auto [fits, fitsStrs] = drawn({.str = "ab", .ellipsis = true});
    CHECK(fits == Extent2D<F32>{TextWidth(scene.ctx, "ab"), 15.0f});
    CHECK(fitsStrs == std::vector<std::string>{"ab"});

    const auto [wrapped, wrappedStrs] = drawn({.str = str, .wrapped = true, .ellipsis = true});
    CHECK(wrapped.y > 15.0f);
    for (const auto& part : wrappedStrs) {
        CHECK(part.find("...") == std::string::npos);
    }
}

TEST_CASE("Text inputs take focus when clicked or configured to focus", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::TextInput first;
    Sakura::TextInput second;
    first.update({.value = "alpha"});
    second.update({.value = "beta"});
    {
        Host firstHost(first);
        Host secondHost(second);
        CHECK(firstHost.measureOf(scene.ctx, {300.0f, 500.0f}) == Extent2D<F32>{300.0f, 25.0f});
        CHECK(firstHost.measureOf(scene.ctx, {kInfinite, 500.0f}) == Extent2D<F32>{200.0f, 25.0f});
        second.update({.value = "beta", .multiline = true, .height = 80.0f});
        CHECK(secondHost.measureOf(scene.ctx, {300.0f, 500.0f}) == Extent2D<F32>{300.0f, 80.0f});
        second.update({.value = "beta"});
    }

    const Rect bounds = {0.0f, 0.0f, 300.0f, 65.0f};
    Pair pair(first, second);
    pair.place(scene.ctx, bounds);
    CHECK_FALSE(first.focused());

    CHECK(pair.click(40.0f, 12.0f));
    CHECK(first.focused());
    CHECK(FocusOwner(pair) != nullptr);

    CHECK(pair.click(40.0f, 52.0f));
    CHECK(second.focused());
    CHECK_FALSE(first.focused());

    ClickFocus(pair, std::nullopt);
    CHECK_FALSE(second.focused());
    CHECK(FocusOwner(pair) == nullptr);

    first.update({.value = "alpha", .focus = true});
    pair.place(scene.ctx, bounds);
    CHECK(first.focused());

    second.update({.value = "beta", .focus = true});
    pair.place(scene.ctx, bounds);
    CHECK(first.focused());
    CHECK_FALSE(second.focused());
}

TEST_CASE("Password text inputs draw a mask instead of their text", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::TextInput input;
    input.update({.value = "hunter2", .password = true});
    Host host(input);
    host.place(scene.ctx, {0.0f, 0.0f, 300.0f, 25.0f});

    std::vector<std::string> drawn;
    for (auto* label : Find<Sakura::Label>(input)) {
        for (const auto& instance : label->config().instances) {
            if (instance.visible && !instance.str.empty()) {
                drawn.push_back(instance.str);
            }
        }
    }
    REQUIRE_FALSE(drawn.empty());
    for (const auto& str : drawn) {
        CHECK(str.find("hunter") == std::string::npos);
    }
    CHECK(std::find(drawn.begin(), drawn.end(), "*******") != drawn.end());

    input.update({.value = "hunter2"});
    host.place(scene.ctx, {0.0f, 0.0f, 300.0f, 25.0f});
    bool plain = false;
    for (auto* label : Find<Sakura::Label>(input)) {
        for (const auto& instance : label->config().instances) {
            plain = plain || (instance.visible && instance.str == "hunter2");
        }
    }
    CHECK(plain);
}

TEST_CASE("Disabled text inputs ignore clicks, show no cursor, and give up focus", "[core][sakura][controls]") {
    const Scene scene;
    std::vector<std::string> changes;
    Sakura::TextInput input;
    const auto configure = [&](bool disabled) {
        input.update({.value = "alpha", .disabled = disabled,
                      .onChange = [&](const std::string& value) { changes.push_back(value); }});
    };
    configure(false);
    Host host(input);
    const Rect bounds = {0.0f, 0.0f, 300.0f, 25.0f};
    host.place(scene.ctx, bounds);
    CHECK(Peek::CursorAt(input, {40.0f, 12.0f}) == SurfaceCursor::TextInput);
    CHECK(host.click(40.0f, 12.0f));
    REQUIRE(input.focused());

    configure(true);
    host.place(scene.ctx, bounds);
    CHECK_FALSE(input.focused());
    CHECK_FALSE(Peek::CursorAt(input, {40.0f, 12.0f}).has_value());
    CHECK(Sakura::Access::cursor(host, {40.0f, 12.0f}) == SurfaceCursor::Default);
    CHECK_FALSE(host.click(40.0f, 12.0f));
    host.place(scene.ctx, bounds);
    CHECK_FALSE(input.focused());
    Type(host, "b");
    CHECK(changes.empty());

    configure(true);
    input.update({.value = "alpha", .focus = true, .disabled = true});
    host.place(scene.ctx, bounds);
    CHECK_FALSE(input.focused());
}

TEST_CASE("Spinners measure their size and turn their arc as time passes", "[core][sakura][controls]") {
    auto ctx = MakeContext();
    Sakura::Spinner spinner;
    Host host(spinner);
    spinner.update({.diameter = 20.0f, .thickness = 2.0f, .period = 0.8f});
    CHECK(host.measureOf(ctx, {100.0f, 100.0f}) == Extent2D<F32>{20.0f, 20.0f});

    const auto head = [&](F64 time) {
        ctx.time = time;
        host.place(ctx, {10.0f, 10.0f, 20.0f, 20.0f});
        const auto lines = Direct<Sakura::Polyline>(spinner);
        REQUIRE(lines.size() == 1);
        const auto& instances = lines.front()->config().instances;
        REQUIRE(instances.size() == 2);
        CHECK(instances[0].closed);
        return instances[1].points.front();
    };
    const auto start = head(0.0);
    CHECK(start.x == Catch::Approx(29.0f).margin(0.01f));
    CHECK(start.y == Catch::Approx(20.0f).margin(0.01f));
    const auto quarter = head(0.2);
    CHECK(quarter.x == Catch::Approx(20.0f).margin(0.01f));
    CHECK(quarter.y == Catch::Approx(29.0f).margin(0.01f));
    const auto turned = head(0.8);
    CHECK(turned.x == Catch::Approx(start.x).margin(0.01f));
    CHECK(turned.y == Catch::Approx(start.y).margin(0.01f));
}

TEST_CASE("Spinners resolve their diameter and scale with the pixel ratio", "[core][sakura][controls]") {
    auto ctx = MakeContext();
    Sakura::Spinner spinner;
    Host host(spinner);
    spinner.update({});
    CHECK(host.measureOf(ctx, {kInfinite, kInfinite}) == Extent2D<F32>{16.0f, 16.0f});
    CHECK(host.measureOf(ctx, {10.0f, 100.0f}) == Extent2D<F32>{10.0f, 10.0f});

    spinner.update({.diameter = 24.0f});
    CHECK(host.measureOf(ctx, {kInfinite, kInfinite}) == Extent2D<F32>{24.0f, 24.0f});
    CHECK(host.measureOf(ctx, {100.0f, 12.0f}) == Extent2D<F32>{12.0f, 12.0f});

    spinner.update({.diameter = Sakura::Fill});
    CHECK(host.measureOf(ctx, {80.0f, 50.0f}) == Extent2D<F32>{50.0f, 50.0f});
    CHECK(host.measureOf(ctx, {kInfinite, kInfinite}) == Extent2D<F32>{16.0f, 16.0f});

    auto dense = ctx;
    dense.pixelRatio = 2.0f;
    spinner.update({.diameter = 20.0f, .thickness = 2.0f, .period = 0.8f});
    CHECK(host.measureOf(dense, {kInfinite, kInfinite}) == Extent2D<F32>{40.0f, 40.0f});
    host.place(dense, {0.0f, 0.0f, 40.0f, 40.0f});
    const auto lines = Direct<Sakura::Polyline>(spinner);
    REQUIRE(lines.size() == 1);
    const auto& instances = lines.front()->config().instances;
    REQUIRE(instances.size() == 2);
    CHECK(instances[0].thickness == 4.0f);
    CHECK(instances[1].points.front().x == Catch::Approx(38.0f).margin(0.01f));
}

TEST_CASE("Spinner tracks are closed rings without a duplicated seam point at the track alpha",
          "[core][sakura][controls]") {
    auto ctx = MakeContext();
    Sakura::Spinner spinner;
    Host host(spinner);
    spinner.update({.diameter = 20.0f});
    host.place(ctx, {10.0f, 10.0f, 20.0f, 20.0f});
    const auto lines = Direct<Sakura::Polyline>(spinner);
    REQUIRE(lines.size() == 1);
    const auto& instances = lines.front()->config().instances;
    REQUIRE(instances.size() == 2);
    const auto& track = instances[0];
    REQUIRE(track.points.size() > 2);
    CHECK(track.closed);
    const auto first = track.points.front();
    const auto last = track.points.back();
    CHECK(std::hypot(last.x - first.x, last.y - first.y) > 0.5f);
    CHECK(track.color.a == Catch::Approx(instances[1].color.a * 0.2f));
}

TEST_CASE("Spinners repaint only while the clock ticks and settle when frozen or static",
          "[core][sakura][controls][retention]") {
    Scene scene;
    Sakura::Spinner spinner;
    Place place(spinner, {10.0f, 10.0f, 20.0f, 20.0f});
    Frames frames(place, kScreen, scene.context());
    F32 period = 0.9f;
    const auto update = [&] {
        spinner.update({.period = period});
    };
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));

    frames.timeStep = 0.05;
    for (U64 frame = 0; frame < 4; ++frame) {
        CAPTURE(frame);
        CHECK(RepaintOnly(frames.run(update)));
    }

    frames.timeStep = 0.0;
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));

    period = 0.0f;
    frames.timeStep = 0.05;
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));
    CHECK(frames.restructures == 0);
}

TEST_CASE("Spinners stop scheduling while fully clipped and resume at the current phase",
          "[core][sakura][controls][spinner][retention]") {
    const auto clipped = GENERATE(Rect{10, -22, 20, 20}, Rect{10, 602, 20, 20},
                                   Rect{-22, 10, 20, 20}, Rect{802, 10, 20, 20});
    const bool initiallyClipped = GENERATE(false, true);
    const Rect shown = {10, 10, 20, 20};
    auto ctx = MakeContext();
    Sakura::Spinner spinner;
    spinner.update({.diameter = 20.0f, .thickness = 2.0f, .period = 1.0f});
    Place place(spinner, initiallyClipped ? clipped : shown);
    Host host(place);
    const auto tick = [&] {
        ctx.time += 0.05;
        const U64 before = Sakura::Access::layoutRuns();
        host.place(ctx, kScreen);
        return Sakura::Access::layoutRuns() - before;
    };
    REQUIRE(tick() > 0);
    if (!initiallyClipped) {
        for (U64 frame = 0; frame < 4; ++frame) {
            CHECK(tick() > 0);
        }
        place.move(clipped);
        REQUIRE(tick() > 0);
    }
    for (U64 frame = 0; frame < 8; ++frame) {
        CHECK(tick() == 0);
    }

    place.move(shown);
    ctx.time = 8.2;
    REQUIRE(tick() > 0);
    const auto lines = Direct<Sakura::Polyline>(spinner);
    REQUIRE(lines.size() == 1);
    const auto head = lines.front()->config().instances.at(1).points.front();
    CHECK(head.x == Catch::Approx(20.0f).margin(0.01f));
    CHECK(head.y == Catch::Approx(29.0f).margin(0.01f));
    for (U64 frame = 0; frame < 4; ++frame) {
        CHECK(tick() > 0);
    }
}

TEST_CASE("Spinner scheduling follows inherited clips without moving its frame",
          "[core][sakura][controls][spinner][retention]") {
    struct ClippedSpinner : Sakura::Component {
        Sakura::Spinner spinner;
        Rect area = {0, 0, 15, 40};

        ClippedSpinner() {
            addChild(spinner);
            spinner.update({.diameter = 20.0f});
        }

        void layout(const Sakura::Context& ctx) override {
            layoutChild(ctx, spinner, {10, 10, 20, 20}, area);
        }
    } content;
    const auto shown = GENERATE(Rect{0, 0, 15, 40}, Rect{0, 0, 10, 40});
    content.area = shown;
    Host host(content);
    auto ctx = MakeContext();
    const auto tick = [&] {
        ctx.time += 0.05;
        const U64 before = Sakura::Access::layoutRuns();
        host.place(ctx, kScreen);
        return Sakura::Access::layoutRuns() - before;
    };
    for (U64 frame = 0; frame < 4; ++frame) {
        CHECK(tick() > 0);
    }

    content.area = GENERATE(Rect{0, 0, 8, 40}, Rect{0, 0, 0, 0}, Rect{32, 0, 10, 40});
    Sakura::Access::invalidate(content);
    REQUIRE(tick() > 0);
    for (U64 frame = 0; frame < 8; ++frame) {
        CHECK(tick() == 0);
    }

    content.area = shown;
    Sakura::Access::invalidate(content);
    for (U64 frame = 0; frame < 4; ++frame) {
        CHECK(tick() > 0);
    }
    CHECK(Sakura::Access::frame(content.spinner) == Rect{10, 10, 20, 20});
}

TEST_CASE("Disabled pill buttons ignore clicks, drop hover and the hand cursor, and fade",
          "[core][sakura][controls]") {
    const Scene scene;
    auto ctx = scene.context();
    ctx.palette = DistinctPalette();
    U64 clicked = 0;
    Sakura::PillButton button;
    const auto configure = [&](bool disabled) {
        button.update({.icon = "+", .label = "Send", .disabled = disabled, .onClick = [&] { ++clicked; }});
    };
    const auto fill = [&] {
        return Find<Sakura::Box>(button).at(2)->config().instances.at(0).backgroundColor;
    };
    Host host(button);
    configure(false);
    host.place(ctx, {10.0f, 10.0f, 120.0f, 28.0f});
    const auto enabled = fill();
    CHECK(Peek::CursorAt(button, {50.0f, 24.0f}) == SurfaceCursor::Hand);
    CHECK(host.click(50.0f, 24.0f));
    CHECK(clicked == 1);
    host.send(Mouse(MouseEventType::Move, 50.0f, 24.0f));
    host.place(ctx, {10.0f, 10.0f, 120.0f, 28.0f});
    CHECK(fill().r == ctx.color("pill_hover_bg").r);

    configure(true);
    host.place(ctx, {10.0f, 10.0f, 120.0f, 28.0f});
    CHECK(fill().r == ctx.color("pill_bg").r);
    CHECK(fill().a == Catch::Approx(enabled.a * 0.6f));
    for (const auto* text : Find<Sakura::Text>(button)) {
        CHECK(text->config().opacity == 0.6f);
    }
    CHECK_FALSE(Peek::CursorAt(button, {50.0f, 24.0f}).has_value());
    CHECK_FALSE(host.click(50.0f, 24.0f));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Move, 50.0f, 24.0f)));
    CHECK(clicked == 1);

    configure(false);
    host.place(ctx, {10.0f, 10.0f, 120.0f, 28.0f});
    CHECK(fill() == enabled);
    CHECK(host.click(50.0f, 24.0f));
    CHECK(clicked == 2);
}

TEST_CASE("Pill buttons can center their icon and label together", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::PillButton button;
    Host host(button);
    const Rect bounds{0.0f, 0.0f, 200.0f, 34.0f};

    button.update({.icon = ICON_LC_DOWNLOAD, .label = "Download", .centerContent = true, .height = 34.0f});
    host.place(scene.ctx, bounds);
    const auto groupIcon = Texts(button, ICON_LC_DOWNLOAD);
    const auto groupLabel = Texts(button, "Download");
    REQUIRE(groupIcon.size() == 1);
    REQUIRE(groupLabel.size() == 1);
    CHECK(groupIcon.front().rect.right() < groupLabel.front().rect.x);
    const F32 groupCenter = (groupIcon.front().rect.x + groupLabel.front().rect.right()) * 0.5f;
    CHECK(groupCenter == Catch::Approx(bounds.center().x).margin(1.5f));
}

TEST_CASE("Plugin details views center their install button content", "[core][sakura][controls]") {
    const Scene scene;
    PluginDetailsView view;
    view.update({
        .id = "plugin",
        .title = "Sample",
        .summary = "Summary",
        .installLabel = "Install",
    });
    Host host(view.component());
    host.place(scene.ctx, {0.0f, 0.0f, 600.0f, 480.0f});
    Sakura::PillButton* install = nullptr;
    for (auto* button : Find<Sakura::PillButton>(view.component())) {
        if (!Texts(*button, "Install").empty()) {
            install = button;
            break;
        }
    }
    REQUIRE(install);
    const auto icon = Texts(*install, ICON_LC_DOWNLOAD);
    const auto label = Texts(*install, "Install");
    REQUIRE(icon.size() == 1);
    REQUIRE(label.size() == 1);
    const F32 groupCenter = (icon.front().rect.x + label.front().rect.right()) * 0.5f;
    CHECK(groupCenter == Catch::Approx(Peek::Frame(*install).center().x).margin(1.5f));
}

TEST_CASE("Pill buttons repaint without rebuilding when they toggle disabled", "[core][sakura][controls]") {
    Scene scene;
    auto ctx = scene.context();
    ctx.palette = DistinctPalette();
    Sakura::PillButton button;
    Place place(button, {10.0f, 10.0f, 120.0f, 28.0f});
    Frames frames(place, kScreen, ctx);
    bool disabled = false;
    const auto update = [&] {
        button.update({.label = "Send", .disabled = disabled, .onClick = [] {}});
    };
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));

    disabled = true;
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));
    CHECK(QuietMoves(frames, update, {{50.0f, 24.0f}, {60.0f, 24.0f}}, [&](const MouseEvent& event) {
        return place.send(event);
    }));

    disabled = false;
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));
    CHECK(frames.restructures == 0);
}

TEST_CASE("Assistant pills add the unread dot to their measure and draw it only while unread",
          "[core][sakura][controls]") {
    const Scene scene;
    Sakura::AssistantPill pill;
    Host host(pill);
    pill.update({.state = Sakura::AssistantPill::State::Working, .icon = ICON_LC_WAND_SPARKLES, .label = "Reply"});
    const auto working = host.measureOf(scene.ctx, {kInfinite, kInfinite});
    pill.update({.state = Sakura::AssistantPill::State::Unread, .icon = ICON_LC_WAND_SPARKLES, .label = "Reply"});
    const auto unread = host.measureOf(scene.ctx, {kInfinite, kInfinite});
    CHECK(working.y == 28.0f);
    CHECK(unread.y == 28.0f);
    const F32 glyph = TextSize(scene.ctx, {.str = ICON_LC_WAND_SPARKLES, .scale = 13.0f / 15.0f}).x;
    const F32 text = TextSize(scene.ctx, {.str = "Reply", .font = Sakura::Text::Font::Display, .scale = 14.0f / 15.0f}).x;
    REQUIRE(glyph > 0.0f);
    REQUIRE(text > 0.0f);
    CHECK(working.x == std::ceil(10.0f + 12.0f + glyph + 6.0f + text));
    CHECK(unread.x == working.x + 8.0f + 6.0f);
    CHECK(host.measureOf(scene.ctx, {40.0f, 20.0f}) == Extent2D<F32>{40.0f, 20.0f});

    auto dense = scene.ctx;
    dense.pixelRatio = 2.0f;
    const auto doubled = host.measureOf(dense, {kInfinite, kInfinite});
    const F32 denseGlyph = TextSize(dense, {.str = ICON_LC_WAND_SPARKLES, .scale = 13.0f / 15.0f}).x;
    const F32 denseText = TextSize(dense, {.str = "Reply", .font = Sakura::Text::Font::Display, .scale = 14.0f / 15.0f}).x;
    CHECK(doubled.y == 56.0f);
    CHECK(doubled.x == std::ceil(2.0f * (10.0f + 12.0f + 6.0f + 8.0f + 6.0f) + denseGlyph + denseText));

    const auto dot = [&]() -> const Sakura::Box::Instance& {
        return Direct<Sakura::Box>(pill).back()->config().instances.front();
    };
    host.place(scene.ctx, {10.0f, 10.0f, unread.x, unread.y});
    auto* label = ShownText(pill, "Reply");
    auto* icon = ShownText(pill, ICON_LC_WAND_SPARKLES);
    REQUIRE(label != nullptr);
    REQUIRE(icon != nullptr);
    CHECK(Peek::Frame(*icon).x == 20.0f);
    CHECK(Peek::Frame(*label).x == Peek::Frame(*icon).right() + 6.0f);
    CHECK(dot().visible);
    CHECK(dot().rect == Rect{std::round(Peek::Frame(*label).right() + 8.0f), 21.0f, 6.0f, 6.0f});
    CHECK(dot().rect.right() <= 10.0f + unread.x - 12.0f + 1.0f);

    pill.update({.state = Sakura::AssistantPill::State::Working, .icon = ICON_LC_WAND_SPARKLES, .label = "Reply"});
    host.place(scene.ctx, {10.0f, 10.0f, working.x, working.y});
    CHECK_FALSE(dot().visible);
}

TEST_CASE("Assistant pills click on release inside and show the hand cursor", "[core][sakura][controls]") {
    const Scene scene;
    U64 clicked = 0;
    Sakura::AssistantPill pill;
    pill.update({.state = Sakura::AssistantPill::State::Unread, .icon = ICON_LC_WAND_SPARKLES, .label = "New reply",
                 .onClick = [&] { ++clicked; }});
    Host host(pill);
    host.place(scene.ctx, {10.0f, 10.0f, 120.0f, 28.0f});

    CHECK(Peek::CursorAt(pill, {50.0f, 24.0f}) == SurfaceCursor::Hand);
    CHECK_FALSE(Peek::CursorAt(pill, {200.0f, 24.0f}).has_value());
    CHECK(host.click(50.0f, 24.0f));
    CHECK(clicked == 1);

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 24.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, 400.0f, 400.0f)));
    CHECK(clicked == 1);

    CHECK_FALSE(host.send(Mouse(MouseEventType::Click, 50.0f, 24.0f, MouseButton::Right)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 50.0f, 24.0f)));
    CHECK(clicked == 1);

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 24.0f)));
    host.send(Mouse(MouseEventType::Cancel, 50.0f, 24.0f));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 50.0f, 24.0f)));
    CHECK(clicked == 1);
}

TEST_CASE("Assistant pills animate only while working and shown and settle otherwise",
          "[core][sakura][controls][retention]") {
    Scene scene;
    Sakura::AssistantPill pill;
    Place place(pill, {10.0f, 10.0f, 120.0f, 28.0f});
    Frames frames(place, kScreen, scene.context());
    auto state = Sakura::AssistantPill::State::Unread;
    const auto update = [&] {
        pill.update({.state = state, .icon = ICON_LC_WAND_SPARKLES, .label = "Working"});
    };
    frames.timeStep = 0.05;
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));

    state = Sakura::AssistantPill::State::Working;
    for (U64 frame = 0; frame < 4; ++frame) {
        CAPTURE(frame);
        CHECK(RepaintOnly(frames.run(update)));
    }

    frames.timeStep = 0.0;
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));

    frames.timeStep = 0.05;
    const bool verify = frames.verify;
    frames.verify = false;
    place.move({10.0f, 10.0f, 0.0f, 0.0f});
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));
    frames.verify = verify;

    place.move({10.0f, 10.0f, 120.0f, 28.0f});
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(RepaintOnly(frames.run(update)));

    state = Sakura::AssistantPill::State::Unread;
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));
    CHECK(frames.restructures == 0);
}

TEST_CASE("Tables shift their rows with the elastic overscroll and spring back", "[core][sakura][controls]") {
    Sakura::Table::Config config{.columns = {"Name", "Value"}};
    for (U64 row = 0; row < 10; ++row) {
        config.rows.push_back({"name" + std::to_string(row), "value" + std::to_string(row)});
    }
    Sakura::Table table;
    table.update(config);
    Host host(table);
    auto ctx = MakeContext();
    ctx.time = 1.0;
    const Rect bounds = {0.0f, 0.0f, 400.0f, 100.0f};
    host.place(ctx, bounds);
    const auto top = [&](const std::string& name) {
        return TableCell(table, 0, name).value_or(Rect{}).y;
    };
    const F32 rest = top("name0");
    const auto trackpad = [&](F32 dy, ScrollPhase phase) {
        auto event = Wheel(50.0f, 50.0f, 0.0f, dy);
        event.phase = phase;
        host.send(event);
        host.place(ctx, bounds);
    };

    trackpad(0.0f, ScrollPhase::Began);
    trackpad(3.0f, ScrollPhase::Changed);
    const F32 stretched = top("name0");
    CHECK(stretched > rest);
    CHECK(top("name1") - top("name0") > 0.0f);

    trackpad(0.0f, ScrollPhase::Ended);
    for (U64 frame = 0; frame < 120; ++frame) {
        ctx.time += 1.0 / 60.0;
        host.place(ctx, bounds);
    }
    CHECK(top("name0") == rest);
}

TEST_CASE("Combo dropdown rows follow the elastic overscroll for drawing and picking", "[core][sakura][controls]") {
    const Scene scene;
    std::vector<std::string> options;
    for (U64 index = 0; index < 20; ++index) {
        options.push_back("option " + std::to_string(index));
    }
    std::optional<U64> selected;
    Sakura::Combo combo;
    combo.update({
        .id = "elastic",
        .options = options,
        .value = options[0],
        .onSelect = [&](U64 index) { selected = index; },
    });
    LayerSlot mount;
    mount.hold(combo, {100.0f, 100.0f, 200.0f, 25.0f});
    LayerHost host({&mount});
    auto ctx = scene.ctx;
    ctx.time = 1.0;
    host.place(ctx, kScreen);
    host.click(150.0f, 112.0f);
    host.place(ctx, kScreen);

    const auto row = [&](const std::string& str) -> std::optional<Rect> {
        for (auto* label : Find<Sakura::Label>(host.popups)) {
            for (const auto& instance : label->config().instances) {
                if (instance.str == str && instance.visible) {
                    return instance.rect;
                }
            }
        }
        return std::nullopt;
    };
    const auto rest = row("option 2");
    REQUIRE(rest.has_value());

    const F32 x = rest->x + 20.0f;
    const F32 y = rest->y + rest->height * 0.5f;
    auto began = Wheel(x, y, 0.0f, 0.0f);
    began.phase = ScrollPhase::Began;
    host.send(began);
    host.place(ctx, kScreen);
    auto changed = Wheel(x, y, 0.0f, 3.0f);
    changed.phase = ScrollPhase::Changed;
    host.send(changed);
    host.place(ctx, kScreen);

    const auto stretched = row("option 2");
    REQUIRE(stretched.has_value());
    REQUIRE(stretched->y > rest->y);
    host.click(x, stretched->y + stretched->height * 0.5f);
    REQUIRE(selected.has_value());
    CHECK(*selected == 2);
}

TEST_CASE("Reopening a combo dropdown drops the previous opening stretch", "[core][sakura][controls]") {
    const Scene scene;
    std::vector<std::string> options;
    for (U64 index = 0; index < 30; ++index) {
        options.push_back("option " + std::to_string(index));
    }
    Sakura::Combo combo;
    combo.update({.id = "reopen", .options = options, .value = options[0]});
    LayerSlot mount;
    mount.hold(combo, {100.0f, 100.0f, 200.0f, 25.0f});
    LayerHost host({&mount});
    auto ctx = scene.ctx;
    ctx.time = 1.0;
    host.place(ctx, kScreen);
    const auto row = [&]() -> std::optional<Rect> {
        for (auto* label : Find<Sakura::Label>(host.popups)) {
            for (const auto& instance : label->config().instances) {
                if (instance.str == "option 0" && instance.visible) {
                    return instance.rect;
                }
            }
        }
        return std::nullopt;
    };
    host.click(150.0f, 112.0f);
    host.place(ctx, kScreen);
    const auto rest = row();
    REQUIRE(rest.has_value());

    auto stretch = Wheel(rest->x + 20.0f, rest->y + rest->height * 0.5f, 0.0f, 4.0f);
    stretch.phase = ScrollPhase::Changed;
    host.send(stretch);
    host.place(ctx, kScreen);
    REQUIRE(row().has_value());
    REQUIRE(row()->y > rest->y + 1.0f);

    host.click(150.0f, 112.0f);
    host.place(ctx, kScreen);
    REQUIRE_FALSE(row().has_value());
    host.click(150.0f, 112.0f);
    host.place(ctx, kScreen);
    REQUIRE(row().has_value());
    CHECK(row()->y == Catch::Approx(rest->y));
}

TEST_CASE("Pill buttons let wheel events pass to the views around them", "[core][sakura][controls]") {
    const auto ctx = MakeContext();
    Sakura::PillButton button;
    Host host(button);
    button.update({.icon = "!", .label = "Report", .onClick = [] {}});
    host.place(ctx, {0.0f, 0.0f, 120.0f, 28.0f});
    CHECK_FALSE(host.send(Wheel(60.0f, 14.0f, -1.0f)));
    CHECK(host.send(Mouse(MouseEventType::Click, 60.0f, 14.0f)));
}

TEST_CASE("Pill buttons click on release inside and ignore releases they did not start",
          "[core][sakura][controls]") {
    const Scene scene;
    U64 clicked = 0;
    Sakura::PillButton button;
    button.update({.label = "Remove", .height = 34.0f, .onClick = [&] { ++clicked; }});
    Host host(button);
    host.place(scene.ctx, {10.0f, 10.0f, 120.0f, 34.0f});

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 27.0f)));
    CHECK(clicked == 0);
    CHECK(host.send(Mouse(MouseEventType::Release, 60.0f, 27.0f)));
    CHECK(clicked == 1);

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 27.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, 400.0f, 400.0f)));
    CHECK(clicked == 1);

    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 50.0f, 27.0f)));
    CHECK(clicked == 1);

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 27.0f)));
    host.send(Mouse(MouseEventType::Cancel, 50.0f, 27.0f));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 50.0f, 27.0f)));
    CHECK(clicked == 1);
}

TEST_CASE("Outlined pill buttons draw their outline and sit raised on an opaque base", "[core][sakura][controls]") {
    const Scene scene;
    auto ctx = scene.context();
    ctx.palette = DistinctPalette();
    Sakura::PillButton button;
    button.update({.label = "Remove", .colorKey = "tint_red_text", .backgroundColorKey = "tint_red_bg",
                   .hoverColorKey = "tint_red_hover", .outlineColorKey = "tint_red_border", .raised = true,
                   .height = 34.0f});
    Host host(button);
    host.place(ctx, {10.0f, 10.0f, 120.0f, 34.0f});
    const auto boxes = Direct<Sakura::Box>(button);
    REQUIRE(boxes.size() == 4);
    CHECK(boxes[0]->config().instances.front().visible);
    CHECK(boxes[1]->config().instances.front().backgroundColor == ctx.color("pill_field_bg"));
    CHECK(boxes[2]->config().instances.front().backgroundColor == ctx.color("tint_red_bg"));
    const auto& outline = boxes[3]->config();
    CHECK(outline.instances.front().visible);
    CHECK(outline.borderColor == ctx.color("tint_red_border"));
    CHECK_FALSE(outline.topLit);
    CHECK(outline.cornerRadius == 17.0f);

    button.update({.label = "Open", .height = 34.0f});
    host.place(ctx, {10.0f, 10.0f, 120.0f, 34.0f});
    CHECK_FALSE(boxes[0]->config().instances.front().visible);
    CHECK_FALSE(boxes[1]->config().instances.front().visible);
    CHECK_FALSE(boxes[3]->config().instances.front().visible);
}

TEST_CASE("Pill button padding and text size widen the measure and offset the content", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::PillButton button;
    Host host(button);
    button.update({.icon = "+", .label = "Add"});
    const auto base = host.measureOf(scene.ctx, {kInfinite, kInfinite});
    button.update({.icon = "+", .label = "Add", .padLeft = 12.0f, .padRight = 15.0f});
    const auto padded = host.measureOf(scene.ctx, {kInfinite, kInfinite});
    CHECK(padded.x == base.x + 7.0f);
    host.place(scene.ctx, {0.0f, 0.0f, padded.x, padded.y});
    auto* icon = ShownText(button, "+");
    REQUIRE(icon != nullptr);
    CHECK(Peek::Frame(*icon).x == 12.0f);
    button.update({.icon = "+", .label = "Add", .textSize = 18.0f, .padLeft = 12.0f, .padRight = 15.0f});
    CHECK(host.measureOf(scene.ctx, {kInfinite, kInfinite}).x > padded.x);
}

TEST_CASE("Combo dropdowns draw option details right aligned in the secondary color and widen to fit them",
          "[core][sakura][controls]") {
    const Scene scene;
    const std::string detail = "Secondary detail that is much wider than the anchor";
    Sakura::Combo combo;
    combo.update({.id = "details", .options = {"alpha", "beta"}, .details = {"", detail}, .value = "alpha"});
    LayerSlot mount;
    mount.hold(combo, {100.0f, 100.0f, 200.0f, 34.0f});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);

    host.click(150.0f, 117.0f);
    host.place(scene.ctx, kScreen);
    U64 details = 0;
    bool styled = false;
    for (auto* label : Find<Sakura::Label>(host.popups)) {
        for (const auto& instance : label->config().instances) {
            if (instance.str == detail) {
                ++details;
                styled = instance.alignment == Extent2D<I32>{2, 1} &&
                         instance.color == scene.ctx.color("text_secondary") &&
                         label->config().fontName == Sakura::Typography::DisplayFont;
            }
        }
    }
    CHECK(details == 1);
    CHECK(styled);
    CHECK(host.popups.interactiveAt({320.0f, 150.0f}));
}

TEST_CASE("Combo dropdowns without details keep the anchor width", "[core][sakura][controls]") {
    const Scene scene;
    Sakura::Combo plain;
    plain.update({.id = "plain", .options = {"alpha", "beta"}, .value = "alpha"});
    LayerSlot plainMount;
    plainMount.hold(plain, {100.0f, 100.0f, 200.0f, 34.0f});
    LayerHost plainHost({&plainMount});
    plainHost.place(scene.ctx, kScreen);
    plainHost.click(150.0f, 117.0f);
    plainHost.place(scene.ctx, kScreen);
    CHECK(plainHost.popups.interactiveAt({150.0f, 150.0f}));
    CHECK_FALSE(plainHost.popups.interactiveAt({320.0f, 150.0f}));
}

TEST_CASE("Combo dropdowns drop option details that do not fit beside the name", "[core][sakura][controls]") {
    const Scene scene;
    const std::string detail = "Secondary detail that is much wider than the anchor";
    const Jetstream::Rect narrow = {0.0f, 0.0f, 320.0f, 600.0f};
    Sakura::Combo tight;
    tight.update({.id = "tight", .options = {"alpha", "beta"}, .details = {"", detail}, .value = "alpha"});
    LayerSlot tightMount;
    tightMount.hold(tight, {100.0f, 100.0f, 200.0f, 34.0f});
    LayerHost tightHost({&tightMount});
    tightHost.place(scene.ctx, narrow);
    tightHost.click(150.0f, 117.0f);
    tightHost.place(scene.ctx, narrow);
    bool named = false;
    bool crowded = false;
    for (auto* label : Find<Sakura::Label>(tightHost.popups)) {
        for (const auto& instance : label->config().instances) {
            named = named || instance.str == "beta";
            crowded = crowded || instance.str == detail;
        }
    }
    CHECK(named);
    CHECK_FALSE(crowded);
}

TEST_CASE("Combos draw a pill with a chevron and list their options in the display font",
          "[core][sakura][controls]") {
    const Scene scene;
    Sakura::Combo combo;
    combo.update({.id = "pill", .options = {"alpha", "beta"}, .value = "alpha"});
    LayerSlot mount;
    mount.hold(combo, {100.0f, 100.0f, 200.0f, 34.0f});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);

    bool chevron = false;
    bool preview = false;
    for (auto* label : Find<Sakura::Label>(combo)) {
        for (const auto& instance : label->config().instances) {
            chevron = chevron || (instance.visible && instance.str == ICON_LC_CHEVRON_DOWN &&
                                  label->config().fontName == Sakura::Typography::IconFont);
            preview = preview || (instance.visible && instance.str == "alpha" &&
                                  label->config().fontName == Sakura::Typography::DisplayFont);
        }
    }
    CHECK(chevron);
    CHECK(preview);

    host.click(150.0f, 117.0f);
    host.place(scene.ctx, kScreen);
    bool listed = false;
    for (auto* label : Find<Sakura::Label>(host.popups)) {
        for (const auto& instance : label->config().instances) {
            listed = listed || (instance.visible && instance.str == "beta" &&
                                label->config().fontName == Sakura::Typography::DisplayFont);
        }
    }
    CHECK(listed);
}
