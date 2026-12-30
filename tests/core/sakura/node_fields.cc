#include <catch2/catch_test_macros.hpp>

#include "fonts.hh"
#include "component_harness.hh"
#include "typist.hh"

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/layer.hh>
#include <jetstream/render/sakura/components/node/bool_input.hh>
#include <jetstream/render/sakura/components/node/channel_picker.hh>
#include <jetstream/render/sakura/components/node/combo.hh>
#include <jetstream/render/sakura/components/node/content_stack.hh>
#include <jetstream/render/sakura/components/node/device_picker.hh>
#include <jetstream/render/sakura/components/node/field.hh>
#include <jetstream/render/sakura/components/node/field_grid.hh>
#include <jetstream/render/sakura/components/node/field_panel.hh>
#include <jetstream/render/sakura/components/node/float_input.hh>
#include <jetstream/render/sakura/components/node/input_row.hh>
#include <jetstream/render/sakura/components/node/int_input.hh>
#include <jetstream/render/sakura/components/node/label.hh>
#include <jetstream/render/sakura/components/node/path_input.hh>
#include <jetstream/render/sakura/components/node/playback.hh>
#include <jetstream/render/sakura/components/node/progress_bar.hh>
#include <jetstream/render/sakura/components/node/range_input.hh>
#include <jetstream/render/sakura/components/node/stream_scope.hh>
#include <jetstream/render/sakura/components/node/surface.hh>
#include <jetstream/render/sakura/components/table.hh>
#include <jetstream/render/sakura/components/node/text_input.hh>
#include <jetstream/render/sakura/components/node/uint_input.hh>
#include <jetstream/render/sakura/components/text_grid.hh>

#include "harness.hh"
#include "compositor/default/views/components/tooltip.hh"
#include "compositor/default/views/flowgraph/editor/config/base.hh"
#include "compositor/default/views/flowgraph/editor/field_tooltip.hh"
#include "render/sakura/metrics.hh"
#include "render/sakura/detail/text_metrics.hh"
#include "scene.hh"

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace Jetstream;
using namespace SakuraTest;

namespace {


constexpr const char* kTags = "[core][sakura][node-fields]";

Extent2D<F32> MeasureOf(const Sakura::Context& ctx, Sakura::Component& component, Extent2D<F32> available) {
    Host host(component);
    return host.measureOf(ctx, available);
}

constexpr const char* kRetentionTags = "[core][sakura][node-fields][retention]";

Sakura::Context NodeContext(Render::Window* window) {
    auto ctx = MakeContext();
    ctx.render = window;
    ctx.palette = DistinctPalette();
    ctx.fontSize = Sakura::kNodeFont;
    ctx.mouse = Extent2D<F32>{790.0f, 590.0f};
    return ctx;
}

struct Pointer {
    LayerHost& host;
    Frames& frames;

    bool send(const MouseEvent& event) {
        if (event.type != MouseEventType::Leave && event.type != MouseEventType::Cancel) {
            frames.ctx.mouse = event.position;
        }
        return host.send(event);
    }
};

struct Bench {
    MonoFontWindow window;
    LayerSlot slot;
    LayerHost host{std::vector<Sakura::Layer*>{&slot}};
    Frames frames{host, kScreen, NodeContext(&window)};
    Pointer pointer{host, frames};
    U64 rebuilds = 0;
    U64 restructures = 0;

    Bench(Sakura::Component& component, Rect at) {
        slot.hold(component, at);
    }

    std::function<bool(const MouseEvent&)> sender() {
        return [this](const MouseEvent& event) {
            return pointer.send(event);
        };
    }

    template<typename Update>
    bool settle(Update update) {
        if (!frames.settle(update) || !Retains(frames, update)) {
            return false;
        }
        rebuilds = frames.rebuilds;
        restructures = frames.restructures;
        return true;
    }

    bool unchanged() const {
        return frames.rebuilds == rebuilds && frames.restructures == restructures;
    }
};

template<typename Update>
void CheckRepaintOnly(Frames& frames, Update update) {
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));
}

template<typename Update>
void CheckRestructuresOnce(Frames& frames, Update update) {
    const U64 restructures = frames.restructures;
    const U64 rebuilds = frames.rebuilds;
    const auto stats = frames.run(update);
    CHECK(stats.restructured);
    CHECK_FALSE(stats.rebuilt);
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));
    CHECK(frames.restructures == restructures + 1);
    CHECK(frames.rebuilds == rebuilds);
}

template<typename T>
std::vector<T*> ChildrenOf(const Sakura::Component& component) {
    std::vector<T*> result;
    for (auto* child : Peek::Children(component)) {
        if (auto* typed = dynamic_cast<T*>(child)) {
            result.push_back(typed);
        }
    }
    return result;
}

Sakura::NodeStreamScope::Config StreamScopeConfig() {
    return {
        .id = "scope",
        .history = {{.fill = 0.1f}, {.fill = 0.6f, .colorKey = "progress_warning"}, {.fill = 0.9f, .colorKey = "progress_error"}},
        .samples = 3,
        .threshold = 0.5f,
        .thresholdColorKey = "progress_warning",
        .caption = "Buffer",
        .fill = {.text = "90%", .colorKey = "progress_error"},
        .rate = {.text = "16.0 MB/s"},
        .loss = {.label = "Loss", .text = "0.0%"},
    };
}

bool Mounted(const Sakura::Component& parent, const Sakura::Component& child) {
    const auto& children = Peek::Children(parent);
    return std::find(children.begin(), children.end(), &child) != children.end();
}

Sakura::NodeDevicePicker::Config DevicePickerConfig(std::vector<U64>& selections) {
    return {
        .id = "device-picker",
        .options = {
            {.title = "None", .note = "No radio selected", .muted = true},
            {.title = "Radio A", .tags = {"Driver", "S/N 0001", "1 CH"}},
            {.title = "Radio B", .tags = {"Driver", "S/N 0002", "2 CH"}},
        },
        .selected = 1,
        .placeholder = {.title = "None", .note = "No radio selected", .muted = true},
        .onSelect = [&selections](U64 index) { selections.push_back(index); },
    };
}

}  // namespace

TEST_CASE("Node fields place their child below a card label and keep the card height as a floor", kTags) {
    const auto ctx = MakeContext();
    Probe child({0.0f, 21.0f});
    Sakura::NodeField field;
    field.update({.id = "gain", .label = "Gain", .content = &child});
    Host host(field);

    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 34.25f});
    host.place(ctx, {10.0f, 20.0f, 300.0f, 34.25f});
    CHECK(child.laidFrame == Rect{10.0f, 33.25f, 300.0f, 21.0f});

    child.resize({0.0f, 5.0f});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 29.0f});
    host.place(ctx, {10.0f, 20.0f, 300.0f, 29.0f});
    CHECK(child.laidFrame == Rect{10.0f, 33.25f, 300.0f, 15.75f});
}

TEST_CASE("Node fields without a card or title move the child up and drop the height floor", kTags) {
    const auto ctx = MakeContext();
    Probe child({0.0f, 5.0f});
    Sakura::NodeField field;
    Host host(field);

    field.update({.id = "plain", .label = "Gain", .background = false, .content = &child});
    CHECK(host.measureOf(ctx, {200.0f, kInfinite}) == Extent2D<F32>{200.0f, 20.25f});
    host.place(ctx, {0.0f, 0.0f, 200.0f, 20.25f});
    CHECK(child.laidFrame == Rect{0.0f, 15.25f, 200.0f, 5.0f});

    field.update({.id = "plain", .label = "Gain", .title = false, .content = &child});
    CHECK(host.measureOf(ctx, {200.0f, kInfinite}) == Extent2D<F32>{200.0f, 5.0f});
    host.place(ctx, {0.0f, 0.0f, 200.0f, 5.0f});
    CHECK(child.laidFrame == Rect{0.0f, 0.0f, 200.0f, 5.0f});

    field.update({.id = "plain", .content = &child});
    CHECK(host.measureOf(ctx, {200.0f, kInfinite}) == Extent2D<F32>{200.0f, 5.0f});
}

TEST_CASE("Node field label offsets and card floor scale with the pixel ratio", kTags) {
    auto ctx = MakeContext();
    ctx.pixelRatio = 2.0f;
    Probe child({0.0f, 21.0f});
    Sakura::NodeField field;
    field.update({.id = "gain", .label = "Gain", .content = &child});
    Host host(field);

    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 58.0f});
    child.resize({0.0f, 40.0f});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 66.5f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 66.5f});
    CHECK(child.laidFrame == Rect{0.0f, 26.5f, 300.0f, 40.0f});
}

TEST_CASE("Node fields show only their configured content", kTags) {
    const auto ctx = MakeContext();
    Probe first({0.0f, 21.0f});
    Probe second({0.0f, 40.0f});
    Sakura::NodeField field;
    Host host(field);

    field.update({.id = "swap", .label = "Value", .content = &first});
    CHECK(first.visible());
    CHECK(host.measureOf(ctx, {100.0f, kInfinite}).y == 34.25f);

    field.update({.id = "swap", .label = "Value", .content = &second});
    CHECK_FALSE(first.visible());
    CHECK(second.visible());
    CHECK(host.measureOf(ctx, {100.0f, kInfinite}).y == 53.25f);
    host.place(ctx, {0.0f, 0.0f, 100.0f, 53.25f});
    CHECK(second.layouts == 1);
    CHECK(first.layouts == 0);

    field.update({.id = "swap", .label = "Value", .content = &first});
    CHECK(first.visible());
    CHECK_FALSE(second.visible());

    field.update({.id = "swap", .label = "Value"});
    CHECK_FALSE(first.visible());
    CHECK(host.measureOf(ctx, {100.0f, kInfinite}).y == 29.0f);
}

TEST_CASE("Node field labels request their tooltip at the mouse after the hover delay", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    ctx.hoverDelay = 0.5f;
    Probe tip({100.0f, 20.0f});
    Probe child({0.0f, 21.0f});
    Sakura::NodeField field;
    field.update({.id = "gain", .label = "Gain", .tooltip = {.content = [&] { return &tip; }}, .content = &child});
    LayerSlot slot;
    slot.hold(field, {100.0f, 100.0f, 300.0f, 34.25f});
    LayerHost host({&slot});

    const auto hover = [&](F32 x, F32 y) {
        ctx.mouse = Extent2D<F32>{x, y};
        host.send(Mouse(MouseEventType::Move, x, y));
    };
    host.place(ctx, kScreen);
    hover(110.0f, 106.0f);
    ctx.time = 1.0;
    host.place(ctx, kScreen);
    CHECK(tip.layouts == 0);

    ctx.time = 1.6;
    host.place(ctx, kScreen);
    REQUIRE(tip.layouts == 1);
    CHECK(tip.laidFrame == Rect{122.0f, 142.0f, 100.0f, 20.0f});

    hover(110.0f, 125.0f);
    host.place(ctx, kScreen);
    CHECK_FALSE(tip.visible());

    hover(110.0f, 106.0f);
    ctx.time = 1.7;
    host.place(ctx, kScreen);
    CHECK_FALSE(tip.visible());
    ctx.time = 2.2;
    host.place(ctx, kScreen);
    CHECK(tip.visible());
}

TEST_CASE("Node field labels with a lazily prepared tooltip show it after the delay without further input", kTags) {
    Probe tip({100.0f, 20.0f});
    Probe child({0.0f, 21.0f});
    Tooltip tooltip;
    Sakura::NodeField field;
    Bench bench(field, {100.0f, 100.0f, 300.0f, 34.25f});
    bench.frames.verify = false;
    bench.frames.timeStep = 0.1;
    bench.frames.ctx.hoverDelay = 0.25f;
    const auto update = [&] {
        if (tooltip.requested()) {
            tooltip.update({.id = "gain", .content = &tip});
        }
        field.update({.id = "gain", .label = "Gain", .tooltip = {.content = [&] { return tooltip.show(); }}, .content = &child});
    };
    const auto shown = [&] {
        const auto probes = Find<Probe>(bench.host);
        return std::find(probes.begin(), probes.end(), &tip) != probes.end();
    };
    REQUIRE(bench.settle(update));

    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 106.0f));
    for (U64 frame = 0; frame < 8; ++frame) {
        bench.frames.run(update);
    }
    CHECK(shown());
    CHECK(tip.layouts > 0);
    CHECK(Retains(bench.frames, update));

    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 125.0f));
    bench.frames.run(update);
    CHECK_FALSE(shown());
    CHECK(Retains(bench.frames, update));
}

TEST_CASE("Node field tooltips follow the pointer along the label and stay clean while it rests", kTags) {
    Probe tip({100.0f, 20.0f});
    Probe child({0.0f, 21.0f});
    Sakura::NodeField field;
    Bench bench(field, {100.0f, 100.0f, 300.0f, 34.25f});
    bench.frames.verify = false;
    bench.frames.timeStep = 0.1;
    bench.frames.ctx.hoverDelay = 0.25f;
    const auto update = [&] {
        field.update({.id = "gain", .label = "Gain", .tooltip = {.content = [&] { return &tip; }}, .content = &child});
    };
    REQUIRE(bench.settle(update));

    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 106.0f));
    for (U64 frame = 0; frame < 5; ++frame) {
        bench.frames.run(update);
    }
    REQUIRE(tip.visible());
    const Rect entered = tip.currentFrame();
    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 106.0f));
    CHECK(bench.frames.run(update).clean());

    bench.pointer.send(Mouse(MouseEventType::Move, 120.0f, 107.0f));
    bench.frames.run(update);
    CHECK(tip.visible());
    CHECK(tip.currentFrame().x == entered.x + 10.0f);
    CHECK(tip.currentFrame().y == entered.y + 1.0f);
    CHECK(Retains(bench.frames, update));

    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 125.0f));
    bench.frames.run(update);
    CHECK_FALSE(tip.visible());
    CHECK(QuietMoves(bench.frames, update, {{120.0f, 126.0f}, {130.0f, 127.0f}}, bench.sender()));
}

TEST_CASE("Node field tooltips follow the pointer while help is missing and show when help returns under it", kTags) {
    Probe tip({100.0f, 20.0f});
    Probe child({0.0f, 21.0f});
    Sakura::NodeField field;
    Bench bench(field, {100.0f, 100.0f, 300.0f, 34.25f});
    bench.frames.verify = false;
    bench.frames.timeStep = 0.1;
    bench.frames.ctx.hoverDelay = 0.25f;
    bool help = true;
    const auto update = [&] {
        field.update({.id = "gain",
                      .label = "Gain",
                      .tooltip = help ? Sakura::NodeOverlay{.content = [&] { return &tip; }} : Sakura::NodeOverlay{},
                      .content = &child});
    };
    const auto shown = [&] {
        const auto probes = Find<Probe>(bench.host);
        return std::find(probes.begin(), probes.end(), &tip) != probes.end();
    };
    const auto wait = [&] {
        for (U64 frame = 0; frame < 6; ++frame) {
            bench.frames.run(update);
        }
    };
    REQUIRE(bench.settle(update));

    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 106.0f));
    wait();
    REQUIRE(shown());
    help = false;
    wait();
    REQUIRE_FALSE(shown());
    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 125.0f));
    wait();
    help = true;
    wait();
    CHECK_FALSE(shown());

    help = false;
    wait();
    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 106.0f));
    wait();
    REQUIRE_FALSE(shown());
    help = true;
    wait();
    CHECK(shown());
}

TEST_CASE("Node path inputs follow the pointer while their tooltip is unavailable", kTags) {
    Probe tip({100.0f, 20.0f});
    Sakura::NodePathInput path;
    Bench bench(path, {0.0f, 100.0f, 300.0f, 21.0f});
    bench.frames.verify = false;
    bench.frames.timeStep = 0.1;
    bench.frames.ctx.hoverDelay = 0.25f;
    std::string value = "/tmp/capture.bin";
    const auto update = [&] {
        path.update({.id = "path", .value = value, .tooltip = {.content = [&] { return &tip; }}});
    };
    const auto shown = [&] {
        const auto probes = Find<Probe>(bench.host);
        return std::find(probes.begin(), probes.end(), &tip) != probes.end();
    };
    const auto wait = [&] {
        for (U64 frame = 0; frame < 6; ++frame) {
            bench.frames.run(update);
        }
    };
    REQUIRE(bench.settle(update));

    value.clear();
    wait();
    bench.pointer.send(Mouse(MouseEventType::Move, 50.0f, 110.0f));
    wait();
    REQUIRE_FALSE(shown());
    value = "/tmp/capture.bin";
    wait();
    CHECK(shown());

    value.clear();
    wait();
    bench.pointer.send(Mouse(MouseEventType::Move, 50.0f, 300.0f));
    wait();
    value = "/tmp/capture.bin";
    wait();
    CHECK_FALSE(shown());
}

TEST_CASE("Node field tooltips and hover clear when the pointer is cancelled", kTags) {
    Probe tip({100.0f, 20.0f});
    Probe child({0.0f, 21.0f});
    Sakura::NodeField field;
    Bench bench(field, {100.0f, 100.0f, 300.0f, 34.25f});
    bench.frames.verify = false;
    bench.frames.timeStep = 0.1;
    bench.frames.ctx.hoverDelay = 0.25f;
    const auto update = [&] {
        field.update({.id = "gain", .label = "Gain", .tooltip = {.content = [&] { return &tip; }}, .content = &child});
    };
    const auto shown = [&] {
        const auto probes = Find<Probe>(bench.host);
        return std::find(probes.begin(), probes.end(), &tip) != probes.end();
    };
    REQUIRE(bench.settle(update));
    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 106.0f));
    for (U64 frame = 0; frame < 6; ++frame) {
        bench.frames.run(update);
    }
    REQUIRE(shown());

    bench.pointer.send(Mouse(MouseEventType::Cancel, 110.0f, 106.0f));
    bench.frames.run(update);
    CHECK_FALSE(shown());
    CHECK(bench.frames.run(update).clean());
}

TEST_CASE("Node field grids split into as many 140 pixel columns as fit and stretch rows to the tallest item", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 21.0f});
    Probe b({0.0f, 30.0f});
    Probe c({0.0f, 10.0f});
    Sakura::NodeFieldGrid grid;
    grid.update({.id = "grid", .items = {{.child = &a}, {.child = &b}, {.child = &c}}});
    Host host(grid);

    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 42.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 42.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 149.0f, 30.0f});
    CHECK(b.laidFrame == Rect{151.0f, 0.0f, 149.0f, 30.0f});
    CHECK(c.laidFrame == Rect{0.0f, 32.0f, 149.0f, 10.0f});

    CHECK(host.measureOf(ctx, {424.0f, kInfinite}) == Extent2D<F32>{424.0f, 30.0f});
    host.place(ctx, {0.0f, 0.0f, 424.0f, 30.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 140.0f, 30.0f});
    CHECK(b.laidFrame == Rect{142.0f, 0.0f, 140.0f, 30.0f});
    CHECK(c.laidFrame == Rect{284.0f, 0.0f, 140.0f, 30.0f});

    CHECK(host.measureOf(ctx, {282.0f, kInfinite}).y == 42.0f);
    CHECK(host.measureOf(ctx, {281.0f, kInfinite}) == Extent2D<F32>{281.0f, 65.0f});
    host.place(ctx, {0.0f, 0.0f, 281.0f, 65.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 281.0f, 21.0f});
    CHECK(b.laidFrame == Rect{0.0f, 23.0f, 281.0f, 30.0f});
    CHECK(c.laidFrame == Rect{0.0f, 55.0f, 281.0f, 10.0f});
}

TEST_CASE("Node field grids measured without a width bound stack in one finite column", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 21.0f});
    Probe b({0.0f, 30.0f});
    Sakura::NodeFieldGrid grid;
    grid.update({.id = "unbounded-grid", .items = {{.child = &a}, {.child = &b}}});
    Host host(grid);

    const auto size = host.measureOf(ctx, {kInfinite, kInfinite});
    CHECK(std::isfinite(size.x));
    CHECK(size.y == 53.0f);
}

TEST_CASE("Node field grids keep painted cell gaps uniform at fractional DPI and zoom", kTags) {
    const F32 scale = GENERATE(0.7f, 0.9f, 1.0f, 1.25f, 1.5f, 1.8f, 2.0f);
    const F32 origin = GENERATE(10.25f, 10.75f);
    const U64 columns = GENERATE(1, 2, 3);
    CAPTURE(scale, origin, columns);
    const Scene scene;
    auto ctx = scene.context();
    ctx.pixelRatio = scale;
    ctx.fontSize = Sakura::kNodeFont;
    std::vector<std::unique_ptr<Sakura::Component>> inputs;
    std::vector<std::unique_ptr<Sakura::NodeField>> fields;
    Sakura::NodeFieldGrid grid;
    Sakura::NodeFieldGrid::Config config;
    for (U64 i = 0; i < 11; ++i) {
        if (i % 2 == 0) {
            auto input = std::make_unique<Sakura::NodeCombo>();
            input->update({.value = "Client"});
            inputs.push_back(std::move(input));
        } else {
            auto input = std::make_unique<Sakura::NodeTextInput>();
            input->update({.value = "127.0.0.1"});
            inputs.push_back(std::move(input));
        }
        auto field = std::make_unique<Sakura::NodeField>();
        field->update({.label = "Value", .content = inputs.back().get()});
        config.items.push_back({.child = field.get()});
        fields.push_back(std::move(field));
    }
    grid.update(std::move(config));
    Host host(grid);
    const F32 width = 150.0f * columns * scale + 0.3f;
    const auto size = host.measureOf(ctx, {width, kInfinite});
    host.place(ctx, {origin, origin, size.x, size.y});

    std::vector<Rect> painted;
    for (const auto& field : fields) {
        std::optional<Rect> bounds;
        for (const auto* box : Find<Sakura::Box>(*field)) {
            for (const auto& instance : box->config().instances) {
                if (instance.visible && !instance.rect.empty() && instance.backgroundColor.a > 0.0f) {
                    bounds = bounds ? Sakura::Union(*bounds, instance.rect) : instance.rect;
                }
            }
        }
        REQUIRE(bounds.has_value());
        painted.push_back(*bounds);
    }
    const F32 gap = painted[columns].y - painted.front().bottom();
    CHECK(gap >= 1.0f);
    for (U64 i = 0; i < painted.size(); ++i) {
        CAPTURE(i);
        if (i >= columns) {
            CHECK(painted[i].y - painted[i - columns].bottom() == gap);
        }
        if (i % columns != 0) {
            CHECK(painted[i].x - painted[i - 1].right() == gap);
        }
    }
}

TEST_CASE("Full width node grid items break the column groups around them", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 21.0f});
    Probe b({0.0f, 30.0f});
    Probe c({0.0f, 10.0f});
    Probe d({0.0f, 21.0f});
    Sakura::NodeFieldGrid grid;
    grid.update({.id = "grid", .items = {
        {.child = &a},
        {.child = &b, .fullWidth = true},
        {.child = &c},
        {.child = &d},
    }});
    Host host(grid);

    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 76.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 76.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 300.0f, 21.0f});
    CHECK(b.laidFrame == Rect{0.0f, 23.0f, 300.0f, 30.0f});
    CHECK(c.laidFrame == Rect{0.0f, 55.0f, 149.0f, 21.0f});
    CHECK(d.laidFrame == Rect{151.0f, 55.0f, 149.0f, 21.0f});

    grid.update({.id = "grid"});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 0.0f});
}

TEST_CASE("Node field grid columns and full width rows preserve the parent clip at every pixel ratio", kTags) {
    const F32 scale = GENERATE(1.0f, 2.0f);
    const U64 columns = GENERATE(1, 2, 3);
    const bool fullWidth = GENERATE(false, true);
    auto ctx = MakeContext();
    ctx.pixelRatio = scale;
    std::vector<std::unique_ptr<Probe>> probes;
    Sakura::NodeFieldGrid grid;
    Sakura::NodeFieldGrid::Config config{.id = "clipped-grid"};
    for (U64 i = 0; i < columns * 2; ++i) {
        probes.push_back(std::make_unique<Probe>(Extent2D<F32>{0.0f, 40.0f * scale}));
        config.items.push_back({.child = probes.back().get(), .fullWidth = fullWidth});
    }
    grid.update(std::move(config));
    const F32 width = 160.0f * columns * scale;
    Place placement(grid, {100.0f, 100.0f, width, 300.0f * scale});
    Host host(placement, true);
    const Rect clip{100.0f, 100.0f + 5.0f * scale, width - 20.0f * scale, 50.0f * scale};
    host.place(ctx, clip);
    CHECK(Peek::Clip(host) == clip);
    REQUIRE_FALSE(probes.front()->laidClip.empty());
    for (const auto& probe : probes) {
        if (!probe->laidClip.empty()) {
            CHECK(probe->laidClip.x >= clip.x);
            CHECK(probe->laidClip.y >= clip.y);
            CHECK(probe->laidClip.right() <= clip.right());
            CHECK(probe->laidClip.bottom() <= clip.bottom());
        }
    }
}

TEST_CASE("Node content stacks space items by default, custom and trailing gaps and skip hidden items", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 20.0f});
    Probe b({0.0f, 30.0f});
    Probe c({0.0f, 10.0f});
    Probe d({0.0f, 15.0f});
    Sakura::NodeContentStack stack;
    stack.update({.id = "stack", .items = {
        {.child = &a},
        {.child = &b, .gap = 4.0f},
        {.child = &c, .trailingGap = 6.0f},
        {.child = &d},
    }});
    Host host(stack);

    CHECK(Sakura::NodeContentStack::Spacing == 8.0f);
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 101.0f});
    host.place(ctx, {0.0f, 10.0f, 300.0f, 101.0f});
    CHECK(a.laidFrame == Rect{0.0f, 10.0f, 300.0f, 20.0f});
    CHECK(b.laidFrame == Rect{0.0f, 34.0f, 300.0f, 30.0f});
    CHECK(c.laidFrame == Rect{0.0f, 72.0f, 300.0f, 10.0f});
    CHECK(d.laidFrame == Rect{0.0f, 96.0f, 300.0f, 15.0f});
    CHECK_FALSE(stack.empty());
    CHECK(stack.leadingGap() == 8.0f);
    CHECK_FALSE(stack.hasFlexible());

    b.setVisible(false);
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}).y == 67.0f);

    a.setVisible(false);
    b.setVisible(true);
    CHECK(stack.leadingGap() == 4.0f);
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}).y == 77.0f);
    host.place(ctx, {0.0f, 0.0f, 300.0f, 77.0f});
    CHECK(b.laidFrame == Rect{0.0f, 0.0f, 300.0f, 30.0f});

    for (auto* probe : {&b, &c, &d}) {
        probe->setVisible(false);
    }
    CHECK(stack.empty());
    CHECK(stack.leadingGap() == 8.0f);
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}).y == 0.0f);
}

TEST_CASE("Flexible node stack items share the leftover height by grow and never shrink below their minimum",
          kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 20.0f});
    Probe b({0.0f, 10.0f});
    Probe c({0.0f, 40.0f});
    Sakura::NodeContentStack stack;
    stack.update({.id = "stack", .items = {
        {.child = &a},
        {.child = &b, .flex = Sakura::NodeContentStack::Flex{.minimum = 50.0f, .grow = 1.0f}},
        {.child = &c, .flex = Sakura::NodeContentStack::Flex{.minimum = 30.0f, .grow = 3.0f}},
    }});
    Host host(stack);

    CHECK(stack.hasFlexible());
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 126.0f});

    host.place(ctx, {0.0f, 0.0f, 300.0f, 200.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 300.0f, 20.0f});
    CHECK(b.laidFrame == Rect{0.0f, 28.0f, 300.0f, 71.0f});
    CHECK(c.laidFrame == Rect{0.0f, 107.0f, 300.0f, 93.0f});

    host.place(ctx, {0.0f, 0.0f, 300.0f, 60.0f});
    CHECK(b.laidFrame == Rect{0.0f, 28.0f, 300.0f, 50.0f});
    CHECK(c.laidFrame == Rect{0.0f, 86.0f, 300.0f, 30.0f});
}

TEST_CASE("Node splitters highlight only the hovered or dragged gap", kTags) {
    const auto ctx = MakeContext();
    Probe a, b, c;
    Sakura::NodeContentStack stack;
    const Sakura::NodeContentStack::Flex flex{.minimum = 50.0f, .resizable = true};
    stack.update({.items = {
        {.child = &a, .flex = flex},
        {.child = &b, .flex = flex},
        {.child = &c, .flex = flex},
    }});
    Host host(stack);
    const Rect bounds{0.0f, 0.0f, 300.0f, 316.0f};
    host.place(ctx, bounds);
    const auto boxes = Find<Sakura::Box>(stack);
    REQUIRE(boxes.size() == 1);
    const auto& handles = boxes.front()->config().instances;
    REQUIRE(handles.size() == 2);
    CHECK_FALSE(handles[0].visible);
    CHECK_FALSE(handles[1].visible);

    const auto send = [&](MouseEventType type, F32 y) {
        host.send(Mouse(type, 20.0f, y));
        host.place(ctx, bounds);
    };
    send(MouseEventType::Move, 104.0f);
    CHECK(handles[0].visible);
    CHECK(handles[0].backgroundColor == ctx.color("separator_hovered"));
    CHECK_FALSE(handles[1].visible);
    send(MouseEventType::Move, 212.0f);
    CHECK_FALSE(handles[0].visible);
    CHECK(handles[1].visible);
    send(MouseEventType::Leave, 212.0f);
    CHECK_FALSE(handles[1].visible);

    send(MouseEventType::Move, 104.0f);
    send(MouseEventType::Click, 104.0f);
    send(MouseEventType::Move, 190.0f);
    CHECK(handles[0].visible);
    CHECK_FALSE(handles[1].visible);
    send(MouseEventType::Release, 190.0f);
    CHECK_FALSE(handles[0].visible);
    CHECK_FALSE(handles[1].visible);
}

TEST_CASE("Released node splitters let both plots grow on the next resize", kTags) {
    const F32 delta = GENERATE(0.0f, 20.0f);
    const auto ctx = MakeContext();
    Probe a, b;
    Sakura::NodeContentStack stack;
    using Flex = Sakura::NodeContentStack::Flex;
    const auto update = [&](F32 offset) {
        stack.update({.items = {
            {.child = &a, .flex = Flex{.minimum = 50.0f, .basis = 100.0f + offset, .resizable = true}},
            {.child = &b, .flex = Flex{.minimum = 50.0f, .basis = 100.0f - offset, .resizable = true}},
        }});
    };
    update(0.0f);
    Host host(stack);
    const Rect bounds{0.0f, 0.0f, 300.0f, 208.0f};
    host.place(ctx, bounds);
    host.send(Mouse(MouseEventType::Click, 20.0f, 104.0f));
    host.send(Mouse(MouseEventType::Move, 20.0f, 104.0f + delta));
    host.place(ctx, bounds);
    REQUIRE(a.laidFrame.height == 100.0f + delta);
    const bool saved = GENERATE(false, true);
    const F32 basis = saved ? delta : 0.0f;
    update(basis);
    host.place(ctx, bounds);
    host.send(Mouse(MouseEventType::Release, 20.0f, 104.0f + delta));
    host.place(ctx, bounds);
    host.place(ctx, {0.0f, 0.0f, 300.0f, 248.0f});
    CHECK(a.laidFrame.height == 120.0f + basis);
    CHECK(b.laidFrame.height == 120.0f - basis);
}

TEST_CASE("Clicking a node splitter without moving preserves fractional plot heights", kTags) {
    const bool atMinimum = GENERATE(false, true);
    auto ctx = MakeContext();
    ctx.pixelRatio = 0.8f;
    Probe a, b, c;
    Sakura::NodeContentStack stack;
    const auto flex = [](F32 height) {
        return Sakura::NodeContentStack::Flex{.minimum = 150.0f, .basis = height, .resizable = true};
    };
    stack.update({.items = {
        {.child = &a, .flex = flex(atMinimum ? 153.0f : 200.0f)},
        {.child = &b, .flex = flex(atMinimum ? 150.0f : 201.0f)},
        {.child = &c, .flex = flex(atMinimum ? 152.0f : 204.0f)},
    }});
    Host host(stack);
    const Rect bounds{0.0f, 0.0f, 300.0f, atMinimum ? 376.0f : 496.0f};
    host.place(ctx, bounds);
    const auto upper = a.laidFrame;
    const auto lower = b.laidFrame;
    const F32 gap = (upper.bottom() + lower.y) * 0.5f;
    for (const auto type : {MouseEventType::Click, MouseEventType::Release}) {
        REQUIRE(host.send(Mouse(type, 20.0f, gap)));
        host.place(ctx, bounds);
        CHECK(a.laidFrame == upper);
        CHECK(b.laidFrame == lower);
    }
}

TEST_CASE("Node splitters settle and repaint only on hover and drag changes", kRetentionTags) {
    Probe a, b;
    Sakura::NodeContentStack stack;
    Bench bench(stack, {10.0f, 10.0f, 300.0f, 208.0f});
    const Sakura::NodeContentStack::Flex flex{.minimum = 50.0f, .resizable = true};
    const auto update = [&] {
        stack.update({.items = {
            {.child = &a, .flex = flex},
            {.child = &b, .flex = flex},
        }});
    };
    REQUIRE(bench.settle(update));
    CheckHoverRepaintsOnce(bench.frames, bench.pointer, update, {160.0f, 114.0f}, {600.0f, 400.0f});
    CheckLeaveRepaintsOnce(bench.frames, bench.pointer, update, {160.0f, 114.0f});

    bench.pointer.send(Mouse(MouseEventType::Move, 160.0f, 114.0f));
    CheckRepaintOnly(bench.frames, update);
    bench.pointer.send(Mouse(MouseEventType::Click, 160.0f, 114.0f));
    REQUIRE(bench.frames.settle(update));
    bench.pointer.send(Mouse(MouseEventType::Move, 160.0f, 134.0f));
    CheckRepaintOnly(bench.frames, update);
    CHECK(QuietMoves(bench.frames, update, {{160.0f, 134.0f}, {170.0f, 134.0f}}, bench.sender()));
    bench.pointer.send(Mouse(MouseEventType::Release, 170.0f, 134.0f));
    REQUIRE(bench.frames.settle(update));
    CHECK(Retains(bench.frames, update));
    CHECK(bench.unchanged());
}

TEST_CASE("Node content stack metrics report natural, fixed, minimum and flexible basis heights", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 20.0f});
    Probe b({0.0f, 10.0f});
    Probe c({0.0f, 40.0f});
    Sakura::NodeContentStack stack;
    stack.update({.id = "stack", .items = {
        {.child = &a},
        {.child = &b, .flex = Sakura::NodeContentStack::Flex{.minimum = 50.0f, .basis = 60.0f}},
        {.child = &c, .flex = Sakura::NodeContentStack::Flex{.minimum = 30.0f}},
    }});

    const auto metrics = stack.metrics(ctx, 300.0f);
    CHECK(metrics.natural == 126.0f);
    CHECK(metrics.fixed == 36.0f);
    CHECK(metrics.minimum == 116.0f);
    CHECK(metrics.flexibleBasis == 90.0f);

    auto doubled = ctx;
    doubled.pixelRatio = 2.0f;
    const auto scaled = stack.metrics(doubled, 300.0f);
    CHECK(scaled.fixed == 52.0f);
    CHECK(scaled.minimum == 212.0f);
    CHECK(scaled.flexibleBasis == 180.0f);
}

TEST_CASE("Node content stacks keep repeated painted gaps uniform at fractional DPI and zoom", kTags) {
    const F32 scale = GENERATE(0.7f, 0.9f, 1.0f, 1.25f, 1.5f, 1.8f, 2.0f);
    const F32 origin = GENERATE(10.25f, 10.75f);
    CAPTURE(scale, origin);
    const Scene scene;
    auto ctx = scene.context();
    ctx.pixelRatio = scale;
    ctx.fontSize = Sakura::kNodeFont;

    std::vector<std::unique_ptr<Sakura::NodeTextInput>> inputs;
    std::vector<std::unique_ptr<Sakura::NodeField>> fields;
    const auto makeField = [&](const std::string& label) {
        auto input = std::make_unique<Sakura::NodeTextInput>();
        input->update({.value = "127.0.0.1"});
        auto field = std::make_unique<Sakura::NodeField>();
        field->update({.label = label, .content = input.get()});
        inputs.push_back(std::move(input));
        fields.push_back(std::move(field));
        return fields.back().get();
    };
    Sakura::NodeFieldGrid grid;
    Sakura::NodeFieldGrid::Config gridConfig;
    for (U64 i = 0; i < 3; ++i) {
        gridConfig.items.push_back({.child = makeField("Cell")});
    }
    grid.update(std::move(gridConfig));

    struct Expected {
        Sakura::Component* child;
        std::optional<F32> gap;
        F32 trailingGap = 0.0f;
    };
    const std::vector<Expected> layout = {
        {makeField("Metric A"), std::nullopt},
        {makeField("Metric B"), std::nullopt},
        {makeField("Metric C"), std::nullopt, Sakura::NodeContentStack::Spacing},
        {&grid, Sakura::NodeField::Gap},
        {makeField("Stepped"), Sakura::NodeField::Gap},
        {makeField("Tail"), Sakura::NodeField::Gap},
        {makeField("Flush"), 0.0f},
        {makeField("Last"), std::nullopt},
    };
    Sakura::NodeContentStack stack;
    Sakura::NodeContentStack::Config config{.id = "stack"};
    for (const auto& entry : layout) {
        config.items.push_back({.child = entry.child, .gap = entry.gap, .trailingGap = entry.trailingGap});
    }
    stack.update(std::move(config));
    Host host(stack);
    const auto size = host.measureOf(ctx, {375.0f * scale + 0.3f, kInfinite});
    host.place(ctx, {origin, origin, size.x, size.y});

    std::vector<Rect> painted;
    for (const auto& entry : layout) {
        std::optional<Rect> bounds;
        for (const auto* box : Find<Sakura::Box>(*entry.child)) {
            for (const auto& instance : box->config().instances) {
                if (instance.visible && !instance.rect.empty() && instance.backgroundColor.a > 0.0f) {
                    bounds = bounds ? Sakura::Union(*bounds, instance.rect) : instance.rect;
                }
            }
        }
        REQUIRE(bounds.has_value());
        painted.push_back(*bounds);
    }

    std::vector<F32> gaps;
    for (U64 i = 1; i < painted.size(); ++i) {
        gaps.push_back(painted[i].y - painted[i - 1].bottom());
    }
    CAPTURE(gaps);
    CHECK(gaps[0] >= 1.0f);
    CHECK(gaps[1] == gaps[0]);
    CHECK(gaps[6] == gaps[0]);
    CHECK(gaps[3] >= 1.0f);
    CHECK(gaps[4] == gaps[3]);
    CHECK(gaps[0] > gaps[3]);
    CHECK(gaps[2] > gaps[0]);
    CHECK(gaps[5] == 0.0f);
    CHECK(painted.back().bottom() <= std::ceil(origin + size.y));
}

TEST_CASE("Node field panels measure their content naturally, by its minimum when flexible, or fill", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 20.0f});
    Probe b({0.0f, 100.0f});
    Sakura::NodeContentStack stack;
    stack.update({.id = "stack", .items = {{.child = &a}, {.child = &b}}});
    Sakura::NodeFieldPanel panel;
    Host host(panel);

    panel.update({.id = "panel"});
    CHECK(host.measureOf(ctx, {300.0f, 400.0f}) == Extent2D<F32>{300.0f, 0.0f});

    panel.update({.id = "panel", .content = &stack});
    CHECK(host.measureOf(ctx, {300.0f, 400.0f}) == Extent2D<F32>{300.0f, 128.0f});
    CHECK(host.measureOf(ctx, {kInfinite, 400.0f}) == Extent2D<F32>{0.0f, 128.0f});

    stack.update({.id = "stack", .items = {
        {.child = &a},
        {.child = &b, .flex = Sakura::NodeContentStack::Flex{.minimum = 50.0f}},
    }});
    CHECK(host.measureOf(ctx, {300.0f, 400.0f}) == Extent2D<F32>{300.0f, 78.0f});

    panel.update({.id = "panel", .content = &stack, .height = Sakura::Fill});
    CHECK(host.measureOf(ctx, {300.0f, 400.0f}) == Extent2D<F32>{300.0f, 400.0f});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 0.0f});
}

TEST_CASE("Node field panels pass their parent's backdrop to their content", kTags) {
    BackdropProbe content;
    content.resize({0.0f, 30.0f});
    Sakura::NodeContentStack stack;
    stack.update({.id = "stack", .items = {{.child = &content}}});
    Sakura::NodeFieldPanel panel;
    panel.update({.id = "panel", .content = &stack});
    Host host(panel);

    auto ctx = MakeContext();
    host.place(ctx, {0.0f, 0.0f, 300.0f, 50.0f});
    CHECK(content.backdrop == "background");

    ctx.backdropColorKey = "tile_bg";
    host.place(ctx, {0.0f, 0.0f, 300.0f, 50.0f});
    CHECK(content.backdrop == "tile_bg");

    ctx.backdropColorKey = "node_background";
    host.place(ctx, {0.0f, 0.0f, 300.0f, 50.0f});
    CHECK(content.backdrop == "node_background");
}

TEST_CASE("Node field panels give content their bounds, let flexible items fill and clip overflow", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 30.0f});
    Probe b({0.0f, 30.0f});
    Sakura::NodeContentStack stack;
    stack.update({.id = "stack", .items = {{.child = &a}, {.child = &b}}});
    Sakura::NodeFieldPanel panel;
    panel.update({.id = "panel", .content = &stack});
    LayerSlot slot;
    slot.hold(panel, {10.0f, 10.0f, 300.0f, 50.0f});
    LayerHost host({&slot});

    host.place(ctx, kScreen);
    CHECK(a.laidFrame == Rect{10.0f, 10.0f, 300.0f, 30.0f});
    CHECK(b.laidFrame == Rect{10.0f, 48.0f, 300.0f, 30.0f});
    CHECK(b.laidClip == Rect{10.0f, 10.0f, 300.0f, 50.0f});

    slot.hold(stack, {10.0f, 10.0f, 300.0f, 50.0f});
    host.place(ctx, kScreen);
    CHECK(b.laidClip == kScreen);

    stack.update({.id = "stack", .items = {
        {.child = &a},
        {.child = &b, .flex = Sakura::NodeContentStack::Flex{.minimum = 10.0f}},
    }});
    panel.update({.id = "panel", .content = &stack, .height = Sakura::Fill});
    slot.hold(panel, {0.0f, 0.0f, 300.0f, 200.0f});
    host.place(ctx, kScreen);
    CHECK(b.laidFrame == Rect{0.0f, 38.0f, 300.0f, 162.0f});
}

TEST_CASE("Node inputs fill the available width at one frame height", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    Sakura::NodeTextInput text;
    text.update({.id = "text"});
    Sakura::NodeFloatInput plain;
    plain.update({.id = "plain"});
    Sakura::NodeFloatInput stepped;
    stepped.update({.id = "stepped", .step = 0.5f});
    Sakura::NodeIntInput integer;
    integer.update({.id = "int"});
    Sakura::NodeUIntInput unsignedInteger;
    unsignedInteger.update({.id = "uint"});
    Sakura::NodeBoolInput toggle;
    toggle.update({.id = "bool"});
    Sakura::NodeRangeInput range;
    range.update({.id = "range"});
    Sakura::NodeCombo combo;
    combo.update({.id = "combo", .options = {"a"}});
    Sakura::NodePathInput path;
    path.update({.id = "path"});

    for (Sakura::Component* input : std::vector<Sakura::Component*>{
             &text, &plain, &integer, &unsignedInteger, &toggle, &range, &combo, &path}) {
        CHECK(MeasureOf(ctx, *input, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 21.0f});
    }
    CHECK(MeasureOf(ctx, stepped, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 40.0f});

    text.update({.id = "text", .height = 60.0f});
    CHECK(MeasureOf(ctx, text, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 60.0f});

    ctx.pixelRatio = 2.0f;
    CHECK(MeasureOf(ctx, text, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 120.0f});
    CHECK(MeasureOf(ctx, toggle, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 42.0f});
    CHECK(MeasureOf(ctx, stepped, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 80.0f});

    ctx.pixelRatio = 1.0f;
    ctx.fontSize = 20.0f;
    CHECK(MeasureOf(ctx, combo, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 26.0f});
    CHECK(MeasureOf(ctx, stepped, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 50.0f});
}

TEST_CASE("Node bool inputs request the toggled value on a full click inside", kTags) {
    const Scene scene;
    std::vector<bool> changes;
    Sakura::NodeBoolInput toggle;
    toggle.update({.id = "bool", .value = false, .onChange = [&](bool value) { changes.push_back(value); }});
    Host host(toggle);
    host.place(scene.ctx, {0.0f, 0.0f, 200.0f, 21.0f});

    CHECK(host.send(Mouse(MouseEventType::Click, 100.0f, 10.0f)));
    CHECK(changes.empty());
    CHECK(host.send(Mouse(MouseEventType::Release, 150.0f, 15.0f)));
    CHECK(changes == std::vector<bool>{true});

    toggle.update({.id = "bool", .value = true, .onChange = [&](bool value) { changes.push_back(value); }});
    CHECK(host.click(10.0f, 10.0f));
    CHECK(changes == std::vector<bool>{true, false});

    CHECK(host.send(Mouse(MouseEventType::Click, 100.0f, 10.0f)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 300.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Click, 100.0f, 10.0f)));
    host.send(Mouse(MouseEventType::Cancel, 100.0f, 10.0f));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 100.0f, 10.0f)));
    CHECK_FALSE(host.click(100.0f, 10.0f, MouseButton::Right));
    CHECK(changes.size() == 2);
}

TEST_CASE("Node range inputs map clicks and drags across the track to clamped values", kTags) {
    const Scene scene;
    std::vector<F32> changes;
    Sakura::NodeRangeInput range;
    const auto configure = [&](F32 value, bool integer) {
        range.update({.id = "range", .min = 0.0f, .max = 10.0f, .value = value, .integer = integer,
                      .onChange = [&](F32 next) { changes.push_back(next); }});
    };
    configure(0.0f, false);
    Host host(range);
    host.place(scene.ctx, {0.0f, 0.0f, 200.0f, 21.0f});

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Move, 150.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Move, 150.0f, 40.0f)));
    CHECK(host.send(Mouse(MouseEventType::Move, 500.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Move, -20.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, -20.0f, 10.0f)));
    CHECK(changes == std::vector<F32>{2.5f, 7.5f, 10.0f, 0.0f});

    CHECK_FALSE(host.send(Mouse(MouseEventType::Move, 100.0f, 10.0f)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 100.0f, 10.0f)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Click, 100.0f, 10.0f, MouseButton::Right)));
    CHECK(changes.size() == 4);

    changes.clear();
    configure(5.0f, true);
    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Move, 52.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Move, 109.0f, 10.0f)));
    host.send(Mouse(MouseEventType::Cancel, 109.0f, 10.0f));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Move, 180.0f, 10.0f)));
    CHECK(changes == std::vector<F32>{3.0f, 5.0f});

    changes.clear();
    configure(5.0f, true);
    CHECK(host.send(Mouse(MouseEventType::Click, 100.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, 100.0f, 10.0f)));
    CHECK(changes.empty());
}

TEST_CASE("Node range inputs draw their dragged value when the owner does not echo it", kTags) {
    Sakura::NodeRangeInput range;
    Bench bench(range, {10.0f, 10.0f, 200.0f, 19.5f});
    bench.frames.verify = false;
    std::vector<F32> reported;
    const auto update = [&] {
        range.update({.id = "range", .min = 0.0f, .max = 10.0f, .value = 4.0f, .unit = "dB",
                      .onChange = [&](F32 next) { reported.push_back(next); }});
    };
    const auto shown = [&]() -> std::string {
        for (auto* label : Find<Sakura::Label>(range)) {
            for (const auto& instance : label->config().instances) {
                if (instance.str != "dB") {
                    return instance.str;
                }
            }
        }
        return {};
    };
    REQUIRE(bench.settle(update));
    REQUIRE(shown() == "4");

    bench.pointer.send(Mouse(MouseEventType::Click, 60.0f, 15.0f));
    CHECK(RepaintOnly(bench.frames.run(update)));
    CHECK(shown() == "2");
    bench.pointer.send(Mouse(MouseEventType::Move, 160.0f, 15.0f));
    CHECK(RepaintOnly(bench.frames.run(update)));
    CHECK(shown() == "8");
    CHECK(reported == std::vector<F32>{2.5f, 7.5f});

    bench.pointer.send(Mouse(MouseEventType::Release, 160.0f, 15.0f));
    bench.frames.run(update);
    bench.frames.run(update);
    CHECK(shown() == "4");
}

TEST_CASE("Node range inputs hold their dragged value against owner echoes until release", kTags) {
    Sakura::NodeRangeInput range;
    Bench bench(range, {10.0f, 10.0f, 200.0f, 19.5f});
    bench.frames.verify = false;
    std::vector<F32> reported;
    F32 value = 4.0f;
    const auto update = [&] {
        range.update({.id = "range", .min = 0.0f, .max = 10.0f, .value = value, .unit = "dB",
                      .onChange = [&](F32 next) { reported.push_back(next); }});
    };
    const auto shown = [&]() -> std::string {
        for (auto* label : Find<Sakura::Label>(range)) {
            for (const auto& instance : label->config().instances) {
                if (instance.str != "dB") {
                    return instance.str;
                }
            }
        }
        return {};
    };
    REQUIRE(bench.settle(update));

    bench.pointer.send(Mouse(MouseEventType::Click, 60.0f, 15.0f));
    bench.frames.run(update);
    bench.pointer.send(Mouse(MouseEventType::Move, 160.0f, 15.0f));
    bench.frames.run(update);
    REQUIRE(shown() == "8");
    REQUIRE(reported == std::vector<F32>{2.5f, 7.5f});

    for (const F32 echo : {2.5f, 7.0f, 6.0f}) {
        value = echo;
        for (int frame = 0; frame < 3; ++frame) {
            bench.pointer.send(Mouse(MouseEventType::Move, 160.0f, 15.0f));
            bench.frames.run(update);
            CHECK(shown() == "8");
        }
    }
    CHECK(reported == std::vector<F32>{2.5f, 7.5f});

    bench.pointer.send(Mouse(MouseEventType::Release, 160.0f, 15.0f));
    bench.frames.run(update);
    bench.frames.run(update);
    CHECK(shown() == "6");
    CHECK(reported == std::vector<F32>{2.5f, 7.5f});
}

TEST_CASE("Node range inputs drop a drag when they are reused for another field", kTags) {
    Sakura::NodeRangeInput range;
    Bench bench(range, {10.0f, 10.0f, 200.0f, 19.5f});
    bench.frames.verify = false;
    std::vector<F32> reported;
    std::string id = "first";
    F32 value = 4.0f;
    const auto update = [&] {
        range.update({.id = id, .min = 0.0f, .max = 10.0f, .value = value,
                      .onChange = [&](F32 next) { reported.push_back(next); }});
    };
    REQUIRE(bench.settle(update));

    bench.pointer.send(Mouse(MouseEventType::Click, 60.0f, 15.0f));
    bench.frames.run(update);
    REQUIRE(reported == std::vector<F32>{2.5f});

    id = "second";
    value = 1.0f;
    bench.frames.run(update);
    bench.pointer.send(Mouse(MouseEventType::Move, 160.0f, 15.0f));
    bench.frames.run(update);
    bench.pointer.send(Mouse(MouseEventType::Release, 160.0f, 15.0f));
    bench.frames.run(update);
    CHECK(reported == std::vector<F32>{2.5f});
}

TEST_CASE("Node range inputs draw their value with the configured precision unless integer", kTags) {
    Sakura::NodeRangeInput range;
    Bench bench(range, {10.0f, 10.0f, 200.0f, 19.5f});
    I32 precision = 0;
    bool integer = false;
    const auto update = [&] {
        range.update({.id = "range", .min = 0.0f, .max = 1.0f, .value = 0.25f, .integer = integer,
                      .precision = precision});
    };
    const auto shown = [&]() -> std::string {
        for (auto* label : Find<Sakura::Label>(range)) {
            return label->config().instances.front().str;
        }
        return {};
    };
    REQUIRE(bench.settle(update));
    CHECK(shown() == "0");

    precision = 3;
    CHECK(RepaintOnly(bench.frames.run(update)));
    CHECK(shown() == "0.250");
    CHECK(Retains(bench.frames, update));

    integer = true;
    CHECK(RepaintOnly(bench.frames.run(update)));
    CHECK(shown() == "0");
    CHECK(bench.unchanged());
}

TEST_CASE("Node range inputs switch to a focused text editor on double click and commit typed values", kTags) {
    Typist typist;
    std::vector<F32> changes;
    Sakura::NodeRangeInput range;
    range.update({.id = "range-edit", .min = 0.0f, .max = 10.0f, .value = 4.0f,
                  .onChange = [&](F32 next) { changes.push_back(next); }});
    Host host(range);
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 200.0f, 21.0f}); };
    typist.root = &host;
    typist.frame();

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 10.0f, MouseButton::Left, 2)));
    CHECK(changes.empty());
    typist.frame();
    CHECK(FocusOwner(host) != nullptr);
    CHECK_FALSE(host.send(Mouse(MouseEventType::Move, 150.0f, 10.0f)));

    typist.type("12.5");
    typist.press(KeyCode::Enter);
    CHECK(changes == std::vector<F32>{12.5f});
    CHECK(FocusOwner(host) == nullptr);

    CHECK(host.send(Mouse(MouseEventType::Click, 100.0f, 10.0f)));
    CHECK(changes == std::vector<F32>{12.5f, 5.0f});
    host.send(Mouse(MouseEventType::Release, 100.0f, 10.0f));

    CHECK(host.send(Mouse(MouseEventType::Click, 50.0f, 10.0f, MouseButton::Left, 2)));
    typist.frame();
    typist.type("9");
    typist.press(KeyCode::Escape);
    CHECK(changes.size() == 2);
    CHECK(FocusOwner(host) == nullptr);
    CHECK(host.send(Mouse(MouseEventType::Click, 150.0f, 10.0f)));
    CHECK(changes.back() == 7.5f);
}

TEST_CASE("Node tuners draft typed digits in place and commit them with the step when focus leaves", kTags) {
    Typist typist;
    std::vector<F64> changes;
    std::vector<F64> steps;
    Sakura::NodeTuner tuner;
    tuner.update({.id = "tuner-edit", .value = 96.9e6, .step = 1.0e6,
                  .onChange = [&](F64 next) { changes.push_back(next); },
                  .onStepChange = [&](F64 next) { steps.push_back(next); }});
    Host host(tuner);
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 320.0f, 60.0f}); };
    typist.root = &host;
    typist.frame();

    CHECK(host.send(Mouse(MouseEventType::Click, 160.0f, 25.0f)));
    typist.frame();
    CHECK(FocusOwner(host) != nullptr);
    for (U64 i = 0; i < 12; ++i) {
        typist.press(KeyCode::LeftArrow);
    }
    typist.type("0100500000");
    CHECK(changes.empty());
    CHECK(steps.empty());

    typist.press(KeyCode::Enter);
    CHECK(FocusOwner(host) == nullptr);
    CHECK(changes == std::vector<F64>{100.5e6});
    CHECK(steps == std::vector<F64>{1.0});
}

TEST_CASE("Node tuners drop a held step button press on cancel", kTags) {
    const Scene scene;
    std::vector<F64> changes;
    Sakura::NodeTuner tuner;
    tuner.update({.id = "tuner-cancel", .value = 96.9e6, .step = 1.0e6,
                  .onChange = [&](F64 next) { changes.push_back(next); }});
    Host host(tuner);
    host.place(scene.ctx, {0.0f, 0.0f, 320.0f, 60.0f});

    CHECK(host.send(Mouse(MouseEventType::Click, 15.0f, 30.0f)));
    host.send(Mouse(MouseEventType::Cancel, 15.0f, 30.0f));
    host.send(Mouse(MouseEventType::Release, 15.0f, 30.0f));
    CHECK(changes.empty());

    CHECK(host.click(15.0f, 30.0f));
    CHECK(changes == std::vector<F64>{95.9e6});
}

TEST_CASE("Detailed dropdowns show stream metadata and select the current row by its value", kTags) {
    const Scene scene;
    FlowgraphConfigFieldInstance field;
    std::vector<Parser::Map> edits;
    FlowgraphConfigFieldConfig config{
        .id = "receiver:stream",
        .name = "stream",
        .label = "Source",
        .format = {{"type", "dropdown"}, {"style", "detailed"}},
        .values = {{"stream", ""}},
        .onApply = [&](Parser::Map patch, bool, Sakura::Callback<void(Result)>) {
            edits.push_back(std::move(patch));
        },
    };
    const auto update = [&](const std::string& hostName, const std::string& id) {
        config.format["options"] = Parser::Sequence{
            Parser::Map{{"label", "None"}, {"value", ""}, {"note", "No stream selected"}},
            Parser::Map{{"label", "Wideband IQ"}, {"value", id}, {"name", "IQ"},
                        {"tags", Parser::MakeSequence({"Lab", "CF32", "[2, 8192]", hostName})}},
        };
        field.update(config);
    };
    update("Lab PC", "first");
    REQUIRE_FALSE(field.isSimple());
    auto& component = field.component();
    LayerSlot mount;
    mount.hold(component, {100.0f, 100.0f, 320.0f, 90.0f});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);
    const auto pickers = Find<Sakura::NodeDevicePicker>(component);
    REQUIRE(pickers.size() == 1);
    const auto text = [](Sakura::Component& root, const std::string& value) -> std::optional<Rect> {
        const auto matches = Texts(root, value);
        if (matches.size() != 1) {
            return std::nullopt;
        }
        return matches.front().rect;
    };
    REQUIRE(text(component, "No stream selected"));
    const auto well = Peek::Frame(*pickers.front());
    REQUIRE(host.click(200.0f, well.y + well.height * 0.5f));
    host.place(scene.ctx, kScreen);
    REQUIRE(text(host.popups, "Lab"));
    REQUIRE(text(host.popups, "CF32"));
    REQUIRE(text(host.popups, "[2, 8192]"));
    REQUIRE(text(host.popups, "Lab PC"));
    const auto title = text(host.popups, "IQ");
    REQUIRE(title);
    const auto y = title->y + title->height * 0.5f;
    REQUIRE(host.send(Mouse(MouseEventType::Click, 200.0f, y)));
    update("Roof Pi", "second");
    host.place(scene.ctx, kScreen);
    host.send(Mouse(MouseEventType::Release, 200.0f, y));
    REQUIRE(edits.empty());
    REQUIRE(host.send(Mouse(MouseEventType::Click, 200.0f, y)));
    update("Roof Pi", "third");
    host.place(scene.ctx, kScreen);
    host.send(Mouse(MouseEventType::Release, 200.0f, y));
    REQUIRE(edits.empty());
    REQUIRE(host.click(200.0f, y));
    REQUIRE(edits.size() == 1);
    REQUIRE(edits.front() == Parser::Map{{"stream", "third"}});
    config.values = edits.front();
    update("Roof Pi", "third");
    host.place(scene.ctx, kScreen);
    REQUIRE(text(component, "IQ"));
    REQUIRE(text(component, "Lab"));
    REQUIRE(text(component, "CF32"));
    REQUIRE(text(component, "[2, 8192]"));
    REQUIRE(text(component, "Roof Pi"));

    config.format["options"] = Parser::Sequence{
        Parser::Map{{"label", "None"}, {"value", ""}, {"note", "No stream selected"}},
    };
    field.update(config);
    auto ctx = scene.context();
    host.place(ctx, kScreen);
    const auto missingTitle = Texts(component, "third");
    REQUIRE(missingTitle.size() == 1);
    CHECK(missingTitle.front().color == ctx.color("status_warning"));
    REQUIRE(Texts(component, "Selection unavailable").size() == 1);
    CHECK(Texts(component, "No selection").empty());

    update("Roof Pi", "third");
    host.place(ctx, kScreen);
    REQUIRE(Texts(component, "IQ").size() == 1);
    REQUIRE(Texts(component, "Roof Pi").size() == 1);
    CHECK(Texts(component, "Selection unavailable").empty());

    edits.clear();
    config.values = {{"stream", "missing-a"}};
    update("Roof Pi", "third");
    host.place(ctx, kScreen);
    REQUIRE(host.click(200.0f, well.y + well.height * 0.5f));
    host.place(ctx, kScreen);
    const auto popupTitle = text(host.popups, "IQ");
    REQUIRE(popupTitle);
    const F32 popupY = popupTitle->y + popupTitle->height * 0.5f;
    REQUIRE(host.send(Mouse(MouseEventType::Click, 200.0f, popupY)));
    config.values = {{"stream", "missing-b"}};
    update("Roof Pi", "third");
    host.place(ctx, kScreen);
    host.send(Mouse(MouseEventType::Release, 200.0f, popupY));
    CHECK(edits.empty());
}

TEST_CASE("Standard dropdown fields cancel a held press when an option value changes", kTags) {
    const Scene scene;
    FlowgraphConfigFieldInstance field;
    std::vector<Parser::Map> edits;
    FlowgraphConfigFieldConfig config{
        .id = "sender:profile",
        .name = "profile",
        .label = "Profile",
        .format = {{"type", "dropdown"}},
        .values = {{"profile", ""}},
        .onApply = [&](Parser::Map patch, bool, Sakura::Callback<void(Result)>) {
            edits.push_back(std::move(patch));
        },
    };
    const auto update = [&](const std::string& id) {
        config.format["options"] = Parser::Sequence{
            Parser::Map{{"label", "Select a profile"}, {"value", ""}},
            Parser::Map{{"label", "Lab"}, {"value", id}},
        };
        field.update(config);
    };
    update("profile-a");
    auto& component = field.component();
    LayerSlot mount;
    mount.hold(component, {100.0f, 100.0f, 240.0f, 60.0f});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);
    const auto combos = Find<Sakura::NodeCombo>(component);
    REQUIRE(combos.size() == 1);
    const auto frame = Peek::Frame(*combos.front());
    REQUIRE(host.click(frame.x + frame.width * 0.5f, frame.y + 10.0f));
    host.place(scene.ctx, kScreen);
    const auto matches = Texts(host.popups, "Lab");
    REQUIRE(matches.size() == 1);
    const Rect rowRect = matches.front().rect;
    const F32 x = rowRect.x + rowRect.width * 0.5f;
    const F32 y = rowRect.y + rowRect.height * 0.5f;
    REQUIRE(host.send(Mouse(MouseEventType::Click, x, y)));
    update("profile-b");
    host.place(scene.ctx, kScreen);
    host.send(Mouse(MouseEventType::Release, x, y));
    REQUIRE(edits.empty());
    REQUIRE(host.click(x, y));
    REQUIRE(edits.size() == 1);
    REQUIRE(edits.front() == Parser::Map{{"profile", "profile-b"}});

    const auto hasPopupFill = [&](const Sakura::Context& context, const char* key) {
        const auto target = context.color(key);
        for (const auto* box : Find<Sakura::Box>(host.popups)) {
            for (const auto& instance : box->config().instances) {
                if (instance.visible && instance.backgroundColor == target) {
                    return true;
                }
            }
        }
        return false;
    };
    const auto ctx = scene.context();
    edits.clear();
    config.values = {{"profile", "missing-a"}};
    update("profile-b");
    host.place(ctx, kScreen);
    REQUIRE(host.click(frame.x + frame.width * 0.5f, frame.y + 10.0f));
    host.place(ctx, kScreen);
    REQUIRE(host.send(Mouse(MouseEventType::Click, x, y)));
    host.place(ctx, kScreen);
    REQUIRE(hasPopupFill(ctx, "header_active"));
    CHECK_FALSE(hasPopupFill(ctx, "header_hovered"));
    config.values = {{"profile", "missing-b"}};
    update("profile-b");
    host.place(ctx, kScreen);
    CHECK_FALSE(hasPopupFill(ctx, "header_active"));
    CHECK(hasPopupFill(ctx, "header_hovered"));
    host.send(Mouse(MouseEventType::Release, x, y));
    CHECK(edits.empty());
}

TEST_CASE("Node device pickers open a row list below the well and report the chosen row", kTags) {
    const Scene scene;
    std::vector<U64> selections;
    Sakura::NodeDevicePicker picker;
    picker.update(DevicePickerConfig(selections));
    const F32 height = MeasureOf(scene.ctx, picker, {300.0f, kInfinite}).y;
    const F32 row = height - 9.0f;
    const F32 wellY = 103.0f;
    LayerSlot mount;
    mount.hold(picker, {100.0f, 100.0f, 300.0f, height});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.interactiveAt({200.0f, wellY + row + 10.0f}));

    using Queue = Render::InputQueue;
    InputDriver driver;
    driver.run(host, scene.ctx, kScreen, {
        Queue::Pointer{Extent2D<F32>{200.0f, wellY + row * 0.5f}},
        Queue::Button{MouseButton::Left, true},
        Queue::Button{MouseButton::Left, false},
    });
    host.place(scene.ctx, kScreen);
    const F32 listTop = wellY + row + 4.0f;
    CHECK(host.popups.interactiveAt({200.0f, listTop + row * 0.5f}));
    CHECK(selections.empty());

    driver.run(host, scene.ctx, kScreen, {
        Queue::Pointer{Extent2D<F32>{200.0f, listTop + 2.0f * (row + 2.0f) + row * 0.5f}},
        Queue::Button{MouseButton::Left, true},
        Queue::Button{MouseButton::Left, false},
    });
    host.place(scene.ctx, kScreen);
    CHECK(selections == std::vector<U64>{2});
    CHECK_FALSE(host.popups.interactiveAt({200.0f, listTop + row * 0.5f}));
}

TEST_CASE("Node device pickers close their list on a second click without selecting", kTags) {
    const Scene scene;
    std::vector<U64> selections;
    Sakura::NodeDevicePicker picker;
    picker.update(DevicePickerConfig(selections));
    const F32 height = MeasureOf(scene.ctx, picker, {300.0f, kInfinite}).y;
    const F32 row = height - 9.0f;
    LayerSlot mount;
    mount.hold(picker, {100.0f, 100.0f, 300.0f, height});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);

    const Extent2D<F32> well = {200.0f, 103.0f + row * 0.5f};
    const Extent2D<F32> list = {200.0f, 103.0f + row + 4.0f + row * 0.5f};
    host.click(well.x, well.y);
    host.place(scene.ctx, kScreen);
    REQUIRE(host.popups.interactiveAt(list));
    host.click(well.x, well.y);
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.interactiveAt(list));
    CHECK(selections.empty());
}

TEST_CASE("Node device pickers drop a held row press on cancel and select on the next full click", kTags) {
    const Scene scene;
    std::vector<U64> selections;
    Sakura::NodeDevicePicker picker;
    picker.update(DevicePickerConfig(selections));
    const F32 height = MeasureOf(scene.ctx, picker, {300.0f, kInfinite}).y;
    const F32 row = height - 9.0f;
    LayerSlot mount;
    mount.hold(picker, {100.0f, 100.0f, 300.0f, height});
    LayerHost host({&mount});
    host.place(scene.ctx, kScreen);

    host.click(200.0f, 103.0f + row * 0.5f);
    host.place(scene.ctx, kScreen);
    const F32 target = 103.0f + row + 4.0f + (row + 2.0f) + row * 0.5f;
    CHECK(host.send(Mouse(MouseEventType::Click, 200.0f, target)));
    host.send(Mouse(MouseEventType::Cancel, 200.0f, target));
    host.send(Mouse(MouseEventType::Release, 200.0f, target));
    host.place(scene.ctx, kScreen);
    CHECK(selections.empty());
    CHECK(host.popups.interactiveAt({200.0f, target}));

    CHECK(host.click(200.0f, target));
    CHECK(selections == std::vector<U64>{1});
}

TEST_CASE("Node device picker lists scroll with the trackpad and select the revealed row", kTags) {
    const Scene scene;
    std::vector<U64> selections;
    auto config = DevicePickerConfig(selections);
    config.options.clear();
    for (U64 index = 0; index < 10; ++index) {
        config.options.push_back({.title = "Radio " + std::to_string(index), .tags = {"Driver"}});
    }
    config.selected = 0;
    Sakura::NodeDevicePicker picker;
    picker.update(config);
    const F32 height = MeasureOf(scene.ctx, picker, {300.0f, kInfinite}).y;
    LayerSlot mount;
    mount.hold(picker, {100.0f, 100.0f, 300.0f, height});
    LayerHost host({&mount});
    auto ctx = scene.ctx;
    ctx.time = 1.0;
    host.place(ctx, kScreen);
    host.click(200.0f, 103.0f + (height - 9.0f) * 0.5f);
    host.place(ctx, kScreen);

    const auto title = [&](const std::string& str) -> std::optional<Rect> {
        for (auto* label : Find<Sakura::Label>(host.popups)) {
            for (const auto& instance : label->config().instances) {
                if (instance.str == str && instance.visible) {
                    return instance.rect;
                }
            }
        }
        return std::nullopt;
    };
    REQUIRE(title("Radio 0").has_value());
    CHECK_FALSE(title("Radio 9").has_value());

    const auto start = title("Radio 0");
    const auto trackpad = [&](F32 dy, ScrollPhase phase) {
        auto event = Wheel(start->x + 20.0f, start->y, 0.0f, dy);
        event.phase = phase;
        host.send(event);
        host.place(ctx, kScreen);
    };
    trackpad(0.0f, ScrollPhase::Began);
    trackpad(-200.0f, ScrollPhase::Changed);
    trackpad(0.0f, ScrollPhase::Ended);
    for (U64 frame = 0; frame < 120; ++frame) {
        ctx.time += 1.0 / 60.0;
        host.place(ctx, kScreen);
    }

    const auto last = title("Radio 9");
    REQUIRE(last.has_value());
    CHECK(host.click(last->x + 10.0f, last->y + last->height * 0.5f));
    CHECK(selections == std::vector<U64>{9});
}

TEST_CASE("Stepped node float inputs nudge the value by the step when the buttons are released", kTags) {
    const Scene scene;
    std::vector<F32> changes;
    Sakura::NodeFloatInput input;
    input.update({.id = "stepped", .value = 1.0f, .step = 0.25f,
                  .onChange = [&](F32 next) { changes.push_back(next); }});
    Host host(input);
    host.place(scene.ctx, {0.0f, 0.0f, 200.0f, 40.0f});

    CHECK(host.click(20.0f, 30.0f));
    CHECK(host.click(180.0f, 30.0f));
    CHECK(changes == std::vector<F32>{0.75f, 1.25f});

    CHECK(host.send(Mouse(MouseEventType::Click, 20.0f, 30.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, 500.0f, 500.0f)));
    CHECK(changes == std::vector<F32>{0.75f, 1.25f, 0.75f});

    CHECK(host.send(Mouse(MouseEventType::Click, 180.0f, 30.0f)));
    host.send(Mouse(MouseEventType::Cancel, 180.0f, 30.0f));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 180.0f, 30.0f)));
    CHECK_FALSE(host.click(20.0f, 30.0f, MouseButton::Right));
    CHECK(changes.size() == 3);

    input.update({.id = "stepped", .value = 1.0f, .onChange = [&](F32 next) { changes.push_back(next); }});
    host.place(scene.ctx, {0.0f, 0.0f, 200.0f, 40.0f});
    CHECK(FocusOwner(host) == nullptr);
    CHECK(host.click(20.0f, 30.0f));
    CHECK(FocusOwner(host) != nullptr);
    CHECK(changes.size() == 3);
}

TEST_CASE("Stepped node float inputs edit the step size in place of the toggle label", kTags) {
    Typist typist;
    std::vector<F32> changes;
    std::vector<F32> steps;
    Sakura::NodeFloatInput input;
    input.update({.id = "step-edit", .value = 1.0f, .step = 0.25f,
                  .onChange = [&](F32 next) { changes.push_back(next); },
                  .onStepChange = [&](F32 next) { steps.push_back(next); }});
    Host host(input);
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 200.0f, 40.0f}); };
    typist.root = &host;
    typist.frame();

    CHECK(host.click(100.0f, 30.0f));
    CHECK(FocusOwner(host) == nullptr);
    typist.frame();
    CHECK(FocusOwner(host) != nullptr);

    typist.press(KeyCode::A, {.control = true});
    typist.type("0.5");
    typist.press(KeyCode::Enter);
    CHECK(steps == std::vector<F32>{0.5f});
    CHECK(changes.empty());
    CHECK(FocusOwner(host) == nullptr);

    CHECK(host.click(100.0f, 30.0f));
    typist.frame();
    typist.press(KeyCode::Escape);
    CHECK(steps.size() == 1);
    CHECK(host.click(180.0f, 30.0f));
    CHECK(changes == std::vector<F32>{1.25f});
}

TEST_CASE("Scaled node float inputs show, parse, and step in raw units", kTags) {
    Typist typist;
    std::vector<F64> changes;
    std::vector<F64> steps;
    Sakura::NodeFloatInput input;
    const auto update = [&](const F64 value) {
        input.update({.id = "scaled", .value = value, .scale = 1.0e6, .unit = "MHz", .precision = 3, .step = 1.0e3,
                      .onChange = [&](F64 next) { changes.push_back(next); },
                      .onStepChange = [&](F64 next) { steps.push_back(next); }});
    };
    update(2749.998e6);
    Host host(input);
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 200.0f, 40.0f}); };
    typist.root = &host;
    typist.frame();

    CHECK(host.click(50.0f, 10.0f));
    typist.frame();
    typist.press(KeyCode::Enter);
    CHECK(changes.empty());

    CHECK(host.click(50.0f, 10.0f));
    typist.frame();
    typist.type("1024.016");
    typist.press(KeyCode::Enter);
    CHECK(changes == std::vector<F64>{1024016000.0});

    changes.clear();
    CHECK(host.click(180.0f, 30.0f));
    REQUIRE(changes.size() == 1);
    update(changes.back());
    typist.frame();
    CHECK(host.click(180.0f, 30.0f));
    CHECK(changes == std::vector<F64>{2749999000.0, 2750000000.0});

    CHECK(host.click(100.0f, 30.0f));
    typist.frame();
    typist.press(KeyCode::A, {.control = true});
    typist.type("0.0005");
    typist.press(KeyCode::Enter);
    CHECK(steps == std::vector<F64>{500.0});
}

TEST_CASE("Node float inputs select all on click and commit parsed values on enter", kTags) {
    Typist typist;
    std::vector<F32> changes;
    Sakura::NodeFloatInput input;
    input.update({.id = "float", .value = 1.5f, .unit = "dB", .onChange = [&](F32 next) { changes.push_back(next); }});
    Host host(input);
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 200.0f, 21.0f}); };
    typist.root = &host;
    typist.frame();

    const auto submit = [&](const std::string& text) {
        CHECK(host.click(50.0f, 10.0f));
        typist.frame();
        REQUIRE(FocusOwner(host) != nullptr);
        typist.type(text);
        typist.press(KeyCode::Enter);
        CHECK(FocusOwner(host) == nullptr);
    };

    submit("2.5e1");
    CHECK(changes == std::vector<F32>{25.0f});
    submit("4x2");
    CHECK(changes == std::vector<F32>{25.0f, 42.0f});
    submit("3*2/1");
    CHECK(changes == std::vector<F32>{25.0f, 42.0f, 321.0f});
    submit("1.50");
    submit("-");
    CHECK(changes.size() == 3);

    CHECK(host.click(50.0f, 10.0f));
    typist.frame();
    typist.type("7");
    typist.blur();
    CHECK(changes.size() == 3);
}

TEST_CASE("Node int and uint inputs commit parsed integers and reject what their type cannot hold", kTags) {
    Typist typist;
    std::vector<I64> ints;
    std::vector<U64> uints;
    Sakura::NodeIntInput integer;
    integer.update({.id = "int", .value = 64, .onChange = [&](I64 next) { ints.push_back(next); }});
    Sakura::NodeUIntInput unsignedInteger;
    unsignedInteger.update({.id = "uint", .value = 2048, .onChange = [&](U64 next) { uints.push_back(next); }});
    Host intHost(integer);
    Host uintHost(unsignedInteger);
    typist.place = [&] {
        intHost.place(typist.ctx, {0.0f, 0.0f, 200.0f, 21.0f});
        uintHost.place(typist.ctx, {0.0f, 40.0f, 200.0f, 21.0f});
    };
    typist.frame();

    const auto submit = [&](Host& host, F32 y, const std::string& text) {
        typist.root = &host;
        CHECK(host.click(50.0f, y));
        typist.frame();
        typist.type(text);
        typist.press(KeyCode::Enter);
    };

    submit(intHost, 10.0f, "-42");
    submit(intHost, 10.0f, "12.7");
    submit(intHost, 10.0f, "64");
    submit(intHost, 10.0f, "1e3");
    CHECK(ints == std::vector<I64>{-42, 12, 13});
    submit(intHost, 10.0f, "99999999999999999999");
    submit(intHost, 10.0f, "-99999999999999999999");
    CHECK(ints == std::vector<I64>{-42, 12, 13});

    submit(uintHost, 50.0f, "-5");
    submit(uintHost, 50.0f, "4096");
    submit(uintHost, 50.0f, "2048");
    CHECK(uints == std::vector<U64>{4096});
}

TEST_CASE("Node text inputs commit on enter or focus loss according to their submit mode", kTags) {
    Typist typist;
    std::vector<std::string> changes;
    U64 deactivated = 0;
    Sakura::NodeTextInput input;
    const auto configure = [&](Sakura::NodeTextInput::Submit submit) {
        input.update({.id = "name", .value = "alpha", .hint = "Name", .submit = submit,
                      .onChange = [&](const std::string& value) { changes.push_back(value); },
                      .onDeactivate = [&] { ++deactivated; }});
    };
    configure(Sakura::NodeTextInput::Submit::OnEnter);
    Host host(input);
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 200.0f, 21.0f}); };
    typist.root = &host;
    typist.frame();
    CHECK_FALSE(input.focused());

    input.focus(true);
    CHECK(input.focused());
    typist.frame();
    typist.type("beta");
    typist.blur();
    CHECK_FALSE(input.focused());
    CHECK(changes.empty());
    CHECK(deactivated == 1);

    input.focus(true);
    typist.frame();
    typist.press(KeyCode::Enter);
    CHECK(changes == std::vector<std::string>{"alpha"});
    CHECK(deactivated == 2);

    changes.clear();
    configure(Sakura::NodeTextInput::Submit::OnCommit);
    input.focus(true);
    typist.frame();
    typist.type("beta");
    typist.blur();
    CHECK(changes == std::vector<std::string>{"beta"});
    CHECK(deactivated == 3);

    input.focus(true);
    typist.frame();
    typist.blur();
    CHECK(changes.size() == 1);

    input.focus(true);
    typist.frame();
    typist.type("gamma");
    typist.press(KeyCode::Escape);
    CHECK_FALSE(input.focused());
    CHECK(changes.size() == 1);

    input.focus(true);
    typist.frame();
    typist.type("delta");
    typist.press(KeyCode::Enter);
    CHECK(changes == std::vector<std::string>{"beta", "delta"});
    CHECK(deactivated == 6);
}

TEST_CASE("Node text inputs drop characters their filter rejects", kTags) {
    Typist typist;
    std::vector<std::string> changes;
    Sakura::NodeTextInput input;
    input.update({.id = "filtered",
                  .characterFilter = [](U32 character) { return character >= '0' && character <= '9'; },
                  .onChange = [&](const std::string& value) { changes.push_back(value); }});
    Host host(input);
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 200.0f, 21.0f}); };
    typist.root = &host;
    typist.frame();

    CHECK(host.click(20.0f, 10.0f));
    CHECK(input.focused());
    typist.frame();
    typist.type("a1b2 3");
    typist.press(KeyCode::Enter);
    CHECK(changes == std::vector<std::string>{"123"});
}

TEST_CASE("A focused node text input applies a replaced character filter to the next keystroke", kTags) {
    U32 accepted = 'a';
    std::vector<std::string> changes;
    std::vector<std::string> mirrored;
    Sakura::NodeTextInput input;
    Sakura::NodeTextInput mirror;
    const auto apply = [&](Sakura::NodeTextInput& target, std::vector<std::string>& log) {
        target.update({.id = "filtered",
                       .characterFilter = [accepted](U32 character) { return character == accepted; },
                       .onChange = [&log](const std::string& value) { log.push_back(value); }});
    };
    const auto update = [&] {
        apply(input, changes);
        apply(mirror, mirrored);
    };
    Place live(input, {0.0f, 0.0f, 200.0f, 21.0f});
    Place reference(mirror, {0.0f, 0.0f, 200.0f, 21.0f});
    Frames frames(live, reference);
    REQUIRE(frames.settle(update));
    for (Place* root : {&live, &reference}) {
        CHECK(root->send(Mouse(MouseEventType::Click, 20.0f, 10.0f)));
        root->send(Mouse(MouseEventType::Release, 20.0f, 10.0f));
    }
    REQUIRE(frames.settle(update));
    REQUIRE(input.focused());
    Type(live, "ab");
    Type(reference, "ab");
    REQUIRE(frames.settle(update));

    accepted = 'b';
    CHECK(frames.run(update).clean());
    Type(live, "ab");
    Type(reference, "ab");
    frames.run(update);
    Tap(live, KeyCode::Enter);
    Tap(reference, KeyCode::Enter);
    frames.run(update);
    CHECK(changes == std::vector<std::string>{"ab"});
    CHECK(mirrored == changes);
}

TEST_CASE("Node field help tooltips refresh their text under a resting pointer", kTags) {
    Probe child({0.0f, 21.0f});
    FlowgraphFieldTooltip help;
    Sakura::NodeField field;
    Bench bench(field, {100.0f, 100.0f, 300.0f, 34.25f});
    bench.frames.verify = false;
    bench.frames.timeStep = 0.1;
    bench.frames.ctx.hoverDelay = 0.25f;
    std::string text = "Gain in decibels";
    const auto update = [&] {
        help.update("gain", text);
        field.update({.id = "gain", .label = "Gain", .tooltip = help.overlay(), .content = &child});
    };
    const auto draws = [&](const std::string& str) {
        for (const auto& leaf : Drawn(bench.host)) {
            if (const auto* label = std::get_if<Sakura::Label::Config>(&leaf.config)) {
                for (const auto& instance : label->instances) {
                    if (instance.visible && instance.str == str) {
                        return true;
                    }
                }
            }
        }
        return false;
    };
    REQUIRE(bench.settle(update));

    bench.pointer.send(Mouse(MouseEventType::Move, 110.0f, 106.0f));
    for (U64 frame = 0; frame < 8; ++frame) {
        bench.frames.run(update);
    }
    REQUIRE(draws("Gain in decibels"));
    REQUIRE(bench.frames.run(update).clean());

    text = "Gain in volts";
    bench.frames.run(update);
    bench.frames.run(update);
    CHECK(draws("Gain in volts"));
    CHECK_FALSE(draws("Gain in decibels"));
    CHECK(Retains(bench.frames, update));
}

TEST_CASE("Node combos open a frame height dropdown below and report the chosen row", kTags) {
    const Scene scene;
    std::vector<std::string> events;
    Sakura::NodeCombo combo;
    combo.update({
        .id = "mode",
        .options = {"FM", "AM", "USB"},
        .value = "FM",
        .onChange = [&](const std::string& value) { events.push_back("change:" + value); },
        .onSelect = [&](U64 index) { events.push_back("select:" + std::to_string(index)); },
    });
    LayerSlot slot;
    slot.hold(combo, {100.0f, 100.0f, 200.0f, 25.0f});
    LayerHost host({&slot});
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));

    CHECK_FALSE(host.click(150.0f, 123.0f));
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));

    CHECK(host.click(150.0f, 110.0f));
    host.place(scene.ctx, kScreen);
    CHECK(host.popups.interactiveAt({100.0f, 121.0f}));
    CHECK(host.popups.interactiveAt({299.0f, 195.0f}));
    CHECK_FALSE(host.popups.interactiveAt({150.0f, 197.0f}));
    CHECK_FALSE(host.popups.interactiveAt({150.0f, 120.0f}));

    CHECK(host.click(150.0f, 158.0f));
    CHECK(events == std::vector<std::string>{"select:1", "change:AM"});
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));
}

TEST_CASE("Node combos toggle their dropdown on repeated clicks and close when dismissed outside", kTags) {
    const Scene scene;
    U64 changes = 0;
    Sakura::NodeCombo combo;
    combo.update({.id = "mode", .options = {"FM", "AM"}, .value = "AM",
                  .onChange = [&](const std::string&) { ++changes; }});
    LayerSlot slot;
    slot.hold(combo, {100.0f, 100.0f, 200.0f, 21.0f});
    LayerHost host({&slot});
    host.place(scene.ctx, kScreen);

    host.click(150.0f, 110.0f);
    host.place(scene.ctx, kScreen);
    REQUIRE(host.popups.covers({600.0f, 500.0f}));
    host.click(150.0f, 110.0f);
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));

    CHECK_FALSE(host.click(150.0f, 110.0f, MouseButton::Right));
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));

    host.click(150.0f, 110.0f);
    host.place(scene.ctx, kScreen);
    REQUIRE(host.popups.covers({600.0f, 500.0f}));
    host.click(600.0f, 500.0f);
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));
    CHECK(changes == 0);
}

TEST_CASE("Node path inputs browse from the square button and accept typed paths", kTags) {
    Typist typist;
    U64 browsed = 0;
    std::vector<std::string> changes;
    Sakura::NodePathInput path;
    path.update({.id = "path", .onChange = [&](const std::string& value) { changes.push_back(value); },
                 .onBrowse = [&] { ++browsed; }});
    Host host(path);
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 300.0f, 21.0f}); };
    typist.root = &host;
    typist.frame();

    CHECK(host.click(289.0f, 10.0f));
    CHECK(browsed == 1);
    CHECK(FocusOwner(host) == nullptr);
    CHECK_FALSE(host.click(275.0f, 10.0f));
    CHECK(host.send(Mouse(MouseEventType::Click, 280.0f, 10.0f)));
    CHECK_FALSE(host.send(Mouse(MouseEventType::Release, 260.0f, 10.0f)));
    CHECK(browsed == 1);

    CHECK(host.click(100.0f, 10.0f));
    CHECK(FocusOwner(host) != nullptr);
    typist.frame();
    typist.type("/tmp/a.bin");
    typist.press(KeyCode::Enter);
    CHECK(changes == std::vector<std::string>{"/tmp/a.bin"});
    CHECK(browsed == 1);
}

TEST_CASE("Node path inputs show their tooltip only while hovered with a value", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    Probe tip({100.0f, 20.0f});
    Sakura::NodePathInput path;
    LayerSlot slot;
    slot.hold(path, {0.0f, 100.0f, 300.0f, 21.0f});
    LayerHost host({&slot});

    path.update({.id = "path", .value = "/tmp/capture.bin", .tooltip = {.content = [&] { return &tip; }}});
    host.place(ctx, kScreen);
    const auto hover = [&](F32 x, F32 y) {
        ctx.mouse = Extent2D<F32>{x, y};
        host.send(Mouse(MouseEventType::Move, x, y));
        host.place(ctx, kScreen);
    };
    hover(50.0f, 110.0f);
    CHECK(tip.layouts == 1);
    CHECK(tip.visible());
    hover(290.0f, 110.0f);
    CHECK(tip.layouts == 2);
    CHECK(tip.laidFrame == Rect{302.0f, 146.0f, 100.0f, 20.0f});

    hover(50.0f, 130.0f);
    CHECK_FALSE(tip.visible());

    path.update({.id = "path", .tooltip = {.content = [&] { return &tip; }}});
    hover(50.0f, 110.0f);
    CHECK_FALSE(tip.visible());
}

TEST_CASE("Node path inputs show a lazily prepared tooltip and move it with the pointer", kTags) {
    Probe tip({100.0f, 20.0f});
    bool asked = false;
    bool ready = false;
    Sakura::NodePathInput path;
    Bench bench(path, {0.0f, 100.0f, 300.0f, 21.0f});
    bench.frames.verify = false;
    bench.frames.timeStep = 0.1;
    bench.frames.ctx.hoverDelay = 0.25f;
    const auto update = [&] {
        ready = ready || std::exchange(asked, false);
        path.update({.id = "path", .value = "/tmp/capture.bin", .tooltip = {.content = [&]() -> Sakura::Component* {
            asked = true;
            return ready ? &tip : nullptr;
        }}});
    };
    REQUIRE(bench.settle(update));

    bench.pointer.send(Mouse(MouseEventType::Move, 50.0f, 110.0f));
    for (U64 frame = 0; frame < 8; ++frame) {
        bench.frames.run(update);
    }
    REQUIRE(tip.visible());
    const Rect entered = tip.currentFrame();
    bench.pointer.send(Mouse(MouseEventType::Move, 60.0f, 110.0f));
    bench.frames.run(update);
    CHECK(tip.currentFrame().x == entered.x + 10.0f);
    CHECK(Retains(bench.frames, update));
}

TEST_CASE("Node input rows stack their fields when the minimum widths no longer fit", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    Sakura::NodeInputRow row;
    const Sakura::NodeInputRow::Combo dtype{.options = {"CF32", "F32"}, .value = "CF32", .width = 64.0f};
    row.update({.id = "row", .onAxesChange = [](const std::string&) {}, .combos = {dtype}});
    Host host(row);

    CHECK(host.measureOf(ctx, {224.0f, kInfinite}) == Extent2D<F32>{224.0f, 21.0f});
    CHECK(host.measureOf(ctx, {223.0f, kInfinite}) == Extent2D<F32>{223.0f, 69.0f});

    row.update({.id = "row", .combos = {dtype}});
    CHECK(host.measureOf(ctx, {128.0f, kInfinite}) == Extent2D<F32>{128.0f, 21.0f});
    CHECK(host.measureOf(ctx, {127.0f, kInfinite}) == Extent2D<F32>{127.0f, 45.0f});

    row.update({.id = "row"});
    CHECK(host.measureOf(ctx, {56.0f, kInfinite}).y == 21.0f);
    CHECK(host.measureOf(ctx, {55.0f, kInfinite}).y == 21.0f);

    row.update({.id = "row", .shapeMinWidth = 100.0f, .onAxesChange = [](const std::string&) {}, .combos = {dtype}});
    CHECK(host.measureOf(ctx, {267.0f, kInfinite}).y == 69.0f);
    CHECK(host.measureOf(ctx, {268.0f, kInfinite}).y == 21.0f);

    ctx.pixelRatio = 2.0f;
    row.update({.id = "row", .onAxesChange = [](const std::string&) {}, .combos = {dtype}});
    CHECK(host.measureOf(ctx, {447.0f, kInfinite}) == Extent2D<F32>{447.0f, 138.0f});
    CHECK(host.measureOf(ctx, {448.0f, kInfinite}) == Extent2D<F32>{448.0f, 42.0f});
}

TEST_CASE("Node input row combos sit at the right end inline and on their own rows when stacked", kTags) {
    const Scene scene;
    std::vector<std::string> changes;
    Sakura::NodeInputRow row;
    row.update({.id = "row", .shape = "[8, 1024]", .axes = "[0]", .onAxesChange = [](const std::string&) {},
                .combos = {{.options = {"CF32", "F32"}, .value = "CF32", .width = 64.0f,
                            .onChange = [&](const std::string& value) { changes.push_back(value); }}}});
    LayerSlot slot;
    LayerHost host({&slot});

    slot.hold(row, {0.0f, 0.0f, 300.0f, 21.0f});
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.click(230.0f, 10.0f));
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));
    CHECK(host.click(240.0f, 10.0f));
    host.place(scene.ctx, kScreen);
    CHECK(host.popups.interactiveAt({240.0f, 22.0f}));
    CHECK(host.click(250.0f, 48.0f));
    CHECK(changes == std::vector<std::string>{"F32"});
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));

    slot.hold(row, {0.0f, 0.0f, 200.0f, 69.0f});
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.click(100.0f, 45.0f));
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));
    CHECK(host.click(20.0f, 58.0f));
    host.place(scene.ctx, kScreen);
    CHECK(host.popups.interactiveAt({20.0f, 70.0f}));
    CHECK_FALSE(host.popups.interactiveAt({20.0f, 68.0f}));
}

TEST_CASE("Node input row shape and axes fields commit when they lose focus", kTags) {
    Typist typist;
    std::vector<std::string> shapes;
    std::vector<std::string> axes;
    Sakura::NodeInputRow row;
    row.update({.id = "row-commit", .shapeHint = "Shape",
                .onShapeChange = [&](const std::string& value) { shapes.push_back(value); },
                .axesHint = "Axes",
                .onAxesChange = [&](const std::string& value) { axes.push_back(value); }});
    Host host(row);
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 300.0f, 21.0f}); };
    typist.root = &host;
    typist.frame();

    CHECK(host.click(20.0f, 10.0f));
    typist.frame();
    typist.type("4,2");
    typist.blur();
    CHECK(shapes == std::vector<std::string>{"4,2"});
    CHECK(axes.empty());

    CHECK(host.click(250.0f, 10.0f));
    typist.frame();
    typist.type("1");
    typist.press(KeyCode::Enter);
    CHECK(axes == std::vector<std::string>{"1"});

    CHECK(host.click(20.0f, 10.0f));
    typist.frame();
    typist.type("8");
    typist.press(KeyCode::Escape);
    CHECK(shapes.size() == 1);
}

TEST_CASE("Node label values stay one line tall for long, unbroken and multi-line text at any width", kTags) {
    const Scene scene;
    Sakura::NodeLabel label;
    Host host(label);

    std::string value;
    SECTION("words") {
        value = "AAAA AAAA AAAA AAAA AAAA";
    }
    SECTION("unbroken identifier") {
        value = std::string(40, 'A');
    }
    SECTION("explicit lines and surrounding whitespace") {
        value = "AAAA AAAA AAAA   \nAA\n\nAAAA";
    }
    SECTION("device name") {
        value = "LimeSDR Mini [USB 3.0] 1D4249D8AEC2A9";
    }
    SECTION("short value") {
        value = "AAAA";
    }

    Sakura::TextMetrics metrics;
    metrics.setWindow(scene.ctx.render);

    for (const auto align : {Sakura::NodeLabel::Align::Left, Sakura::NodeLabel::Align::Right,
                             Sakura::NodeLabel::Align::Center}) {
        label.update({.id = "metric", .str = value, .align = align});
        for (const F32 width : {80.0f, 150.0f, 500.0f, 150.0f, 0.0f}) {
            CAPTURE(width);
            CHECK(host.measureOf(scene.ctx, {width, kInfinite}) == Extent2D<F32>{width, 15.0f});
            host.place(scene.ctx, {0.0f, 0.0f, width, 15.0f});
            const auto labels = Find<Sakura::Label>(label);
            REQUIRE(labels.size() == 1);
            const auto& config = labels.front()->config();
            REQUIRE(config.instances.size() == 1);
            const auto& instance = config.instances.front();
            CHECK(instance.str == value.substr(0, value.find('\n')));
            CHECK(instance.rect == Rect{0.0f, 0.0f, width, 15.0f});
            const bool overflows = metrics.measure(config.fontName, instance.str, instance.fontSize) > width;
            const I32 alignment = overflows || align == Sakura::NodeLabel::Align::Left ? 0
                                  : align == Sakura::NodeLabel::Align::Right ? 2 : 1;
            CHECK(instance.alignment == Extent2D<I32>{alignment, 1});
        }
    }
}

TEST_CASE("Node labels inside a node keep the node height when the value grows", kTags) {
    const Scene scene;
    Sakura::NodeLabel label;
    Sakura::NodeField field;
    field.update({.id = "field", .label = "Device", .background = false, .content = &label});
    Sakura::NodeContentStack stack;
    stack.update({.id = "stack", .items = {{.child = &field}}});
    Sakura::NodeFieldPanel panel;
    panel.update({.id = "panel", .content = &stack});
    Host host(panel);

    label.update({.id = "metric", .str = "AAAA", .align = Sakura::NodeLabel::Align::Right});
    const auto compact = host.measureOf(scene.ctx, {150.0f, kInfinite});
    CHECK(compact == Extent2D<F32>{150.0f, 30.25f});

    label.update({.id = "metric", .str = "LimeSDR Mini [USB 3.0] 1D4249D8AEC2A9",
                  .align = Sakura::NodeLabel::Align::Right});
    CHECK(host.measureOf(scene.ctx, {150.0f, kInfinite}) == compact);
    CHECK(host.measureOf(scene.ctx, {500.0f, kInfinite}) == Extent2D<F32>{500.0f, 30.25f});
    CHECK(host.measureOf(scene.ctx, {150.0f, kInfinite}) == compact);
}

TEST_CASE("Boxed node labels reserve an eight pixel inset around one line at every pixel ratio", kTags) {
    const Scene scene;
    for (const F32 scale : {1.0f, 2.0f}) {
        auto ctx = scene.ctx;
        ctx.pixelRatio = scale;
        Sakura::NodeLabel label;
        label.update({.id = "error", .str = "No metric", .colorKey = "text_secondary",
                      .align = Sakura::NodeLabel::Align::Center, .boxed = true});
        Host host(label);
        Sakura::TextMetrics metrics;
        metrics.setWindow(ctx.render);
        for (const F32 width : {320.0f, 120.0f, 40.0f, 320.0f}) {
            CAPTURE(scale, width);
            const auto size = host.measureOf(ctx, {width, kInfinite});
            CHECK(size == Extent2D<F32>{width, 15.0f * scale + 16.0f * scale});
            host.place(ctx, {0.0f, 0.0f, width, size.y});
            const auto labels = Find<Sakura::Label>(label);
            REQUIRE(labels.size() == 1);
            const auto& config = labels.front()->config();
            REQUIRE(config.instances.size() == 1);
            const auto& instance = config.instances.front();
            CHECK(instance.str == "No metric");
            CHECK(instance.rect == Rect{8.0f * scale, 8.0f * scale,
                                        width - 16.0f * scale, 15.0f * scale});
            CHECK(instance.rect.x + instance.rect.width * 0.5f == width * 0.5f);
            REQUIRE(config.clip.has_value());
            CHECK(*config.clip == instance.rect);
            const bool fits = metrics.measure(config.fontName, instance.str, instance.fontSize) <= instance.rect.width;
            CHECK(instance.alignment == Extent2D<I32>{fits ? 1 : 0, 1});
        }
    }
}

TEST_CASE("Node progress bars and tables measure to fixed row heights", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    Sakura::NodeProgressBar bar;
    bar.update({.id = "progress", .value = 1.5f, .overlay = "150%"});
    CHECK(MeasureOf(ctx, bar, {200.0f, kInfinite}) == Extent2D<F32>{200.0f, 25.0f});

    Sakura::Table table;
    Host host(table);
    table.update({.id = "table"});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 0.0f});
    table.update({.id = "table", .columns = {"Key", "Value"}, .rows = {{"rate", "2 MHz"}, {"gain"}}});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 75.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 75.0f});
    table.update({.id = "table", .columns = {"Key", "Value"}, .rows = {{"rate", "2 MHz"}, {"gain"}},
                  .showHeaders = false});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 50.0f});

    ctx.pixelRatio = 2.0f;
    CHECK(MeasureOf(ctx, bar, {200.0f, kInfinite}) == Extent2D<F32>{200.0f, 50.0f});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 100.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 100.0f});
}

TEST_CASE("Node tables cap their height at the visible row count", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    std::vector<std::vector<std::string>> rows;
    for (U64 i = 0; i < 36; ++i) {
        rows.push_back({jst::fmt::format("row{}", i), jst::fmt::format("{}", i * 10)});
    }

    Sakura::Table table;
    Host host(table);
    table.update({.id = "table", .columns = {"Key", "Value"}, .rows = rows, .maxRows = 12});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 325.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 325.0f});

    table.update({.id = "table", .columns = {"Key", "Value"}, .rows = rows});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 925.0f});
    table.update({.id = "table", .columns = {"Key", "Value"}, .rows = rows, .maxRows = 40});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 925.0f});
    table.update({.id = "table", .columns = {"Key", "Value"}, .rows = rows, .maxRows = 12, .showHeaders = false});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 300.0f});

    ctx.pixelRatio = 2.0f;
    table.update({.id = "table", .columns = {"Key", "Value"}, .rows = rows, .maxRows = 12});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 650.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 650.0f});
}

TEST_CASE("Node surfaces report their size and scale their minimum height", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    std::vector<Sakura::SurfaceResize> sizes;
    Sakura::NodeSurface surface;
    surface.update({.id = "surface",
                    .onSize = [&](const Sakura::SurfaceResize& size) { sizes.push_back(size); }});
    Host host(surface);

    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 150.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 150.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 150.0f});
    REQUIRE(sizes.size() == 1);
    CHECK(sizes[0].logicalSize == Extent2D<U64>{300, 150});
    CHECK(sizes[0].framebufferSize == Extent2D<U64>{300, 150});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 150.0f});
    CHECK(sizes.size() == 1);
    host.place(ctx, {0.0f, 0.0f, 240.0f, 150.0f});
    REQUIRE(sizes.size() == 2);
    CHECK(sizes[1].logicalSize == Extent2D<U64>{240, 150});

    surface.update({.id = "surface", .minimumHeight = 90.0f});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 90.0f});
    ctx.pixelRatio = 2.0f;
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 180.0f});
}

TEST_CASE("Attached node surfaces forward every mouse event to the plot", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    std::vector<MouseEvent> forwarded;
    Sakura::NodeSurface surface;
    surface.update({
        .id = "surface",
        .onInput = [&](InputEvent event) {
            if (const auto* mouse = std::get_if<MouseEvent>(&event)) {
                forwarded.push_back(*mouse);
            }
        },
        .resolveCursor = [] { return SurfaceCursor::Hand; },
    });
    Host host(surface);
    host.place(ctx, {0.0f, 0.0f, 300.0f, 150.0f});
    CHECK(Sakura::Access::cursor(host, {150.0f, 75.0f}) == SurfaceCursor::Hand);

    CHECK_FALSE(host.send(Mouse(MouseEventType::Move, 150.0f, 75.0f)));
    REQUIRE(forwarded.size() == 1);
    CHECK(forwarded[0].type == MouseEventType::Move);
    CHECK(forwarded[0].position == Extent2D<F32>{0.5f, 0.5f});

    CHECK(host.send(Mouse(MouseEventType::Click, 75.0f, 30.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, 75.0f, 30.0f)));
    CHECK(host.send(Mouse(MouseEventType::Click, 75.0f, 30.0f, MouseButton::Right)));
    CHECK(host.send(Wheel(75.0f, 30.0f, -1.0f)));
    CHECK(host.send(Mouse(MouseEventType::Click, 280.0f, 20.0f)));
    REQUIRE(forwarded.size() == 6);
    CHECK(forwarded[1].type == MouseEventType::Click);
    CHECK(forwarded[1].position == Extent2D<F32>{0.25f, 0.2f});
    CHECK(forwarded[2].type == MouseEventType::Release);
    CHECK(forwarded[3].button == MouseButton::Right);
    CHECK(forwarded[4].type == MouseEventType::Scroll);
    CHECK(forwarded[5].type == MouseEventType::Click);

    surface.update({.id = "surface"});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 150.0f});
    CHECK(Sakura::Access::cursor(host, {150.0f, 75.0f}) != SurfaceCursor::Hand);
    CHECK_FALSE(host.send(Mouse(MouseEventType::Click, 150.0f, 75.0f)));
    CHECK_FALSE(host.send(Wheel(150.0f, 75.0f, -1.0f)));
}

TEST_CASE("Node text ellipsizing keeps fitting text and cuts long text on a character boundary", kTags) {
    const Scene scene;
    Sakura::TextMetrics metrics;
    metrics.setWindow(scene.ctx.render);
    const std::string font = Sakura::Typography::MonoFont;
    const F32 glyph = metrics.measure(font, "A", 15.0f);
    REQUIRE(glyph > 0.0f);
    REQUIRE(metrics.measure(font, "AAAAA", 15.0f) == glyph * 5.0f);

    CHECK(metrics.ellipsize(font, "abc", 15.0f, 1000.0f) == "abc");
    CHECK(metrics.ellipsize(font, "abcde", 15.0f, glyph * 5.0f) == "abcde");

    const F32 width = glyph * 5.0f + 0.5f;
    const std::string cut = metrics.ellipsize(font, "abcdefghij", 15.0f, width);
    CHECK(cut == "ab...");
    CHECK(metrics.measure(font, cut, 15.0f) <= width);
    CHECK(metrics.ellipsize(font, "abcdefghij", 15.0f, glyph) == "...");

    const std::string accents = "\xC3\xA9\xC3\xA9\xC3\xA9\xC3\xA9\xC3\xA9\xC3\xA9";
    const std::string accented = metrics.ellipsize(font, accents, 15.0f, width);
    REQUIRE(accented.size() >= 3);
    CHECK(accented.substr(accented.size() - 3) == "...");
    CHECK((accented.size() - 3) % 2 == 0);
}

TEST_CASE("Hidden node grid items give up their column slot and gap until shown again", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 21.0f});
    Probe b({0.0f, 30.0f});
    Probe c({0.0f, 10.0f});
    Sakura::NodeFieldGrid grid;
    grid.update({.id = "grid", .items = {{.child = &a}, {.child = &b}, {.child = &c}}});
    Host host(grid);

    b.setVisible(false);
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 21.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 21.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 149.0f, 21.0f});
    CHECK(c.laidFrame == Rect{151.0f, 0.0f, 149.0f, 21.0f});
    CHECK(b.layouts == 0);

    CHECK(host.measureOf(ctx, {281.0f, kInfinite}) == Extent2D<F32>{281.0f, 33.0f});
    host.place(ctx, {0.0f, 0.0f, 281.0f, 33.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 281.0f, 21.0f});
    CHECK(c.laidFrame == Rect{0.0f, 23.0f, 281.0f, 10.0f});

    a.setVisible(false);
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 10.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 10.0f});
    CHECK(c.laidFrame == Rect{0.0f, 0.0f, 300.0f, 10.0f});

    c.setVisible(false);
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 0.0f});
    CHECK(host.measureOf(ctx, {281.0f, kInfinite}) == Extent2D<F32>{281.0f, 0.0f});

    for (auto* probe : {&a, &b, &c}) {
        probe->setVisible(true);
    }
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 42.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 42.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 149.0f, 30.0f});
    CHECK(b.laidFrame == Rect{151.0f, 0.0f, 149.0f, 30.0f});
    CHECK(c.laidFrame == Rect{0.0f, 32.0f, 149.0f, 10.0f});
    CHECK(b.layouts == 1);
}

TEST_CASE("A hidden full width node grid item lets the columns on either side merge", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 21.0f});
    Probe b({0.0f, 30.0f});
    Probe c({0.0f, 10.0f});
    Probe d({0.0f, 21.0f});
    Sakura::NodeFieldGrid grid;
    grid.update({.id = "grid", .items = {
        {.child = &a},
        {.child = &b, .fullWidth = true},
        {.child = &c},
        {.child = &d},
    }});
    Host host(grid);

    b.setVisible(false);
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 44.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 44.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 149.0f, 21.0f});
    CHECK(c.laidFrame == Rect{151.0f, 0.0f, 149.0f, 21.0f});
    CHECK(d.laidFrame == Rect{0.0f, 23.0f, 149.0f, 21.0f});

    b.setVisible(true);
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 76.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 76.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 300.0f, 21.0f});
    CHECK(b.laidFrame == Rect{0.0f, 23.0f, 300.0f, 30.0f});
    CHECK(c.laidFrame == Rect{0.0f, 55.0f, 149.0f, 21.0f});
    CHECK(d.laidFrame == Rect{151.0f, 55.0f, 149.0f, 21.0f});
}

TEST_CASE("Node text inputs settle, ignore mouse moves and repaint only when their value or hint changes",
          kRetentionTags) {
    Sakura::NodeTextInput input;
    Bench bench(input, {10.0f, 10.0f, 240.0f, 19.5f});
    std::string value = "alpha";
    std::string hint = "Name";
    const auto update = [&] {
        input.update({.id = "name", .value = value, .hint = hint, .unit = "Hz",
                      .onChange = [&](const std::string& next) { value = next; }});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {200.0f, 20.0f}, {600.0f, 400.0f}}, bench.sender()));

    value = "beta";
    CheckRepaintOnly(bench.frames, update);
    value.clear();
    CheckRepaintOnly(bench.frames, update);
    hint = "Label";
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node float inputs settle and repaint only when their value or unit changes", kRetentionTags) {
    Sakura::NodeFloatInput input;
    Bench bench(input, {10.0f, 10.0f, 240.0f, 19.5f});
    F32 value = 1.5f;
    std::string unit = "dB";
    const auto update = [&] {
        input.update({.id = "gain", .value = value, .unit = unit, .onChange = [&](F32 next) { value = next; }});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {600.0f, 400.0f}}, bench.sender()));

    value = 2.25f;
    CheckRepaintOnly(bench.frames, update);
    unit = "Hz";
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Stepped node float input buttons repaint once on hover and once when a cancelled press clears it",
          kRetentionTags) {
    Sakura::NodeFloatInput input;
    Bench bench(input, {10.0f, 10.0f, 240.0f, 37.0f});
    F32 value = 1.0f;
    const auto update = [&] {
        input.update({.id = "stepped", .value = value, .step = 0.25f,
                      .onChange = [&](F32 next) { value = next; }});
    };
    REQUIRE(bench.settle(update));

    for (const F32 x : {30.0f, 130.0f, 230.0f}) {
        CAPTURE(x);
        CheckHoverRepaintsOnce(bench.frames, bench.pointer, update, {x, 38.0f}, {600.0f, 400.0f});
    }
    CheckLeaveRepaintsOnce(bench.frames, bench.pointer, update, {30.0f, 38.0f});

    bench.pointer.send(Mouse(MouseEventType::Move, 30.0f, 38.0f));
    REQUIRE(bench.frames.settle(update));
    bench.pointer.send(Mouse(MouseEventType::Click, 30.0f, 38.0f));
    CHECK(bench.frames.run(update).clean());
    bench.pointer.send(Mouse(MouseEventType::Cancel, 30.0f, 38.0f));
    CHECK(RepaintOnly(bench.frames.run(update)));
    CHECK(bench.frames.run(update).clean());
    bench.pointer.send(Mouse(MouseEventType::Release, 30.0f, 38.0f));
    CHECK(bench.frames.run(update).clean());
    CHECK(value == 1.0f);
    bench.pointer.send(Mouse(MouseEventType::Move, 30.0f, 38.0f));
    CHECK(RepaintOnly(bench.frames.run(update)));
    CHECK(bench.frames.run(update).clean());

    bench.pointer.send(Mouse(MouseEventType::Click, 30.0f, 38.0f));
    bench.pointer.send(Mouse(MouseEventType::Release, 30.0f, 38.0f));
    CHECK(value == 0.75f);
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node int and uint inputs settle and repaint only when their value changes", kRetentionTags) {
    Sakura::NodeIntInput integer;
    Sakura::NodeUIntInput unsignedInteger;
    Sakura::NodeContentStack stack;
    Bench bench(stack, {10.0f, 10.0f, 240.0f, 60.0f});
    I64 signedValue = -64;
    U64 unsignedValue = 2048;
    const auto update = [&] {
        integer.update({.id = "int", .value = signedValue, .onChange = [&](I64 next) { signedValue = next; }});
        unsignedInteger.update({.id = "uint", .value = unsignedValue,
                                .onChange = [&](U64 next) { unsignedValue = next; }});
        stack.update({.id = "stack", .items = {{.child = &integer}, {.child = &unsignedInteger}}});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {20.0f, 45.0f}, {600.0f, 400.0f}}, bench.sender()));

    signedValue = 12;
    CheckRepaintOnly(bench.frames, update);
    unsignedValue = 4096;
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node bool inputs settle, show no press state and repaint only when toggled", kRetentionTags) {
    Sakura::NodeBoolInput toggle;
    Bench bench(toggle, {10.0f, 10.0f, 240.0f, 19.5f});
    bool value = false;
    const auto update = [&] {
        toggle.update({.id = "bool", .value = value, .onChange = [&](bool next) { value = next; }});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {200.0f, 20.0f}, {600.0f, 400.0f}}, bench.sender()));

    bench.pointer.send(Mouse(MouseEventType::Click, 100.0f, 15.0f));
    CHECK(bench.frames.run(update).clean());
    bench.pointer.send(Mouse(MouseEventType::Cancel, 100.0f, 15.0f));
    CHECK(bench.frames.run(update).clean());
    CHECK_FALSE(value);

    bench.pointer.send(Mouse(MouseEventType::Click, 100.0f, 15.0f));
    bench.pointer.send(Mouse(MouseEventType::Release, 100.0f, 15.0f));
    REQUIRE(value);
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node range inputs settle and repaint only when a drag or the owner moves the value", kRetentionTags) {
    Sakura::NodeRangeInput range;
    Bench bench(range, {10.0f, 10.0f, 200.0f, 19.5f});
    F32 value = 4.0f;
    const auto update = [&] {
        range.update({.id = "range", .min = 0.0f, .max = 10.0f, .value = value, .unit = "dB",
                      .onChange = [&](F32 next) { value = next; }});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{60.0f, 15.0f}, {150.0f, 20.0f}, {600.0f, 400.0f}}, bench.sender()));

    bench.pointer.send(Mouse(MouseEventType::Click, 60.0f, 15.0f));
    CHECK(value == 2.5f);
    CheckRepaintOnly(bench.frames, update);
    bench.pointer.send(Mouse(MouseEventType::Move, 160.0f, 15.0f));
    CHECK(value == 7.5f);
    CheckRepaintOnly(bench.frames, update);
    bench.pointer.send(Mouse(MouseEventType::Move, 160.0f, 18.0f));
    CHECK(bench.frames.run(update).clean());
    bench.pointer.send(Mouse(MouseEventType::Cancel, 160.0f, 18.0f));
    CHECK(bench.frames.run(update).clean());
    CHECK(QuietMoves(bench.frames, update, {{60.0f, 15.0f}, {190.0f, 15.0f}}, bench.sender()));

    value = 1.0f;
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node combos settle, repaint once on hover enter and leave and when their value changes",
          kRetentionTags) {
    Sakura::NodeCombo combo;
    Bench bench(combo, {10.0f, 10.0f, 200.0f, 19.5f});
    std::string value = "AM";
    const auto update = [&] {
        combo.update({.id = "mode", .options = {"FM", "AM", "USB"}, .value = value,
                      .onChange = [&](const std::string& next) { value = next; }});
    };
    REQUIRE(bench.settle(update));

    CheckHoverRepaintsOnce(bench.frames, bench.pointer, update, {60.0f, 15.0f}, {600.0f, 400.0f});
    CheckLeaveRepaintsOnce(bench.frames, bench.pointer, update, {60.0f, 15.0f});

    bench.pointer.send(Mouse(MouseEventType::Move, 600.0f, 400.0f));
    REQUIRE(bench.frames.settle(update));
    value = "USB";
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node path inputs settle, ignore mouse moves without a tooltip and repaint only when their value changes",
          kRetentionTags) {
    Sakura::NodePathInput path;
    Bench bench(path, {10.0f, 10.0f, 240.0f, 19.5f});
    std::string value = "/tmp/a.bin";
    const auto update = [&] {
        path.update({.id = "path", .value = value, .onChange = [&](const std::string& next) { value = next; },
                     .onBrowse = [] {}});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {240.0f, 15.0f}, {600.0f, 400.0f}}, bench.sender()));

    value = "/tmp/b.bin";
    CheckRepaintOnly(bench.frames, update);
    value.clear();
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node input rows settle, repaint once on combo hover and restructure once when a combo is added or removed",
          kRetentionTags) {
    Sakura::NodeInputRow row;
    Bench bench(row, {10.0f, 10.0f, 300.0f, 19.5f});
    std::string shape = "[8, 1024]";
    U64 combos = 1;
    const auto update = [&] {
        std::vector<Sakura::NodeInputRow::Combo> list;
        for (U64 index = 0; index < combos; ++index) {
            list.push_back({.options = {"CF32", "F32"}, .value = "CF32", .width = 64.0f});
        }
        row.update({.id = "row", .shape = shape, .axes = "[0]", .onAxesChange = [](const std::string&) {},
                    .combos = std::move(list)});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {200.0f, 15.0f}, {600.0f, 400.0f}}, bench.sender()));
    CheckHoverRepaintsOnce(bench.frames, bench.pointer, update, {270.0f, 15.0f}, {600.0f, 400.0f});

    shape = "[4, 2]";
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());

    combos = 2;
    CheckRestructuresOnce(bench.frames, update);
    combos = 1;
    CheckRepaintOnly(bench.frames, update);
    combos = 2;
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.frames.restructures == 1);
}

TEST_CASE("Node labels settle, repaint only for text and color changes and restructure once when boxed",
          kRetentionTags) {
    Sakura::NodeLabel label;
    Bench bench(label, {10.0f, 10.0f, 240.0f, 29.5f});
    std::string str = "Running";
    std::string colorKey = "text_primary";
    bool boxed = false;
    const auto update = [&] {
        label.update({.id = "status", .str = str, .colorKey = colorKey, .boxed = boxed});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {600.0f, 400.0f}}, bench.sender()));

    str = "Stopped";
    CheckRepaintOnly(bench.frames, update);
    colorKey = "text_secondary";
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());

    boxed = true;
    CheckRestructuresOnce(bench.frames, update);
}

TEST_CASE("Node progress bars settle and repaint only when their value, overlay or color changes",
          kRetentionTags) {
    Sakura::NodeProgressBar bar;
    Bench bench(bar, {10.0f, 10.0f, 200.0f, 23.5f});
    F32 value = 0.4f;
    std::string overlay = "40%";
    std::string colorKey = "button_active";
    const auto update = [&] {
        bar.update({.id = "progress", .value = value, .overlay = overlay, .colorKey = colorKey});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {600.0f, 400.0f}}, bench.sender()));

    value = 0.6f;
    CheckRepaintOnly(bench.frames, update);
    overlay = "60%";
    CheckRepaintOnly(bench.frames, update);
    colorKey = "success_green";
    bench.frames.timeStep = 0.1;
    U64 repaints = 0;
    for (U64 i = 0; i < 4; ++i) {
        const auto stats = bench.frames.run(update);
        CHECK_FALSE(stats.rebuilt);
        CHECK_FALSE(stats.restructured);
        repaints += stats.repainted ? 1 : 0;
    }
    CHECK(repaints >= 2);
    CHECK(Retains(bench.frames, update));
    CHECK(bench.unchanged());
}

TEST_CASE("Node tables settle, repaint only for cell and row changes and restructure once for a new column",
          kRetentionTags) {
    Sakura::Table table;
    Bench bench(table, {10.0f, 10.0f, 300.0f, 120.0f});
    std::vector<std::string> columns = {"Key", "Value"};
    std::vector<std::vector<std::string>> rows = {{"rate", "2 MHz"}, {"gain", "10 dB"}};
    const auto update = [&] {
        table.update({.id = "table", .columns = columns, .rows = rows});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {200.0f, 40.0f}, {600.0f, 400.0f}}, bench.sender()));

    rows[0][1] = "4 MHz";
    CheckRepaintOnly(bench.frames, update);
    rows.push_back({"mode", "FM"});
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());

    columns.push_back("Unit");
    CheckRestructuresOnce(bench.frames, update);
}

TEST_CASE("Node tables scroll rows under a fixed header and leave the wheel alone when they fit",
          kRetentionTags) {
    Sakura::Table table;
    Bench bench(table, {10.0f, 10.0f, 300.0f, 325.0f});
    std::vector<std::vector<std::string>> rows;
    for (U64 i = 0; i < 36; ++i) {
        rows.push_back({jst::fmt::format("row{}", i), jst::fmt::format("{}", i * 10)});
    }
    const auto update = [&] {
        table.update({.id = "table", .columns = {"Key", "Value"}, .rows = rows, .maxRows = 12});
    };
    REQUIRE(bench.settle(update));

    const auto* header = TableHeader(table);
    const auto columns = TableColumns(table);
    REQUIRE(header != nullptr);
    REQUIRE(columns.size() == 2);
    const auto* keys = columns[0];
    REQUIRE(header->config().instances.size() == 2);
    CHECK(header->config().instances[0].str == "Key");
    const Rect headerRect = header->config().instances[0].rect;
    REQUIRE_FALSE(keys->config().instances.empty());
    CHECK(keys->config().instances.front().str == "row0");
    CHECK(keys->config().instances.size() <= 14);
    REQUIRE(keys->config().clip.has_value());
    CHECK(keys->config().clip->y >= headerRect.y + headerRect.height - 1.0f);

    const U64 rebuilds = bench.frames.rebuilds;
    const U64 restructures = bench.frames.restructures;
    CHECK(bench.sender()(Wheel(100.0f, 200.0f, -3.0f)));
    REQUIRE(bench.frames.settle(update));
    CHECK(bench.frames.rebuilds == rebuilds);
    CHECK(bench.frames.restructures == restructures);
    CHECK(Retains(bench.frames, update));
    const std::string scrolled = keys->config().instances.front().str;
    CHECK(scrolled != "row0");
    CHECK(header->config().instances[0].str == "Key");
    CHECK(header->config().instances[0].rect == headerRect);

    bench.frames.ctx.pixelRatio = 2.0f;
    Sakura::Access::invalidateLayout(bench.host);
    REQUIRE(bench.frames.settle(update));
    CHECK(keys->config().instances.front().str == scrolled);
    bench.frames.ctx.pixelRatio = 1.0f;
    Sakura::Access::invalidateLayout(bench.host);
    REQUIRE(bench.frames.settle(update));
    CHECK(keys->config().instances.front().str == scrolled);

    std::string id = "other";
    const auto renamed = [&] {
        table.update({.id = id, .columns = {"Key", "Value"}, .rows = rows, .maxRows = 12});
    };
    REQUIRE(bench.frames.settle(renamed));
    CHECK(keys->config().instances.front().str == "row0");

    rows.resize(3);
    REQUIRE(bench.frames.settle(update));
    CHECK(keys->config().instances.front().str == "row0");
    CHECK_FALSE(bench.sender()(Wheel(100.0f, 40.0f, -3.0f)));
}

TEST_CASE("Node tables that fit their frame never scroll", kRetentionTags) {
    std::vector<std::vector<std::string>> rows;
    for (U64 i = 0; i < 16; ++i) {
        rows.push_back({jst::fmt::format("row{}", i), jst::fmt::format("{}", i * 10)});
    }
    Sakura::Table roomy;
    Bench roomyBench(roomy, {10.0f, 10.0f, 300.0f, 460.0f});
    const auto roomyUpdate = [&] {
        roomy.update({.id = "roomy", .columns = {"Key", "Value"}, .rows = rows, .maxRows = 20});
    };
    REQUIRE(roomyBench.settle(roomyUpdate));
    CHECK_FALSE(roomyBench.sender()(Wheel(100.0f, 200.0f, -3.0f)));
    CHECK(TableColumns(roomy)[0]->config().instances.size() == 16);

    Sakura::Table empty;
    Bench emptyBench(empty, {10.0f, 10.0f, 300.0f, 120.0f});
    const auto emptyUpdate = [&] {
        empty.update({.id = "empty", .rows = std::vector<std::vector<std::string>>(36), .maxRows = 12});
    };
    REQUIRE(emptyBench.settle(emptyUpdate));
    CHECK_FALSE(emptyBench.sender()(Wheel(100.0f, 80.0f, -3.0f)));
}

TEST_CASE("Node fields build a new child in one restructure, swap children with a repaint and restructure once per title change",
          kRetentionTags) {
    Sakura::NodeLabel first;
    Sakura::NodeLabel second;
    Sakura::NodeField field;
    Bench bench(field, {10.0f, 10.0f, 240.0f, 40.0f});
    std::string label = "Gain";
    Sakura::Component* content = &first;
    const auto update = [&] {
        first.update({.id = "first", .str = "One"});
        second.update({.id = "second", .str = "Two"});
        field.update({.id = "field", .label = label, .content = content});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {20.0f, 35.0f}, {600.0f, 400.0f}}, bench.sender()));

    label = "Level";
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());

    content = &second;
    CheckRestructuresOnce(bench.frames, update);
    REQUIRE(bench.settle(update));
    content = &first;
    CheckRepaintOnly(bench.frames, update);
    content = &second;
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());

    label.clear();
    CheckRestructuresOnce(bench.frames, update);
    label = "Gain";
    CheckRestructuresOnce(bench.frames, update);
}

TEST_CASE("Node field grids park dropped items with a repaint and restructure once for a new item",
          kRetentionTags) {
    Sakura::NodeLabel a;
    Sakura::NodeLabel b;
    Sakura::NodeLabel c;
    Sakura::NodeLabel d;
    Sakura::NodeFieldGrid grid;
    Bench bench(grid, {10.0f, 10.0f, 300.0f, 60.0f});
    bool withB = true;
    bool withD = false;
    const auto update = [&] {
        a.update({.id = "a", .str = "A"});
        b.update({.id = "b", .str = "B"});
        c.update({.id = "c", .str = "C"});
        d.update({.id = "d", .str = "D"});
        std::vector<Sakura::NodeFieldGrid::Item> items = {{.child = &a}};
        if (withB) {
            items.push_back({.child = &b});
        }
        items.push_back({.child = &c, .fullWidth = true});
        if (withD) {
            items.push_back({.child = &d});
        }
        grid.update({.id = "grid", .items = std::move(items)});
    };
    REQUIRE(bench.settle(update));

    withB = false;
    CheckRepaintOnly(bench.frames, update);
    CHECK_FALSE(b.visible());
    CHECK(Mounted(grid, b));
    withB = true;
    CheckRepaintOnly(bench.frames, update);
    CHECK(b.visible());
    CHECK(bench.unchanged());

    withD = true;
    CheckRestructuresOnce(bench.frames, update);
    REQUIRE(bench.settle(update));
    withD = false;
    CheckRepaintOnly(bench.frames, update);
    CHECK_FALSE(d.visible());
    CHECK(bench.unchanged());
}

TEST_CASE("Node content stacks park dropped items with a repaint and restructure once for a new item",
          kRetentionTags) {
    Sakura::NodeLabel a;
    Sakura::NodeLabel b;
    Sakura::NodeLabel c;
    Sakura::NodeContentStack stack;
    Bench bench(stack, {10.0f, 10.0f, 240.0f, 80.0f});
    bool withA = true;
    bool withC = false;
    const auto update = [&] {
        a.update({.id = "a", .str = "A"});
        b.update({.id = "b", .str = "B"});
        c.update({.id = "c", .str = "C"});
        std::vector<Sakura::NodeContentStack::Item> items;
        if (withA) {
            items.push_back({.child = &a});
        }
        items.push_back({.child = &b, .gap = 4.0f});
        if (withC) {
            items.push_back({.child = &c});
        }
        stack.update({.id = "stack", .items = std::move(items)});
    };
    REQUIRE(bench.settle(update));

    withA = false;
    CheckRepaintOnly(bench.frames, update);
    CHECK_FALSE(a.visible());
    CHECK(Mounted(stack, a));
    withA = true;
    CheckRepaintOnly(bench.frames, update);
    CHECK(a.visible());
    CHECK(bench.unchanged());

    withC = true;
    CheckRestructuresOnce(bench.frames, update);
    REQUIRE(bench.settle(update));
    withC = false;
    CheckRepaintOnly(bench.frames, update);
    CHECK_FALSE(c.visible());
    CHECK(bench.unchanged());
}

TEST_CASE("Node field panels park dropped content with a repaint and restructure once for new content",
          kRetentionTags) {
    Sakura::NodeLabel a;
    Sakura::NodeLabel b;
    Sakura::NodeContentStack first;
    Sakura::NodeContentStack second;
    Sakura::NodeFieldPanel panel;
    Bench bench(panel, {10.0f, 10.0f, 240.0f, 80.0f});
    bool withB = true;
    Sakura::NodeContentStack* content = &first;
    const auto update = [&] {
        a.update({.id = "a", .str = "A"});
        b.update({.id = "b", .str = "B"});
        std::vector<Sakura::NodeContentStack::Item> items = {{.child = &a}};
        if (withB) {
            items.push_back({.child = &b});
        }
        first.update({.id = "first", .items = std::move(items)});
        second.update({.id = "second"});
        panel.update({.id = "panel", .content = content});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{20.0f, 15.0f}, {600.0f, 400.0f}}, bench.sender()));

    withB = false;
    CheckRepaintOnly(bench.frames, update);
    withB = true;
    CheckRepaintOnly(bench.frames, update);
    content = nullptr;
    CheckRepaintOnly(bench.frames, update);
    CHECK_FALSE(first.visible());
    content = &first;
    CheckRepaintOnly(bench.frames, update);
    CHECK(first.visible());
    CHECK(bench.unchanged());

    content = &second;
    CheckRestructuresOnce(bench.frames, update);
    CHECK_FALSE(first.visible());
}

TEST_CASE("Node field panels with a fixed height measure it in logical units whatever their content", kTags) {
    const auto ctx = MakeContext();
    Probe a({0.0f, 20.0f});
    Probe b({0.0f, 100.0f});
    Sakura::NodeContentStack stack;
    stack.update({.id = "stack", .items = {{.child = &a}, {.child = &b}}});
    Sakura::NodeFieldPanel panel;
    panel.update({.id = "panel", .content = &stack, .height = 50.0f});
    Host host(panel);

    CHECK(host.measureOf(ctx, {300.0f, 400.0f}) == Extent2D<F32>{300.0f, 50.0f});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 50.0f});
    CHECK(host.measureOf(ctx, {300.0f, 30.0f}) == Extent2D<F32>{300.0f, 30.0f});

    panel.update({.id = "panel", .height = 50.0f});
    CHECK(host.measureOf(ctx, {300.0f, 400.0f}) == Extent2D<F32>{300.0f, 50.0f});
}

TEST_CASE("Node field panels scale their fixed height and content gaps with the pixel ratio", kTags) {
    auto ctx = MakeContext();
    ctx.pixelRatio = 2.0f;
    Probe a({0.0f, 20.0f});
    Probe b({0.0f, 100.0f});
    Sakura::NodeContentStack stack;
    stack.update({.id = "stack", .items = {{.child = &a}, {.child = &b}}});
    Sakura::NodeFieldPanel panel;
    Host host(panel);

    panel.update({.id = "panel", .content = &stack});
    CHECK(host.measureOf(ctx, {300.0f, 400.0f}) == Extent2D<F32>{300.0f, 136.0f});

    panel.update({.id = "panel", .content = &stack, .height = 50.0f});
    CHECK(host.measureOf(ctx, {300.0f, 400.0f}) == Extent2D<F32>{300.0f, 100.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 100.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 300.0f, 20.0f});
    CHECK(b.laidFrame == Rect{0.0f, 36.0f, 300.0f, 100.0f});
    CHECK(b.laidClip == Rect{0.0f, 0.0f, 300.0f, 100.0f});

    panel.update({.id = "panel", .content = &stack, .height = Sakura::Fill});
    CHECK(host.measureOf(ctx, {300.0f, 400.0f}) == Extent2D<F32>{300.0f, 400.0f});
}

TEST_CASE("Node text inputs with a fill height take the available height and one frame when unbounded", kTags) {
    const Scene scene;
    Sakura::NodeTextInput text;
    text.update({.id = "text", .height = Sakura::Fill});

    CHECK(MeasureOf(scene.ctx, text, {240.0f, 60.0f}) == Extent2D<F32>{240.0f, 60.0f});
    CHECK(MeasureOf(scene.ctx, text, {240.0f, 10.0f}) == Extent2D<F32>{240.0f, 10.0f});
    CHECK(MeasureOf(scene.ctx, text, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 21.0f});

    auto doubled = scene.ctx;
    doubled.pixelRatio = 2.0f;
    CHECK(MeasureOf(doubled, text, {240.0f, 60.0f}) == Extent2D<F32>{240.0f, 60.0f});
    CHECK(MeasureOf(doubled, text, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 42.0f});
}

TEST_CASE("Inline node input row combos take their fixed width and a natural width resolves to zero", kTags) {
    const Scene scene;
    Sakura::NodeInputRow row;
    Host host(row);
    const auto comboFrame = [&] {
        const auto combos = ChildrenOf<Sakura::NodeCombo>(row);
        REQUIRE(combos.size() == 1);
        return Peek::Frame(*combos[0]);
    };
    const auto configure = [&](F32 width) {
        row.update({.id = "row", .combos = {{.options = {"CF32", "F32"}, .value = "CF32", .width = width}}});
    };

    configure(64.0f);
    host.place(scene.ctx, {0.0f, 0.0f, 300.0f, 21.0f});
    CHECK(comboFrame() == Rect{236.0f, 0.0f, 64.0f, 21.0f});

    configure(0.0f);
    host.place(scene.ctx, {0.0f, 0.0f, 300.0f, 21.0f});
    CHECK(comboFrame() == Rect{300.0f, 0.0f, 0.0f, 21.0f});
    CHECK(host.measureOf(scene.ctx, {64.0f, kInfinite}).y == 21.0f);
    CHECK(host.measureOf(scene.ctx, {63.0f, kInfinite}).y == 45.0f);

    auto doubled = scene.ctx;
    doubled.pixelRatio = 2.0f;
    configure(64.0f);
    host.place(doubled, {0.0f, 0.0f, 600.0f, 42.0f});
    CHECK(comboFrame() == Rect{472.0f, 0.0f, 128.0f, 42.0f});
}

TEST_CASE("Node int and uint inputs scale their frame height with the pixel ratio", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    ctx.pixelRatio = 2.0f;
    Sakura::NodeIntInput integer;
    integer.update({.id = "int", .value = 64});
    Sakura::NodeUIntInput unsignedInteger;
    unsignedInteger.update({.id = "uint", .value = 2048});

    for (Sakura::Component* input : std::vector<Sakura::Component*>{&integer, &unsignedInteger}) {
        CHECK(MeasureOf(ctx, *input, {240.0f, kInfinite}) == Extent2D<F32>{240.0f, 42.0f});
        Host host(*input);
        host.place(ctx, {0.0f, 0.0f, 240.0f, 42.0f});
        const auto fields = ChildrenOf<Sakura::NodeTextInput>(*input);
        REQUIRE(fields.size() == 1);
        CHECK(Peek::Frame(*fields[0]) == Rect{0.0f, 0.0f, 240.0f, 42.0f});
    }
}

TEST_CASE("Node range input knobs and unit insets scale with the pixel ratio", kTags) {
    const Scene scene;
    Sakura::TextMetrics metrics;
    metrics.setWindow(scene.ctx.render);
    for (const F32 scale : {1.0f, 2.0f}) {
        CAPTURE(scale);
        auto ctx = scene.ctx;
        ctx.pixelRatio = scale;
        Sakura::NodeRangeInput range;
        range.update({.id = "range", .min = 0.0f, .max = 10.0f, .value = 0.0f, .unit = "dB"});
        Host host(range);
        CHECK(host.measureOf(ctx, {200.0f, kInfinite}) == Extent2D<F32>{200.0f, 21.0f * scale});
        host.place(ctx, {0.0f, 0.0f, 200.0f, 21.0f * scale});

        const auto boxes = ChildrenOf<Sakura::Box>(range);
        const auto labels = ChildrenOf<Sakura::Label>(range);
        REQUIRE(boxes.size() == 3);
        REQUIRE(labels.size() == 1);
        REQUIRE(boxes[2]->config().instances.size() == 1);
        CHECK(boxes[2]->config().instances[0].rect == Rect{0.0f, 0.0f, 16.0f * scale, 21.0f * scale});
        REQUIRE(labels[0]->config().instances.size() == 2);
        const F32 unitWidth = metrics.measure(Sakura::Typography::MonoFont, "dB", 15.0f * scale);
        CHECK(labels[0]->config().instances[1].rect.x == 200.0f - unitWidth - 3.0f * scale);
        CHECK(labels[0]->config().instances[0].rect.x == 6.0f * scale);
    }
}

TEST_CASE("Node tuner buttons, well and step underline scale with the pixel ratio", kTags) {
    const Scene scene;
    for (const F32 scale : {1.0f, 2.0f}) {
        CAPTURE(scale);
        auto ctx = scene.ctx;
        ctx.pixelRatio = scale;
        Sakura::NodeTuner tuner;
        tuner.update({.id = "tuner", .value = 96.9e6, .step = 1.0e6});
        Host host(tuner);
        CHECK(host.measureOf(ctx, {320.0f * scale, kInfinite}) == Extent2D<F32>{320.0f * scale, 57.0f * scale});
        host.place(ctx, {0.0f, 0.0f, 320.0f * scale, 57.0f * scale});

        const auto boxes = ChildrenOf<Sakura::Box>(tuner);
        REQUIRE(boxes.size() == 6);
        REQUIRE(boxes[1]->config().instances.size() == 2);
        CHECK(boxes[1]->config().instances[0].rect == Rect{6.0f * scale, 3.0f * scale, 30.0f * scale, 48.0f * scale});
        CHECK(boxes[1]->config().instances[1].rect ==
              Rect{(320.0f - 36.0f) * scale, 3.0f * scale, 30.0f * scale, 48.0f * scale});
        REQUIRE(boxes[5]->config().instances.size() == 1);
        CHECK(boxes[5]->config().instances[0].rect.height == 2.0f * scale);
        CHECK(boxes[5]->config().instances[0].rect.bottom() == 46.0f * scale);
    }
}

TEST_CASE("Node tuners give up the unit before the step buttons as they narrow", kTags) {
    const Scene scene;
    Sakura::NodeTuner tuner;
    tuner.update({.id = "tuner", .value = 88.9e6, .step = 1.0e6});
    Host host(tuner);
    const auto place = [&](const F32 width) {
        host.place(scene.ctx, {0.0f, 0.0f, width, 57.0f});
        const auto boxes = ChildrenOf<Sakura::Box>(tuner);
        const auto labels = ChildrenOf<Sakura::Label>(tuner);
        const auto unit = std::find_if(labels.begin(), labels.end(), [](const Sakura::Label* label) {
            return label->config().instances.size() == 1 && label->config().instances[0].str == "MHz";
        });
        REQUIRE(unit != labels.end());
        return std::tuple{boxes[1]->config().instances[0].visible, (*unit)->config().instances[0].visible,
                          boxes[2]->config().instances[0].rect};
    };

    const auto [wideButtons, wideUnit, wideWell] = place(320.0f);
    CHECK(wideButtons);
    CHECK(wideUnit);
    CHECK(wideWell.x == 40.0f);

    const auto [narrowButtons, narrowUnit, narrowWell] = place(80.0f);
    CHECK_FALSE(narrowButtons);
    CHECK_FALSE(narrowUnit);
    CHECK(narrowWell.x == 6.0f);

    for (F32 width = 320.0f; width >= 80.0f; width -= 5.0f) {
        CAPTURE(width);
        const auto [buttons, unit, well] = place(width);
        CHECK((buttons || !unit));
    }
}

TEST_CASE("Node device picker wells and row lists scale with the pixel ratio", kTags) {
    const Scene scene;
    for (const F32 scale : {1.0f, 2.0f}) {
        CAPTURE(scale);
        auto ctx = scene.ctx;
        ctx.pixelRatio = scale;
        ctx.fontSize = 15.0f;
        std::vector<U64> selections;
        Sakura::NodeDevicePicker picker;
        picker.update(DevicePickerConfig(selections));
        CHECK(MeasureOf(ctx, picker, {320.0f * scale, kInfinite}) == Extent2D<F32>{320.0f * scale, 57.0f * scale});
        LayerSlot slot;
        slot.hold(picker, {100.0f, 100.0f, 320.0f * scale, 57.0f * scale});
        LayerHost host({&slot});
        host.place(ctx, kScreen);

        const auto boxes = ChildrenOf<Sakura::Box>(picker);
        REQUIRE(boxes.size() == 4);
        REQUIRE(boxes[1]->config().instances.size() == 1);
        CHECK(boxes[1]->config().instances[0].rect ==
              Rect{100.0f + 6.0f * scale, 100.0f + 3.0f * scale, 308.0f * scale, 48.0f * scale});

        CHECK(host.click(200.0f, 100.0f + 27.0f * scale));
        host.place(ctx, kScreen);
        const F32 listTop = 100.0f + 51.0f * scale;
        const F32 listBottom = listTop + 156.0f * scale;
        CHECK(host.popups.interactiveAt({100.0f + 3.0f * scale, listTop + 1.0f}));
        CHECK(host.popups.interactiveAt({200.0f, listBottom - 1.0f}));
        CHECK_FALSE(host.popups.interactiveAt({200.0f, listBottom + 1.0f}));
        CHECK_FALSE(host.popups.interactiveAt({100.0f + 1.0f * scale, listTop + 1.0f}));
    }
}

TEST_CASE("Node channel pickers keep one row of frame-height segments at every pixel ratio", kTags) {
    const Scene scene;
    for (const F32 scale : {1.0f, 2.0f}) {
        CAPTURE(scale);
        auto ctx = scene.ctx;
        ctx.pixelRatio = scale;
        ctx.fontSize = 15.0f;
        Sakura::NodeChannelPicker picker;
        picker.update({.id = "channel", .options = {"0", "1", "2"}, .selected = 0});
        CHECK(MeasureOf(ctx, picker, {300.0f * scale, kInfinite}) == Extent2D<F32>{300.0f * scale, 40.0f * scale});
    }
}

TEST_CASE("Node channel pickers wrap their segments onto more rows when narrow", kTags) {
    const Scene scene;
    Sakura::NodeChannelPicker picker;
    picker.update({.id = "channel", .options = {"Input 0", "Input 1", "Input 2", "Input 3", "Input 4", "Input 5"}});
    const F32 wide = MeasureOf(scene.ctx, picker, {1200.0f, kInfinite}).y;
    const F32 narrow = MeasureOf(scene.ctx, picker, {140.0f, kInfinite}).y;
    CHECK(narrow > wide);
}

TEST_CASE("Node channel pickers select on a full click and ignore the current, outside and cancelled presses", kTags) {
    const Scene scene;
    std::vector<U64> selections;
    Sakura::NodeChannelPicker picker;
    picker.update({.id = "channel", .options = {"0", "1", "2"}, .selected = 0,
                   .onSelect = [&](U64 index) { selections.push_back(index); }});
    Host host(picker);
    host.place(scene.ctx, {0.0f, 0.0f, 300.0f, 40.0f});

    const F32 y = 12.0f;
    CHECK(host.click(50.0f, y));
    CHECK(selections.empty());

    CHECK(host.send(Mouse(MouseEventType::Click, 150.0f, y)));
    host.send(Mouse(MouseEventType::Release, 290.0f, y));
    CHECK(selections.empty());

    CHECK(host.send(Mouse(MouseEventType::Click, 150.0f, y)));
    host.send(Mouse(MouseEventType::Cancel, 150.0f, y));
    host.send(Mouse(MouseEventType::Release, 150.0f, y));
    CHECK(selections.empty());

    CHECK(host.click(150.0f, y));
    CHECK(selections == std::vector<U64>{1});
}

TEST_CASE("Node stream scopes keep their well and readout row heights at every pixel ratio", kTags) {
    const Scene scene;
    for (const F32 scale : {1.0f, 2.0f}) {
        CAPTURE(scale);
        auto ctx = scene.ctx;
        ctx.pixelRatio = scale;
        Sakura::NodeStreamScope scope;
        scope.update(StreamScopeConfig());
        Host host(scope);
        CHECK(host.measureOf(ctx, {300.0f * scale, kInfinite}) == Extent2D<F32>{300.0f * scale, 74.0f * scale});
        host.place(ctx, {0.0f, 0.0f, 300.0f * scale, 74.0f * scale});

        const auto boxes = ChildrenOf<Sakura::Box>(scope);
        REQUIRE_FALSE(boxes.empty());
        REQUIRE(boxes[0]->config().instances.size() == 1);
        CHECK(boxes[0]->config().instances[0].rect == Rect{0.0f, 0.0f, 300.0f * scale, 74.0f * scale});
        const auto separator = std::find_if(boxes.begin(), boxes.end(), [&](const Sakura::Box* box) {
            return box->config().instances.size() > 1 &&
                   box->config().instances[1].rect.width == 300.0f * scale;
        });
        REQUIRE(separator != boxes.end());
        CHECK((*separator)->config().instances[1].rect.y == 46.0f * scale);
    }
}

TEST_CASE("Node stream scopes stack readouts that do not fit one row and drop readouts that do not fit at all", kTags) {
    const Scene scene;
    auto config = StreamScopeConfig();
    config.rate = {.label = "BW", .text = "12.3 MB/s (82%)"};
    Sakura::NodeStreamScope scope;
    scope.update(config);
    Host host(scope);
    CHECK(host.measureOf(scene.ctx, {600.0f, kInfinite}).y == 74.0f);
    CHECK(host.measureOf(scene.ctx, {200.0f, kInfinite}).y == 102.0f);
    CHECK(host.measureOf(scene.ctx, {40.0f, kInfinite}).y == 46.0f);

    host.place(scene.ctx, {0.0f, 0.0f, 200.0f, 102.0f});
    const auto labels = ChildrenOf<Sakura::Label>(scope);
    const auto texts = std::find_if(labels.begin(), labels.end(), [](const Sakura::Label* label) {
        return label->config().instances.size() == 2 && label->config().instances[0].str == "12.3 MB/s (82%)";
    });
    REQUIRE(texts != labels.end());
    CHECK((*texts)->config().instances[0].rect.y < (*texts)->config().instances[1].rect.y);
    CHECK((*texts)->config().instances[1].str == "0.0%");
}

TEST_CASE("Compact stream scopes align network rates and queue readings at both pixel ratios", kTags) {
    Scene scene;
    for (const F32 scale : {1.0f, 2.0f}) {
        CAPTURE(scale);
        auto ctx = NodeContext(&scene.window);
        ctx.pixelRatio = scale;
        Sakura::NodeStreamScope scope;
        Host host(scope);
        auto config = StreamScopeConfig();
        config.compact = true;
        config.rate = {.label = "BW", .text = "16.0 MB/s"};
        config.loss.text = "0.00%";
        const Rect bounds{0.0f, 0.0f, 330.0f * scale, 60.0f * scale};
        scope.update(config);
        REQUIRE(host.measureOf(ctx, {bounds.width, kInfinite}).y == bounds.height);
        host.place(ctx, bounds);
        REQUIRE(Texts(scope, "Buffer").size() == 1);
        const auto gutter = Texts(scope, "Buffer").front().rect;
        REQUIRE(Texts(scope, "BW").size() == 1);
        const auto footer = Texts(scope, "BW").front().rect;

        config.caption = "MB/s";
        config.fill = {.text = "16.0"};
        config.threshold.reset();
        config.rate = {.label = "Clients", .text = "1"};
        config.loss = {};
        scope.update(config);
        REQUIRE(host.measureOf(ctx, {bounds.width, kInfinite}).y == bounds.height);
        host.place(ctx, bounds);
        REQUIRE(Texts(scope, "MB/s").size() == 1);
        CHECK(Texts(scope, "MB/s").front().rect == gutter);
        REQUIRE(Texts(scope, "Clients").size() == 1);
        CHECK(Texts(scope, "Clients").front().rect == footer);
        CHECK(Texts(scope, "50%").empty());
    }
}

TEST_CASE("Node stream scopes fall back to the compact rate before stacking readouts", kTags) {
    const Scene scene;
    auto config = StreamScopeConfig();
    config.rate = {.label = "BW", .text = "12.3 / 16.0 MB/s", .compact = "12.3 MB/s"};
    Sakura::NodeStreamScope scope;
    scope.update(config);
    Host host(scope);
    const auto singleRowRate = [&](const F32 width) -> std::string {
        const F32 height = host.measureOf(scene.ctx, {width, kInfinite}).y;
        host.place(scene.ctx, {0.0f, 0.0f, width, height});
        if (height != 74.0f) {
            return {};
        }
        for (const auto* label : ChildrenOf<Sakura::Label>(scope)) {
            const auto& instances = label->config().instances;
            if (instances.size() == 2 && instances[1].str == "0.0%") {
                return instances[0].str;
            }
        }
        return {};
    };
    CHECK(singleRowRate(600.0f) == "12.3 / 16.0 MB/s");
    bool compact = false;
    for (F32 width = 600.0f; width >= 100.0f; width -= 5.0f) {
        compact = compact || singleRowRate(width) == "12.3 MB/s";
    }
    CHECK(compact);
}

TEST_CASE("Node combos at a pixel ratio of two hit test a doubled frame and open a doubled dropdown", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    ctx.pixelRatio = 2.0f;
    std::vector<std::string> changes;
    Sakura::NodeCombo combo;
    combo.update({.id = "mode", .options = {"FM", "AM", "USB"}, .value = "FM",
                  .onChange = [&](const std::string& value) { changes.push_back(value); }});
    CHECK(MeasureOf(ctx, combo, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 42.0f});
    LayerSlot slot;
    slot.hold(combo, {100.0f, 100.0f, 300.0f, 50.0f});
    LayerHost host({&slot});
    host.place(ctx, kScreen);

    CHECK_FALSE(host.click(150.0f, 145.0f));
    host.place(ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));

    CHECK(host.click(150.0f, 135.0f));
    host.place(ctx, kScreen);
    CHECK(host.popups.interactiveAt({150.0f, 143.0f}));
    CHECK_FALSE(host.popups.interactiveAt({150.0f, 141.0f}));
    CHECK(host.popups.interactiveAt({390.0f, 290.0f}));
    CHECK_FALSE(host.popups.interactiveAt({150.0f, 294.0f}));

    CHECK(host.click(150.0f, 217.0f));
    CHECK(changes == std::vector<std::string>{"AM"});
}

TEST_CASE("Node path input buttons and connectors scale with the pixel ratio", kTags) {
    const Scene scene;
    auto ctx = scene.ctx;
    ctx.pixelRatio = 2.0f;
    U64 browsed = 0;
    Sakura::NodePathInput path;
    path.update({.id = "path", .onBrowse = [&] { ++browsed; }});
    Host host(path);

    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 42.0f});
    host.place(ctx, {0.0f, 0.0f, 300.0f, 42.0f});
    const auto fields = ChildrenOf<Sakura::NodeTextInput>(path);
    REQUIRE(fields.size() == 1);
    CHECK(Peek::Frame(*fields[0]) == Rect{0.0f, 0.0f, 242.0f, 42.0f});

    CHECK_FALSE(host.click(250.0f, 20.0f));
    CHECK(browsed == 0);
    CHECK(host.click(265.0f, 20.0f));
    CHECK(browsed == 1);
}

TEST_CASE("Node field grid gaps and column minimums scale with the pixel ratio", kTags) {
    auto ctx = MakeContext();
    ctx.pixelRatio = 2.0f;
    Probe a({0.0f, 21.0f});
    Probe b({0.0f, 30.0f});
    Probe c({0.0f, 10.0f});
    Sakura::NodeFieldGrid grid;
    grid.update({.id = "grid", .items = {{.child = &a}, {.child = &b}, {.child = &c}}});
    Host host(grid);

    CHECK(host.measureOf(ctx, {600.0f, kInfinite}) == Extent2D<F32>{600.0f, 44.0f});
    host.place(ctx, {0.0f, 0.0f, 600.0f, 44.0f});
    CHECK(a.laidFrame == Rect{0.0f, 0.0f, 298.0f, 30.0f});
    CHECK(b.laidFrame == Rect{302.0f, 0.0f, 298.0f, 30.0f});
    CHECK(c.laidFrame == Rect{0.0f, 34.0f, 298.0f, 10.0f});

    CHECK(host.measureOf(ctx, {564.0f, kInfinite}).y == 44.0f);
    CHECK(host.measureOf(ctx, {563.0f, kInfinite}) == Extent2D<F32>{563.0f, 69.0f});
}

TEST_CASE("A cancelled press on a node combo row selects nothing and keeps the dropdown open", kTags) {
    const Scene scene;
    std::vector<std::string> changes;
    Sakura::NodeCombo combo;
    combo.update({.id = "mode", .options = {"FM", "AM", "USB"}, .value = "FM",
                  .onChange = [&](const std::string& value) { changes.push_back(value); }});
    LayerSlot slot;
    slot.hold(combo, {100.0f, 100.0f, 200.0f, 25.0f});
    LayerHost host({&slot});
    host.place(scene.ctx, kScreen);

    host.send(Mouse(MouseEventType::Click, 150.0f, 110.0f));
    host.send(Mouse(MouseEventType::Cancel, 150.0f, 110.0f));
    host.send(Mouse(MouseEventType::Release, 150.0f, 110.0f));
    host.place(scene.ctx, kScreen);
    REQUIRE(host.popups.covers({600.0f, 500.0f}));

    CHECK(host.send(Mouse(MouseEventType::Click, 150.0f, 158.0f)));
    host.send(Mouse(MouseEventType::Cancel, 150.0f, 158.0f));
    host.send(Mouse(MouseEventType::Release, 150.0f, 158.0f));
    host.place(scene.ctx, kScreen);
    CHECK(changes.empty());
    CHECK(host.popups.covers({600.0f, 500.0f}));

    CHECK(host.click(150.0f, 158.0f));
    CHECK(changes == std::vector<std::string>{"AM"});
    host.place(scene.ctx, kScreen);
    CHECK_FALSE(host.popups.covers({600.0f, 500.0f}));
}

TEST_CASE("Stepped node float inputs forget a press when the pointer leaves", kTags) {
    const auto ctx = MakeContext();
    U64 changes = 0;
    Sakura::NodeFloatInput input;
    input.update({.id = "leave", .value = 1.0f, .step = 0.25f, .onChange = [&](F32) { ++changes; }});
    Host host(input);
    host.place(ctx, {0.0f, 0.0f, 200.0f, 40.0f});

    host.send(Mouse(MouseEventType::Click, 10.0f, 30.0f));
    host.send(Mouse(MouseEventType::Leave, 10.0f, 30.0f));
    host.send(Mouse(MouseEventType::Release, 10.0f, 30.0f));
    CHECK(changes == 0);
}

TEST_CASE("Node playback controls transport seeking and bounds interactively", kTags) {
    MonoFontWindow window;
    const auto ctx = NodeContext(&window);

    bool playing = true;
    bool loop = true;
    F32 position = 0.5f;
    F32 startBound = 0.0f;
    F32 endBound = 1.0f;
    std::vector<bool> playingChanges;
    std::vector<bool> loopChanges;
    std::vector<F32> seeks;
    std::vector<std::pair<F32, F32>> boundChanges;

    Sakura::NodePlayback playback;
    const auto pushConfig = [&](const bool streaming = false) {
        playback.update({
            .id = "playback",
            .playing = playing,
            .loop = loop,
            .loaded = true,
            .streaming = streaming,
            .position = position,
            .startPosition = startBound,
            .endPosition = endBound,
            .fileSize = 1000 * sizeof(CF32),
            .currentBytes = 500 * sizeof(CF32),
            .sampleRate = 100.0f,
            .sampleSize = sizeof(CF32),
            .onPlayingChange = [&](bool next) {
                playing = next;
                playingChanges.push_back(next);
            },
            .onLoopChange = [&](bool next) {
                loop = next;
                loopChanges.push_back(next);
            },
            .onSeek = [&](F32 next) {
                position = next;
                seeks.push_back(next);
            },
            .onBoundsChange = [&](F32 nextStart, F32 nextEnd) {
                startBound = nextStart;
                endBound = nextEnd;
                boundChanges.emplace_back(nextStart, nextEnd);
            },
        });
    };

    pushConfig();
    Host host(playback);
    const auto measured = host.measureOf(ctx, {260.0f, kInfinite});
    REQUIRE(measured.x == 260.0f);
    REQUIRE(measured.y > 0.0f);
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});

    CHECK(host.click(18.0f, 16.0f));
    REQUIRE(playingChanges == std::vector<bool>{false});

    pushConfig();
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});
    CHECK(host.click(68.0f, 16.0f));
    REQUIRE(loopChanges == std::vector<bool>{false});

    const F32 trackY = measured.y - 15.0f;
    const F32 trackLeft = 6.0f;
    const F32 trackRight = 260.0f - 6.0f;
    const F32 trackWidth = trackRight - trackLeft;

    CHECK(Sakura::Access::cursor(host, {trackLeft, trackY}) == SurfaceCursor::ResizeEW);
    CHECK(Sakura::Access::cursor(host, {trackRight - 1.0f, trackY}) == SurfaceCursor::ResizeEW);
    CHECK(Sakura::Access::cursor(host, {trackLeft + trackWidth * 0.5f, trackY}) == SurfaceCursor::Hand);

    host.send(Mouse(MouseEventType::Click, trackLeft, trackY));
    host.send(Mouse(MouseEventType::Move, trackLeft + trackWidth * 0.25f, trackY));
    host.send(Mouse(MouseEventType::Release, trackLeft + trackWidth * 0.25f, trackY));
    REQUIRE(!boundChanges.empty());
    CHECK(std::abs(startBound - 0.25f) < 0.02f);
    CHECK(endBound == 1.0f);

    pushConfig();
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});
    host.send(Mouse(MouseEventType::Click, trackRight - 1.0f, trackY));
    host.send(Mouse(MouseEventType::Move, trackLeft + trackWidth * 0.75f, trackY));
    host.send(Mouse(MouseEventType::Release, trackLeft + trackWidth * 0.75f, trackY));
    CHECK(std::abs(endBound - 0.75f) < 0.02f);

    pushConfig();
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});
    CHECK(host.click(44.0f, 16.0f));
    REQUIRE(!seeks.empty());
    CHECK(std::abs(seeks.back() - startBound) < 0.02f);

    pushConfig();
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});
    host.send(Mouse(MouseEventType::Click, trackLeft + trackWidth * 0.6f, trackY));
    host.send(Mouse(MouseEventType::Release, trackLeft + trackWidth * 0.6f, trackY));
    CHECK(std::abs(position - 0.6f) < 0.02f);

    pushConfig();
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});
    CHECK(host.click(92.0f, 16.0f));
    CHECK(startBound == 0.0f);
    CHECK(endBound == 1.0f);

    pushConfig(true);
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});
    const U64 loopCountBefore = loopChanges.size();
    const U64 seekCountBefore = seeks.size();
    host.click(68.0f, 16.0f);
    host.click(trackLeft + trackWidth * 0.5f, trackY);
    CHECK(loopChanges.size() == loopCountBefore);
    CHECK(seeks.size() == seekCountBefore);

    pushConfig(false);
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});
    const U64 playingCountBefore = playingChanges.size();
    host.send(Mouse(MouseEventType::Click, 18.0f, 16.0f));
    host.send(Mouse(MouseEventType::Move, 240.0f, 16.0f));
    host.send(Mouse(MouseEventType::Release, 240.0f, 16.0f));
    CHECK(playingChanges.size() == playingCountBefore);

    const U64 boundsCountBefore = boundChanges.size();
    host.send(Mouse(MouseEventType::Click, trackLeft, trackY));
    host.send(Mouse(MouseEventType::Cancel, trackLeft, trackY));
    host.send(Mouse(MouseEventType::Move, trackLeft + trackWidth * 0.4f, trackY));
    CHECK(boundChanges.size() == boundsCountBefore);

    host.send(Mouse(MouseEventType::Click, trackLeft + trackWidth * 0.5f, trackY));
    const U64 seekBeforeStream = seeks.size();
    pushConfig(true);
    host.send(Mouse(MouseEventType::Move, trackLeft + trackWidth * 0.7f, trackY));
    CHECK(seeks.size() == seekBeforeStream);

    playback.update({
        .id = "playback",
        .playing = playing,
        .loop = loop,
        .loaded = false,
        .streaming = false,
        .position = 0.0f,
        .startPosition = 0.0f,
        .endPosition = 1.0f,
        .onSeek = [&](F32 next) { seeks.push_back(next); },
    });
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});
    const U64 seekBeforeUnloaded = seeks.size();
    host.click(44.0f, 16.0f);
    host.click(trackLeft + trackWidth * 0.5f, trackY);
    CHECK(seeks.size() == seekBeforeUnloaded);

    playback.update({
        .id = "playback",
        .playing = true,
        .loop = true,
        .loaded = true,
        .streaming = false,
        .position = 0.5f,
        .startPosition = 0.48f,
        .endPosition = 0.52f,
        .fileSize = 16,
        .currentBytes = 8,
        .sampleRate = 1e-20f,
        .sampleSize = 8,
    });
    for (const F32 width : {0.0f, 140.0f, 260.0f, 420.0f}) {
        const auto m = host.measureOf(ctx, {width, kInfinite});
        CHECK(m.x == width);
        CHECK(m.y == measured.y);
        host.place(ctx, {0.0f, 0.0f, width, m.y});
    }
    const F32 narrowCenter = 6.0f + (260.0f - 12.0f) * 0.5f;
    host.place(ctx, {0.0f, 0.0f, 260.0f, measured.y});
    CHECK(Sakura::Access::cursor(host, {narrowCenter, trackY}) == SurfaceCursor::Hand);

    Sakura::Context scaledCtx = ctx;
    scaledCtx.pixelRatio = 2.0f;
    const auto scaledMeasured = host.measureOf(scaledCtx, {520.0f, kInfinite});
    CHECK(std::abs(scaledMeasured.y - measured.y * 2.0f) < 0.01f);
    host.place(scaledCtx, {0.0f, 0.0f, 520.0f, scaledMeasured.y});
}

TEST_CASE("Node tuners settle and repaint only when the frequency, step or hovered digit changes", kRetentionTags) {
    Sakura::NodeTuner tuner;
    Bench bench(tuner, {10.0f, 10.0f, 320.0f, 57.0f});
    F64 value = 96.9e6;
    F64 step = 1.0e6;
    const auto update = [&] {
        tuner.update({.id = "tuner", .value = value, .step = step});
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{600.0f, 400.0f}, {610.0f, 410.0f}}, bench.sender()));
    bench.pointer.send(Mouse(MouseEventType::Move, 120.0f, 38.0f));
    CheckRepaintOnly(bench.frames, update);
    CHECK(QuietMoves(bench.frames, update, {{121.0f, 38.0f}}, bench.sender()));
    bench.pointer.send(Mouse(MouseEventType::Leave, 600.0f, 400.0f));
    CheckRepaintOnly(bench.frames, update);
    value = 100.5e6;
    CheckRepaintOnly(bench.frames, update);
    step = 1.0e3;
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node device pickers settle and repaint only on hover, selection or option changes", kRetentionTags) {
    std::vector<U64> selections;
    Sakura::NodeDevicePicker picker;
    Bench bench(picker, {10.0f, 10.0f, 320.0f, 55.0f});
    auto config = DevicePickerConfig(selections);
    const auto update = [&] {
        picker.update(config);
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{600.0f, 400.0f}, {610.0f, 410.0f}}, bench.sender()));
    bench.pointer.send(Mouse(MouseEventType::Move, 120.0f, 35.0f));
    CheckRepaintOnly(bench.frames, update);
    CHECK(QuietMoves(bench.frames, update, {{121.0f, 35.0f}}, bench.sender()));
    bench.pointer.send(Mouse(MouseEventType::Leave, 600.0f, 400.0f));
    CheckRepaintOnly(bench.frames, update);
    config.selected = 2;
    CheckRepaintOnly(bench.frames, update);
    config.options[2].tags.push_back("Not connected");
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node device pickers reopen their built row list without a rebuild or restructure", kRetentionTags) {
    std::vector<U64> selections;
    Sakura::NodeDevicePicker picker;
    Bench bench(picker, {10.0f, 10.0f, 320.0f, 55.0f});
    const auto config = DevicePickerConfig(selections);
    const auto update = [&] {
        picker.update(config);
    };
    REQUIRE(bench.settle(update));
    const auto toggle = [&] {
        bench.pointer.send(Mouse(MouseEventType::Click, 120.0f, 35.0f));
        bench.pointer.send(Mouse(MouseEventType::Release, 120.0f, 35.0f));
        REQUIRE(bench.frames.settle(update));
    };
    toggle();
    toggle();
    const U64 rebuilds = bench.frames.rebuilds;
    const U64 restructures = bench.frames.restructures;
    toggle();
    toggle();
    CHECK(bench.frames.rebuilds == rebuilds);
    CHECK(bench.frames.restructures == restructures);
    CHECK(selections.empty());
}

TEST_CASE("Node channel pickers settle and repaint only on selection, option or hover changes", kRetentionTags) {
    Sakura::NodeChannelPicker picker;
    Bench bench(picker, {10.0f, 10.0f, 300.0f, 40.0f});
    Sakura::NodeChannelPicker::Config config{.id = "channel", .options = {"0", "1", "2"}, .selected = 0};
    const auto update = [&] {
        picker.update(config);
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{600.0f, 400.0f}, {610.0f, 410.0f}}, bench.sender()));
    CheckHoverRepaintsOnce(bench.frames, bench.pointer, update, {160.0f, 22.0f}, {600.0f, 400.0f});
    CheckLeaveRepaintsOnce(bench.frames, bench.pointer, update, {160.0f, 22.0f});
    config.selected = 2;
    CheckRepaintOnly(bench.frames, update);
    config.options = {"0", "1", "2", "3"};
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node stream scopes settle and repaint only when their readings change", kRetentionTags) {
    Sakura::NodeStreamScope scope;
    Bench bench(scope, {10.0f, 10.0f, 300.0f, 68.0f});
    auto config = StreamScopeConfig();
    const auto update = [&] {
        scope.update(config);
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{600.0f, 400.0f}, {610.0f, 410.0f}}, bench.sender()));
    config.history.push_back({.fill = 0.6f, .colorKey = "progress_warning"});
    config.samples += 1;
    config.fill = {.text = "60%", .colorKey = "progress_warning"};
    CheckRepaintOnly(bench.frames, update);
    config.loss = {.label = "Loss", .text = "0.2%", .colorKey = "progress_warning"};
    CheckRepaintOnly(bench.frames, update);
    config.compact = true;
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}

TEST_CASE("Node stream scopes stay quiet while the pointer moves over the scope and readouts", kRetentionTags) {
    Sakura::NodeStreamScope scope;
    Bench bench(scope, {10.0f, 10.0f, 300.0f, 68.0f});
    const auto config = StreamScopeConfig();
    const auto update = [&] {
        scope.update(config);
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{160.0f, 30.0f}, {161.0f, 31.0f}, {20.0f, 67.0f}, {300.0f, 67.0f}, {600.0f, 400.0f}},
                     bench.sender()));
    CHECK(bench.unchanged());
}

TEST_CASE("Node playback settles and repaints only when playback state changes", kRetentionTags) {
    Sakura::NodePlayback playback;
    Bench bench(playback, {10.0f, 10.0f, 260.0f, 58.0f});
    bool playing = true;
    F32 position = 0.25f;
    const auto update = [&] {
        playback.update({
            .id = "playback",
            .playing = playing,
            .loop = true,
            .loaded = true,
            .streaming = false,
            .position = position,
            .startPosition = 0.0f,
            .endPosition = 1.0f,
            .fileSize = 1000 * sizeof(CF32),
            .currentBytes = 250 * sizeof(CF32),
            .sampleRate = 100.0f,
            .sampleSize = sizeof(CF32),
        });
    };
    REQUIRE(bench.settle(update));
    CHECK(QuietMoves(bench.frames, update, {{220.0f, 20.0f}, {250.0f, 20.0f}, {600.0f, 400.0f}}, bench.sender()));
    bench.pointer.send(Mouse(MouseEventType::Move, 26.0f, 24.0f));
    CheckRepaintOnly(bench.frames, update);
    bench.pointer.send(Mouse(MouseEventType::Leave, 600.0f, 400.0f));
    CheckRepaintOnly(bench.frames, update);
    playing = false;
    CheckRepaintOnly(bench.frames, update);
    position = 0.5f;
    CheckRepaintOnly(bench.frames, update);
    CHECK(bench.unchanged());
}
