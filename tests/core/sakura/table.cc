#include <catch2/catch_test_macros.hpp>

#include "fonts.hh"
#include "component_harness.hh"
#include "scene.hh"

#include <jetstream/render/sakura/components/polyline.hh>
#include <jetstream/render/sakura/components/scroll_area.hh>
#include <jetstream/render/sakura/components/scroller.hh>
#include <jetstream/render/sakura/components/table.hh>
#include <jetstream/render/sakura/typography.hh>

#include <cmath>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace Jetstream;
using namespace SakuraTest;

namespace {

std::vector<std::vector<std::string>> Rows(U64 count) {
    std::vector<std::vector<std::string>> rows;
    for (U64 row = 0; row < count; ++row) {
        rows.push_back({"row" + std::to_string(row), "value" + std::to_string(row)});
    }
    return rows;
}

Sakura::Table::Nodes Tree() {
    return {
        {.id = "a", .label = "Alpha", .cells = {"1"}, .children = {{.label = "Child", .cells = {"2"}}}},
        {.id = "b", .label = "Beta", .cells = {"3"}},
    };
}

Rect Cell(Sakura::Table& table, U64 column, const std::string& str) {
    const auto rect = TableCell(table, column, str);
    REQUIRE(rect.has_value());
    return *rect;
}

}  // namespace

TEST_CASE("Table columns split the width evenly when their text measures the same", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(2), .showHeaders = false});
    Host host(table);
    host.place(MakeContext(), {10.0f, 20.0f, 400.0f, 100.0f});

    CHECK(Cell(table, 0, "row0") == Rect{20.0f, 25.0f, 180.0f, 15.0f});
    CHECK(Cell(table, 1, "value0") == Rect{220.0f, 25.0f, 180.0f, 15.0f});
    CHECK(Cell(table, 0, "row1") == Rect{20.0f, 50.0f, 180.0f, 15.0f});
    CHECK(Cell(table, 1, "value1") == Rect{220.0f, 50.0f, 180.0f, 15.0f});
}

TEST_CASE("Table columns share the width in proportion to their natural text widths", "[core][sakura][table]") {
    Scene scene;
    Sakura::Table table;
    table.update({.columns = {"A", "B"}, .rows = {{"ab", "abcdefghijklmnop"}}, .showHeaders = false});
    Host host(table);
    host.place(scene.ctx, {0.0f, 0.0f, 400.0f, 100.0f});

    const Rect narrow = Cell(table, 0, "ab");
    const Rect wide = Cell(table, 1, "abcdefghijklmnop");
    CHECK(narrow.width < wide.width);
    CHECK(narrow.width + wide.width + 40.0f == 400.0f);
}

TEST_CASE("Table fixed column widths are honoured and the rest fills the remaining width",
          "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(1), .fixedColumnWidths = {0.0f, 150.0f},
                  .showHeaders = false});
    Host host(table);
    host.place(MakeContext(), {0.0f, 0.0f, 400.0f, 100.0f});

    CHECK(Cell(table, 0, "row0") == Rect{10.0f, 5.0f, 230.0f, 15.0f});
    CHECK(Cell(table, 1, "value0") == Rect{260.0f, 5.0f, 130.0f, 15.0f});

    auto ctx = MakeContext();
    ctx.pixelRatio = 2.0f;
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 1, "value0") == Rect{120.0f, 10.0f, 260.0f, 30.0f});
}

TEST_CASE("Table rows grow to their tallest cell", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = {{"a\nb\nc", "x"}, {"next", ""}}, .showHeaders = false});
    Host host(table);

    CHECK(host.measureOf(MakeContext(), {400.0f, kInfinite}) == Extent2D<F32>{400.0f, 55.0f + 25.0f});

    host.place(MakeContext(), {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "a").y == 5.0f);
    CHECK(Cell(table, 0, "c").y == 35.0f);
    CHECK(Cell(table, 1, "x").y == 5.0f);
    CHECK(Cell(table, 0, "next").y == 60.0f);
}

TEST_CASE("Table headers take the first row and push the body down", "[core][sakura][table]") {
    Sakura::Table table;
    Sakura::Table::Config config{.columns = {"Name", "Value"}, .rows = Rows(2)};
    table.update(config);
    Host host(table);

    CHECK(host.measureOf(MakeContext(), {400.0f, kInfinite}).y == 75.0f);
    host.place(MakeContext(), {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "row0").y == 30.0f);
    CHECK(Cell(table, 0, "row1").y == 55.0f);
    REQUIRE(TableHeader(table) != nullptr);
    REQUIRE(TableHeader(table)->config().instances.size() == 2);
    CHECK(TableHeader(table)->config().instances[0].str == "Name");
    CHECK(TableHeader(table)->config().instances[0].rect.y == 5.0f);

    config.showHeaders = false;
    table.update(config);
    CHECK(host.measureOf(MakeContext(), {400.0f, kInfinite}).y == 50.0f);
    host.place(MakeContext(), {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "row0").y == 5.0f);
    CHECK(TableHeader(table)->config().instances.empty());
}

TEST_CASE("Table headers use the bold body font in the secondary tone and cells use mono text", "[core][sakura][table]") {
    auto ctx = MakeContext();
    ctx.palette = DistinctPalette();
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(1)});
    Host host(table);
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});

    const auto* header = TableHeader(table);
    REQUIRE(header != nullptr);
    CHECK(header->config().fontName == Sakura::Typography::BodyBoldFont);
    CHECK(header->config().instances[0].color == ctx.color("text_secondary"));
    const auto columns = TableColumns(table);
    REQUIRE(columns.size() == 2);
    CHECK(columns[0]->config().fontName == Sakura::Typography::MonoFont);
    CHECK(columns[0]->config().instances[0].color == ctx.color("text_primary"));
}

TEST_CASE("Table columns align their text as configured", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(1),
                  .alignment = {Sakura::Table::Align::Left, Sakura::Table::Align::Right}});
    Host host(table);
    host.place(MakeContext(), {0.0f, 0.0f, 400.0f, 100.0f});

    const auto columns = TableColumns(table);
    REQUIRE(columns.size() == 2);
    CHECK(columns[0]->config().instances[0].alignment.x == 0);
    CHECK(columns[1]->config().instances[0].alignment.x == 2);
    CHECK(TableHeader(table)->config().instances[1].alignment.x == 2);
}

TEST_CASE("Table measure follows the configured size, max height and row cap", "[core][sakura][table]") {
    Sakura::Table table;
    const Sakura::Table::Config config{.columns = {"Name", "Value"}, .rows = Rows(4)};
    Host host(table);
    const auto measure = [&](Sakura::Table::Config next, Extent2D<F32> available = {500.0f, kInfinite}) {
        table.update(std::move(next));
        return host.measureOf(MakeContext(), available);
    };

    CHECK(measure(config) == Extent2D<F32>{500.0f, 125.0f});

    auto sized = config;
    sized.size = {300.0f, 60.0f};
    CHECK(measure(sized) == Extent2D<F32>{300.0f, 60.0f});

    auto capped = config;
    capped.maxHeight = 50.0f;
    CHECK(measure(capped) == Extent2D<F32>{500.0f, 50.0f});

    auto rowCapped = config;
    rowCapped.maxRows = 2;
    CHECK(measure(rowCapped) == Extent2D<F32>{500.0f, 75.0f});
    rowCapped.maxRows = 10;
    CHECK(measure(rowCapped) == Extent2D<F32>{500.0f, 125.0f});

    auto filling = config;
    filling.size = {Sakura::Fill, Sakura::Fill};
    CHECK(measure(filling) == Extent2D<F32>{500.0f, 0.0f});
    CHECK(measure(filling, {500.0f, 80.0f}) == Extent2D<F32>{500.0f, 80.0f});

    auto natural = config;
    natural.size = {0.0f, 0.0f};
    CHECK(measure(natural) == Extent2D<F32>{40.0f, 125.0f});

    CHECK(measure(config, {kInfinite, kInfinite}) == Extent2D<F32>{40.0f, 125.0f});
}

TEST_CASE("Empty tables measure to just their header row", "[core][sakura][table]") {
    Sakura::Table table;
    Host host(table);
    const auto ctx = MakeContext();

    table.update({.columns = {"Key", "Value"}});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 25.0f});

    table.update({.columns = {"Key", "Value"}, .showHeaders = false});
    CHECK(host.measureOf(ctx, {300.0f, kInfinite}) == Extent2D<F32>{300.0f, 0.0f});

    table.update({.showHeaders = false});
    CHECK(host.measureOf(ctx, {kInfinite, kInfinite}) == Extent2D<F32>{0.0f, 0.0f});

    host.place(ctx, {0.0f, 0.0f, 300.0f, 100.0f});
    CHECK_FALSE(host.click(50.0f, 10.0f));
    CHECK_FALSE(host.send(Wheel(50.0f, 10.0f, -1.0f)));
}

TEST_CASE("Table body cells are clipped to their column below the header", "[core][sakura][table]") {
    std::vector<std::vector<std::string>> rows;
    for (U64 row = 0; row < 6; ++row) {
        rows.push_back({"top" + std::to_string(row) + "\na\nb\nc", "v" + std::to_string(row)});
    }
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = rows});
    Host host(table);
    const auto ctx = MakeContext();
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});

    const auto columns = TableColumns(table);
    REQUIRE(columns.size() == 2);
    REQUIRE(columns[0]->config().clip.has_value());
    CHECK(columns[0]->config().clip->y == 25.0f);
    CHECK(columns[0]->config().clip->bottom() == 100.0f);
    CHECK(columns[0]->config().clip->right() <= columns[1]->config().clip->x);
    const F32 before = Cell(table, 0, "c").y;

    REQUIRE(host.send(Wheel(50.0f, 50.0f, -1.0f)));
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "c").y == before - 48.0f);
    CHECK_FALSE(TableCell(table, 0, "top0").has_value());
    CHECK(columns[0]->config().clip->y == 25.0f);
}

TEST_CASE("Tables skip wrapped lines scrolled out of view", "[core][sakura][table]") {
    std::string tall;
    for (U64 line = 0; line < 400; ++line) {
        tall += "line" + std::to_string(line) + "\n";
    }
    Sakura::Table table;
    table.update({.columns = {"Key", "Value"}, .rows = {{"key", tall}}});
    Host host(table);
    const auto ctx = MakeContext();
    const Rect bounds = {0.0f, 0.0f, 400.0f, 200.0f};
    host.place(ctx, bounds);
    for (int notch = 0; notch < 60; ++notch) {
        host.send(Wheel(50.0f, 100.0f, -1.0f));
        host.place(ctx, bounds);
    }

    const auto* values = TableColumns(table).at(1);
    REQUIRE_FALSE(values->config().instances.empty());
    CHECK(values->config().instances.size() <= values->config().capacity);
    for (const auto& instance : values->config().instances) {
        CHECK(instance.rect.bottom() > 25.0f);
        CHECK(instance.rect.y < 200.0f);
    }
}

TEST_CASE("Wrapped cells narrower than one character keep a single line", "[core][sakura][table]") {
    Scene scene;
    Sakura::Table table;
    table.update({.columns = {"Key", "Value"}, .rows = {{"twenty character key", "v"}},
                  .fixedColumnWidths = {25.0f, 0.0f}, .showHeaders = false, .wrapped = true});
    Host host(table);
    CHECK(host.measureOf(scene.ctx, {300.0f, kInfinite}).y == 25.0f);
}

TEST_CASE("Table max height caps the header too", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Key", "Value"}, .rows = Rows(4), .maxHeight = 20.0f});
    Host host(table);
    CHECK(host.measureOf(MakeContext(), {300.0f, kInfinite}).y == 20.0f);
    host.place(MakeContext(), {0.0f, 0.0f, 300.0f, 20.0f});
    for (auto* box : Direct<Sakura::Box>(table)) {
        if (box->config().borderWidth > 0.0f) {
            continue;
        }
        for (const auto& instance : box->config().instances) {
            CHECK(instance.rect.bottom() <= 19.0f);
        }
    }
}

TEST_CASE("Table row dividers stay inside the outline", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Key", "Value"}, .rows = Rows(4)});
    Host host(table);
    host.place(MakeContext(), {0.0f, 0.0f, 300.0f, 101.0f});
    for (auto* box : Direct<Sakura::Box>(table)) {
        if (box->config().borderWidth > 0.0f) {
            continue;
        }
        for (const auto& instance : box->config().instances) {
            CHECK(instance.rect.bottom() <= 100.0f);
        }
    }
}

TEST_CASE("Wheel scrolling moves body rows under a fixed header and clamps at the end",
          "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(10)});
    Host host(table);
    const auto ctx = MakeContext();
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    REQUIRE(Cell(table, 0, "row0").y == 30.0f);

    CHECK_FALSE(host.send(Wheel(50.0f, 10.0f, 0.0f)));
    CHECK(host.send(Wheel(50.0f, 50.0f, -1.0f)));
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK_FALSE(TableCell(table, 0, "row0").has_value());
    CHECK(Cell(table, 0, "row2").y == 80.0f - 48.0f);
    CHECK(TableHeader(table)->config().instances[0].rect.y == 5.0f);

    for (int notch = 0; notch < 10; ++notch) {
        host.send(Wheel(50.0f, 50.0f, -1.0f));
        host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    }
    CHECK(Cell(table, 0, "row9").y == 80.0f);
    CHECK(Cell(table, 0, "row9").bottom() + 5.0f == 100.0f);

    CHECK(host.send(Wheel(50.0f, 50.0f, 20.0f)));
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "row0").y == 30.0f);
}

TEST_CASE("Scrollable tables keep their full width and draw a thumb that stays inside the table",
          "[core][sakura][table]") {
    Sakura::Table table;
    Host host(table);
    auto ctx = MakeContext();
    ctx.time = 1.0;
    const Rect bounds = {0.0f, 0.0f, 400.0f, 100.0f};
    const auto thumb = [&]() -> std::optional<Rect> {
        const auto boxes = Direct<Sakura::Box>(table);
        const auto& instances = boxes.back()->config().instances;
        if (instances.empty()) {
            return std::nullopt;
        }
        return instances.front().rect;
    };

    table.update({.columns = {"Name", "Value"}, .rows = Rows(2)});
    host.place(ctx, bounds);
    CHECK(Cell(table, 1, "value0").right() == 390.0f);
    CHECK_FALSE(thumb().has_value());

    table.update({.columns = {"Name", "Value"}, .rows = Rows(10)});
    host.place(ctx, bounds);
    CHECK(Cell(table, 1, "value0").right() == 390.0f);
    for (const auto& scroller : Find<Sakura::Scroller>(table)) {
        for (auto* box : Find<Sakura::Box>(*scroller)) {
            for (const auto& instance : box->config().instances) {
                CHECK((!instance.visible || instance.rect.empty()));
            }
        }
    }
    REQUIRE(thumb().has_value());
    CHECK(thumb()->width == 3.0f);
    CHECK(thumb()->y == 28.0f);
    CHECK(thumb()->right() == 396.0f);

    const auto inside = [&] {
        const auto rect = thumb();
        REQUIRE(rect.has_value());
        CHECK(rect->y >= 28.0f);
        CHECK(rect->bottom() <= 96.0f);
    };
    for (int notch = 0; notch < 20; ++notch) {
        host.send(Wheel(50.0f, 50.0f, -1.0f));
        host.place(ctx, bounds);
    }
    inside();
    CHECK(thumb()->bottom() == 96.0f);

    const auto trackpad = [&](F32 dy, ScrollPhase phase) {
        auto event = Wheel(50.0f, 50.0f, 0.0f, dy);
        event.phase = phase;
        host.send(event);
        host.place(ctx, bounds);
    };
    const F32 full = thumb()->height;
    trackpad(0.0f, ScrollPhase::Began);
    trackpad(-40.0f, ScrollPhase::Changed);
    inside();
    CHECK(thumb()->height < full);
    CHECK(thumb()->bottom() == 96.0f);
    trackpad(0.0f, ScrollPhase::Ended);
    for (U64 frame = 0; frame < 120; ++frame) {
        ctx.time += 1.0 / 60.0;
        host.place(ctx, bounds);
    }
    CHECK(thumb()->height == full);
    CHECK(TableCell(table, 0, "row9").has_value());
    CHECK(thumb()->bottom() == 96.0f);

    for (int notch = 0; notch < 20; ++notch) {
        host.send(Wheel(50.0f, 50.0f, 1.0f));
        host.place(ctx, bounds);
    }
    trackpad(0.0f, ScrollPhase::Began);
    trackpad(40.0f, ScrollPhase::Changed);
    inside();
    CHECK(thumb()->height < full);
    CHECK(thumb()->y == 28.0f);
}

TEST_CASE("Dragging the table thumb scrolls the rows without toggling the row under it", "[core][sakura][table]") {
    Sakura::Table::Nodes nodes;
    for (U64 i = 0; i < 20; ++i) {
        nodes.push_back({.id = std::to_string(i), .label = "node" + std::to_string(i), .cells = {"1"},
                         .children = {{.label = "child", .cells = {"2"}}}});
    }
    Sakura::Table table;
    const auto update = [&] {
        table.update({.columns = {"Key", "Value"}, .nodes = nodes});
    };
    update();
    Host host(table);
    const auto ctx = MakeContext();
    const Rect bounds = {0.0f, 0.0f, 400.0f, 200.0f};
    host.place(ctx, bounds);
    const auto boxes = Direct<Sakura::Box>(table);
    REQUIRE_FALSE(boxes.back()->config().instances.empty());
    const Rect thumb = boxes.back()->config().instances.front().rect;
    const F32 height = host.measureOf(ctx, {400.0f, kInfinite}).y;

    const F32 x = thumb.x + thumb.width * 0.5f;
    const F32 y = thumb.y + thumb.height * 0.5f;
    CHECK(host.send(Mouse(MouseEventType::Click, x, y)));
    CHECK(host.send(Mouse(MouseEventType::Move, x, y + 400.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, x, y + 400.0f)));
    host.place(ctx, bounds);
    CHECK(TableCell(table, 0, "node19").has_value());
    CHECK_FALSE(TableCell(table, 0, "node0").has_value());
    CHECK(host.measureOf(ctx, {400.0f, kInfinite}).y == height);

    CHECK_FALSE(host.send(Mouse(MouseEventType::Move, x, 10.0f)));
    host.place(ctx, bounds);
    CHECK(TableCell(table, 0, "node19").has_value());
}

TEST_CASE("Tables that fit their rows ignore the wheel", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(2)});
    Host host(table);
    host.place(MakeContext(), {0.0f, 0.0f, 400.0f, 100.0f});

    CHECK_FALSE(host.send(Wheel(50.0f, 50.0f, -1.0f)));
    host.place(MakeContext(), {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "row0").y == 30.0f);
}

TEST_CASE("Tables reset their scroll when their id changes", "[core][sakura][table]") {
    Sakura::Table table;
    Host host(table);
    const auto ctx = MakeContext();
    table.update({.id = "first", .columns = {"Name", "Value"}, .rows = Rows(10)});
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    REQUIRE(host.send(Wheel(50.0f, 50.0f, -1.0f)));
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    REQUIRE(Cell(table, 0, "row2").y == 80.0f - 48.0f);

    table.update({.id = "first", .columns = {"Name", "Value"}, .rows = Rows(10)});
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "row2").y == 80.0f - 48.0f);

    table.update({.id = "second", .columns = {"Name", "Value"}, .rows = Rows(10)});
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "row0").y == 30.0f);
}

TEST_CASE("Scrolled tables keep their place when the font scale changes", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(36), .maxRows = 12});
    Host host(table);
    auto ctx = MakeContext();
    ctx.fontSize = 13.5f * 1.05f;
    const auto place = [&] {
        host.place(ctx, {0.0f, 0.0f, 400.0f, host.measureOf(ctx, {400.0f, kInfinite}).y});
    };
    place();
    for (int notch = 0; notch < 40; ++notch) {
        host.send(Wheel(50.0f, 100.0f, -1.0f));
        place();
    }
    REQUIRE(TableCell(table, 0, "row35").has_value());

    ctx.fontSize = 13.5f * 1.10f;
    place();
    CHECK(TableCell(table, 0, "row35").has_value());

    for (int notch = 0; notch < 6; ++notch) {
        host.send(Wheel(50.0f, 100.0f, 1.0f));
        place();
    }
    const auto columns = TableColumns(table);
    const std::string top = columns[0]->config().instances.front().str;
    ctx.fontSize = 13.5f;
    place();
    CHECK(columns[0]->config().instances.front().str == top);
}

TEST_CASE("Table heights scale continuously with the node zoom", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(36), .maxRows = 12});
    Host host(table);
    auto ctx = MakeContext();
    ctx.fontSize = 13.5f;
    for (const F32 zoom : {0.55f, 0.6f, 1.0f, 1.37f}) {
        CAPTURE(zoom);
        ctx.pixelRatio = zoom;
        const F32 height = host.measureOf(ctx, {400.0f, kInfinite}).y;
        CHECK(std::abs(height / zoom - 13.0f * (13.5f + 9.0f)) < 0.01f);
    }
}

TEST_CASE("Tables follow the node font size inside nodes", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(2)});
    Host host(table);
    auto ctx = MakeContext();
    ctx.fontSize = 12.0f;

    CHECK(host.measureOf(ctx, {400.0f, kInfinite}).y == 3.0f * (12.0f + 8.0f));
    host.place(ctx, {0.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "row0") == Rect{8.0f, 24.0f, 184.0f, 12.0f});
    CHECK(TableColumns(table)[0]->config().instances[0].fontSize == 12.0f);
}

TEST_CASE("Table lengths scale with the pixel ratio", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(2)});
    Host host(table);
    auto ctx = MakeContext();
    ctx.pixelRatio = 2.0f;

    CHECK(host.measureOf(ctx, {800.0f, kInfinite}).y == 150.0f);
    host.place(ctx, {0.0f, 0.0f, 800.0f, 200.0f});
    CHECK(Cell(table, 0, "row0") == Rect{20.0f, 60.0f, 360.0f, 30.0f});
}

TEST_CASE("Clicking an expandable tree row toggles its children", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .nodes = Tree()});
    Host host(table);
    const auto ctx = MakeContext();
    const auto height = [&] {
        return host.measureOf(ctx, {400.0f, kInfinite}).y;
    };
    REQUIRE(height() == 75.0f);
    host.place(ctx, {0.0f, 0.0f, 400.0f, 200.0f});

    CHECK(host.click(200.0f, 37.0f));
    CHECK(height() == 100.0f);
    host.place(ctx, {0.0f, 0.0f, 400.0f, 200.0f});

    CHECK_FALSE(host.click(200.0f, 62.0f));
    CHECK_FALSE(host.click(200.0f, 10.0f));
    CHECK(height() == 100.0f);

    CHECK(host.click(200.0f, 37.0f));
    CHECK(height() == 75.0f);

    host.place(ctx, {0.0f, 0.0f, 400.0f, 200.0f});
    CHECK_FALSE(host.click(200.0f, 37.0f, MouseButton::Right));
    CHECK(height() == 75.0f);
}

TEST_CASE("Tree rows start from the configured open state and keep user toggles across updates",
          "[core][sakura][table]") {
    auto nodes = Tree();
    nodes[0].open = true;
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .nodes = nodes});
    Host host(table);
    const auto ctx = MakeContext();
    const auto height = [&] {
        return host.measureOf(ctx, {400.0f, kInfinite}).y;
    };
    CHECK(height() == 100.0f);

    host.place(ctx, {0.0f, 0.0f, 400.0f, 200.0f});
    CHECK(host.click(200.0f, 37.0f));
    CHECK(height() == 75.0f);

    nodes[1].cells = {"4"};
    table.update({.columns = {"Name", "Value"}, .nodes = nodes});
    CHECK(height() == 75.0f);

    nodes[0].id = "renamed";
    table.update({.columns = {"Name", "Value"}, .nodes = nodes});
    CHECK(height() == 100.0f);
}

TEST_CASE("Tree rows indent their label column by depth", "[core][sakura][table]") {
    auto nodes = Tree();
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .nodes = nodes, .showHeaders = false});
    Host host(table);
    const auto ctx = MakeContext();

    CHECK(host.measureOf(ctx, {kInfinite, kInfinite}).x == 39.0f + 20.0f + 20.0f);

    nodes[0].open = true;
    table.update({.columns = {"Name", "Value"}, .nodes = nodes, .showHeaders = false});
    CHECK(host.measureOf(ctx, {kInfinite, kInfinite}).x == 59.0f + 20.0f + 20.0f);

    host.place(ctx, {0.0f, 0.0f, 400.0f, 200.0f});
    CHECK(Cell(table, 0, "Child").x - Cell(table, 0, "Alpha").x == 20.0f);
}

TEST_CASE("Tree cells after the label use the secondary tone when asked", "[core][sakura][table]") {
    auto ctx = MakeContext();
    ctx.palette = DistinctPalette();
    Sakura::Table table;
    table.update({.columns = {"Key", "Value"},
                  .nodes = {{.label = "plain", .cells = {"1"}}, {.label = "muted", .cells = {"2"}, .secondary = true}}});
    Host host(table);
    host.place(ctx, {0.0f, 0.0f, 400.0f, 200.0f});

    const auto columns = TableColumns(table);
    REQUIRE(columns.size() == 2);
    CHECK(columns[1]->config().instances[0].color == ctx.color("text_primary"));
    CHECK(columns[1]->config().instances[1].color == ctx.color("text_secondary"));
    CHECK(columns[0]->config().instances[1].color == ctx.color("text_primary"));
}

TEST_CASE("Table cursor marks expandable rows and resizable column borders", "[core][sakura][table]") {
    Sakura::Table tree;
    tree.update({.columns = {"Name", "Value"}, .nodes = Tree()});
    Host treeHost(tree);
    treeHost.place(MakeContext(), {0.0f, 0.0f, 400.0f, 200.0f});

    CHECK(Peek::CursorAt(tree, {200.0f, 37.0f}) == SurfaceCursor::Hand);
    CHECK(Peek::CursorAt(tree, {200.0f, 62.0f}) == SurfaceCursor::Default);
    CHECK(Peek::CursorAt(tree, {200.0f, 10.0f}) == SurfaceCursor::Default);
    CHECK_FALSE(Peek::CursorAt(tree, {200.0f, 150.0f}).has_value());

    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(1), .showHeaders = false, .resizable = true});
    Host host(table);
    host.place(MakeContext(), {10.0f, 0.0f, 400.0f, 100.0f});

    CHECK(Peek::CursorAt(table, {213.0f, 10.0f}) == SurfaceCursor::ResizeEW);
    CHECK(Peek::CursorAt(table, {206.0f, 10.0f}) == SurfaceCursor::ResizeEW);
    CHECK(Peek::CursorAt(table, {220.0f, 10.0f}) == SurfaceCursor::Default);
    CHECK(Peek::CursorAt(table, {10.0f, 10.0f}) == SurfaceCursor::Default);
}

TEST_CASE("Dragging a resizable column border overrides the column width", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(1), .showHeaders = false, .resizable = true});
    Host host(table);
    const auto ctx = MakeContext();
    host.place(ctx, {10.0f, 0.0f, 400.0f, 100.0f});
    REQUIRE(Cell(table, 1, "value0").x == 220.0f);

    CHECK(host.send(Mouse(MouseEventType::Click, 211.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Move, 261.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Release, 261.0f, 10.0f)));
    host.place(ctx, {10.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "row0").width == 230.0f);
    CHECK(Cell(table, 1, "value0") == Rect{270.0f, 5.0f, 130.0f, 15.0f});

    host.send(Mouse(MouseEventType::Move, 300.0f, 10.0f));
    host.place(ctx, {10.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 1, "value0").x == 270.0f);

    CHECK(host.send(Mouse(MouseEventType::Click, 260.0f, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Move, -100.0f, 10.0f)));
    host.send(Mouse(MouseEventType::Cancel, -100.0f, 10.0f));
    host.place(ctx, {10.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "row0").width == 12.0f);
}

TEST_CASE("Table borders are not draggable unless the table is resizable", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(1), .showHeaders = false});
    Host host(table);
    const auto ctx = MakeContext();
    host.place(ctx, {10.0f, 0.0f, 400.0f, 100.0f});

    CHECK_FALSE(host.send(Mouse(MouseEventType::Click, 211.0f, 10.0f)));
    host.send(Mouse(MouseEventType::Move, 261.0f, 10.0f));
    host.send(Mouse(MouseEventType::Release, 261.0f, 10.0f));
    host.place(ctx, {10.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 1, "value0").x == 220.0f);
    CHECK(Peek::CursorAt(table, {211.0f, 10.0f}) == SurfaceCursor::Default);
}

TEST_CASE("Wrapped table text grows the row to fit the column", "[core][sakura][table]") {
    Scene scene;
    Sakura::Table table;
    Host host(table);
    Sakura::Table::Config config{
        .columns = {"Key", "Value"},
        .rows = {{"Driver", "alpha beta gamma delta epsilon zeta eta theta"}},
        .fixedColumnWidths = {80.0f, 120.0f},
        .showHeaders = false,
    };

    table.update(config);
    CHECK(host.measureOf(scene.ctx, {200.0f, kInfinite}).y == 25.0f);

    config.wrapped = true;
    table.update(config);
    const F32 wrapped = host.measureOf(scene.ctx, {200.0f, kInfinite}).y;
    CHECK(wrapped > 25.0f);
    CHECK(static_cast<U64>(wrapped - 10.0f) % 15 == 0);

    host.place(scene.ctx, {0.0f, 0.0f, 200.0f, wrapped});
    const auto& lines = TableColumns(table)[1]->config().instances;
    CHECK(lines.size() == static_cast<U64>((wrapped - 10.0f) / 15.0f));
    CHECK(lines[0].str == "alpha beta");
    for (U64 line = 1; line < lines.size(); ++line) {
        CHECK(lines[line].rect.y == lines[line - 1].rect.y + 15.0f);
    }
}

TEST_CASE("Tables measure rows at their capped width", "[core][sakura][table]") {
    Scene scene;
    Sakura::Table table;
    Host host(table);
    const std::string long_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";

    for (const auto size : {Extent2D<F32>{0.0f, 0.0f}, Extent2D<F32>{400.0f, 0.0f}}) {
        CAPTURE(size.x);
        table.update({.columns = {"Value"}, .rows = {{long_text}, {long_text}}, .size = size, .wrapped = true});
        const auto loose = host.measureOf(scene.ctx, {kInfinite, kInfinite});
        const auto tight = host.measureOf(scene.ctx, {150.0f, kInfinite});
        CHECK(tight.x == 150.0f);
        CHECK(tight.y > loose.y);
    }
}

TEST_CASE("Identical table updates settle without rebuilds", "[core][sakura][table]") {
    Scene scene;
    Sakura::Table table;
    Host host(table);
    Frames frames(host, {0.0f, 0.0f, 400.0f, 200.0f}, scene.ctx);
    const auto update = [&] {
        table.update({.columns = {"Name", "Value"}, .nodes = Tree()});
    };
    REQUIRE(frames.settle(update));
    const U64 rebuilds = frames.rebuilds;
    for (int frame = 0; frame < 4; ++frame) {
        CHECK(frames.run(update).clean());
    }

    host.click(200.0f, 37.0f);
    CHECK(frames.settle(update));
    CHECK(frames.rebuilds == rebuilds);
}

TEST_CASE("Column resize moves that keep the same width stay clean", "[core][sakura][table]") {
    Scene scene;
    Sakura::Table table;
    Host host(table);
    Frames frames(host, {10.0f, 0.0f, 400.0f, 100.0f}, scene.ctx);
    const auto update = [&] {
        table.update({.columns = {"Name", "Value"}, .rows = Rows(1), .showHeaders = false, .resizable = true});
    };
    REQUIRE(frames.settle(update));
    const U64 rebuilds = frames.rebuilds;
    std::optional<F32> border;
    for (F32 x = 12.0f; x < 408.0f && !border.has_value(); x += 1.0f) {
        if (Peek::CursorAt(table, {x, 10.0f}) == SurfaceCursor::ResizeEW) {
            border = x + 4.0f;
        }
    }
    REQUIRE(border.has_value());
    const F32 before = Cell(table, 1, "value0").x;

    CHECK(host.send(Mouse(MouseEventType::Click, *border, 10.0f)));
    CHECK(host.send(Mouse(MouseEventType::Move, *border + 50.0f, 10.0f)));
    CHECK(RepaintOnly(frames.run(update)));
    REQUIRE(frames.settle(update));
    for (int frame = 0; frame < 3; ++frame) {
        CHECK(host.send(Mouse(MouseEventType::Move, *border + 50.0f, 10.0f)));
        CHECK(frames.run(update).clean());
    }

    CHECK(host.send(Mouse(MouseEventType::Move, *border + 60.0f, 10.0f)));
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(host.send(Mouse(MouseEventType::Move, *border + 60.0f, 10.0f)));
    CHECK(frames.run(update).clean());
    CHECK(host.send(Mouse(MouseEventType::Release, *border + 60.0f, 10.0f)));
    CHECK(Cell(table, 1, "value0").x == before + 60.0f);
    CHECK(frames.rebuilds == rebuilds);
}

TEST_CASE("Table cell text changes repaint without restructuring", "[core][sakura][table][retention]") {
    Scene scene;
    Sakura::Table table;
    Host host(table);
    Frames frames(host, {0.0f, 0.0f, 400.0f, 200.0f}, scene.context());
    std::string value = "1.0";
    const auto update = [&] {
        table.update({.columns = {"Name", "Value"}, .rows = {{"Gain", value}, {"Rate", "2.0"}}});
    };
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));
    CHECK(QuietMoves(frames, update, {{20.0f, 15.0f}, {200.0f, 40.0f}, {600.0f, 400.0f}}, [&](const MouseEvent& e) {
        return host.send(e);
    }));
    const U64 rebuilds = frames.rebuilds;
    const U64 restructures = frames.restructures;

    value = "3.0";
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));

    value = "a much longer value";
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));
    CHECK(frames.rebuilds == rebuilds);
    CHECK(frames.restructures == restructures);
}

TEST_CASE("Table rows come and go with a repaint and a new column restructures once",
          "[core][sakura][table][retention]") {
    Scene scene;
    Sakura::Table table;
    Host host(table);
    Frames frames(host, {0.0f, 0.0f, 400.0f, 200.0f}, scene.context());
    std::vector<std::string> columns = {"Name", "Value"};
    std::vector<std::vector<std::string>> rows = {{"Gain", "1.0"}};
    const auto update = [&] {
        table.update({.columns = columns, .rows = rows});
    };
    REQUIRE(frames.settle(update));
    const U64 rebuilds = frames.rebuilds;
    const U64 restructures = frames.restructures;

    rows.push_back({"Rate", "2.0"});
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));

    rows.pop_back();
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));
    CHECK(frames.restructures == restructures);

    columns.push_back("Unit");
    for (auto& row : rows) {
        row.push_back("dB");
    }
    const auto added = frames.run(update);
    CHECK_FALSE(added.rebuilt);
    CHECK(added.restructured);
    CHECK(Retains(frames, update));
    CHECK(frames.restructures == restructures + 1);
    CHECK(frames.rebuilds == rebuilds);
}

TEST_CASE("Tree table row hover clears on a cancelled pointer and returns on the next move",
          "[core][sakura][table][retention]") {
    Scene scene;
    Sakura::Table table;
    Place place(table, {10.0f, 10.0f, 300.0f, 100.0f});
    Frames frames(place, kScreen, scene.context());
    frames.verify = false;
    const auto update = [&] {
        table.update({.columns = {"Key", "Value"},
                      .nodes = {{.id = "a", .label = "a", .cells = {"1"}}, {.id = "b", .label = "b", .cells = {"2"}}},
                      .showHeaders = false});
    };
    const auto highlighted = [&] {
        const auto hovered = frames.ctx.color("header_hovered");
        for (const auto& leaf : Drawn(place)) {
            if (const auto* box = std::get_if<Sakura::Box::Config>(&leaf.config)) {
                for (const auto& instance : box->instances) {
                    if (instance.visible && instance.backgroundColor == hovered) {
                        return true;
                    }
                }
            }
        }
        return false;
    };
    REQUIRE(frames.settle(update));
    REQUIRE_FALSE(highlighted());

    place.send(Mouse(MouseEventType::Move, 50.0f, 15.0f));
    CHECK(RepaintOnly(frames.run(update)));
    REQUIRE(highlighted());
    CHECK(frames.run(update).clean());

    place.send(Mouse(MouseEventType::Cancel, 50.0f, 15.0f));
    CHECK(RepaintOnly(frames.run(update)));
    CHECK_FALSE(highlighted());
    CHECK(frames.run(update).clean());

    place.send(Mouse(MouseEventType::Move, 50.0f, 15.0f));
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(highlighted());
    CHECK(frames.run(update).clean());
}

TEST_CASE("A cancelled column resize clears the tree row hover it started on", "[core][sakura][table][retention]") {
    Scene scene;
    Sakura::Table table;
    Place place(table, {10.0f, 10.0f, 300.0f, 100.0f});
    Frames frames(place, kScreen, scene.context());
    frames.verify = false;
    const auto update = [&] {
        table.update({.columns = {"Key", "Value"},
                      .nodes = {{.id = "a", .label = "a", .cells = {"1"}}, {.id = "b", .label = "b", .cells = {"2"}}},
                      .showHeaders = false,
                      .resizable = true});
    };
    const auto highlighted = [&] {
        const auto hovered = frames.ctx.color("header_hovered");
        for (const auto& leaf : Drawn(place)) {
            if (const auto* box = std::get_if<Sakura::Box::Config>(&leaf.config)) {
                for (const auto& instance : box->instances) {
                    if (instance.visible && instance.backgroundColor == hovered) {
                        return true;
                    }
                }
            }
        }
        return false;
    };
    REQUIRE(frames.settle(update));
    std::optional<F32> border;
    for (F32 x = 12.0f; x < 308.0f && !border.has_value(); x += 1.0f) {
        if (Peek::CursorAt(table, {x, 15.0f}) == SurfaceCursor::ResizeEW) {
            border = x;
        }
    }
    REQUIRE(border.has_value());

    place.send(Mouse(MouseEventType::Move, *border, 15.0f));
    frames.run(update);
    REQUIRE(highlighted());
    CHECK(place.send(Mouse(MouseEventType::Click, *border, 15.0f)));
    frames.run(update);

    place.send(Mouse(MouseEventType::Cancel, *border, 15.0f));
    CHECK(RepaintOnly(frames.run(update)));
    CHECK_FALSE(highlighted());
    CHECK(frames.run(update).clean());
}

TEST_CASE("Tables draw only the rows in view within a viewport budget", "[core][sakura][table]") {
    const auto nodes = [](U64 count) {
        Sakura::Table::Nodes nodes;
        for (U64 i = 0; i < count; ++i) {
            nodes.push_back({.id = std::to_string(i), .label = "Node", .cells = {"1"},
                             .children = {{.label = "Child", .cells = {"2"}}}});
        }
        return nodes;
    };
    Sakura::Table table;
    table.update({.columns = {"Key", "Value"}, .nodes = nodes(120)});
    Host host(table);
    const auto ctx = MakeContext();
    const Rect bounds = {0.0f, 0.0f, 400.0f, 100.0f};
    host.place(ctx, bounds);

    const auto arrows = [&] { return Find<Sakura::Polyline>(table).at(0); };
    const auto labels = [&] { return TableColumns(table).at(0); };
    CHECK_FALSE(arrows()->config().instances.empty());
    CHECK(arrows()->config().instances.size() < 20);
    CHECK(labels()->config().instances.size() < 20);
    const U64 capacity = arrows()->config().capacity;
    const U64 labelCapacity = labels()->config().capacity;

    for (int notch = 0; notch < 200; ++notch) {
        host.send(Wheel(50.0f, 50.0f, -1.0f));
        host.place(ctx, bounds);
    }
    CHECK_FALSE(arrows()->config().instances.empty());
    CHECK(arrows()->config().instances.size() < 20);
    CHECK(labels()->config().instances.size() < 20);

    table.update({.columns = {"Key", "Value"}, .nodes = nodes(240)});
    host.place(ctx, bounds);
    CHECK(arrows()->config().capacity == capacity);
    CHECK(labels()->config().capacity == labelCapacity);
}

TEST_CASE("Removing columns during a border drag ends the drag", "[core][sakura][table]") {
    Sakura::Table table;
    table.update({.columns = {"Name", "Value"}, .rows = Rows(1), .showHeaders = false, .resizable = true});
    Host host(table);
    const auto ctx = MakeContext();
    host.place(ctx, {10.0f, 0.0f, 400.0f, 100.0f});
    REQUIRE(host.send(Mouse(MouseEventType::Click, 211.0f, 10.0f)));

    table.update({.columns = {"Name"}, .rows = {{"only"}}, .showHeaders = false, .resizable = true});
    host.place(ctx, {10.0f, 0.0f, 400.0f, 100.0f});
    host.send(Mouse(MouseEventType::Move, 200.0f, 10.0f));
    host.send(Mouse(MouseEventType::Release, 200.0f, 10.0f));
    host.place(ctx, {10.0f, 0.0f, 400.0f, 100.0f});
    CHECK(Cell(table, 0, "only").width == 380.0f);
}

TEST_CASE("Natural height tables inside a scroll area draw only the rows its clip shows", "[core][sakura][table]") {
    Sakura::Table::Nodes nodes;
    for (U64 i = 0; i < 120; ++i) {
        nodes.push_back({.id = std::to_string(i), .label = "Node", .cells = {"1"},
                         .children = {{.label = "Child", .cells = {"2"}}}});
    }
    Sakura::Table table;
    table.update({.columns = {"Key", "Value"}, .nodes = nodes});
    Sakura::ScrollArea area;
    area.update({.content = &table, .height = 120.0f});
    Host host(area);
    const auto ctx = MakeContext();
    const Rect bounds = {0.0f, 0.0f, 400.0f, 120.0f};
    host.place(ctx, bounds);

    const auto arrows = [&] { return Find<Sakura::Polyline>(table).at(0); };
    CHECK_FALSE(arrows()->config().instances.empty());
    CHECK(arrows()->config().instances.size() < 20);

    for (int notch = 0; notch < 200; ++notch) {
        host.send(Wheel(50.0f, 50.0f, -1.0f));
        host.place(ctx, bounds);
    }
    CHECK_FALSE(arrows()->config().instances.empty());
    CHECK(arrows()->config().instances.size() < 20);
}
