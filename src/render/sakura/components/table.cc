#include <jetstream/render/sakura/components/table.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/polyline.hh>
#include <jetstream/render/sakura/components/scroller.hh>
#include <jetstream/render/sakura/typography.hh>

#include "../context.hh"
#include "../metrics.hh"
#include "../detail/helpers.hh"
#include "../detail/text_metrics.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kIndentSpacing = 20.0f;
constexpr F32 kArrowScale = 0.70f;
constexpr F32 kResizeGrab = 4.0f;
constexpr F32 kMinColumnWidth = 32.0f;
constexpr F32 kPaddingXRatio = 2.0f / 3.0f;
constexpr F32 kPaddingYRatio = 1.0f / 3.0f;
constexpr F32 kRoundingRatio = 8.0f / 15.0f;
constexpr F32 kOverflowTolerance = 0.5f;
constexpr F32 kThumbWidth = 3.0f;
constexpr F32 kThumbGap = 3.0f;
constexpr F32 kThumbMinimum = 16.0f;
constexpr U64 kCellCharacters = 256;

I32 AlignmentX(Table::Align align) {
    switch (align) {
        case Table::Align::Center:
            return 1;
        case Table::Align::Right:
            return 2;
        case Table::Align::Left:
            break;
    }
    return 0;
}

std::vector<std::string> Paragraphs(const std::string& text) {
    std::vector<std::string> lines;
    U64 start = 0;
    while (true) {
        const U64 end = std::min<U64>(text.find('\n', start), text.size());
        lines.push_back(text.substr(start, end - start));
        if (end >= text.size()) {
            break;
        }
        start = end + 1;
    }
    return lines;
}

}  // namespace

struct Table::Impl {
    struct Row {
        std::vector<std::string> cells;
        U64 depth = 0;
        bool secondary = false;
        bool expandable = false;
        bool expanded = false;
        std::string key;
    };

    struct Arrangement {
        bool valid = false;
        F32 width = 0.0f;
        F32 font = 0.0f;
        U64 fonts = 0;
        U64 revision = 0;
        std::vector<F32> columnX;
        std::vector<std::vector<std::vector<std::string>>> lines;
        std::vector<F32> rowTops;
        std::vector<F32> rowHeights;
        F32 headerHeight = 0.0f;
        F32 contentHeight = 0.0f;
    };

    Config config;
    std::vector<Row> rows;
    std::unordered_map<std::string, bool> expanded;
    U64 revision = 0;
    U64 contentRevision = 0;
    Arrangement arranged;
    std::vector<F32> naturals;
    bool naturalsValid = false;
    F32 naturalsFont = 0.0f;
    U64 naturalsFonts = 0;
    U64 naturalsRevision = 0;

    TextMetrics metrics;
    Box headerBackground;
    Box bodyBackgrounds;
    Box bodyLines;
    Box frameLines;
    Box outline;
    Box thumb;
    Label headers;
    std::vector<std::unique_ptr<Label>> cells;
    std::optional<U64> mountedColumns;
    Polyline arrows;
    Scroller scroll;

    F32 scrollY = 0.0f;
    F32 overscrollY = 0.0f;
    F32 pixelRatio = 0.0f;
    F32 scrolledFont = 0.0f;
    F32 scrolledContent = 0.0f;
    bool scrolledEnd = false;
    bool scrollable = false;
    Rect bodyRect;
    std::vector<F32> widthOverrides;
    std::optional<U64> resizing;
    F32 resizeStartX = 0.0f;
    F32 resizeStartWidth = 0.0f;
    std::optional<U64> hoveredRow;
    Rect thumbGrab;
    F32 thumbTravel = 0.0f;
    F32 thumbRange = 0.0f;
    std::optional<F32> thumbDragY;
    F32 thumbDragScroll = 0.0f;

    static F32 FontOf(const Context& ctx) {
        return Px(ctx, NodeFontOf(ctx));
    }

    static F32 LineOf(F32 font) {
        return font;
    }

    static F32 PadX(const Context& ctx) {
        return Px(ctx, NodeFontOf(ctx) * kPaddingXRatio);
    }

    static F32 PadY(const Context& ctx) {
        return Px(ctx, NodeFontOf(ctx) * kPaddingYRatio);
    }

    static U64 Fonts(const Context& ctx) {
        return ctx.render ? ctx.render->fontRevision() : 0;
    }

    void flatten(const std::vector<Node>& nodes, U64 depth, const std::string& prefix) {
        for (const auto& node : nodes) {
            const std::string& segment = node.id.empty() ? node.label : node.id;
            const std::string key = jst::fmt::format("{}/{}:{}", prefix, segment.size(), segment);
            const bool expandable = !node.children.empty();
            const auto it = expanded.find(key);
            const bool open = expandable && (it != expanded.end() ? it->second : node.open);
            Row row{.depth = depth, .secondary = node.secondary, .expandable = expandable, .expanded = open, .key = key};
            row.cells.push_back(node.label);
            for (U64 column = 1; column < config.columns.size(); ++column) {
                row.cells.push_back(column - 1 < node.cells.size() ? node.cells[column - 1] : std::string());
            }
            rows.push_back(std::move(row));
            if (open) {
                flatten(node.children, depth + 1, key);
            }
        }
    }

    void rebuild() {
        rows.clear();
        ++contentRevision;
        ++revision;
        if (config.columns.empty()) {
            return;
        }
        if (!config.nodes.empty()) {
            flatten(config.nodes, 0, "");
        } else {
            for (const auto& values : config.rows) {
                Row row;
                row.cells.resize(config.columns.size());
                for (U64 column = 0; column < config.columns.size() && column < values.size(); ++column) {
                    row.cells[column] = values[column];
                }
                rows.push_back(std::move(row));
            }
        }
    }

    F32 treeOffset(const Context& ctx, const Row& row) const {
        if (config.nodes.empty()) {
            return 0.0f;
        }
        return Px(ctx, kIndentSpacing) * static_cast<F32>(row.depth) + FontOf(ctx) + 2.0f * Px(ctx, kFramePaddingX);
    }

    const std::vector<F32>& naturalWidths(const Context& ctx) {
        const F32 font = FontOf(ctx);
        const U64 fonts = Fonts(ctx);
        if (naturalsValid && naturalsFont == font && naturalsFonts == fonts && naturalsRevision == contentRevision) {
            return naturals;
        }
        naturalsValid = true;
        naturalsFont = font;
        naturalsFonts = fonts;
        naturalsRevision = contentRevision;
        const U64 count = config.columns.size();
        const F32 padX = PadX(ctx);
        naturals.assign(count, 0.0f);
        for (U64 column = 0; column < count; ++column) {
            F32 natural = config.showHeaders
                              ? metrics.measure(Typography::BodyBoldFont, config.columns[column], font)
                              : 0.0f;
            for (const auto& row : rows) {
                const F32 offset = column == 0 ? treeOffset(ctx, row) : 0.0f;
                for (const auto& line : Paragraphs(row.cells[column])) {
                    natural = std::max(natural, metrics.measure(Typography::MonoFont, line, font) + offset);
                }
            }
            naturals[column] = std::max(natural + 2.0f * padX, 1.0f);
        }
        return naturals;
    }

    std::vector<F32> columns(const Context& ctx, F32 width) {
        const U64 count = config.columns.size();
        std::vector<F32> columnX(count + 1, 0.0f);
        if (count == 0) {
            return columnX;
        }
        const auto& weights = naturalWidths(ctx);
        std::vector<F32> widths(count, 0.0f);
        F32 fixed = 0.0f;
        F32 weightSum = 0.0f;
        for (U64 column = 0; column < count; ++column) {
            if (column < widthOverrides.size() && widthOverrides[column] > 0.0f) {
                widths[column] = Px(ctx, widthOverrides[column]);
                fixed += widths[column];
            } else if (column < config.fixedColumnWidths.size() && config.fixedColumnWidths[column] > 0.0f) {
                widths[column] = Px(ctx, config.fixedColumnWidths[column]);
                fixed += widths[column];
            } else {
                weightSum += weights[column];
            }
        }
        const F32 remaining = std::max(0.0f, width - fixed);
        for (U64 column = 0; column < count; ++column) {
            const bool flexible = widths[column] == 0.0f;
            if (flexible) {
                widths[column] = std::isfinite(width) ? remaining * weights[column] / std::max(weightSum, 1.0f)
                                                      : weights[column];
            }
            columnX[column + 1] = std::round(columnX[column] + widths[column]);
        }
        return columnX;
    }

    const Arrangement& arrange(const Context& ctx, F32 width) {
        auto& arrangement = arranged;
        const F32 font = FontOf(ctx);
        const U64 fonts = Fonts(ctx);
        if (arrangement.valid && arrangement.width == width && arrangement.font == font &&
            arrangement.fonts == fonts && arrangement.revision == revision) {
            return arrangement;
        }
        arrangement.valid = true;
        arrangement.width = width;
        arrangement.font = font;
        arrangement.fonts = fonts;
        arrangement.revision = revision;

        const F32 padX = PadX(ctx);
        const F32 padY = PadY(ctx);
        const F32 line = LineOf(font);
        arrangement.columnX = columns(ctx, width);
        const U64 count = config.columns.size();
        const auto measure = [&](const std::string& value) {
            return metrics.measure(Typography::MonoFont, value, font);
        };

        arrangement.lines.assign(rows.size(), {});
        arrangement.rowTops.assign(rows.size(), 0.0f);
        arrangement.rowHeights.assign(rows.size(), 0.0f);
        F32 y = 0.0f;
        for (U64 index = 0; index < rows.size(); ++index) {
            const auto& row = rows[index];
            auto& cellLines = arrangement.lines[index];
            cellLines.resize(count);
            U64 tallest = 1;
            for (U64 column = 0; column < count; ++column) {
                const F32 offset = column == 0 ? treeOffset(ctx, row) : 0.0f;
                const F32 available = arrangement.columnX[column + 1] - arrangement.columnX[column] - 2.0f * padX - offset;
                cellLines[column] = config.wrapped && std::isfinite(available) && available >= font
                                        ? TextMetrics::Wrap(row.cells[column], available, measure)
                                        : Paragraphs(row.cells[column]);
                tallest = std::max<U64>(tallest, cellLines[column].size());
            }
            arrangement.rowTops[index] = y;
            arrangement.rowHeights[index] = line * static_cast<F32>(tallest) + 2.0f * padY;
            y += arrangement.rowHeights[index];
        }
        arrangement.contentHeight = y;
        arrangement.headerHeight = config.showHeaders && count > 0 ? line + 2.0f * padY : 0.0f;
        return arrangement;
    }

    F32 bodyLimit(const Context& ctx, const Arrangement& arrangement) const {
        F32 limit = std::numeric_limits<F32>::infinity();
        if (config.maxRows > 0 && config.maxRows < arrangement.rowHeights.size()) {
            limit = arrangement.rowTops[config.maxRows];
        }
        if (config.maxHeight > 0.0f) {
            limit = std::min(limit, std::max(0.0f, Px(ctx, config.maxHeight) - arrangement.headerHeight));
        }
        return limit;
    }

    F32 rowTop(U64 index) const {
        return bodyRect.y + arranged.rowTops[index] - scrollY - overscrollY;
    }

    std::optional<U64> rowAt(F32 x, F32 y) const {
        if (!bodyRect.contains(x, y)) {
            return std::nullopt;
        }
        const auto& arrangement = arranged;
        for (U64 index = 0; index < rows.size() && index < arrangement.rowHeights.size(); ++index) {
            const F32 top = rowTop(index);
            if (y >= top && y < top + arrangement.rowHeights[index]) {
                return index;
            }
        }
        return std::nullopt;
    }

    std::optional<U64> borderAt(const Rect& bounds, F32 x, F32 y) const {
        if (!config.resizable || !bounds.contains(x, y)) {
            return std::nullopt;
        }
        const auto& columnX = arranged.columnX;
        for (U64 column = 0; column + 2 < columnX.size(); ++column) {
            if (std::abs(x - (bounds.x + columnX[column + 1])) <= kResizeGrab * pixelRatio) {
                return column;
            }
        }
        return std::nullopt;
    }
};

Table::Table() {
    impl = std::make_unique<Impl>();
    setClipsChildren(true);
    update({});
}

Table::~Table() = default;

void Table::update(Config config) {
    if (config == impl->config && impl->mountedColumns.has_value()) {
        impl->config = std::move(config);
        return;
    }
    invalidate(Dirty::Layout);
    const bool content = config.columns != impl->config.columns || config.rows != impl->config.rows ||
                         config.nodes != impl->config.nodes || config.showHeaders != impl->config.showHeaders;
    if (config.id != impl->config.id) {
        impl->scrollY = 0.0f;
    }
    impl->config = std::move(config);
    impl->widthOverrides.resize(impl->config.columns.size(), 0.0f);
    if (impl->resizing.has_value() && *impl->resizing + 1 >= impl->config.columns.size()) {
        impl->resizing.reset();
    }
    if (content) {
        impl->rebuild();
    } else {
        ++impl->revision;
    }

    const U64 count = impl->config.columns.size();
    if (impl->mountedColumns == count) {
        return;
    }
    impl->mountedColumns = count;
    while (impl->cells.size() < count) {
        impl->cells.push_back(std::make_unique<Label>());
    }
    std::vector<Component*> children = {&impl->headerBackground, &impl->bodyBackgrounds, &impl->bodyLines};
    for (U64 column = 0; column < count; ++column) {
        children.push_back(impl->cells[column].get());
    }
    children.push_back(&impl->headers);
    children.push_back(&impl->arrows);
    children.push_back(&impl->frameLines);
    children.push_back(&impl->outline);
    children.push_back(&impl->thumb);
    children.push_back(&impl->scroll);
    setChildren(children);
}

Extent2D<F32> Table::measure(const Context& ctx, Extent2D<F32> available) {
    const auto& config = impl->config;
    impl->metrics.setWindow(ctx.render);
    F32 width = config.size.x > 0.0f                                ? Px(ctx, config.size.x)
                : config.size.x < 0.0f && std::isfinite(available.x) ? available.x
                                                                     : std::numeric_limits<F32>::infinity();
    if (!std::isfinite(width)) {
        width = impl->columns(ctx, width).back();
    }
    width = FitLength(width, available.x);
    const auto& arrangement = impl->arrange(ctx, width);
    F32 natural = 0.0f;
    if (config.size.y == 0.0f && !config.columns.empty()) {
        natural = arrangement.headerHeight +
                  std::min(arrangement.contentHeight, impl->bodyLimit(ctx, arrangement));
        if (config.maxHeight > 0.0f) {
            natural = std::min(natural, Px(ctx, config.maxHeight));
        }
    }
    return {width, ResolveLength(ctx, config.size.y, natural, available.y)};
}

void Table::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    impl->metrics.setWindow(ctx.render);
    impl->pixelRatio = ctx.pixelRatio;

    const auto& arrangement = impl->arrange(ctx, bounds.width);
    const F32 headerHeight = std::min(bounds.height, arrangement.headerHeight);
    const Rect body = {bounds.x, bounds.y + headerHeight, bounds.width, std::max(0.0f, bounds.height - headerHeight)};
    impl->bodyRect = body;
    const bool wasScrollable = impl->scrollable;
    impl->scrollable = arrangement.contentHeight - body.height > kOverflowTolerance;
    if (wasScrollable && !impl->scrollable) {
        cancelMouse(impl->scroll);
    }
    const F32 maxScroll = impl->scrollable ? std::max(0.0f, arrangement.contentHeight - body.height) : 0.0f;
    const F32 scaledFont = Impl::FontOf(ctx);
    if (impl->scrolledFont > 0.0f && impl->scrolledFont != scaledFont && impl->scrolledContent > 0.0f) {
        impl->scrollY = impl->scrolledEnd ? maxScroll
                                          : impl->scrollY * arrangement.contentHeight / impl->scrolledContent;
    }
    impl->scrollY = std::clamp(impl->scrollY, 0.0f, maxScroll);
    impl->scrolledFont = scaledFont;
    impl->scrolledContent = arrangement.contentHeight;
    impl->scrolledEnd = impl->scrollable && impl->scrollY >= maxScroll - kOverflowTolerance;

    impl->scroll.update({
        .id = config.id.empty() ? std::string() : config.id + ":scroll",
        .contentHeight = impl->scrollable ? arrangement.contentHeight : 0.0f,
        .scrollY = impl->scrollY,
        .scrollbar = false,
        .wheel = impl->scrollable,
        .wheelStep = Px(ctx, kWheelStep),
        .thickness = Px(ctx, kScrollbarThickness),
        .margin = Px(ctx, kScrollbarMargin),
        .onScrollY = [this](F32 next) {
            impl->scrollY = next;
            invalidate(Dirty::Layout);
        },
        .onOverscroll = [this] {
            requestFrame();
        },
    });
    layoutChild(ctx, impl->scroll, body, body);
    impl->overscrollY = impl->scrollable ? impl->scroll.overscroll(ctx).y : 0.0f;

    const F32 font = Impl::FontOf(ctx);
    const F32 line = Impl::LineOf(font);
    const F32 padX = Impl::PadX(ctx);
    const F32 padY = Impl::PadY(ctx);
    const F32 hairline = Hairline(ctx);
    const F32 radius = Px(ctx, NodeFontOf(ctx) * kRoundingRatio);
    const U64 count = config.columns.size();
    const auto& columnX = arrangement.columnX;
    const U64 rowCapacity = static_cast<U64>(std::ceil(static_cast<F32>(ctx.framebufferSize.y) /
                                                       std::max(1.0f, line + 2.0f * padY))) + 2;
    const U64 lineCapacity = static_cast<U64>(std::ceil(static_cast<F32>(ctx.framebufferSize.y) /
                                                        std::max(1.0f, line))) + 2;
    const auto primary = ctx.color("text_primary");
    const auto secondary = ctx.color("text_secondary");
    const auto divider = ctx.color("table_divider");
    const auto outlineColor = ctx.color("table_outline");
    const F32 scrolled = impl->scrollY + impl->overscrollY;
    const F32 bottom = count == 0         ? bounds.y
                       : impl->scrollable ? bounds.bottom()
                                          : std::min(bounds.bottom(), body.y + arrangement.contentHeight - scrolled);
    const F32 height = std::max(0.0f, bottom - bounds.y);
    const F32 border = Px(ctx, 1.0f);
    const Rect inner = Inset(Rect{bounds.x, bounds.y, bounds.width, height}, border);
    const F32 separator = std::floor(bounds.y + headerHeight - hairline);
    std::vector<F32> stops;
    if (headerHeight > 0.0f && !impl->rows.empty() && separator + hairline <= inner.bottom()) {
        stops.push_back(separator);
    }
    const auto alignOf = [&](U64 column) {
        return column < config.alignment.size() ? AlignmentX(config.alignment[column]) : 0;
    };
    const auto columnRect = [&](U64 column) {
        return Rect{bounds.x + columnX[column], bounds.y, columnX[column + 1] - columnX[column], bounds.height};
    };

    std::vector<Box::Instance> headerBackground;
    std::vector<Label::Instance> headerCells;
    if (headerHeight > 0.0f) {
        headerBackground.push_back({.rect = {inner.x, inner.y, inner.width, std::max(0.0f, separator - inner.y)},
                                    .backgroundColor = ctx.color("table_header_fill"),
                                    .corners = static_cast<U8>(Box::TopLeft | Box::TopRight)});
        for (U64 column = 0; column < count; ++column) {
            const F32 width = std::max(0.0f, columnX[column + 1] - columnX[column] - 2.0f * padX);
            const Rect rect = {bounds.x + columnX[column] + padX, bounds.y + padY, width, line};
            headerCells.push_back({
                .rect = rect,
                .str = impl->metrics.ellipsize(Typography::BodyBoldFont, config.columns[column], font, width),
                .visible = !rect.empty(),
                .color = secondary,
                .fontSize = font,
                .alignment = {alignOf(column), 1},
            });
        }
    }

    std::vector<Box::Instance> bodyBackgrounds;
    bool hoverRounded = false;
    std::vector<Box::Instance> bodyLines;
    std::vector<Polyline::Instance> arrows;
    std::vector<std::vector<Label::Instance>> cells(count);
    const Rect visible = Intersect(body, clip());
    if (!visible.empty() && count > 0) {
        const F32 top = visible.y - body.y + scrolled;
        const auto& tops = arrangement.rowTops;
        U64 index = static_cast<U64>(std::max<I64>(
            0, std::upper_bound(tops.begin(), tops.end(), top) - tops.begin() - 1));
        for (; index < impl->rows.size(); ++index) {
            const auto& row = impl->rows[index];
            const F32 rowY = body.y + tops[index] - scrolled;
            const F32 rowHeight = arrangement.rowHeights[index];
            if (rowY >= visible.bottom()) {
                break;
            }
            const F32 rowLine = std::floor(rowY);
            const F32 rowTop = index > 0 ? rowLine + hairline : rowY;
            const F32 rowBottom = std::min(rowY + rowHeight, inner.bottom());
            if (!config.nodes.empty() && impl->hoveredRow == index) {
                hoverRounded = rowY + rowHeight >= inner.bottom() - hairline;
                bodyBackgrounds.push_back({.rect = {inner.x, rowTop, inner.width, std::max(0.0f, rowBottom - rowTop)},
                                           .backgroundColor = ctx.color("header_hovered"),
                                           .corners = static_cast<U8>(Box::BottomLeft | Box::BottomRight)});
            }
            if (index > 0 && rowLine + hairline <= inner.bottom()) {
                bodyLines.push_back({.rect = {inner.x, rowLine, inner.width, hairline}, .backgroundColor = divider});
                if (rowLine + hairline > body.y) {
                    stops.push_back(rowLine);
                }
            }
            for (U64 column = 0; column < count; ++column) {
                const F32 offset = column == 0 ? impl->treeOffset(ctx, row) : 0.0f;
                const F32 x = bounds.x + columnX[column] + padX + offset;
                const F32 width = std::max(0.0f, columnX[column + 1] - columnX[column] - 2.0f * padX - offset);
                const auto& lines = arrangement.lines[index][column];
                for (U64 i = 0; i < lines.size(); ++i) {
                    const Rect rect = {x, rowY + padY + line * static_cast<F32>(i), width, line};
                    if (rect.bottom() <= visible.y || rect.y >= visible.bottom()) {
                        continue;
                    }
                    cells[column].push_back({
                        .rect = rect,
                        .str = lines[i],
                        .visible = !rect.empty(),
                        .color = row.secondary && column > 0 ? secondary : primary,
                        .fontSize = font,
                        .alignment = {alignOf(column), 1},
                    });
                }
            }
            if (row.expandable) {
                const F32 r = font * 0.40f * kArrowScale;
                const Extent2D<F32> center = {bounds.x + Px(ctx, kIndentSpacing) * static_cast<F32>(row.depth) + padX +
                                                  Px(ctx, kFramePaddingX) + font * 0.5f,
                                              rowY + padY + line * 0.5f};
                const std::vector<Extent2D<F32>> points = row.expanded
                    ? std::vector<Extent2D<F32>>{{center.x, center.y + 0.75f * r},
                                                 {center.x - 0.866f * r, center.y - 0.75f * r},
                                                 {center.x + 0.866f * r, center.y - 0.75f * r}}
                    : std::vector<Extent2D<F32>>{{center.x + 0.75f * r, center.y},
                                                 {center.x - 0.75f * r, center.y - 0.866f * r},
                                                 {center.x - 0.75f * r, center.y + 0.866f * r}};
                arrows.push_back({.points = points, .color = primary, .closed = true, .filled = true});
            }
        }
    }

    std::vector<Box::Instance> frameLines;
    for (U64 column = 1; column < count; ++column) {
        const F32 x = std::floor(bounds.x + columnX[column]);
        F32 from = inner.y;
        for (const F32 stop : stops) {
            if (stop > from) {
                frameLines.push_back({.rect = {x, from, hairline, stop - from}, .backgroundColor = divider});
            }
            from = std::max(from, stop + hairline);
        }
        if (inner.bottom() > from) {
            frameLines.push_back({.rect = {x, from, hairline, inner.bottom() - from}, .backgroundColor = divider});
        }
    }
    if (!stops.empty() && stops.front() == separator) {
        frameLines.push_back({.rect = {inner.x, separator, inner.width, hairline}, .backgroundColor = outlineColor});
    }

    impl->headerBackground.update({.instances = std::move(headerBackground),
                                   .clip = bounds,
                                   .cornerRadius = std::max(0.0f, radius - border),
                                   .capacity = 1});
    impl->bodyBackgrounds.update({.instances = std::move(bodyBackgrounds),
                                  .clip = body,
                                  .cornerRadius = hoverRounded ? std::max(0.0f, radius - border) : 0.0f,
                                  .capacity = 1});
    impl->bodyLines.update({.instances = std::move(bodyLines), .clip = body, .capacity = rowCapacity});
    impl->arrows.update({.instances = std::move(arrows),
                         .clip = body,
                         .fringe = Fringe(ctx),
                         .capacity = 6 * rowCapacity});
    impl->frameLines.update({.instances = std::move(frameLines), .clip = bounds, .capacity = count * (rowCapacity + 2)});
    std::vector<Box::Instance> thumb;
    impl->thumbGrab = {};
    const F32 gap = Px(ctx, kThumbGap);
    const F32 track = inner.bottom() - gap - (body.y + gap);
    if (impl->scrollable && maxScroll > 0.0f && track > 0.0f) {
        const F32 width = Px(ctx, kThumbWidth);
        const F32 top = body.y + gap;
        const F32 length = std::min(track, std::max(Px(ctx, kThumbMinimum), track * body.height / arrangement.contentHeight));
        const F32 past = scrolled < 0.0f ? scrolled : std::max(0.0f, scrolled - maxScroll);
        const F32 stretch = std::abs(past) > kOverflowTolerance ? past : 0.0f;
        const F32 squeezed = std::max(std::min(length, width), length - std::abs(stretch));
        const F32 offset = stretch < 0.0f   ? 0.0f
                           : stretch > 0.0f ? track - squeezed
                                            : (track - length) * std::clamp(scrolled / maxScroll, 0.0f, 1.0f);
        thumb.push_back({.rect = {inner.right() - gap - width, top + offset, width, squeezed},
                         .backgroundColor = ctx.color("editor_scrollbar_thumb")});
        impl->thumbGrab = {inner.right() - 2.0f * gap - width, top + offset, width + 2.0f * gap, squeezed};
        impl->thumbTravel = track - length;
        impl->thumbRange = maxScroll;
    }
    impl->thumb.update({.instances = std::move(thumb), .clip = bounds, .cornerRadius = Px(ctx, kThumbWidth * 0.5f),
                        .capacity = 1});
    impl->outline.update({
        .instances = {{.rect = {bounds.x, bounds.y, bounds.width, height},
                       .visible = count > 0 && height > 0.0f,
                       .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
        .clip = bounds,
        .cornerRadius = radius,
        .borderWidth = border,
        .borderColor = outlineColor,
        .strokeFringe = true,
    });
    impl->headers.update({
        .instances = std::move(headerCells),
        .clip = Rect{bounds.x, bounds.y, bounds.width, headerHeight},
        .fontName = Typography::BodyBoldFont,
        .maxCharacters = kCellCharacters,
    });
    for (U64 column = 0; column < count; ++column) {
        impl->cells[column]->update({
            .instances = std::move(cells[column]),
            .clip = Intersect(body, columnRect(column)),
            .fontName = Typography::MonoFont,
            .maxCharacters = kCellCharacters,
            .capacity = lineCapacity,
        });
    }

    layoutChild(ctx, impl->headerBackground, bounds);
    layoutChild(ctx, impl->bodyBackgrounds, bounds);
    layoutChild(ctx, impl->bodyLines, bounds);
    for (U64 column = 0; column < count; ++column) {
        layoutChild(ctx, *impl->cells[column], bounds);
    }
    layoutChild(ctx, impl->headers, bounds);
    layoutChild(ctx, impl->arrows, bounds);
    layoutChild(ctx, impl->frameLines, bounds);
    layoutChild(ctx, impl->outline, bounds);
    layoutChild(ctx, impl->thumb, bounds);
}

bool Table::mouseEvent(const MouseEvent& event) {
    const Rect bounds = frame();
    if (impl->thumbDragY.has_value()) {
        if (event.type == MouseEventType::Move) {
            const F32 travel = std::max(1e-3f, impl->thumbTravel);
            const F32 next = std::clamp(
                impl->thumbDragScroll + (event.position.y - *impl->thumbDragY) * impl->thumbRange / travel, 0.0f,
                impl->thumbRange);
            if (next != impl->scrollY) {
                impl->scrollY = next;
                invalidate(Dirty::Layout);
            }
            return true;
        }
        if (event.type == MouseEventType::Release || event.type == MouseEventType::Cancel) {
            impl->thumbDragY.reset();
            return true;
        }
        if (event.type == MouseEventType::Click) {
            return true;
        }
    }
    if (event.type == MouseEventType::Click && event.button == MouseButton::Left &&
        impl->thumbGrab.contains(event.position.x, event.position.y)) {
        impl->thumbDragY = event.position.y;
        impl->thumbDragScroll = impl->scrollY;
        return true;
    }
    if (impl->resizing.has_value()) {
        const U64 column = *impl->resizing;
        if (event.type == MouseEventType::Move) {
            const F32 ratio = std::max(1e-3f, impl->pixelRatio);
            const F32 width =
                std::max(kMinColumnWidth, (impl->resizeStartWidth + event.position.x - impl->resizeStartX) / ratio);
            if (impl->widthOverrides[column] != width) {
                impl->widthOverrides[column] = width;
                ++impl->revision;
                invalidate(Dirty::Layout);
            }
            return true;
        }
        if (event.type == MouseEventType::Release && event.button == MouseButton::Left) {
            impl->resizing.reset();
            return true;
        }
        if (event.type == MouseEventType::Cancel) {
            impl->resizing.reset();
        }
        if (event.type == MouseEventType::Click || event.type == MouseEventType::Release) {
            return true;
        }
    }
    if (event.type == MouseEventType::Click && event.button == MouseButton::Left) {
        if (const auto column = impl->borderAt(bounds, event.position.x, event.position.y); column.has_value()) {
            const auto& columnX = impl->arranged.columnX;
            impl->resizing = column;
            impl->resizeStartX = event.position.x;
            impl->resizeStartWidth = columnX[*column + 1] - columnX[*column];
            return true;
        }
    }
    if (event.type == MouseEventType::Move || event.type == MouseEventType::Leave ||
        event.type == MouseEventType::Cancel) {
        std::optional<U64> hovered;
        if (event.type == MouseEventType::Move && !impl->config.nodes.empty()) {
            hovered = impl->rowAt(event.position.x, event.position.y);
        }
        if (hovered != impl->hoveredRow) {
            impl->hoveredRow = hovered;
            invalidate(Dirty::Layout);
        }
    }
    if (mouseEventChildren(event)) {
        return true;
    }
    if (event.type != MouseEventType::Click || event.button != MouseButton::Left) {
        return false;
    }
    const auto index = impl->rowAt(event.position.x, event.position.y);
    if (!index.has_value() || !impl->rows[*index].expandable) {
        return false;
    }
    const auto& row = impl->rows[*index];
    impl->expanded[row.key] = !row.expanded;
    impl->rebuild();
    invalidate(Dirty::Layout);
    return true;
}

std::optional<SurfaceCursor> Table::cursorAt(const Extent2D<F32>& point) const {
    if (impl->resizing.has_value() || impl->borderAt(frame(), point.x, point.y).has_value()) {
        return SurfaceCursor::ResizeEW;
    }
    const auto index = impl->rowAt(point.x, point.y);
    if (!index.has_value()) {
        const Rect bounds = frame();
        const bool header = point.y >= bounds.y && point.y < impl->bodyRect.y && bounds.contains(point.x, point.y);
        return header ? std::optional<SurfaceCursor>(SurfaceCursor::Default) : std::nullopt;
    }
    return impl->rows[*index].expandable ? SurfaceCursor::Hand : SurfaceCursor::Default;
}

}  // namespace Jetstream::Sakura
