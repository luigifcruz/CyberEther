#include <jetstream/render/sakura/components/node/table.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/scroller.hh>

#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

namespace Jetstream::Sakura {

namespace {

constexpr U64 kCellCharacters = 128;
constexpr F32 kOverflowTolerance = 0.5f;

}  // namespace

struct NodeTable::Impl {
    Config config;
    Box backgrounds;
    Box headerBackground;
    Box bodyLines;
    Box frameLines;
    std::vector<std::unique_ptr<Label>> headers;
    std::vector<std::unique_ptr<Label>> columns;
    Scroller scroll;
    TextMetrics metrics;
    std::vector<F32> weights;
    F32 weightsFontSize = -1.0f;
    F32 scrollY = 0.0f;
    F32 overscrollY = 0.0f;
    F32 pixelRatio = 0.0f;

    U64 headerRows() const {
        return config.showHeaders ? 1 : 0;
    }

    U64 shownRows() const {
        const U64 rows = config.rows.size();
        return config.visibleRows > 0 ? std::min(rows, config.visibleRows) : rows;
    }

    bool capped() const {
        return !config.columns.empty() && config.visibleRows > 0 && config.rows.size() > config.visibleRows;
    }

    F32 rowHeight(const Context& ctx) const {
        return Px(ctx, NodeFontOf(ctx) + 8.0f);
    }
};

NodeTable::NodeTable() {
    this->impl = std::make_unique<Impl>();
    addChild(impl->backgrounds);
    addChild(impl->headerBackground);
    addChild(impl->bodyLines);
    addChild(impl->frameLines);
    addChild(impl->scroll);
}

NodeTable::~NodeTable() = default;

void NodeTable::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    if (config.columns != impl->config.columns || config.rows != impl->config.rows ||
        config.showHeaders != impl->config.showHeaders) {
        impl->weightsFontSize = -1.0f;
    }
    if (config.id != impl->config.id) {
        impl->scrollY = 0.0f;
    }
    const bool wasCapped = impl->capped();
    impl->config = std::move(config);
    if (wasCapped && !impl->capped()) {
        cancelMouse(impl->scroll);
    }
    if (impl->columns.size() != impl->config.columns.size()) {
        impl->headers.resize(impl->config.columns.size());
        impl->columns.resize(impl->config.columns.size());
        std::vector<Component*> children = {&impl->backgrounds, &impl->headerBackground, &impl->bodyLines,
                                            &impl->frameLines};
        for (auto& header : impl->headers) {
            if (!header) {
                header = std::make_unique<Label>();
            }
            children.push_back(header.get());
        }
        for (auto& column : impl->columns) {
            if (!column) {
                column = std::make_unique<Label>();
            }
            children.push_back(column.get());
        }
        children.push_back(&impl->scroll);
        setChildren(children);
    }
}

Extent2D<F32> NodeTable::measure(const Context& ctx, Extent2D<F32> available) {
    if (impl->config.columns.empty()) {
        return {FillLength(available.x), FitLength(0.0f, available.y)};
    }
    const F32 rows = static_cast<F32>(impl->headerRows() + impl->shownRows());
    return {FillLength(available.x), FitLength(impl->rowHeight(ctx) * rows, available.y)};
}

void NodeTable::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    const U64 columns = config.columns.size();
    const F32 rowHeight = impl->rowHeight(ctx);
    const U64 rowCapacity = static_cast<U64>(std::ceil(static_cast<F32>(ctx.framebufferSize.y) /
                                                       std::max(1.0f, rowHeight))) + 2;
    const U64 frameCapacity = columns + 5;
    const bool capped = impl->capped();
    const F32 headerBottom = bounds.y + rowHeight * static_cast<F32>(impl->headerRows());
    const F32 split = std::min(bounds.bottom(),
                               capped && config.showHeaders ? std::round(headerBottom) : headerBottom);
    const Rect header = {bounds.x, bounds.y, bounds.width, std::max(0.0f, split - bounds.y)};
    const Rect body = {bounds.x, split, bounds.width, std::max(0.0f, bounds.bottom() - split)};
    const F32 contentHeight = rowHeight * static_cast<F32>(config.rows.size());
    const bool scrollable = capped && contentHeight - body.height > kOverflowTolerance;
    impl->metrics.setWindow(ctx.render);
    if (impl->pixelRatio > 0.0f && impl->pixelRatio != ctx.pixelRatio) {
        impl->scrollY *= ctx.pixelRatio / impl->pixelRatio;
    }
    impl->pixelRatio = ctx.pixelRatio;
    const F32 maxScroll = scrollable ? std::max(0.0f, contentHeight - body.height) : 0.0f;
    impl->scrollY = std::clamp(impl->scrollY, 0.0f, maxScroll);

    impl->scroll.update({
        .id = config.id + "Scroll",
        .contentHeight = scrollable ? contentHeight : 0.0f,
        .scrollY = impl->scrollY,
        .scrollbar = scrollable,
        .wheel = scrollable,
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
    impl->overscrollY = scrollable ? impl->scroll.overscroll(ctx).y : 0.0f;
    const F32 scrollY = impl->scrollY + impl->overscrollY;

    if (columns == 0 || bounds.empty()) {
        impl->backgrounds.update({.instances = {}, .capacity = rowCapacity});
        impl->headerBackground.update({.instances = {}, .capacity = 1});
        impl->bodyLines.update({.instances = {}, .capacity = rowCapacity});
        impl->frameLines.update({.instances = {}, .capacity = frameCapacity});
        for (auto& label : impl->headers) {
            label->update({
                .instances = {},
                .fontName = Typography::MonoFont,
                .maxCharacters = kCellCharacters,
                .capacity = 1,
            });
        }
        for (auto& column : impl->columns) {
            column->update({
                .instances = {},
                .fontName = Typography::MonoFont,
                .maxCharacters = kCellCharacters,
                .capacity = rowCapacity,
            });
        }
        layoutChild(ctx, impl->backgrounds, bounds);
        layoutChild(ctx, impl->headerBackground, bounds);
        layoutChild(ctx, impl->bodyLines, bounds);
        layoutChild(ctx, impl->frameLines, bounds);
        for (auto& label : impl->headers) {
            layoutChild(ctx, *label, bounds);
        }
        for (auto& column : impl->columns) {
            layoutChild(ctx, *column, bounds);
        }
        return;
    }

    const F32 fontSize = Px(ctx, NodeFontOf(ctx));
    const F32 cellPadX = Px(ctx, kNodeFramePadX);
    const F32 line = Hairline(ctx);

    if (impl->weightsFontSize != fontSize || impl->weights.size() != columns) {
        impl->weightsFontSize = fontSize;
        impl->weights.assign(columns, 1.0f);
        for (U64 c = 0; c < columns; ++c) {
            F32 width = config.showHeaders ? impl->metrics.measure(Typography::MonoFont, config.columns[c], fontSize) : 0.0f;
            for (const auto& row : config.rows) {
                if (c < row.size()) {
                    width = std::max(width, impl->metrics.measure(Typography::MonoFont, row[c], fontSize));
                }
            }
            impl->weights[c] = std::max(width, fontSize);
        }
    }
    const auto& weights = impl->weights;
    F32 weightSum = 0.0f;
    for (const F32 weight : weights) {
        weightSum += weight;
    }
    const F32 gutter = scrollable ? Px(ctx, kScrollbarThickness + 2.0f * kScrollbarMargin) : 0.0f;
    const F32 tableWidth = std::max(0.0f, bounds.width - gutter);
    std::vector<F32> columnX(columns + 1, bounds.x);
    for (U64 c = 0; c < columns; ++c) {
        columnX[c + 1] = columnX[c] + tableWidth * weights[c] / std::max(1e-3f, weightSum);
    }
    columnX[columns] = bounds.x + tableWidth;

    const auto cellRect = [&](U64 c, F32 y) {
        return Rect{columnX[c] + cellPadX, y, std::max(0.0f, columnX[c + 1] - columnX[c] - 2.0f * cellPadX), rowHeight};
    };

    std::vector<Box::Instance> headerBackground;
    std::vector<std::vector<Label::Instance>> headerCells(columns);
    if (config.showHeaders) {
        headerBackground.push_back({.rect = Snap({bounds.x, bounds.y, bounds.width, rowHeight}),
                                    .backgroundColor = ctx.color("table_header_bg")});
        for (U64 c = 0; c < columns; ++c) {
            headerCells[c].push_back({
                .rect = cellRect(c, bounds.y),
                .str = config.columns[c],
                .color = ctx.color("text_primary"),
                .fontSize = fontSize,
                .alignment = {0, 1},
            });
        }
    }

    std::vector<Box::Instance> backgrounds;
    std::vector<Box::Instance> bodyLines;
    std::vector<std::vector<Label::Instance>> cells(columns);
    const Rect viewport = Intersect(body, clip());
    U64 firstRow = 0;
    U64 lastRow = 0;
    if (!viewport.empty()) {
        const F32 top = viewport.y - body.y + scrollY;
        const F32 bottom = viewport.bottom() - body.y + scrollY;
        firstRow = std::min<U64>(config.rows.size(), static_cast<U64>(std::max(0.0f, top / rowHeight)));
        lastRow = std::min<U64>(config.rows.size(), static_cast<U64>(std::ceil(std::max(0.0f, bottom / rowHeight))));
        lastRow = std::min(lastRow, firstRow + rowCapacity);
    }
    for (U64 r = firstRow; r < lastRow; ++r) {
        const F32 rowY = body.y + rowHeight * static_cast<F32>(r) - scrollY;
        const char* key = r % 2 == 1 ? "table_row_bg_alt" : "table_row_bg";
        backgrounds.push_back({.rect = Snap({bounds.x, rowY, bounds.width, rowHeight}),
                               .backgroundColor = ctx.color(key)});
        if (r > 0) {
            bodyLines.push_back({.rect = {bounds.x, std::floor(rowY), bounds.width, line},
                                .backgroundColor = ctx.color("table_border_light")});
        }
        const auto& values = config.rows[r];
        for (U64 c = 0; c < columns; ++c) {
            cells[c].push_back({
                .rect = cellRect(c, rowY),
                .str = c < values.size() ? values[c] : std::string(),
                .color = ctx.color("text_primary"),
                .fontSize = fontSize,
                .alignment = {0, 1},
            });
        }
    }

    const auto light = ctx.color("table_border_light");
    const auto strong = ctx.color("table_border_strong");
    const F32 bottom = scrollable ? std::min(bounds.bottom(), body.y + contentHeight - scrollY)
                                  : bounds.y + rowHeight * static_cast<F32>(impl->headerRows() + config.rows.size());
    std::vector<Box::Instance> frameLines;
    if (config.showHeaders && !config.rows.empty()) {
        const F32 divider = scrollable ? body.y : headerBottom;
        frameLines.push_back({.rect = {bounds.x, std::floor(divider), bounds.width, line}, .backgroundColor = strong});
    }
    for (U64 c = 1; c < columns; ++c) {
        frameLines.push_back({.rect = {std::floor(columnX[c]), bounds.y, line, bottom - bounds.y}, .backgroundColor = light});
    }
    frameLines.push_back({.rect = {bounds.x, bounds.y, bounds.width, line}, .backgroundColor = strong});
    frameLines.push_back({.rect = {bounds.x, std::floor(bottom - line), bounds.width, line}, .backgroundColor = strong});
    frameLines.push_back({.rect = {bounds.x, bounds.y, line, bottom - bounds.y}, .backgroundColor = strong});
    frameLines.push_back({.rect = {std::floor(bounds.right() - line), bounds.y, line, bottom - bounds.y},
                          .backgroundColor = strong});

    impl->backgrounds.update({
        .instances = std::move(backgrounds),
        .clip = body,
        .capacity = rowCapacity,
    });
    impl->headerBackground.update({
        .instances = std::move(headerBackground),
        .clip = header,
        .capacity = 1,
    });
    impl->bodyLines.update({
        .instances = std::move(bodyLines),
        .clip = body,
        .capacity = rowCapacity,
    });
    impl->frameLines.update({
        .instances = std::move(frameLines),
        .clip = bounds,
        .capacity = frameCapacity,
    });
    for (U64 c = 0; c < columns; ++c) {
        const Rect columnRect = {columnX[c], bounds.y, columnX[c + 1] - columnX[c], bounds.height};
        impl->headers[c]->update({
            .instances = std::move(headerCells[c]),
            .clip = Intersect(header, columnRect),
            .fontName = Typography::MonoFont,
            .maxCharacters = kCellCharacters,
            .capacity = 1,
        });
        impl->columns[c]->update({
            .instances = std::move(cells[c]),
            .clip = Intersect(body, columnRect),
            .fontName = Typography::MonoFont,
            .maxCharacters = kCellCharacters,
            .capacity = rowCapacity,
        });
    }

    layoutChild(ctx, impl->backgrounds, bounds);
    layoutChild(ctx, impl->headerBackground, bounds);
    layoutChild(ctx, impl->bodyLines, bounds);
    layoutChild(ctx, impl->frameLines, bounds);
    for (auto& label : impl->headers) {
        layoutChild(ctx, *label, bounds);
    }
    for (auto& column : impl->columns) {
        layoutChild(ctx, *column, bounds);
    }
}

}  // namespace Jetstream::Sakura
