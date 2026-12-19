#include <jetstream/render/sakura/components/tree.hh>

#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/typography.hh>

#include "../context.hh"
#include "../metrics.hh"
#include "../detail/text_metrics.hh"

#include <algorithm>
#include <utility>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kIndentRatio = 1.4f;
constexpr F32 kColumnGapRatio = 1.5f;
constexpr F32 kMinLabelRatio = 6.0f;

}  // namespace

struct Tree::Impl {
    struct Row {
        const Node* node = nullptr;
        U64 depth = 0;
    };

    Config config;
    TextMetrics metrics;
    Label header;
    Label labels;
    std::vector<std::unique_ptr<Label>> values;

    std::vector<Row> rows() const {
        std::vector<Row> rows;
        flatten(config.nodes, 0, rows);
        return rows;
    }

    void flatten(const std::vector<Node>& nodes, U64 depth, std::vector<Row>& rows) const {
        for (const auto& node : nodes) {
            rows.push_back({.node = &node, .depth = depth});
            flatten(node.children, depth + 1, rows);
        }
    }

    U64 headerRows() const {
        return config.columns.empty() ? 0 : 1;
    }

    U64 valueColumns() const {
        return config.columns.empty() ? 0 : config.columns.size() - 1;
    }
};

Tree::Tree() {
    impl = std::make_unique<Impl>();
    addChild(impl->header);
    addChild(impl->labels);
}

Tree::~Tree() = default;

void Tree::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    const U64 mounted = impl->valueColumns();
    impl->config = std::move(config);

    const U64 columns = impl->valueColumns();
    if (columns == mounted) {
        return;
    }
    while (impl->values.size() < columns) {
        impl->values.push_back(std::make_unique<Label>());
    }
    std::vector<Component*> children = {&impl->header, &impl->labels};
    for (U64 c = 0; c < columns; ++c) {
        children.push_back(impl->values[c].get());
    }
    mountChildren(children);
}

Extent2D<F32> Tree::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 rows = static_cast<F32>(impl->headerRows() + impl->rows().size());
    return {FillLength(available.x), FitLength(Px(ctx, NodeFrameHeight(ctx)) * rows, available.y)};
}

void Tree::layout(const Context& ctx) {
    const Rect bounds = frame();
    const F32 font = Px(ctx, NodeFontOf(ctx));
    const F32 rowHeight = Px(ctx, NodeFrameHeight(ctx));
    const F32 indent = font * kIndentRatio;
    const F32 gap = font * kColumnGapRatio;
    const auto primary = ctx.color("text_primary");
    const auto secondary = ctx.color("text_secondary");
    impl->metrics.setWindow(ctx.render);

    const auto rows = impl->rows();
    const U64 columns = impl->valueColumns();
    std::vector<F32> widths(columns, 0.0f);
    for (U64 c = 0; c < columns; ++c) {
        widths[c] = impl->metrics.measure(Typography::MonoFont, impl->config.columns[c + 1], font);
        for (const auto& row : rows) {
            if (c < row.node->values.size()) {
                widths[c] = std::max(widths[c], impl->metrics.measure(Typography::MonoFont, row.node->values[c], font));
            }
        }
    }
    std::vector<U64> order;
    for (const U64 c : impl->config.priority) {
        if (c < columns && std::find(order.begin(), order.end(), c) == order.end()) {
            order.push_back(c);
        }
    }
    for (U64 c = 0; c < columns; ++c) {
        if (std::find(order.begin(), order.end(), c) == order.end()) {
            order.push_back(c);
        }
    }
    std::vector<bool> shown(columns, false);
    F32 labelRight = bounds.right();
    for (const U64 c : order) {
        if (labelRight - widths[c] - gap - bounds.x < font * kMinLabelRatio) {
            break;
        }
        shown[c] = true;
        labelRight -= widths[c] + gap;
    }
    std::vector<F32> rights(columns, bounds.right());
    F32 right = labelRight;
    for (U64 c = 0; c < columns; ++c) {
        if (shown[c]) {
            right += gap + widths[c];
            rights[c] = right;
        }
    }

    const auto rowY = [&](U64 index) {
        return bounds.y + rowHeight * static_cast<F32>(impl->headerRows() + index);
    };

    std::vector<Label::Instance> headerCells;
    if (!impl->config.columns.empty()) {
        headerCells.push_back({
            .rect = {bounds.x, bounds.y, std::max(0.0f, labelRight - bounds.x), rowHeight},
            .str = impl->metrics.ellipsize(Typography::MonoFont, impl->config.columns[0], font,
                                           std::max(0.0f, labelRight - bounds.x)),
            .visible = labelRight > bounds.x,
            .color = secondary,
            .fontSize = font,
            .alignment = {0, 1},
        });
        for (U64 c = 0; c < columns; ++c) {
            if (!shown[c]) {
                continue;
            }
            headerCells.push_back({
                .rect = {rights[c] - widths[c], bounds.y, widths[c], rowHeight},
                .str = impl->config.columns[c + 1],
                .color = secondary,
                .fontSize = font,
                .alignment = {2, 1},
            });
        }
    }

    const F32 ellipsis = impl->metrics.measure(Typography::MonoFont, "...", font);
    std::vector<Label::Instance> labelCells;
    std::vector<std::vector<Label::Instance>> valueCells(columns);
    for (U64 i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        const F32 y = rowY(i);
        const F32 x = bounds.x + indent * static_cast<F32>(row.depth);
        const auto color = row.node->secondary ? secondary : primary;
        F32 textX = x;
        F32 width = std::max(0.0f, (row.node->values.empty() ? bounds.right() : labelRight) - x);
        if (!row.node->tag.empty()) {
            const F32 space = impl->metrics.measure(Typography::MonoFont, " ", font);
            const F32 reserve = std::min(impl->metrics.measure(Typography::MonoFont, row.node->label, font),
                                         font * kMinLabelRatio);
            const F32 room = width - reserve - space;
            if (room >= std::min(impl->metrics.measure(Typography::MonoFont, row.node->tag, font), ellipsis)) {
                const auto tag = impl->metrics.ellipsize(Typography::MonoFont, row.node->tag, font, room);
                const F32 tagWidth = impl->metrics.measure(Typography::MonoFont, tag, font) + space;
                labelCells.push_back({
                    .rect = {x, y, tagWidth, rowHeight},
                    .str = tag,
                    .color = row.node->tagColorKey.empty() ? color : ctx.color(row.node->tagColorKey),
                    .fontSize = font,
                    .alignment = {0, 1},
                });
                textX += tagWidth;
                width -= tagWidth;
            }
        }
        if (width >= std::min(impl->metrics.measure(Typography::MonoFont, row.node->label, font), ellipsis)) {
            labelCells.push_back({
                .rect = {textX, y, width, rowHeight},
                .str = impl->metrics.ellipsize(Typography::MonoFont, row.node->label, font, width),
                .color = color,
                .fontSize = font,
                .alignment = {0, 1},
            });
        }
        for (U64 c = 0; c < columns && c < row.node->values.size(); ++c) {
            if (!shown[c]) {
                continue;
            }
            valueCells[c].push_back({
                .rect = {rights[c] - widths[c], y, widths[c], rowHeight},
                .str = row.node->values[c],
                .color = color,
                .fontSize = font,
                .alignment = {2, 1},
            });
        }
    }

    impl->header.update({
        .instances = std::move(headerCells),
        .clip = bounds,
        .fontName = Typography::MonoFont,
        .maxCharacters = kCellCharacters,
    });
    impl->labels.update({
        .instances = std::move(labelCells),
        .clip = bounds,
        .fontName = Typography::MonoFont,
        .maxCharacters = kCellCharacters,
    });
    layoutChild(ctx, impl->header, bounds);
    layoutChild(ctx, impl->labels, bounds);
    for (U64 c = 0; c < columns; ++c) {
        impl->values[c]->update({
            .instances = std::move(valueCells[c]),
            .clip = bounds,
            .fontName = Typography::MonoFont,
            .maxCharacters = kCellCharacters,
        });
        layoutChild(ctx, *impl->values[c], bounds);
    }
}

}  // namespace Jetstream::Sakura
