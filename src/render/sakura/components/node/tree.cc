#include <jetstream/render/sakura/components/node/tree.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/panel.hh>
#include <jetstream/render/sakura/components/scroller.hh>
#include <jetstream/render/sakura/components/stack.hh>
#include <jetstream/render/sakura/components/text.hh>
#include <jetstream/render/sakura/style.hh>
#include <jetstream/render/sakura/typography.hh>
#include <jetstream/render/tools/icons_lucide.hh>

#include "pointer.hh"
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

constexpr F32 kIndent = 14.0f;
constexpr F32 kGuideAlpha = 0.48f;
constexpr F32 kIconScale = 0.95f;
constexpr F32 kInset = 2.0f;
constexpr F32 kGap = 4.0f;
constexpr F32 kTooltipMaxWidth = 560.0f;
constexpr F32 kTooltipLabelWidth = 76.0f;

}  // namespace

struct NodeTree::Impl {
    struct Item {
        U64 index;
        U64 lastChild;
        bool highlighted;
    };

    struct Hit {
        U64 index;
        bool locate;

        bool operator==(const Hit&) const = default;
    };

    struct DetailRow {
        Text label;
        Text value;
        Stack row;
    };

    Config config;
    Scroller scroll;
    Box backgrounds;
    Box guides;
    Label labels;
    Label values;
    Label icons;
    std::vector<std::unique_ptr<DetailRow>> details;
    Stack tooltip;
    Panel tooltipPanel;
    TextMetrics metrics;
    Pointer pointer;
    std::vector<bool> closed;
    std::vector<Item> items;
    std::optional<Hit> pressed;
    F32 offset = 0.0f;
    F32 top = 0.0f;
    F32 pitch = 0.0f;

    bool branch(U64 index) const {
        const auto& rows = *config.rows;
        return index + 1 < rows.size() && rows[index + 1].depth > rows[index].depth;
    }

    bool actionable(const Hit& hit) const {
        return hit.locate || branch(hit.index);
    }

    void rebuild() {
        items.clear();
        if (!config.rows) {
            return;
        }
        const auto& rows = *config.rows;
        std::vector<bool> matches(rows.size());
        for (const auto index : config.matches) {
            if (index < rows.size()) {
                matches[index] = true;
            }
        }
        std::vector<U64> path;
        for (U64 i = 0; i < rows.size(); ++i) {
            const auto depth = rows[i].depth;
            if (path.size() > depth) {
                path.resize(depth);
            }
            if (!path.empty()) {
                auto& parent = items[path.back()];
                if (closed[parent.index]) {
                    parent.highlighted |= matches[i];
                    continue;
                }
                parent.lastChild = items.size();
            }
            path.push_back(items.size());
            items.push_back({i, items.size(), matches[i]});
        }
    }

    void prepareTooltip() {
        U64 count = 0;
        if (config.rows) {
            for (const auto& row : *config.rows) {
                count = std::max<U64>(count, row.details.size());
            }
        }
        while (details.size() < count) {
            details.push_back(std::make_unique<DetailRow>());
        }
        Stack::Config list{.spacing = Spacing::XSmall};
        for (const auto& detail : details) {
            detail->row.update({.axis = Stack::Axis::Horizontal,
                                .spacing = Spacing::Small,
                                .items = {{.child = &detail->label, .size = kTooltipLabelWidth},
                                          {.child = &detail->value, .shrink = 1.0f}}});
            list.items.push_back({.child = &detail->row});
        }
        tooltip.update(std::move(list));
    }

    void describe(const std::vector<Detail>& data) {
        for (U64 i = 0; i < details.size(); ++i) {
            auto& detail = *details[i];
            detail.row.setVisible(i < data.size());
            if (i < data.size()) {
                detail.label.update({.str = data[i].label, .font = Text::Font::Sans, .tone = Text::Tone::Secondary,
                                     .scale = Typography::ChromeScale});
                detail.value.update({.str = data[i].value, .wrapped = true, .scale = Typography::ChromeScale});
            }
        }
    }

    std::optional<Hit> hit(Extent2D<F32> point, Rect bounds, Rect clip) const {
        if (pitch <= 0.0f || point.y < top || !Intersect(bounds, clip).contains(point)) {
            return {};
        }
        const auto slot = static_cast<U64>((point.y - top) / pitch);
        if (slot >= items.size()) {
            return {};
        }
        const U64 index = items[slot].index;
        const bool link = config.onLocate && !(*config.rows)[index].target.empty();
        return Hit{index, link && point.x >= bounds.right() - pitch};
    }
};

NodeTree::NodeTree() {
    impl = std::make_unique<Impl>();
    setClipsChildren(true);
    addChild(impl->scroll);
    addChild(impl->backgrounds);
    addChild(impl->guides);
    addChild(impl->labels);
    addChild(impl->values);
    addChild(impl->icons);
    impl->tooltipPanel.update({.content = &impl->tooltip, .size = {0.0f, 0.0f},
                               .maxWidth = kTooltipMaxWidth, .transparent = true});
}

NodeTree::~NodeTree() = default;

void NodeTree::update(Config config) {
    auto& s = *impl;
    if (config != s.config) {
        invalidate(Dirty::Layout);
    }
    const bool reset = config.rows != s.config.rows;
    const bool rebuild = reset || config.matches != s.config.matches;
    s.config = std::move(config);
    if (reset) {
        s.closed.clear();
        if (s.config.rows) {
            for (const auto& row : *s.config.rows) {
                s.closed.push_back(row.collapsed);
            }
        }
        s.pressed.reset();
        s.offset = 0.0f;
        s.scroll.reset();
        s.prepareTooltip();
    }
    if (rebuild) {
        s.rebuild();
    }
}

Extent2D<F32> NodeTree::measure(const Context& ctx, Extent2D<F32> available) {
    F32 height = Px(ctx, NodeFrameHeight(ctx)) * impl->items.size();
    if (impl->config.maxHeight > 0.0f) {
        height = std::min(height, Px(ctx, impl->config.maxHeight));
    }
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodeTree::layout(const Context& ctx) {
    auto& s = *impl;
    const auto bounds = frame();
    const F32 pitch = Px(ctx, NodeFrameHeight(ctx));
    const F32 height = s.items.size() * pitch;
    const F32 limit = std::max(0.0f, height - bounds.height);
    if (s.pitch > 0.0f && s.pitch != pitch) {
        s.offset *= pitch / s.pitch;
    }
    s.pitch = pitch;
    s.offset = std::clamp(s.offset, 0.0f, limit);
    s.scroll.update({
        .contentHeight = height,
        .scrollY = s.offset,
        .scrollbar = false,
        .wheel = limit > 0.0f,
        .wheelStep = Px(ctx, kWheelStep),
        .thickness = 0.0f,
        .margin = 0.0f,
        .onScrollY = [this](F32 value) {
            impl->offset = value;
            invalidate(Dirty::Layout);
        },
        .onOverscroll = [this] { requestFrame(); },
    });
    layoutChild(ctx, s.scroll, bounds);

    s.top = bounds.y - s.offset - s.scroll.overscroll(ctx).y;
    s.pointer.following = false;
    s.metrics.setWindow(ctx.render);
    std::optional<Impl::Hit> hovered;
    if (s.pointer.position) {
        hovered = s.hit(*s.pointer.position, bounds, clip());
    }

    const F32 font = Px(ctx, NodeFontOf(ctx));
    const F32 indent = Px(ctx, kIndent);
    const F32 gap = Px(ctx, kGap);
    const F32 inset = Px(ctx, kInset);
    const F32 line = Hairline(ctx);
    const auto primary = ctx.color("text_primary");
    const auto secondary = ctx.color("text_secondary");
    const auto accent = ctx.color("info_blue");
    const auto guide = WithAlpha(secondary, kGuideAlpha);
    std::vector<Box::Instance> backgrounds;
    std::vector<Box::Instance> guides;
    std::vector<Label::Instance> labels;
    std::vector<Label::Instance> values;
    std::vector<Label::Instance> icons;

    for (U64 i = 0; i < s.items.size(); ++i) {
        const auto& item = s.items[i];
        const F32 y = s.top + i * pitch;
        if (y >= bounds.bottom()) {
            break;
        }
        const auto& row = (*s.config.rows)[item.index];
        const F32 axis = bounds.x + inset + (row.depth + 0.5f) * indent;
        const F32 center = y + pitch / 2;
        const F32 end = center + (item.lastChild - i) * pitch;
        if (item.lastChild > i && end >= bounds.y) {
            const F32 start = center + indent / 2;
            guides.push_back({.rect = Snap({axis - line / 2, start, line, end - start + line / 2}),
                              .backgroundColor = guide});
        }
        if (y + pitch <= bounds.y) {
            continue;
        }
        const Rect area{bounds.x, y, bounds.width, pitch};
        const bool branch = s.branch(item.index);
        const bool over = hovered && hovered->index == item.index;
        if (item.highlighted || (over && s.actionable(*hovered))) {
            backgrounds.push_back({.rect = Snap(area),
                                   .backgroundColor = ctx.color(item.highlighted ? "banner_info_bg" : "header_hovered")});
        }
        const auto color = item.highlighted ? ctx.color("banner_info_text") : primary;
        if (row.depth) {
            const F32 width = branch ? indent / 2 : indent;
            guides.push_back({.rect = Snap({axis - indent + line / 2, center - line / 2, width, line}),
                              .backgroundColor = guide});
        }
        if (branch) {
            icons.push_back({.rect = {axis - indent / 2, y, indent, pitch},
                             .str = s.closed[item.index] ? ICON_LC_CHEVRON_RIGHT : ICON_LC_CHEVRON_DOWN,
                             .color = over || item.highlighted ? color : secondary,
                             .fontSize = font, .alignment = {1, 1}});
        }
        const F32 x = axis + indent / 2 + inset;
        F32 right = bounds.right() - inset;
        if (!row.target.empty() && s.config.onLocate) {
            icons.push_back({.rect = {bounds.right() - pitch, y, pitch, pitch}, .str = ICON_LC_LOCATE,
                             .color = over && hovered->locate ? accent : secondary,
                             .fontSize = font * kIconScale, .alignment = {1, 1}});
            right = bounds.right() - pitch;
        }
        if (!row.value.empty()) {
            const F32 width = s.metrics.measure(Typography::BodyBoldFont, row.value, font);
            values.push_back({.rect = {right - width, y, width, pitch}, .str = row.value,
                              .color = color, .fontSize = font, .alignment = {2, 1}});
            right -= width + gap;
        }
        const auto full = row.prefix + row.label;
        const F32 width = right - x;
        const bool fits = s.metrics.measure(Typography::BodyFont, full, font) <= width;
        if (over && !hovered->locate && !row.details.empty()) {
            s.describe(row.details);
            s.pointer.tooltip(ctx, area, &s.tooltipPanel, item.index);
        }
        if (width > 0.0f) {
            const auto& text = fits ? full : row.label;
            labels.push_back({.rect = {x, y, width, pitch},
                              .str = s.metrics.ellipsize(Typography::BodyFont, text, font, width),
                              .color = color, .fontSize = font, .alignment = {0, 1}});
        }
    }

    s.backgrounds.update({.instances = std::move(backgrounds), .clip = bounds, .cornerRadius = gap});
    s.guides.update({.instances = std::move(guides), .clip = bounds});
    s.labels.update({.instances = std::move(labels), .clip = bounds, .fontName = Typography::BodyFont,
                     .maxCharacters = kCellCharacters});
    s.values.update({.instances = std::move(values), .clip = bounds, .fontName = Typography::BodyBoldFont});
    s.icons.update({.instances = std::move(icons), .clip = bounds, .fontName = Typography::IconFont});
    layoutChild(ctx, s.backgrounds, bounds);
    layoutChild(ctx, s.guides, bounds);
    layoutChild(ctx, s.labels, bounds);
    layoutChild(ctx, s.values, bounds);
    layoutChild(ctx, s.icons, bounds);
}

bool NodeTree::mouseEvent(const MouseEvent& event) {
    auto& s = *impl;
    const auto hit = s.hit(event.position, frame(), clip());
    const auto before = s.pointer.position ? s.hit(*s.pointer.position, frame(), clip()) : std::nullopt;
    if (s.pointer.track(event, Intersect(frame(), clip()), {frame()}) ||
        (event.type == MouseEventType::Move && hit != before)) {
        invalidate(Dirty::Layout);
    }
    if (event.type == MouseEventType::Leave || event.type == MouseEventType::Cancel) {
        s.pressed.reset();
    }
    if (event.type == MouseEventType::Click && event.button == MouseButton::Left && hit && s.actionable(*hit)) {
        mouseEventChildren(event);
        s.pressed = hit;
        return true;
    }
    if (event.type == MouseEventType::Release && event.button == MouseButton::Left && s.pressed) {
        if (std::exchange(s.pressed, std::nullopt) == hit) {
            if (hit->locate) {
                s.config.onLocate((*s.config.rows)[hit->index].target);
            } else {
                s.closed[hit->index].flip();
                s.rebuild();
            }
            invalidate(Dirty::Layout);
        }
        return true;
    }
    return mouseEventChildren(event);
}

std::optional<SurfaceCursor> NodeTree::cursorAt(const Extent2D<F32>& point) const {
    const auto hit = impl->hit(point, frame(), clip());
    return hit && impl->actionable(*hit) ? std::optional<SurfaceCursor>(SurfaceCursor::Hand) : std::nullopt;
}

}  // namespace Jetstream::Sakura
