#include <jetstream/render/sakura/components/node/channel_picker.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>

#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"
#include "pointer.hh"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kPaddingX = kNodeFramePadX;
constexpr F32 kPaddingTop = 3.0f;
constexpr F32 kPaddingBottom = 6.0f;
constexpr F32 kSegmentExtraHeight = 10.0f;
constexpr F32 kSegmentGap = 4.0f;
constexpr F32 kSegmentPadX = 10.0f;
constexpr F32 kSelectedOutlineAlpha = 0.45f;
constexpr U64 kMaxSegments = 64;
constexpr U64 kTextCharacters = 32;

struct Grid {
    U64 columns = 1;
    U64 rows = 0;
    F32 width = 0.0f;
};

}  // namespace

struct NodeChannelPicker::Impl {
    Config config;
    Box card;
    Box segments;
    Box selection;
    Box rims;
    Label labels;
    TextMetrics metrics;
    std::vector<Rect> rects;
    Pointer pointer;
    std::optional<U64> hovered;
    std::optional<U64> pressed;

    U64 count() const {
        return std::min<U64>(config.options.size(), kMaxSegments);
    }

    Grid grid(const Context& ctx, const F32 width) {
        metrics.setWindow(ctx.render);
        const F32 fontSize = Px(ctx, NodeFontOf(ctx));
        const F32 gap = std::round(Px(ctx, kSegmentGap));
        F32 natural = 0.0f;
        for (U64 index = 0; index < count(); ++index) {
            natural = std::max(natural, metrics.measure(Typography::DisplayFont, config.options[index], fontSize));
        }
        natural = std::ceil(natural + 2.0f * std::round(Px(ctx, kSegmentPadX)));
        Grid result;
        if (count() == 0) {
            return result;
        }
        const U64 fit = std::isfinite(width) && natural > 0.0f
            ? static_cast<U64>(std::max(1.0f, std::floor((width + gap) / (natural + gap))))
            : count();
        result.columns = std::clamp<U64>(fit, 1, count());
        result.rows = (count() + result.columns - 1) / result.columns;
        result.width = std::isfinite(width)
            ? std::floor((width - gap * static_cast<F32>(result.columns - 1)) / static_cast<F32>(result.columns))
            : natural;
        return result;
    }

    std::optional<U64> segmentAt(const Extent2D<F32>& point) const {
        for (U64 index = 0; index < rects.size(); ++index) {
            if (rects[index].contains(point.x, point.y)) {
                return index;
            }
        }
        return std::nullopt;
    }
};

NodeChannelPicker::NodeChannelPicker() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{&impl->card, &impl->segments, &impl->selection, &impl->rims, &impl->labels}) {
        addChild(*child);
    }
}

NodeChannelPicker::~NodeChannelPicker() = default;

void NodeChannelPicker::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    impl->config = std::move(config);
}

Extent2D<F32> NodeChannelPicker::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 inner = std::isfinite(available.x) ? std::max(0.0f, available.x - 2.0f * Px(ctx, kPaddingX)) : available.x;
    const Grid grid = impl->grid(ctx, inner);
    const F32 segment = std::round(Px(ctx, NodeFrameHeight(ctx) + kSegmentExtraHeight));
    const F32 gap = std::round(Px(ctx, kSegmentGap));
    const F32 rows = static_cast<F32>(grid.rows);
    const F32 content = grid.rows > 0 ? rows * segment + (rows - 1.0f) * gap : 0.0f;
    const F32 height = std::round(Px(ctx, kPaddingTop)) + content + std::round(Px(ctx, kPaddingBottom));
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodeChannelPicker::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    const bool visible = !bounds.empty();

    const F32 rounding = Px(ctx, kFrameRounding);
    const F32 borderWidth = Px(ctx, 1.0f);
    const F32 innerX = bounds.x + Px(ctx, kPaddingX);
    const F32 innerWidth = std::max(0.0f, bounds.width - 2.0f * Px(ctx, kPaddingX));
    const F32 fontSize = Px(ctx, NodeFontOf(ctx));
    const F32 segmentHeight = std::round(Px(ctx, NodeFrameHeight(ctx) + kSegmentExtraHeight));
    const F32 segmentPad = std::round(Px(ctx, kSegmentPadX));
    const F32 gap = std::round(Px(ctx, kSegmentGap));
    const Grid grid = impl->grid(ctx, innerWidth);
    const Rect area = Intersect(bounds, clip());

    impl->card.update({
        .instances = {{.rect = Snap(bounds), .visible = visible, .backgroundColor = ctx.color("card")}},
        .clip = bounds,
        .cornerRadius = rounding,
    });

    std::vector<Box::Instance> segments;
    std::vector<Box::Instance> selection;
    std::vector<Box::Instance> rims;
    std::vector<Label::Instance> labels;
    impl->rects.clear();
    const F32 top = bounds.y + std::round(Px(ctx, kPaddingTop));
    for (U64 index = 0; index < impl->count(); ++index) {
        const U64 column = index % grid.columns;
        const U64 row = index / grid.columns;
        const Rect rect = Snap({innerX + static_cast<F32>(column) * (grid.width + gap),
                                top + static_cast<F32>(row) * (segmentHeight + gap),
                                grid.width,
                                segmentHeight});
        impl->rects.push_back(Intersect(rect, area));
        const bool isSelected = config.selected == index;
        const bool isHovered = impl->hovered == index;
        const bool isPressed = isHovered && impl->pressed == index;
        const char* fill = isSelected ? "pill_selected_bg"
                         : isPressed  ? "pill_active_bg"
                         : isHovered  ? "pill_hover_bg"
                                      : "node_background";
        (isSelected ? selection : segments).push_back({.rect = rect, .visible = visible, .backgroundColor = ctx.color(fill)});
        rims.push_back({.rect = rect, .visible = visible, .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}});
        labels.push_back({
            .rect = rect,
            .str = impl->metrics.ellipsize(Typography::DisplayFont, config.options[index], fontSize,
                                           std::max(0.0f, rect.width - 2.0f * segmentPad)),
            .visible = visible,
            .color = ctx.color(isSelected || isHovered ? "text_primary" : "text_secondary"),
            .fontSize = fontSize,
            .alignment = {1, 1},
        });
    }

    impl->segments.update({
        .instances = std::move(segments),
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
        .topLit = true,
        .capacity = kMaxSegments,
    });
    impl->selection.update({
        .instances = std::move(selection),
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(ctx.color("text_secondary"), kSelectedOutlineAlpha),
        .strokeFringe = true,
        .topLit = true,
        .capacity = 1,
    });
    impl->rims.update({
        .instances = std::move(rims),
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(ctx.color("button_outline"), kNodeRimFloorAlpha),
        .strokeFringe = true,
        .capacity = kMaxSegments,
    });
    impl->labels.update({
        .instances = std::move(labels),
        .clip = bounds,
        .fontName = Typography::DisplayFont,
        .maxCharacters = kTextCharacters,
        .capacity = kMaxSegments,
    });

    for (Component* child : std::initializer_list<Component*>{&impl->card, &impl->segments, &impl->selection, &impl->rims, &impl->labels}) {
        layoutChild(ctx, *child, bounds);
    }
}

std::optional<SurfaceCursor> NodeChannelPicker::cursorAt(const Extent2D<F32>& point) const {
    if (!Intersect(frame(), clip()).contains(point.x, point.y)) {
        return std::nullopt;
    }
    return impl->segmentAt(point) ? std::optional<SurfaceCursor>(SurfaceCursor::Hand) : std::nullopt;
}

bool NodeChannelPicker::mouseEvent(const MouseEvent& event) {
    const Rect area = Intersect(frame(), clip());
    impl->pointer.track(event, area, {area});
    const auto next = impl->pointer.position ? impl->segmentAt(*impl->pointer.position) : std::nullopt;
    if (next != impl->hovered) {
        impl->hovered = next;
        invalidate(Dirty::Layout);
    }

    switch (event.type) {
        case MouseEventType::Click: {
            if (event.button != MouseButton::Left) {
                return false;
            }
            impl->pressed = impl->segmentAt(event.position);
            if (impl->pressed) {
                invalidate(Dirty::Layout);
            }
            return impl->pressed.has_value();
        }
        case MouseEventType::Release: {
            if (event.button != MouseButton::Left || !impl->pressed) {
                return false;
            }
            const auto target = impl->segmentAt(event.position);
            const bool activate = target == impl->pressed;
            impl->pressed.reset();
            invalidate(Dirty::Layout);
            if (activate && *target != impl->config.selected && impl->config.onSelect) {
                impl->config.onSelect(*target);
            }
            return true;
        }
        case MouseEventType::Leave:
        case MouseEventType::Cancel: {
            if (impl->pressed) {
                impl->pressed.reset();
                invalidate(Dirty::Layout);
            }
            return false;
        }
        default:
            return false;
    }
}

}  // namespace Jetstream::Sakura
