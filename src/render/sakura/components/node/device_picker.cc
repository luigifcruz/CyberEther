#include <jetstream/render/sakura/components/node/device_picker.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/scroller.hh>
#include <jetstream/render/tools/icons_lucide.hh>

#include "../../detail/helpers.hh"
#include "../../detail/popup_layer.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"
#include "pointer.hh"

#include <algorithm>
#include <cmath>
#include <functional>
#include <span>
#include <utility>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kPaddingX = kNodeFramePadX;
constexpr F32 kPaddingTop = 3.0f;
constexpr F32 kPaddingBottom = 6.0f;
constexpr F32 kRowPad = 6.0f;
constexpr F32 kLineGap = 4.0f;
constexpr F32 kColumnGap = 6.0f;
constexpr F32 kTagPadX = 5.0f;
constexpr F32 kTagPadY = 2.0f;
constexpr F32 kTagRounding = 4.0f;
constexpr F32 kDetailScale = 0.86f;
constexpr F32 kTrailingIconScale = 1.0f;
constexpr F32 kPopupMargin = 4.0f;
constexpr F32 kPopupRowGap = 2.0f;
constexpr U64 kVisibleRows = 6;
constexpr F32 kSelectedOutlineAlpha = 0.25f;
constexpr U64 kRowSlots = kVisibleRows + 2;
constexpr U64 kRowTags = 4;
constexpr U64 kTextCharacters = 128;
constexpr U64 kIconCharacters = 4;

struct RowMetrics {
    F32 unit = 1.0f;
    F32 font = 0.0f;

    bool operator==(const RowMetrics&) const = default;
};

RowMetrics RowMetricsOf(const Context& ctx) {
    return {.unit = Px(ctx, 1.0f), .font = NodeFontOf(ctx)};
}

F32 RowHeight(const RowMetrics& metrics) {
    const F32 unit = metrics.unit;
    const F32 tagHeight = std::round(metrics.font * kDetailScale * unit) + 2.0f * std::round(kTagPadY * unit);
    return 2.0f * std::round(kRowPad * unit) + std::round(metrics.font * unit) + std::round(kLineGap * unit) + tagHeight;
}

struct RowPaint {
    std::vector<Box::Instance> tags;
    std::vector<Label::Instance> texts;
    std::vector<Label::Instance> details;
    std::vector<Label::Instance> icons;
};

void PaintRow(const Context& ctx,
              const RowMetrics& rowMetrics,
              TextMetrics& metrics,
              const Rect& rect,
              const NodeDevicePicker::Option& option,
              const char* trailingIcon,
              const ColorRGBA<F32>& trailingColor,
              RowPaint& out) {
    const F32 unit = rowMetrics.unit;
    const F32 nameSize = std::round(rowMetrics.font * unit);
    const F32 detailSize = std::round(rowMetrics.font * kDetailScale * unit);
    const F32 pad = std::round(kRowPad * unit);
    const F32 lineGap = std::round(kLineGap * unit);
    const F32 columnGap = std::round(kColumnGap * unit);
    const F32 trailingWidth = std::round(rowMetrics.font * kTrailingIconScale * unit);
    const ColorRGBA<F32> primary = ctx.color("text_primary");
    const ColorRGBA<F32> secondary = ctx.color("text_secondary");

    const Rect trailing = {rect.right() - pad - trailingWidth, rect.y, trailingWidth, rect.height};
    if (trailingIcon) {
        out.icons.push_back({
            .rect = trailing,
            .str = trailingIcon,
            .color = trailingColor,
            .fontSize = trailingWidth,
            .alignment = {1, 1},
        });
    }

    const F32 tagPadX = std::round(kTagPadX * unit);
    const bool tagged = !option.tags.empty();
    const F32 textX = rect.x + pad + (tagged ? 0.0f : tagPadX);
    const F32 textRight = trailing.x - pad;
    const F32 tagHeight = tagged ? detailSize + 2.0f * std::round(kTagPadY * unit) : detailSize;
    const F32 blockHeight = nameSize + lineGap + tagHeight;
    const F32 nameY = std::round(rect.y + (rect.height - blockHeight) * 0.5f);
    const F32 detailY = nameY + nameSize + lineGap;

    const ColorRGBA<F32> nameColor = option.warning ? ctx.color("status_warning") : (option.muted ? secondary : primary);
    const F32 room = std::max(0.0f, textRight - textX);
    out.texts.push_back({
        .rect = {textX, nameY, room, nameSize},
        .str = metrics.ellipsize(Typography::DisplayFont, option.title, nameSize, room),
        .color = nameColor,
        .fontSize = nameSize,
        .alignment = {0, 1},
    });

    const std::vector<std::string> details = tagged ? option.tags
                                                    : (option.note.empty() ? std::vector<std::string>{}
                                                                           : std::vector<std::string>{option.note});
    F32 x = textX;
    for (const auto& item : std::span(details).first(std::min<U64>(details.size(), kRowTags))) {
        const F32 inset = tagged ? tagPadX : 0.0f;
        const F32 width = std::min(std::round(metrics.measure(Typography::DisplayFont, item, detailSize) + 2.0f * inset),
                                   std::max(0.0f, textRight - x));
        if (width <= 2.0f * inset) {
            break;
        }
        const Rect tag = Snap({x, detailY, width, tagHeight});
        if (tagged) {
            out.tags.push_back({.rect = tag, .backgroundColor = ctx.color("card")});
        }
        out.details.push_back({
            .rect = tag,
            .str = metrics.ellipsize(Typography::DisplayFont, item, detailSize, width - 2.0f * inset),
            .color = secondary,
            .fontSize = detailSize,
            .alignment = {tagged ? 1 : 0, 1},
        });
        x = tag.right() + columnGap;
    }
}

struct DeviceList : public Component {
    std::vector<NodeDevicePicker::Option> options;
    std::optional<U64> selected;
    std::function<void(U64)> onActivate;
    F32 anchorWidth = 0.0f;
    RowMetrics rowMetrics;
    std::optional<U64> hovered;
    std::optional<U64> pressed;
    F32 scrollY = 0.0f;
    F32 overscrollY = 0.0f;
    bool revealSelected = false;
    F32 rowHeight = 0.0f;
    F32 stride = 0.0f;
    Rect content;
    Rect viewport;
    TextMetrics metrics;
    Box shadow;
    Box panel;
    Box highlights;
    Box selection;
    Box tags;
    Label texts;
    Label details;
    Label icons;
    Scroller scroll;

    DeviceList() {
        for (Component* child : std::initializer_list<Component*>{
                 &shadow, &panel, &highlights, &selection, &tags, &texts, &details, &icons, &scroll}) {
            addChild(*child);
        }
    }

    void refresh() {
        invalidate(Dirty::Layout);
    }

    void reset() {
        scrollY = 0.0f;
        overscrollY = 0.0f;
        revealSelected = true;
        hovered.reset();
        pressed.reset();
        scroll.reset();
        refresh();
    }

    std::optional<U64> rowAt(const Extent2D<F32>& point) const {
        if (stride <= 0.0f || !viewport.contains(point.x, point.y) || point.x < content.x || point.x >= content.right()) {
            return std::nullopt;
        }
        const F32 offset = point.y - content.y + scrollY + overscrollY;
        if (offset < 0.0f) {
            return std::nullopt;
        }
        const U64 row = static_cast<U64>(offset / stride);
        if (row >= options.size() || offset - static_cast<F32>(row) * stride > rowHeight) {
            return std::nullopt;
        }
        return row;
    }

    Extent2D<F32> measure(const Context&, Extent2D<F32> available) override {
        const F32 unit = rowMetrics.unit;
        const F32 row = RowHeight(rowMetrics);
        const F32 gap = std::round(kPopupRowGap * unit);
        const U64 rows = std::min<U64>(options.size(), kVisibleRows);
        const F32 height = rows > 0 ? static_cast<F32>(rows) * (row + gap) - gap : 0.0f;
        const F32 margin = std::round(kPopupMargin * unit);
        return FitExtent({std::round(anchorWidth), std::ceil(height + 2.0f * margin)}, available);
    }

    void layout(const Context& ctx) override {
        metrics.setWindow(ctx.render);
        const Rect outer = frame();
        const F32 unit = rowMetrics.unit;
        const F32 margin = std::round(kPopupMargin * unit);
        const Rect bounds = {outer.x + margin,
                             outer.y + margin,
                             std::max(0.0f, outer.width - 2.0f * margin),
                             std::max(0.0f, outer.height - 2.0f * margin)};
        rowHeight = RowHeight(rowMetrics);
        stride = rowHeight + std::round(kPopupRowGap * unit);
        const U64 count = options.size();
        const F32 contentHeight = count > 0 ? static_cast<F32>(count) * stride - (stride - rowHeight) : 0.0f;

        if (revealSelected && selected && bounds.height > 0.0f) {
            revealSelected = false;
            scrollY = static_cast<F32>(*selected) * stride + rowHeight - bounds.height;
        }
        scrollY = std::clamp(scrollY, 0.0f, std::max(0.0f, contentHeight - bounds.height));

        const F32 softness = kDropdownShadowSoftness * unit;
        shadow.update({
            .instances = {{.rect = Inflate({outer.x, outer.y + kDropdownShadowDrop * unit, outer.width, outer.height}, softness),
                           .visible = !outer.empty(),
                           .backgroundColor = ctx.color(kFloatingShadow)}},
            .cornerRadius = (kFrameRounding + kPopupMargin) * unit,
            .softness = softness,
            .capacity = 1,
        });
        layoutChild(ctx, shadow, outer);
        panel.update({
            .instances = {{.rect = outer, .visible = !outer.empty(), .backgroundColor = ctx.color("popup_bg")}},
            .cornerRadius = (kFrameRounding + kPopupMargin) * unit,
            .borderWidth = unit,
            .borderColor = ctx.color("border"),
            .strokeFringe = true,
        });
        layoutChild(ctx, panel, outer);

        scroll.update({
            .id = "device-picker:scroll",
            .contentHeight = contentHeight,
            .scrollY = scrollY,
            .wheelStep = Px(ctx, kWheelStep),
            .thickness = Px(ctx, kScrollbarThickness),
            .margin = Px(ctx, kScrollbarMargin),
            .onLayout = [this](Rect contentRect, std::optional<Rect> clipRect) {
                content = contentRect;
                viewport = clipRect.value_or(contentRect);
            },
            .onScrollY = [this](F32 next) {
                scrollY = next;
                invalidate(Dirty::Layout);
            },
            .onOverscroll = [this] {
                requestFrame();
            },
        });
        layoutChild(ctx, scroll, bounds);
        overscrollY = scroll.overscroll(ctx).y;

        RowPaint paint;
        std::vector<Box::Instance> boxes;
        std::vector<Box::Instance> selectedBoxes;
        const F32 visual = scrollY + overscrollY;
        const U64 first = stride > 0.0f ? static_cast<U64>(std::max(0.0f, std::floor(visual / stride))) : 0;
        for (U64 row = first; row < count && row < first + kRowSlots; ++row) {
            const Rect rect = Snap({content.x, content.y + static_cast<F32>(row) * stride - visual, content.width, rowHeight});
            if (rect.y >= viewport.bottom()) {
                break;
            }
            const bool isHovered = hovered == row;
            const bool isSelected = selected == row;
            if (isHovered || isSelected) {
                const char* key = isHovered && pressed == row ? "header_active" : (isHovered ? "header_hovered" : "header");
                (isSelected ? selectedBoxes : boxes).push_back({.rect = rect, .backgroundColor = ctx.color(key)});
            }
            PaintRow(ctx,
                     rowMetrics,
                     metrics,
                     rect,
                     options[row],
                     isSelected ? ICON_LC_CHECK : nullptr,
                     ctx.color("text_primary"),
                     paint);
        }

        const F32 rounding = kFrameRounding * unit;
        highlights.update({
            .instances = std::move(boxes),
            .clip = viewport,
            .cornerRadius = rounding,
            .borderWidth = unit,
            .borderColor = ctx.color("button_outline"),
            .strokeFringe = true,
            .capacity = 1,
        });
        selection.update({
            .instances = std::move(selectedBoxes),
            .clip = viewport,
            .cornerRadius = rounding,
            .borderWidth = unit,
            .borderColor = WithAlpha(ctx.color("text_secondary"), kSelectedOutlineAlpha),
            .strokeFringe = true,
            .capacity = 1,
        });
        tags.update({
            .instances = std::move(paint.tags),
            .clip = viewport,
            .cornerRadius = kTagRounding * unit,
            .borderWidth = unit,
            .borderColor = ctx.color("button_outline"),
            .strokeFringe = true,
            .capacity = kRowSlots * kRowTags,
        });
        texts.update({
            .instances = std::move(paint.texts),
            .clip = viewport,
            .fontName = Typography::DisplayFont,
            .maxCharacters = kTextCharacters,
            .capacity = kRowSlots,
        });
        details.update({
            .instances = std::move(paint.details),
            .clip = viewport,
            .fontName = Typography::DisplayFont,
            .maxCharacters = kTextCharacters,
            .capacity = kRowSlots * kRowTags,
        });
        icons.update({
            .instances = std::move(paint.icons),
            .clip = viewport,
            .fontName = Typography::IconFont,
            .maxCharacters = kIconCharacters,
            .capacity = kRowSlots,
        });

        for (Component* child : std::initializer_list<Component*>{&highlights, &selection, &tags, &texts, &details, &icons}) {
            layoutChild(ctx, *child, bounds);
        }
    }

    std::optional<SurfaceCursor> cursorAt(const Extent2D<F32>& point) const override {
        return rowAt(point) ? std::optional<SurfaceCursor>(SurfaceCursor::Hand) : std::nullopt;
    }

    bool mouseEvent(const MouseEvent& event) override {
        if (mouseEventChildren(event)) {
            if (event.type == MouseEventType::Scroll) {
                hovered = rowAt(event.position);
            }
            return true;
        }
        switch (event.type) {
            case MouseEventType::Move: {
                const auto row = rowAt(event.position);
                if (row != hovered) {
                    hovered = row;
                    invalidate(Dirty::Layout);
                }
                return row.has_value();
            }
            case MouseEventType::Click: {
                if (event.button != MouseButton::Left) {
                    return false;
                }
                pressed = rowAt(event.position);
                hovered = pressed;
                invalidate(Dirty::Layout);
                return pressed.has_value();
            }
            case MouseEventType::Release: {
                if (event.button != MouseButton::Left || !pressed.has_value()) {
                    return false;
                }
                const auto row = rowAt(event.position);
                const bool activate = row.has_value() && row == pressed;
                pressed.reset();
                invalidate(Dirty::Layout);
                if (activate && onActivate) {
                    onActivate(*row);
                }
                return true;
            }
            case MouseEventType::Leave:
            case MouseEventType::Cancel: {
                hovered.reset();
                pressed.reset();
                invalidate(Dirty::Layout);
                return false;
            }
            default:
                return false;
        }
    }
};

}  // namespace

struct NodeDevicePicker::Impl {
    Config config;
    Box card;
    Box well;
    Box rims;
    Box tags;
    Label texts;
    Label details;
    Label icons;
    DeviceList list;
    TextMetrics metrics;
    Rect wellRect;
    Pointer pointer;
    bool open = false;

    const Option& current() const {
        if (!config.selected || *config.selected >= config.options.size()) {
            return config.placeholder;
        }
        return config.options[*config.selected];
    }
};

NodeDevicePicker::NodeDevicePicker() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->well, &impl->rims, &impl->tags, &impl->texts, &impl->details, &impl->icons}) {
        addChild(*child);
    }
    impl->list.onActivate = [this](const U64 row) {
        impl->open = false;
        invalidate(Dirty::Layout);
        if (row < impl->config.options.size() && impl->config.onSelect) {
            impl->config.onSelect(row);
        }
    };
}

NodeDevicePicker::~NodeDevicePicker() = default;

void NodeDevicePicker::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    const bool placeholderChanged = config.placeholder != impl->config.placeholder;
    impl->config = std::move(config);
    if (impl->list.options != impl->config.options || impl->list.selected != impl->config.selected ||
        placeholderChanged) {
        impl->list.pressed.reset();
        impl->list.options = impl->config.options;
        impl->list.selected = impl->config.selected;
        impl->list.refresh();
    }
}

Extent2D<F32> NodeDevicePicker::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 height = Px(ctx, kPaddingTop + kPaddingBottom) + RowHeight(RowMetricsOf(ctx));
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodeDevicePicker::layout(const Context& ctx) {
    const Rect bounds = frame();
    const bool visible = !bounds.empty();
    impl->metrics.setWindow(ctx.render);

    const RowMetrics rowMetrics = RowMetricsOf(ctx);
    const F32 rounding = Px(ctx, kFrameRounding);
    const F32 borderWidth = Px(ctx, 1.0f);
    const F32 innerX = bounds.x + Px(ctx, kPaddingX);
    const F32 innerRight = bounds.right() - Px(ctx, kPaddingX);
    impl->wellRect = Snap({innerX,
                           bounds.y + Px(ctx, kPaddingTop),
                           std::max(0.0f, innerRight - innerX),
                           RowHeight(rowMetrics)});
    const Rect& well = impl->wellRect;
    const bool wellVisible = visible && !well.empty();
    const bool hovered = impl->pointer.inside(well);
    const bool lit = impl->open || hovered;
    const char* wellKey = impl->open ? "pill_active_bg" : (hovered ? "pill_hover_bg" : "node_background");

    impl->card.update({
        .instances = {{.rect = Snap(bounds), .visible = visible, .backgroundColor = ctx.color("card")}},
        .clip = bounds,
        .cornerRadius = rounding,
    });
    impl->well.update({
        .instances = {{.rect = well, .visible = wellVisible, .backgroundColor = ctx.color(wellKey)}},
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
        .topLit = true,
    });
    impl->rims.update({
        .instances = {{.rect = well, .visible = wellVisible, .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(ctx.color("button_outline"), kNodeRimFloorAlpha),
        .strokeFringe = true,
    });

    RowPaint paint;
    if (wellVisible) {
        PaintRow(ctx,
                 rowMetrics,
                 impl->metrics,
                 well,
                 impl->current(),
                 ICON_LC_CHEVRONS_UP_DOWN,
                 ctx.color(lit ? "text_primary" : "text_secondary"),
                 paint);
    }
    impl->tags.update({
        .instances = std::move(paint.tags),
        .clip = well,
        .cornerRadius = Px(ctx, kTagRounding),
        .borderWidth = borderWidth,
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
        .capacity = kRowTags,
    });
    impl->texts.update({
        .instances = std::move(paint.texts),
        .clip = well,
        .fontName = Typography::DisplayFont,
        .maxCharacters = kTextCharacters,
        .capacity = 1,
    });
    impl->details.update({
        .instances = std::move(paint.details),
        .clip = well,
        .fontName = Typography::DisplayFont,
        .maxCharacters = kTextCharacters,
        .capacity = kRowTags,
    });
    impl->icons.update({
        .instances = std::move(paint.icons),
        .clip = well,
        .fontName = Typography::IconFont,
        .maxCharacters = kIconCharacters,
        .capacity = 1,
    });

    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->well, &impl->rims, &impl->tags, &impl->texts, &impl->details, &impl->icons}) {
        layoutChild(ctx, *child, bounds);
    }

    if (!impl->open || !wellVisible) {
        return;
    }
    const F32 margin = std::round(Px(ctx, kPopupMargin));
    const Rect anchor = {well.x - margin, well.y, well.width + 2.0f * margin, well.height};
    if (impl->list.anchorWidth != anchor.width || impl->list.rowMetrics != rowMetrics) {
        impl->list.anchorWidth = anchor.width;
        impl->list.rowMetrics = rowMetrics;
        impl->list.refresh();
    }
    RequestPopup(ctx, {
        .content = &impl->list,
        .anchor = anchor,
        .placement = PopupPlacement::Below,
        .onDismiss = [this]() {
            impl->open = false;
            invalidate(Dirty::Layout);
        },
        .passthrough = well,
    });
}

std::optional<SurfaceCursor> NodeDevicePicker::cursorAt(const Extent2D<F32>& point) const {
    if (!Intersect(frame(), clip()).contains(point.x, point.y)) {
        return std::nullopt;
    }
    if (impl->wellRect.contains(point.x, point.y)) {
        return SurfaceCursor::Hand;
    }
    return std::nullopt;
}

bool NodeDevicePicker::mouseEvent(const MouseEvent& event) {
    const Rect area = Intersect(frame(), clip());
    const Rect hit = Intersect(impl->wellRect, area);
    if (impl->pointer.track(event, area, {hit})) {
        invalidate(Dirty::Layout);
    }
    if (event.type == MouseEventType::Click && event.button == MouseButton::Left &&
        hit.contains(event.position.x, event.position.y)) {
        impl->open = !impl->open;
        if (impl->open) {
            impl->list.reset();
        }
        invalidate(Dirty::Layout);
        return true;
    }
    return false;
}

}  // namespace Jetstream::Sakura
