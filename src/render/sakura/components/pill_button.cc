#include <jetstream/render/sakura/components/pill_button.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/text.hh>
#include <jetstream/render/sakura/typography.hh>

#include "../context.hh"
#include "../detail/popup_layer.hh"
#include "../metrics.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kPillButtonHeight = 28.0f;
constexpr F32 kPillButtonIconGap = 6.0f;
constexpr F32 kPillButtonIcon = 13.0f;

}  // namespace

struct PillButton::Impl {
    Config config;
    Box shadow;
    Box base;
    Box fill;
    Box highlight;
    Text icon;
    Text label;
    Text tooltip;
    bool hovered = false;
    bool pressed = false;

    F32 alpha() const {
        return config.disabled ? kDisabledAlpha : 1.0f;
    }

    void prepare() {
        icon.update({.str = config.icon, .colorKey = config.colorKey,
                     .scale = kPillButtonIcon / Typography::FontSize, .opacity = alpha()});
        label.update({.str = config.label, .font = Text::Font::Display, .colorKey = config.colorKey,
                      .scale = config.textSize / Typography::FontSize, .opacity = alpha()});
        tooltip.update({.str = config.tooltip, .font = Text::Font::Sans, .scale = Typography::ChromeScale});
    }
};

PillButton::PillButton() {
    impl = std::make_unique<Impl>();
    mountChildren({&impl->shadow, &impl->base, &impl->fill, &impl->highlight, &impl->icon, &impl->label});
}

PillButton::~PillButton() = default;

void PillButton::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    impl->config = std::move(config);
    if (impl->config.disabled) {
        impl->hovered = false;
        impl->pressed = false;
    }
    impl->prepare();
    markConfigured();
}

Extent2D<F32> PillButton::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 infinite = std::numeric_limits<F32>::infinity();
    const F32 height = ResolveLength(ctx, impl->config.height, Px(ctx, kPillButtonHeight), available.y);
    if (impl->config.label.empty()) {
        return FitExtent({height, height}, available);
    }
    F32 width = Px(ctx, impl->config.padLeft) + Px(ctx, impl->config.padRight) + measureChild(impl->label, ctx, {infinite, infinite}).x;
    if (!impl->config.icon.empty()) {
        width += measureChild(impl->icon, ctx, {infinite, infinite}).x + Px(ctx, kPillButtonIconGap);
    }
    return {FitLength(std::ceil(width), available.x), height};
}

void PillButton::layout(const Context& ctx) {
    auto& s = *impl;
    const Rect bounds = frame();
    const F32 infinite = std::numeric_limits<F32>::infinity();
    const F32 radius = bounds.height * 0.5f;
    const bool outlined = !s.config.outlineColorKey.empty();
    const F32 softness = Px(ctx, kPillShadowSoftness);
    const F32 drop = Px(ctx, kPillShadowDrop);
    s.shadow.update({
        .instances = {{.rect = {bounds.x - softness, bounds.y + drop - softness, bounds.width + 2.0f * softness,
                                bounds.height + 2.0f * softness},
                       .visible = s.config.raised,
                       .backgroundColor = WithAlpha(ctx.color("tile_shadow"), s.alpha())}},
        .cornerRadius = radius,
        .softness = softness,
        .capacity = 1,
    });
    layoutChild(ctx, s.shadow, bounds);
    s.base.update({
        .instances = {{.rect = bounds, .visible = s.config.raised,
                       .backgroundColor = WithAlpha(ctx.color(kPillFill), s.alpha())}},
        .cornerRadius = radius,
        .capacity = 1,
    });
    layoutChild(ctx, s.base, bounds);
    s.fill.update({
        .instances = {{.rect = bounds,
                       .backgroundColor = WithAlpha(ctx.color(s.hovered ? s.config.hoverColorKey
                                                                         : s.config.backgroundColorKey),
                                                    s.alpha())}},
        .cornerRadius = radius,
        .capacity = 1,
    });
    layoutChild(ctx, s.fill, bounds);
    s.highlight.update({
        .instances = {{.rect = bounds, .visible = s.config.raised || outlined,
                       .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
        .cornerRadius = radius,
        .borderWidth = Px(ctx, 1.0f),
        .borderColor = WithAlpha(ctx.color(outlined ? s.config.outlineColorKey : "action_btn_highlight"), s.alpha()),
        .strokeFringe = true,
        .topLit = !outlined,
        .capacity = 1,
    });
    layoutChild(ctx, s.highlight, bounds);
    const bool hasIcon = !s.config.icon.empty();
    const bool iconOnly = s.config.label.empty();
    const F32 iconGap = Px(ctx, kPillButtonIconGap);
    s.icon.setVisible(hasIcon);
    s.label.setVisible(!iconOnly);
    const auto place = [&](Text& text, F32 x, const Extent2D<F32>& size) {
        layoutChild(ctx, text, {x, std::round(bounds.y + (bounds.height - size.y) * 0.5f), size.x, size.y}, bounds);
    };
    if (iconOnly) {
        if (hasIcon) {
            const Extent2D<F32> iconSize = measureChild(s.icon, ctx, {infinite, infinite});
            place(s.icon, std::round(bounds.x + (bounds.width - iconSize.x) * 0.5f), iconSize);
        }
    } else {
        const Extent2D<F32> labelSize = measureChild(s.label, ctx, {infinite, infinite});
        const Extent2D<F32> iconSize = hasIcon ? measureChild(s.icon, ctx, {infinite, infinite}) : Extent2D<F32>{0.0f, 0.0f};
        const F32 contentWidth = labelSize.x + (hasIcon ? iconSize.x + iconGap : 0.0f);
        F32 x = s.config.centerContent && contentWidth <= bounds.width
                    ? std::round(bounds.x + (bounds.width - contentWidth) * 0.5f)
                    : bounds.x + Px(ctx, s.config.padLeft);
        if (hasIcon) {
            place(s.icon, x, iconSize);
            x += iconSize.x + iconGap;
        }
        place(s.label, x, labelSize);
    }

    if (s.hovered && !s.config.tooltip.empty()) {
        RequestPopup(ctx, {
            .content = &s.tooltip,
            .anchor = bounds,
            .placement = PopupPlacement::BelowEnd,
            .panel = true,
            .padding = kTooltipPadding,
            .interactive = false,
            .delayed = true,
        });
    }
}

bool PillButton::mouseEvent(const MouseEvent& event) {
    auto& s = *impl;
    if (s.config.disabled) {
        return false;
    }
    const bool inside = frame().contains(event.position.x, event.position.y);
    switch (event.type) {
        case MouseEventType::Move:
            if (inside != s.hovered) {
                s.hovered = inside;
                invalidate(Dirty::Layout);
            }
            return false;
        case MouseEventType::Click:
            if (event.button == MouseButton::Left) {
                s.pressed = inside;
            }
            return inside;
        case MouseEventType::Release: {
            if (event.button != MouseButton::Left) {
                return false;
            }
            const bool pressed = s.pressed;
            s.pressed = false;
            if (pressed && inside && s.config.onClick) {
                s.config.onClick();
            }
            return pressed;
        }
        case MouseEventType::Leave:
        case MouseEventType::Cancel:
            s.pressed = false;
            if (s.hovered) {
                s.hovered = false;
                invalidate(Dirty::Layout);
            }
            return false;
        case MouseEventType::Scroll:
            return false;
        default:
            return inside;
    }
}

std::optional<SurfaceCursor> PillButton::cursorAt(const Extent2D<F32>& point) const {
    if (!impl->config.disabled && frame().contains(point.x, point.y)) {
        return SurfaceCursor::Hand;
    }
    return std::nullopt;
}

}  // namespace Jetstream::Sakura
