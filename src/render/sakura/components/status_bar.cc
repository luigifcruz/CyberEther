#include <jetstream/render/sakura/components/status_bar.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/menu.hh>
#include <jetstream/render/tools/icons_lucide.hh>

#include "../context.hh"
#include "../detail/helpers.hh"
#include "../detail/text_metrics.hh"
#include "../metrics.hh"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kHeight = 28.0f;
constexpr F32 kDotDiameter = 6.0f;
constexpr F32 kControlInset = 3.0f;
constexpr F32 kControlRounding = 6.0f;
constexpr F32 kMessageReserve = 72.0f;

ColorRGBA<F32> StatusColor(const Context& ctx, const StatusTone tone) {
    switch (tone) {
        case StatusTone::Success: return ctx.color("run_state_running");
        case StatusTone::Warning: return ctx.color("callout_warning");
        case StatusTone::Error: return ctx.color("callout_error");
        case StatusTone::Info: break;
    }
    return ctx.color("info_blue");
}

}  // namespace

struct StatusBar::Impl {
    Config config;

    Box bar;
    Box controls;
    Box dot;
    Label labels;
    Label icons;
    Menu menu;

    TextMetrics textMetrics;
    Rect toggleRect;
    Rect menuRect;
    std::optional<Rect> menuAnchor;
    bool toggleHovered = false;
    bool menuHovered = false;
    bool menuOpen = false;

    std::vector<MenuEntry> menuEntries() const {
        std::vector<MenuEntry> entries;
        for (U64 index = 0; index < config.menuOptions.size(); ++index) {
            entries.push_back({
                .label = config.menuOptions[index],
                .onClick = [this, index]() {
                    if (config.onSelect && index < config.menuOptions.size()) {
                        config.onSelect(index);
                    }
                },
            });
        }
        return entries;
    }
};

Extent2D<F32> StatusBar::measure(const Context& ctx, Extent2D<F32> available) {
    return {FillLength(available.x), FitLength(std::round(Px(ctx, kHeight)), available.y)};
}

StatusBar::StatusBar() {
    this->impl = std::make_unique<Impl>();
    addChild(this->impl->bar);
    addChild(this->impl->controls);
    addChild(this->impl->dot);
    addChild(this->impl->labels);
    addChild(this->impl->icons);
    addChild(this->impl->menu);
}

StatusBar::~StatusBar() = default;

void StatusBar::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    if (config.id != impl->config.id || config.toggleText != impl->config.toggleText || !config.onToggle) {
        impl->toggleHovered = false;
    }
    if (config.id != impl->config.id || config.menuOptions != impl->config.menuOptions) {
        impl->menuOpen = false;
        impl->menuHovered = false;
    }
    impl->config = std::move(config);
}

void StatusBar::layout(const Context& ctx) {
    auto& impl = *this->impl;
    const auto& config = impl.config;
    impl.textMetrics.setWindow(ctx.render);

    const Rect bar = frame();
    const bool visible = !bar.empty();
    const bool statusTextOn = visible && !config.status.empty();
    const bool toggleOn = visible && !config.toggleText.empty();
    const bool menuOn = visible && !config.menuOptions.empty();
    const bool alert = config.tone == StatusTone::Error || config.tone == StatusTone::Warning;
    const F32 pad = std::round(Px(ctx, Spacing::Small));
    const F32 gap = std::round(Px(ctx, Spacing::XSmall));
    const F32 inset = std::round(Px(ctx, kControlInset));
    const F32 dot = std::round(Px(ctx, kDotDiameter));
    const F32 fontSize = config.fontSize * Typography::ChromeScale;
    const F32 iconSize = std::round(fontSize);
    const auto statusColor = StatusColor(ctx, config.tone);
    const bool toggleActive = impl.toggleHovered || config.toggleExpanded;
    const bool menuActive = impl.menuHovered || impl.menuOpen;
    const auto toggleColor = ctx.color(toggleActive ? "text_primary" : "tile_header_text");
    const auto menuColor = ctx.color(menuActive ? "text_primary" : "tile_header_text");
    const auto width = [&](const std::string& text) {
        return std::ceil(impl.textMetrics.measure(Typography::DisplayFont, text, fontSize));
    };

    const F32 messageLeft = bar.x + pad + iconSize + gap;
    const F32 reserve = statusTextOn
                            ? messageLeft - bar.x + std::min(width(config.status), Px(ctx, kMessageReserve)) + gap
                            : 0.0f;
    const F32 compact = iconSize + 2.0f * pad;
    const F32 room = bar.width - reserve - (toggleOn ? compact : 0.0f) - (menuOn ? compact : 0.0f);
    const F32 toggleTextWidth = toggleOn ? width(config.toggleText) : 0.0f;
    const F32 menuTextWidth = menuOn ? width(config.menuText) : 0.0f;
    const bool toggleLabel = toggleOn && toggleTextWidth + gap <= room;
    const F32 toggleCaption = toggleLabel ? toggleTextWidth + gap : 0.0f;
    const bool menuLabel = menuOn && !config.menuText.empty() && toggleCaption + menuTextWidth + gap <= room;
    const F32 toggleWidth = toggleOn ? compact + toggleCaption : 0.0f;
    const F32 menuWidth = menuOn ? compact + (menuLabel ? menuTextWidth + gap : 0.0f) : 0.0f;
    const F32 controlsLeft = bar.right() - menuWidth - toggleWidth;
    impl.menuRect = menuOn ? Rect{bar.right() - menuWidth, bar.y, menuWidth, bar.height} : Rect{};
    impl.toggleRect = toggleOn ? Rect{controlsLeft, bar.y, toggleWidth, bar.height} : Rect{};
    const auto& toggle = impl.toggleRect;
    const auto& menu = impl.menuRect;
    const bool showMarker = statusTextOn && controlsLeft >= messageLeft;

    impl.bar.update({
        .instances = {
            {.rect = bar, .visible = visible, .backgroundColor = ctx.color("card"),
             .corners = Box::BottomLeft | Box::BottomRight},
            {.rect = {bar.x, std::round(bar.y), bar.width, Hairline(ctx)},
             .visible = visible, .backgroundColor = ctx.color("tile_border"), .corners = 0},
        },
        .cornerRadius = config.cornerRadius,
    });
    impl.controls.update({
        .instances = {
            {.rect = Snap(Inset(toggle, inset)), .visible = toggleOn && toggleActive,
             .backgroundColor = ctx.color(config.toggleExpanded ? "tile_button_active_bg" : "chrome_button_hover")},
            {.rect = Snap(Inset(menu, inset)), .visible = menuOn && menuActive,
             .backgroundColor = ctx.color("chrome_button_hover")},
        },
        .clip = bar,
        .cornerRadius = Px(ctx, kControlRounding),
    });
    impl.dot.update({
        .instances = {{
            .rect = {std::round(bar.x + pad + (iconSize - dot) * 0.5f),
                     std::round(bar.y + (bar.height - dot) * 0.5f), dot, dot},
            .visible = showMarker && !alert,
            .backgroundColor = statusColor,
        }},
        .clip = bar,
        .cornerRadius = dot * 0.5f,
    });

    const F32 messageWidth = std::max(0.0f, controlsLeft - messageLeft - (toggleOn || menuOn ? gap : pad));
    auto message = impl.textMetrics.ellipsize(Typography::DisplayFont, config.status, fontSize, messageWidth);
    const bool messageFits = messageWidth > 0.0f && width(message) <= messageWidth;
    impl.labels.update({
        .instances = {
            {.rect = {messageLeft, bar.y, messageWidth, bar.height},
             .str = std::move(message),
             .visible = statusTextOn && messageFits,
             .color = alert ? statusColor : ctx.color("tile_header_text"),
             .fontSize = fontSize,
             .alignment = {0, 1}},
            {.rect = {toggle.x + pad, bar.y, toggleTextWidth, bar.height},
             .str = config.toggleText,
             .visible = toggleLabel,
             .color = toggleColor,
             .fontSize = fontSize,
             .alignment = {0, 1}},
            {.rect = {menu.x + pad, bar.y, menuTextWidth, bar.height},
             .str = config.menuText,
             .visible = menuLabel,
             .color = menuColor,
             .fontSize = fontSize,
             .alignment = {0, 1}},
        },
        .clip = bar,
        .fontName = Typography::DisplayFont,
    });
    const auto toggleIcon = config.toggleExpanded ? ICON_LC_CHEVRON_DOWN : ICON_LC_CHEVRON_UP;
    const auto menuIcon = impl.menuOpen ? ICON_LC_CHEVRON_DOWN : ICON_LC_CHEVRON_UP;
    impl.icons.update({
        .instances = {
            {.rect = {bar.x + pad, bar.y, iconSize, bar.height},
             .str = config.tone == StatusTone::Error ? ICON_LC_CIRCLE_ALERT : ICON_LC_TRIANGLE_ALERT,
             .visible = showMarker && alert,
             .color = statusColor,
             .fontSize = iconSize,
             .alignment = {1, 1}},
            {.rect = {toggle.right() - pad - iconSize, bar.y, iconSize, bar.height},
             .str = toggleLabel ? toggleIcon : ICON_LC_SQUARE_TERMINAL,
             .visible = toggleOn,
             .color = toggleColor,
             .fontSize = iconSize,
             .alignment = {1, 1}},
            {.rect = {menu.right() - pad - iconSize, bar.y, iconSize, bar.height},
             .str = menuLabel ? menuIcon : ICON_LC_LAYOUT_TEMPLATE,
             .visible = menuOn,
             .color = menuColor,
             .fontSize = iconSize,
             .alignment = {1, 1}},
        },
        .clip = bar,
        .fontName = Typography::IconFont,
        .maxCharacters = 4,
    });

    layoutChild(ctx, impl.bar, bar);
    layoutChild(ctx, impl.controls, bar);
    layoutChild(ctx, impl.dot, bar);
    layoutChild(ctx, impl.labels, bar);
    layoutChild(ctx, impl.icons, bar);
    const auto anchor = menuOn && impl.menuOpen ? std::optional{menu} : std::nullopt;
    if (impl.menuAnchor != anchor) {
        impl.menuAnchor = anchor;
        impl.menu.update({
            .entries = impl.menuEntries(),
            .open = anchor.has_value(),
            .placement = PopupPlacement::AboveEnd,
            .atCursor = false,
            .passthrough = anchor,
            .onClose = [this]() {
                this->impl->menuOpen = false;
                invalidate(Dirty::Layout);
            },
        });
    }
    layoutChild(ctx, impl.menu, menu);
}

std::optional<SurfaceCursor> StatusBar::cursorAt(const Extent2D<F32>& point) const {
    const auto& impl = *this->impl;
    if (frame().contains(point.x, point.y) &&
        (impl.menuRect.contains(point.x, point.y) || (impl.config.onToggle && impl.toggleRect.contains(point.x, point.y)))) {
        return SurfaceCursor::Hand;
    }
    return std::nullopt;
}

bool StatusBar::mouseEvent(const MouseEvent& event) {
    const auto& point = event.position;
    const bool inside = frame().contains(point.x, point.y);
    const bool overMenu = inside && impl->menuRect.contains(point.x, point.y);
    const bool overToggle = inside && impl->config.onToggle && impl->toggleRect.contains(point.x, point.y);
    if (event.type == MouseEventType::Move || event.type == MouseEventType::Leave || event.type == MouseEventType::Cancel) {
        const bool menuHovered = event.type == MouseEventType::Move && overMenu;
        const bool toggleHovered = event.type == MouseEventType::Move && overToggle;
        if (menuHovered != impl->menuHovered || toggleHovered != impl->toggleHovered) {
            impl->menuHovered = menuHovered;
            impl->toggleHovered = toggleHovered;
            invalidate(Dirty::Layout);
        }
    }
    if (event.type != MouseEventType::Click || event.button != MouseButton::Left || !inside) {
        return false;
    }
    if (overMenu) {
        impl->menuOpen = !impl->menuOpen;
        invalidate(Dirty::Layout);
        return true;
    }
    if (overToggle) {
        impl->config.onToggle();
        return true;
    }
    return false;
}

}  // namespace Jetstream::Sakura
