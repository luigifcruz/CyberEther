#include <jetstream/render/sakura/components/status_bar.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/menu.hh>

#include "../context.hh"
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

constexpr F32 kHeight = 24.0f;
constexpr F32 kTextHorizontalPadding = 8.0f;
constexpr F32 kDotDiameter = 6.0f;
constexpr F32 kToggleInset = 4.0f;
constexpr F32 kToggleGap = 6.0f;
constexpr F32 kCaretRows = 4.0f;
constexpr F32 kMenuTextAlpha = 0.8f;

ColorRGBA<F32> BarColor(const Context& ctx, const StatusTone tone) {
    switch (tone) {
        case StatusTone::Success: return ctx.color("editor_status_success");
        case StatusTone::Warning: return ctx.color("editor_status_warning");
        case StatusTone::Error: return ctx.color("editor_status_error");
        case StatusTone::Info: break;
    }
    return ctx.color("editor_status_info");
}

ColorRGBA<F32> TextColor(const Context& ctx, const StatusTone tone) {
    switch (tone) {
        case StatusTone::Success: return ctx.color("editor_status_success_text");
        case StatusTone::Warning: return ctx.color("editor_status_warning_text");
        case StatusTone::Error: return ctx.color("editor_status_error_text");
        case StatusTone::Info: break;
    }
    return ctx.color("editor_status_info_text");
}

ColorRGBA<F32> SeparatorColor(const Context& ctx, const StatusTone tone) {
    switch (tone) {
        case StatusTone::Success: return ctx.color("editor_status_success_separator");
        case StatusTone::Warning: return ctx.color("editor_status_warning_separator");
        case StatusTone::Error: return ctx.color("editor_status_error_separator");
        case StatusTone::Info: break;
    }
    return ctx.color("editor_status_info_separator");
}

}  // namespace

struct StatusBar::Impl {
    Config config;

    Box bar;
    Box pill;
    Box dot;
    Box caret;
    Label labels;
    Menu menu;

    TextMetrics textMetrics;
    Rect toggleRect;
    Rect menuRect;
    std::optional<Rect> menuAnchor;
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
    return {FillLength(available.x), FitLength(std::max(kHeight, kHeight * ctx.pixelRatio), available.y)};
}

StatusBar::StatusBar() {
    this->impl = std::make_unique<Impl>();
    addChild(this->impl->bar);
    addChild(this->impl->pill);
    addChild(this->impl->dot);
    addChild(this->impl->caret);
    addChild(this->impl->labels);
    addChild(this->impl->menu);
}

StatusBar::~StatusBar() = default;

void StatusBar::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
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
    const F32 ratio = std::max(0.1f, ctx.pixelRatio);
    const bool visible = !bar.empty();
    const bool statusTextOn = visible && !config.status.empty();
    const bool toggleOn = visible && !config.toggleText.empty();
    const bool menuOn = visible && !config.menuOptions.empty();
    const bool idle = !statusTextOn && !toggleOn;

    const F32 pad = kTextHorizontalPadding * ratio;
    const F32 gap = kToggleGap * ratio;
    const F32 inset = kToggleInset * ratio;
    const F32 outline = Hairline(ctx);
    const F32 dot = std::max(2.0f, std::round(kDotDiameter * ratio));
    const F32 caretRows = std::max(2.0f, std::round(kCaretRows * ratio));
    const F32 caretWidth = 2.0f * caretRows - 1.0f;
    const F32 fontSize = config.fontSize * Typography::ChromeScale;
    const auto textColor = TextColor(ctx, config.tone);
    const auto barColor = idle ? ctx.color("card") : BarColor(ctx, config.tone);
    const auto separatorColor = idle ? ctx.color("editor_gutter_separator") : SeparatorColor(ctx, config.tone);

    const bool menuActive = impl.menuHovered || impl.menuOpen;
    const auto menuColor = idle ? ctx.color(menuActive ? "text_primary" : "text_secondary")
                                : WithAlpha(textColor, menuActive ? 1.0f : kMenuTextAlpha);
    const auto controlWidth = [&](const std::string& text) {
        const F32 textWidth = impl.textMetrics.measure(Typography::MonoFont, text, fontSize);
        return std::round(textWidth + gap + caretWidth + 2.0f * pad);
    };
    const F32 toggleWidth = toggleOn ? controlWidth(config.toggleText) : 0.0f;
    const F32 messageLeft = bar.x + pad + dot + gap;
    F32 messageRight = bar.right() - pad;
    impl.menuRect = {};
    bool menuLabel = false;
    if (menuOn) {
        const F32 width = controlWidth(config.menuText);
        const F32 left = statusTextOn ? messageLeft : bar.x;
        menuLabel = width + toggleWidth + gap <= bar.right() - left;
        const F32 menuWidth = menuLabel ? width : caretWidth + 2.0f * pad;
        impl.menuRect = {bar.right() - menuWidth, bar.y, menuWidth, bar.height};
        messageRight = impl.menuRect.x - gap;
    }
    impl.toggleRect = {};
    if (toggleOn) {
        impl.toggleRect = {std::round(messageRight - toggleWidth),
                           std::round(bar.y + inset),
                           toggleWidth,
                           std::max(0.0f, std::round(bar.height - 2.0f * inset))};
        messageRight = impl.toggleRect.x - gap;
    }
    const auto& toggle = impl.toggleRect;
    const auto& menu = impl.menuRect;

    impl.bar.update({
        .instances = {
            {.rect = bar, .visible = visible, .backgroundColor = barColor,
             .corners = Box::BottomLeft | Box::BottomRight},
            {.rect = {bar.x, std::floor(bar.y), bar.width, outline},
             .visible = visible, .backgroundColor = separatorColor,
             .corners = Box::BottomLeft | Box::BottomRight},
        },
        .cornerRadius = config.cornerRadius,
    });
    impl.dot.update({
        .instances = {{
            .rect = {std::round(bar.x + pad), std::round(bar.y + (bar.height - dot) * 0.5f), dot, dot},
            .visible = statusTextOn && messageRight >= messageLeft,
            .backgroundColor = textColor,
        }},
        .cornerRadius = dot * 0.5f,
    });
    impl.pill.update({
        .instances = {{
            .rect = toggle,
            .visible = toggleOn,
            .backgroundColor = separatorColor,
        }},
        .cornerRadius = toggle.height * 0.5f,
    });

    std::vector<Box::Instance> caretInstances;
    const auto addCaret = [&](const Rect& rect, bool expanded, ColorRGBA<F32> color) {
        if (rect.empty()) {
            return;
        }
        const F32 x = std::round(rect.right() - pad - caretWidth);
        const F32 y = std::round(rect.y + (rect.height - caretRows) * 0.5f);
        for (F32 row = 0.0f; row < caretRows; row += 1.0f) {
            const F32 step = expanded ? caretRows - 1.0f - row : row;
            const F32 width = 2.0f * step + 1.0f;
            caretInstances.push_back({
                .rect = {x + (caretWidth - width) * 0.5f, y + row, width, 1.0f},
                .backgroundColor = color,
            });
        }
    };
    addCaret(toggle, config.toggleExpanded, textColor);
    addCaret(menu, impl.menuOpen, menuColor);
    impl.caret.update({
        .instances = std::move(caretInstances),
    });

    const F32 messageWidth = std::max(0.0f, messageRight - messageLeft);
    std::string message = impl.textMetrics.ellipsize(Typography::MonoFont, config.status, fontSize, messageWidth);
    const bool messageFits = impl.textMetrics.measure(Typography::MonoFont, message, fontSize) <= messageWidth;
    const auto labelRect = [&](const Rect& rect) {
        return Rect{rect.x + pad, rect.y, std::max(0.0f, rect.width - 2.0f * pad - gap - caretWidth), rect.height};
    };
    impl.labels.update({
        .instances = {
            {.rect = {messageLeft, bar.y, messageWidth, bar.height},
             .str = std::move(message),
             .visible = statusTextOn && messageFits,
             .color = textColor,
             .fontSize = fontSize,
             .alignment = {0, 1}},
            {.rect = labelRect(toggle),
             .str = config.toggleText,
             .visible = toggleOn,
             .color = textColor,
             .fontSize = fontSize,
             .alignment = {0, 1}},
            {.rect = labelRect(menu),
             .str = config.menuText,
             .visible = menuLabel,
             .color = menuColor,
             .fontSize = fontSize,
             .alignment = {0, 1}},
        },
        .fontName = Typography::MonoFont,
    });

    layoutChild(ctx, impl.bar, bar);
    layoutChild(ctx, impl.pill, bar);
    layoutChild(ctx, impl.dot, bar);
    layoutChild(ctx, impl.caret, bar);
    layoutChild(ctx, impl.labels, bar);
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
    if (event.type == MouseEventType::Move || event.type == MouseEventType::Leave || event.type == MouseEventType::Cancel) {
        const bool hovered = event.type == MouseEventType::Move && overMenu;
        if (hovered != impl->menuHovered) {
            impl->menuHovered = hovered;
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
    if (impl->config.onToggle && impl->toggleRect.contains(point.x, point.y)) {
        impl->config.onToggle();
        return true;
    }
    return false;
}

}  // namespace Jetstream::Sakura
