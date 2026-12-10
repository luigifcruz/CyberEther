#include <jetstream/render/sakura/components/node/tuner.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/tools/icons_lucide.hh>

#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"
#include "pointer.hh"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kPaddingX = kNodeFramePadX;
constexpr F32 kPaddingTop = 3.0f;
constexpr F32 kPaddingBottom = 6.0f;
constexpr F32 kDigitScale = 2.0f;
constexpr F32 kWellHeightScale = 1.6f;
constexpr F32 kButtonWidth = 30.0f;
constexpr F32 kButtonGap = 4.0f;
constexpr F32 kWellPadX = 8.0f;
constexpr F32 kUnitGap = 6.0f;
constexpr F32 kUnitScale = 1.3f;
constexpr F32 kIconScale = 0.88f;
constexpr F32 kLeadingAlpha = 0.3f;
constexpr F32 kUnderlineHeight = 2.0f;
constexpr F32 kUnderlineGap = 5.0f;
constexpr F32 kPreciseScrollStep = 12.0f;
constexpr F32 kCellHeightScale = 1.2f;
constexpr F64 kStepTolerance = 1e-6;
constexpr F64 kHzPerMHz = 1.0e6;
constexpr I32 kMinIntegerDigits = 4;
constexpr I32 kCompactIntegerDigits = 3;
constexpr I32 kFractionDigits = 6;

struct Glyph {
    char character = ' ';
    std::optional<I32> place;
};

std::vector<Glyph> FormatFrequency(const F64 hz, const I32 minIntegerDigits) {
    const auto total = static_cast<U64>(std::llround(std::max(0.0, hz)));
    const U64 megahertz = total / static_cast<U64>(kHzPerMHz);
    const U64 fraction = total % static_cast<U64>(kHzPerMHz);
    const std::string integer = jst::fmt::format("{:0{}}", megahertz, minIntegerDigits);
    const std::string decimals = jst::fmt::format("{:0{}}", fraction, kFractionDigits);

    std::vector<Glyph> glyphs;
    const I32 integerDigits = static_cast<I32>(integer.size());
    for (I32 i = 0; i < integerDigits; ++i) {
        glyphs.push_back({integer[static_cast<U64>(i)], kFractionDigits + integerDigits - 1 - i});
    }
    glyphs.push_back({'.', std::nullopt});
    for (I32 i = 0; i < kFractionDigits; ++i) {
        if (i == kFractionDigits / 2) {
            glyphs.push_back({' ', std::nullopt});
        }
        glyphs.push_back({decimals[static_cast<U64>(i)], kFractionDigits - 1 - i});
    }
    return glyphs;
}

std::optional<I32> StepPlace(const std::optional<F64>& step) {
    if (!step || !std::isfinite(*step) || *step < 1.0) {
        return std::nullopt;
    }
    const F64 place = std::round(std::log10(*step));
    if (std::abs(std::pow(10.0, place) - *step) > kStepTolerance * *step) {
        return std::nullopt;
    }
    return static_cast<I32>(place);
}

}  // namespace

struct NodeTuner::Impl {
    struct Cell {
        Rect rect;
        I32 place = 0;
    };

    Config config;
    Box card;
    Box buttons;
    Box well;
    Box rims;
    Box hover;
    Box underline;
    Label digits;
    Label unit;
    Label icons;
    TextMetrics metrics;
    Pointer pointer;
    Pressable minus;
    Pressable plus;
    std::vector<Cell> cells;
    Rect wellRect;
    Rect minusRect;
    Rect plusRect;
    std::optional<F64> emitted;
    std::optional<F64> emittedStep;
    std::optional<F64> focusedStep;
    std::optional<F64> draft;
    F32 scrollAccumulator = 0.0f;
    std::optional<I32> scrollPlace;
    std::optional<I32> hoveredPlace;
    std::optional<I32> cursor;
    I32 maxPlace = 0;

    F64 value() const {
        if (draft) {
            return *draft;
        }
        return emitted.value_or(config.value);
    }

    void adjust(NodeTuner& self, const F64 next) {
        if (!cursor) {
            change(self, next);
            return;
        }
        draft = std::max(0.0, std::round(next));
        self.invalidate(Dirty::Layout);
    }

    std::optional<F64> step() const {
        if (focusedStep) {
            return focusedStep;
        }
        return emittedStep ? emittedStep : config.step;
    }

    void change(NodeTuner& self, const F64 next) {
        const F64 clamped = std::max(0.0, std::round(next));
        if (clamped == value()) {
            return;
        }
        emitted = clamped;
        self.invalidate(Dirty::Layout);
        if (config.onChange) {
            config.onChange(clamped);
        }
    }

    void select(NodeTuner& self, const I32 place) {
        const F64 next = std::pow(10.0, place);
        if (StepPlace(step()) == place) {
            return;
        }
        self.invalidate(Dirty::Layout);
        if (self.hasFocus()) {
            focusedStep = next;
            return;
        }
        emittedStep = next;
        if (config.onStepChange) {
            config.onStepChange(next);
        }
    }

    std::optional<I32> placeAt(const Extent2D<F32>& point) const {
        for (const auto& cell : cells) {
            if (cell.rect.contains(point.x, point.y)) {
                return cell.place;
            }
        }
        return std::nullopt;
    }

    void moveCursor(NodeTuner& self, const I32 place) {
        cursor = std::clamp(place, 0, maxPlace);
        select(self, *cursor);
        self.invalidate(Dirty::Layout);
    }

    void typeDigit(NodeTuner& self, const I32 digit) {
        if (!cursor) {
            return;
        }
        const F64 base = std::max(0.0, std::round(value()));
        const F64 scale = std::pow(10.0, *cursor);
        const F64 current = std::fmod(std::floor(base / scale), 10.0);
        adjust(self, base + (static_cast<F64>(digit) - current) * scale);
        moveCursor(self, *cursor - 1);
    }
};

NodeTuner::NodeTuner() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->buttons, &impl->well, &impl->rims, &impl->hover, &impl->underline, &impl->digits,
             &impl->unit, &impl->icons}) {
        addChild(*child);
    }
}

NodeTuner::~NodeTuner() = default;

void NodeTuner::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    if (config.id != impl->config.id) {
        impl->cursor.reset();
        impl->scrollAccumulator = 0.0f;
    }
    impl->config = std::move(config);
    if (impl->emitted || impl->emittedStep) {
        invalidate(Dirty::Layout);
    }
    impl->emitted.reset();
    impl->emittedStep.reset();
}

Extent2D<F32> NodeTuner::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 well = std::round(Px(ctx, NodeFontOf(ctx) * kDigitScale * kWellHeightScale));
    const F32 height = Px(ctx, kPaddingTop + kPaddingBottom) + well;
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodeTuner::layout(const Context& ctx) {
    const Rect bounds = frame();
    const bool visible = !bounds.empty();
    impl->metrics.setWindow(ctx.render);

    const F32 rounding = Px(ctx, kFrameRounding);
    const F32 borderWidth = Px(ctx, 1.0f);
    const F32 innerX = bounds.x + Px(ctx, kPaddingX);
    const F32 innerRight = bounds.right() - Px(ctx, kPaddingX);
    const F32 wellHeight = std::round(Px(ctx, NodeFontOf(ctx) * kDigitScale * kWellHeightScale));
    const F32 top = bounds.y + Px(ctx, kPaddingTop);
    const F32 buttonWidth = std::round(Px(ctx, kButtonWidth));
    const F32 buttonGap = std::round(Px(ctx, kButtonGap));
    const ColorRGBA<F32> primary = ctx.color("text_primary");
    const ColorRGBA<F32> secondary = ctx.color("text_secondary");

    const F32 wellPad = std::round(Px(ctx, kWellPadX));
    const F32 floorSize = std::round(Px(ctx, NodeFontOf(ctx)));
    const F32 floorCell = std::round(impl->metrics.measure(Typography::MonoFont, "0", floorSize));
    const F32 compactWidth = floorCell * static_cast<F32>(FormatFrequency(impl->value(), kCompactIntegerDigits).size()) + 2.0f * wellPad;
    const bool showButtons = innerRight - innerX - 2.0f * (buttonWidth + buttonGap) >= compactWidth;
    if (showButtons) {
        impl->minusRect = Snap({innerX, top, buttonWidth, wellHeight});
        impl->plusRect = Snap({innerRight - buttonWidth, top, buttonWidth, wellHeight});
        impl->wellRect = Snap({impl->minusRect.right() + buttonGap, top,
                               std::max(0.0f, impl->plusRect.x - buttonGap - impl->minusRect.right() - buttonGap), wellHeight});
    } else {
        impl->minusRect = {};
        impl->plusRect = {};
        impl->wellRect = Snap({innerX, top, std::max(0.0f, innerRight - innerX), wellHeight});
    }
    const Rect& well = impl->wellRect;
    const bool wellVisible = visible && !well.empty();

    impl->card.update({
        .instances = {{.rect = Snap(bounds), .visible = visible, .backgroundColor = ctx.color("card")}},
        .clip = bounds,
        .cornerRadius = rounding,
    });

    const bool minusHovered = impl->pointer.inside(impl->minusRect);
    const bool plusHovered = impl->pointer.inside(impl->plusRect);
    const auto buttonFill = [&](const bool hovered, const bool pressed) {
        return ctx.color(pressed ? "pill_active_bg" : (hovered ? "pill_hover_bg" : "node_background"));
    };
    impl->buttons.update({
        .instances = {
            {.rect = impl->minusRect, .visible = visible && showButtons, .backgroundColor = buttonFill(minusHovered, impl->minus.pressed)},
            {.rect = impl->plusRect, .visible = visible && showButtons, .backgroundColor = buttonFill(plusHovered, impl->plus.pressed)},
        },
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
        .topLit = true,
    });
    impl->well.update({
        .instances = {{.rect = well, .visible = wellVisible, .backgroundColor = ctx.color("node_background")}},
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
        .topLit = true,
    });
    impl->rims.update({
        .instances = {
            {.rect = impl->minusRect, .visible = visible && showButtons, .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}},
            {.rect = impl->plusRect, .visible = visible && showButtons, .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}},
            {.rect = well, .visible = wellVisible, .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}},
        },
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(ctx.color("button_outline"), kNodeRimFloorAlpha),
        .strokeFringe = true,
    });

    const F32 unitSize = std::round(Px(ctx, NodeFontOf(ctx) * kUnitScale));
    const F32 unitWidth = std::round(impl->metrics.measure(Typography::MonoFont, "MHz", unitSize));
    const F32 span = well.width - 2.0f * wellPad;
    const F32 unitSpan = unitWidth + Px(ctx, kUnitGap);
    F32 digitSize = std::round(Px(ctx, NodeFontOf(ctx) * kDigitScale));
    const F32 naturalCell = impl->metrics.measure(Typography::MonoFont, "0", digitSize);
    const auto naturalWidth = [&](const std::vector<Glyph>& glyphs) {
        return naturalCell * static_cast<F32>(glyphs.size());
    };
    auto glyphs = FormatFrequency(impl->value(), kMinIntegerDigits);
    bool showUnit = true;
    if (naturalWidth(glyphs) > span - unitSpan) {
        glyphs = FormatFrequency(impl->value(), kCompactIntegerDigits);
        showUnit = naturalWidth(glyphs) <= span - unitSpan;
    }
    const F32 room = std::max(0.0f, showUnit ? span - unitSpan : span);
    if (naturalWidth(glyphs) > room && naturalWidth(glyphs) > 0.0f) {
        digitSize = std::max(floorSize, std::floor(digitSize * room / naturalWidth(glyphs)));
    }
    F32 cellWidth = std::round(impl->metrics.measure(Typography::MonoFont, "0", digitSize));
    while (digitSize > floorSize && cellWidth * static_cast<F32>(glyphs.size()) > room) {
        digitSize -= 1.0f;
        cellWidth = std::round(impl->metrics.measure(Typography::MonoFont, "0", digitSize));
    }
    const F32 cellHeight = std::round(digitSize * kCellHeightScale);
    const F32 cellY = std::round(well.y + (well.height - cellHeight) * 0.5f);

    impl->cells.clear();
    std::vector<Label::Instance> digitInstances;
    bool leading = true;
    F32 x = well.x + wellPad;
    for (const auto& glyph : glyphs) {
        const Rect cell = Snap({x, cellY, cellWidth, cellHeight});
        if (glyph.place && (glyph.character != '0' || *glyph.place == kFractionDigits)) {
            leading = false;
        }
        const bool dim = leading && glyph.place.has_value();
        digitInstances.push_back({.rect = cell, .str = std::string(1, glyph.character), .visible = wellVisible,
                                  .color = dim ? WithAlpha(secondary, kLeadingAlpha) : primary, .fontSize = digitSize,
                                  .alignment = {1, 1}});
        if (glyph.place) {
            impl->cells.push_back({.rect = Intersect(cell, well), .place = *glyph.place});
        }
        x += cellWidth;
    }

    if (!impl->cells.empty()) {
        impl->maxPlace = std::max(impl->cells.front().place, kFractionDigits + kMinIntegerDigits - 1);
    }
    const auto hoveredPlace = impl->hoveredPlace;
    const auto selectedPlace = StepPlace(impl->step());
    Rect hoverRect;
    Rect selectedRect;
    for (const auto& cell : impl->cells) {
        if (hoveredPlace && cell.place == *hoveredPlace) {
            hoverRect = cell.rect;
        }
        if (selectedPlace && cell.place == *selectedPlace) {
            selectedRect = cell.rect;
        }
    }
    impl->hover.update({
        .instances = {{.rect = hoverRect, .visible = wellVisible && hoveredPlace.has_value(),
                       .backgroundColor = ctx.color("frame_bg_hovered")}},
        .clip = well,
        .cornerRadius = rounding,
    });
    const F32 underlineHeight = std::max(1.0f, std::round(Px(ctx, kUnderlineHeight)));
    impl->underline.update({
        .instances = {{.rect = Snap({selectedRect.x, well.bottom() - std::round(Px(ctx, kUnderlineGap)) - underlineHeight,
                                     selectedRect.width, underlineHeight}),
                       .visible = wellVisible && !selectedRect.empty(),
                       .backgroundColor = hasFocus() ? primary : secondary}},
        .clip = well,
        .cornerRadius = underlineHeight * 0.5f,
    });
    impl->digits.update({
        .instances = std::move(digitInstances),
        .clip = well,
        .fontName = Typography::MonoFont,
        .maxCharacters = 32,
    });
    impl->unit.update({
        .instances = {{.rect = {well.right() - wellPad - unitWidth, well.y, unitWidth, well.height}, .str = "MHz",
                       .visible = wellVisible && showUnit, .color = secondary, .fontSize = unitSize,
                       .alignment = {2, 1}}},
        .clip = well,
        .fontName = Typography::MonoFont,
        .maxCharacters = 8,
    });
    const F32 iconSize = Px(ctx, NodeFontOf(ctx)) * kIconScale;
    impl->icons.update({
        .instances = {
            {.rect = impl->minusRect, .str = ICON_LC_MINUS, .visible = visible && showButtons, .color = minusHovered ? primary : secondary,
             .fontSize = iconSize, .alignment = {1, 1}},
            {.rect = impl->plusRect, .str = ICON_LC_PLUS, .visible = visible && showButtons, .color = plusHovered ? primary : secondary,
             .fontSize = iconSize, .alignment = {1, 1}},
        },
        .clip = bounds,
        .fontName = Typography::IconFont,
        .maxCharacters = 8,
    });

    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->buttons, &impl->well, &impl->rims, &impl->hover, &impl->underline, &impl->digits,
             &impl->unit, &impl->icons}) {
        layoutChild(ctx, *child, bounds);
    }
}

std::optional<SurfaceCursor> NodeTuner::cursorAt(const Extent2D<F32>& point) const {
    if (!Intersect(frame(), clip()).contains(point.x, point.y)) {
        return std::nullopt;
    }
    if (impl->wellRect.contains(point.x, point.y)) {
        return SurfaceCursor::TextInput;
    }
    if (impl->minusRect.contains(point.x, point.y) || impl->plusRect.contains(point.x, point.y)) {
        return SurfaceCursor::Hand;
    }
    return std::nullopt;
}

bool NodeTuner::mouseEvent(const MouseEvent& event) {
    const Rect area = Intersect(frame(), clip());
    bool changed = impl->pointer.track(event, area, {impl->wellRect, impl->minusRect, impl->plusRect});
    const bool inside = area.contains(event.position.x, event.position.y);
    bool handled = false;

    switch (event.type) {
        case MouseEventType::Move: {
            const auto place = inside ? impl->placeAt(event.position) : std::nullopt;
            if (place != impl->hoveredPlace) {
                impl->hoveredPlace = place;
                changed = true;
            }
            break;
        }
        case MouseEventType::Scroll: {
            const auto place = !inside ? std::nullopt : impl->placeAt(event.position);
            if (!place || event.scroll.y == 0.0f) {
                break;
            }
            if (impl->scrollPlace != place) {
                impl->scrollAccumulator = 0.0f;
                impl->scrollPlace = place;
            }
            if (impl->cursor) {
                impl->moveCursor(*this, *place);
            } else {
                impl->select(*this, *place);
            }
            impl->scrollAccumulator += event.scroll.y;
            const F32 threshold = event.precise ? kPreciseScrollStep : 1.0f;
            while (std::abs(impl->scrollAccumulator) >= threshold) {
                const F64 direction = impl->scrollAccumulator > 0.0f ? 1.0 : -1.0;
                impl->scrollAccumulator -= static_cast<F32>(direction) * threshold;
                impl->adjust(*this, impl->value() + direction * std::pow(10.0, *place));
            }
            handled = true;
            break;
        }
        case MouseEventType::Click:
            if (event.button != MouseButton::Left || !inside) {
                break;
            }
            if (impl->wellRect.contains(event.position.x, event.position.y)) {
                const auto place = impl->placeAt(event.position);
                const auto fallback = StepPlace(impl->step()).value_or(kFractionDigits);
                if (requestFocus()) {
                    impl->moveCursor(*this, place.value_or(fallback));
                }
                handled = true;
                changed = true;
                break;
            }
            handled = impl->minus.click(event, impl->minusRect) || impl->plus.click(event, impl->plusRect);
            if (handled && hasFocus()) {
                releaseFocus();
            }
            changed = changed || handled;
            break;
        case MouseEventType::Leave:
        case MouseEventType::Cancel:
            changed = changed || impl->minus.pressed || impl->plus.pressed || impl->hoveredPlace.has_value();
            impl->minus.release(event, impl->minusRect);
            impl->plus.release(event, impl->plusRect);
            impl->hoveredPlace.reset();
            impl->scrollAccumulator = 0.0f;
            break;
        case MouseEventType::Release: {
            const F64 step = impl->step().value_or(0.0);
            if (impl->minus.release(event, impl->minusRect)) {
                impl->change(*this, impl->value() - step);
                handled = true;
            } else if (impl->plus.release(event, impl->plusRect)) {
                impl->change(*this, impl->value() + step);
                handled = true;
            }
            changed = changed || handled;
            break;
        }
        default:
            break;
    }

    if (changed) {
        invalidate(Dirty::Layout);
    }
    return handled;
}

bool NodeTuner::keyEvent(const KeyEvent& event) {
    if (event.type != KeyEventType::Press || !impl->cursor) {
        return false;
    }
    const I32 place = *impl->cursor;
    switch (event.key) {
        case KeyCode::LeftArrow:
        case KeyCode::Backspace:
            impl->moveCursor(*this, place + 1);
            return true;
        case KeyCode::RightArrow:
            impl->moveCursor(*this, place - 1);
            return true;
        case KeyCode::UpArrow:
            impl->adjust(*this, impl->value() + std::pow(10.0, place));
            return true;
        case KeyCode::DownArrow:
            impl->adjust(*this, impl->value() - std::pow(10.0, place));
            return true;
        case KeyCode::Escape:
            impl->draft.reset();
            impl->focusedStep.reset();
            releaseFocus();
            return true;
        case KeyCode::Enter:
        case KeyCode::KeypadEnter:
        case KeyCode::Tab:
            releaseFocus();
            return true;
        default:
            return false;
    }
}

bool NodeTuner::textEvent(const TextEvent& event) {
    if (!impl->cursor) {
        return false;
    }
    if (event.codepoint >= U'0' && event.codepoint <= U'9') {
        impl->typeDigit(*this, static_cast<I32>(event.codepoint - U'0'));
        return true;
    }
    if (event.codepoint == U'.' || event.codepoint == U',') {
        impl->moveCursor(*this, kFractionDigits - 1);
        return true;
    }
    return false;
}

void NodeTuner::focusChanged(const bool focused) {
    if (!focused) {
        impl->cursor.reset();
        if (const auto draft = std::exchange(impl->draft, std::nullopt)) {
            impl->change(*this, *draft);
        }
        if (const auto step = std::exchange(impl->focusedStep, std::nullopt)) {
            impl->emittedStep = step;
            if (impl->config.onStepChange && step != impl->config.step) {
                impl->config.onStepChange(*step);
            }
        }
    }
    invalidate(Dirty::Layout);
}

bool NodeTuner::editsText() const {
    return true;
}

}  // namespace Jetstream::Sakura
