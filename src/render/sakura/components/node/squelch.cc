#include <jetstream/render/sakura/components/node/squelch.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/node/level_meter.hh>

#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kPaddingX = kNodeFramePadX;
constexpr F32 kPaddingTop = 3.0f;
constexpr F32 kPaddingBottom = 6.0f;
constexpr F32 kRowGap = 6.0f;
constexpr F32 kRowHeight = 22.0f;
constexpr F32 kPillPadX = 8.0f;
constexpr F32 kTextScale = 0.86f;
constexpr F32 kOpenFillAlpha = 0.12f;
constexpr F32 kOpenBorderAlpha = 0.45f;
constexpr F32 kFloorDb = -60.0f;
constexpr F32 kCeilingDb = 20.0f;

}  // namespace

struct NodeSquelch::Impl {
    Config config;
    Box card;
    NodeLevelMeter meter;
    Box pills;
    Box openPill;
    Label status;
    Label value;
    TextMetrics metrics;
    Rect meterRect;
    bool dragging = false;
    std::optional<F32> dragThreshold;

    F32 threshold() const {
        return dragThreshold.value_or(config.threshold);
    }

    F32 thresholdAt(const F32 x) const {
        const F32 level = meter.levelAt(x);
        return level <= std::pow(10.0f, kFloorDb / 20.0f) ? 0.0f : level;
    }

    void syncMeter() {
        meter.update({
            .id = config.id + "Meter",
            .channels = 1,
            .levelLeft = config.level,
            .peakLeft = config.level,
            .floorDb = kFloorDb,
            .ceilingDb = kCeilingDb,
            .legendDb = {-40.0f, -20.0f, 0.0f, 20.0f},
            .litColorKey = config.open ? "success_green" : "text_secondary",
            .marker = threshold(),
            .hold = false,
        });
    }

    void setThreshold(NodeSquelch& self, const F32 next) {
        if (!std::isfinite(next) || next == threshold()) {
            return;
        }
        dragThreshold = next;
        syncMeter();
        self.invalidate(Dirty::Layout);
        if (config.onThresholdChange) {
            config.onThresholdChange(next);
        }
    }
};

NodeSquelch::NodeSquelch() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->meter, &impl->pills, &impl->openPill, &impl->status, &impl->value}) {
        addChild(*child);
    }
}

NodeSquelch::~NodeSquelch() = default;

void NodeSquelch::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    if (config.id != impl->config.id) {
        impl->dragging = false;
        impl->dragThreshold.reset();
    }
    impl->config = std::move(config);
    if (!impl->dragging) {
        impl->dragThreshold.reset();
    }
    impl->syncMeter();
}

Extent2D<F32> NodeSquelch::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 inner = std::isfinite(available.x) ? std::max(0.0f, available.x - 2.0f * Px(ctx, kPaddingX)) : available.x;
    const F32 meterHeight = measureChild(impl->meter, ctx, {inner, std::numeric_limits<F32>::infinity()}).y;
    const F32 height = Px(ctx, kPaddingTop + kRowGap + kRowHeight + kPaddingBottom) + meterHeight;
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodeSquelch::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    const bool visible = !bounds.empty();
    impl->metrics.setWindow(ctx.render);

    const F32 rounding = Px(ctx, kFrameRounding);
    const F32 borderWidth = Px(ctx, 1.0f);
    const F32 innerX = bounds.x + Px(ctx, kPaddingX);
    const F32 innerRight = bounds.right() - Px(ctx, kPaddingX);
    const F32 innerWidth = std::max(0.0f, innerRight - innerX);
    const F32 textSize = Px(ctx, NodeFontOf(ctx)) * kTextScale;
    const F32 padX = Px(ctx, kPillPadX);
    const ColorRGBA<F32> green = ctx.color("success_green");

    impl->card.update({
        .instances = {{.rect = Snap(bounds), .visible = visible, .backgroundColor = ctx.color("card")}},
        .clip = bounds,
        .cornerRadius = rounding,
    });

    const F32 meterHeight = measureChild(impl->meter, ctx, {innerWidth, std::numeric_limits<F32>::infinity()}).y;
    impl->meterRect = Snap({innerX, bounds.y + Px(ctx, kPaddingTop), innerWidth, meterHeight});

    const F32 rowHeight = Px(ctx, kRowHeight);
    const F32 rowY = impl->meterRect.bottom() + Px(ctx, kRowGap);
    const std::string statusText = config.open ? "OPEN" : "CLOSED";
    const F32 statusWidth = std::round(impl->metrics.measure(Typography::DisplayFont, "CLOSED", textSize) + 2.0f * padX);
    const Rect statusRect = Snap({innerX, rowY, statusWidth, rowHeight});

    const F32 threshold = impl->threshold();
    const std::string valueText = threshold > 0.0f ? jst::fmt::format("{:.1f} dB", 20.0f * std::log10(threshold))
                                                   : std::string("-inf dB");
    const F32 valueWidth = std::round(impl->metrics.measure(Typography::MonoFont, valueText, textSize) + 2.0f * padX);
    const Rect valueRect = Snap({std::max(statusRect.right(), innerRight - valueWidth), rowY, std::min(valueWidth, innerWidth), rowHeight});

    impl->pills.update({
        .instances = {
            {.rect = statusRect, .visible = visible && !config.open, .backgroundColor = ctx.color("node_background")},
            {.rect = valueRect, .visible = visible, .backgroundColor = ctx.color("node_background")},
        },
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
    });
    impl->openPill.update({
        .instances = {{.rect = statusRect, .visible = visible && config.open,
                       .backgroundColor = BlendOver(ctx.color("node_background"), WithAlpha(green, kOpenFillAlpha))}},
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(green, kOpenBorderAlpha),
        .strokeFringe = true,
    });
    impl->status.update({
        .instances = {{.rect = statusRect, .str = statusText, .visible = visible,
                       .color = config.open ? green : ctx.color("text_secondary"), .fontSize = textSize, .alignment = {1, 1}}},
        .clip = bounds,
        .fontName = Typography::DisplayFont,
        .maxCharacters = 16,
    });
    impl->value.update({
        .instances = {{.rect = valueRect, .str = valueText, .visible = visible,
                       .color = ctx.color("text_primary"), .fontSize = textSize, .alignment = {1, 1}}},
        .clip = bounds,
        .fontName = Typography::MonoFont,
        .maxCharacters = 32,
    });

    layoutChild(ctx, impl->card, bounds);
    layoutChild(ctx, impl->meter, impl->meterRect);
    for (Component* child : std::initializer_list<Component*>{&impl->pills, &impl->openPill, &impl->status, &impl->value}) {
        layoutChild(ctx, *child, bounds);
    }
}

std::optional<SurfaceCursor> NodeSquelch::cursorAt(const Extent2D<F32>& point) const {
    if (!Intersect(frame(), clip()).contains(point.x, point.y)) {
        return std::nullopt;
    }
    if (impl->dragging || impl->meterRect.contains(point.x, point.y)) {
        return SurfaceCursor::ResizeEW;
    }
    return std::nullopt;
}

bool NodeSquelch::mouseEvent(const MouseEvent& event) {
    const Rect meterHit = Intersect(impl->meterRect, Intersect(frame(), clip()));

    if (event.type == MouseEventType::Click && event.button == MouseButton::Left) {
        if (!meterHit.contains(event.position.x, event.position.y)) {
            return false;
        }
        impl->dragging = true;
        impl->setThreshold(*this, impl->thresholdAt(event.position.x));
        requestCursor(SurfaceCursor::ResizeEW);
        return true;
    }

    if (event.type == MouseEventType::Move && impl->dragging) {
        impl->setThreshold(*this, impl->thresholdAt(event.position.x));
        requestCursor(SurfaceCursor::ResizeEW);
        return true;
    }

    if (event.type == MouseEventType::Cancel && impl->dragging) {
        impl->dragging = false;
        invalidate(Dirty::Layout);
        return false;
    }

    if (event.type == MouseEventType::Release && event.button == MouseButton::Left && impl->dragging) {
        impl->dragging = false;
        invalidate(Dirty::Layout);
        return true;
    }

    return false;
}

}  // namespace Jetstream::Sakura
