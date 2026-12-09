#include <jetstream/render/sakura/components/node/recorder.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/polyline.hh>

#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"
#include "pointer.hh"
#include "readout.hh"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kPaddingX = kNodeFramePadX;
constexpr F32 kPaddingTop = 6.0f;
constexpr F32 kPaddingBottom = 6.0f;
constexpr F32 kButtonSize = 22.0f;
constexpr F32 kPillGap = 4.0f;
constexpr F32 kReadoutGap = 8.0f;
constexpr F32 kReadoutPadX = 8.0f;
constexpr F32 kReadoutScale = 0.86f;
constexpr F32 kDotSize = 9.0f;
constexpr F32 kStopSize = 8.0f;
constexpr F32 kStopRounding = 1.5f;
constexpr F32 kTintedFillIdle = 0.10f;
constexpr F32 kTintedFillHover = 0.16f;
constexpr F32 kTintedFillPressed = 0.22f;
constexpr F32 kTintedBorderIdle = 0.26f;
constexpr F32 kTintedBorderHover = 0.45f;
constexpr F32 kRowGap = 6.0f;
constexpr F32 kTrackHeight = 16.0f;
constexpr F32 kTrackRounding = 3.0f;
constexpr F32 kStripeWidth = 7.0f;
constexpr F32 kStripePeriod = 14.0f;
constexpr F32 kStripeSpeed = 18.0f;
constexpr F32 kStripeAlpha = 0.35f;
constexpr F32 kTrackTintAlpha = 0.08f;
constexpr F32 kIdleStripeAlpha = 0.10f;
constexpr F32 kStatusScale = 1.0f;
constexpr F32 kStatusShadowSoftness = 10.0f;
constexpr F32 kStatusShadowAlpha = 0.9f;

}  // namespace

struct NodeRecorder::Impl {
    Config config;
    Box card;
    Box idleButton;
    Box activeButton;
    Box readoutPills;
    Box dot;
    Box stop;
    Box trackFill;
    Polyline stripes;
    Polyline trackCorners;
    Box statusShadow;
    Label status;
    Box trackBorder;
    Label readout;
    TextMetrics metrics;
    Pointer pointer;
    Pressable press;
    Rect buttonRect;

    bool enabled() const {
        return config.recording || config.ready;
    }

    F64 durationSeconds() const {
        if (config.sampleRate <= 0.0f || !std::isfinite(config.sampleRate) || config.sampleSize == 0) {
            return -1.0;
        }
        return static_cast<F64>(config.dataBytes / config.sampleSize) / static_cast<F64>(config.sampleRate);
    }
};

NodeRecorder::NodeRecorder() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->idleButton, &impl->activeButton, &impl->readoutPills,
             &impl->dot, &impl->stop, &impl->trackFill, &impl->stripes, &impl->statusShadow, &impl->trackCorners,
             &impl->trackBorder, &impl->readout, &impl->status}) {
        addChild(*child);
    }
}

NodeRecorder::~NodeRecorder() = default;

void NodeRecorder::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    if (config.id != impl->config.id) {
        impl->press.pressed = false;
    }
    impl->config = std::move(config);
    if (!impl->enabled()) {
        impl->press.pressed = false;
    }
}

Extent2D<F32> NodeRecorder::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 height = Px(ctx, kPaddingTop + kButtonSize + kRowGap + kTrackHeight + kPaddingBottom);
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodeRecorder::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    const bool visible = !bounds.empty();
    impl->metrics.setWindow(ctx.render);

    const F32 buttonSize = Px(ctx, kButtonSize);
    const F32 rounding = Px(ctx, kFrameRounding);
    const F32 borderWidth = Px(ctx, 1.0f);
    const F32 readoutSize = Px(ctx, NodeFontOf(ctx)) * kReadoutScale;
    const F32 innerX = bounds.x + Px(ctx, kPaddingX);
    const F32 innerRight = bounds.right() - Px(ctx, kPaddingX);
    const F32 topY = bounds.y + Px(ctx, kPaddingTop);

    impl->buttonRect = {innerX, topY, buttonSize, buttonSize};
    const bool enabled = impl->enabled();
    const bool hovered = enabled && impl->pointer.inside(impl->buttonRect);
    const bool pressed = impl->press.pressed;
    const ColorRGBA<F32> red = ctx.color("error_red");

    impl->card.update({
        .instances = {
            {.rect = Snap(bounds), .visible = visible, .backgroundColor = ctx.color("card")},
            {.rect = Snap(impl->buttonRect), .visible = visible && config.recording,
             .backgroundColor = ctx.color("node_background")},
        },
        .clip = bounds,
        .cornerRadius = rounding,
    });

    const ColorRGBA<F32> idleFill = ctx.color(pressed ? "pill_active_bg" : (hovered ? "pill_hover_bg" : "node_background"));
    impl->idleButton.update({
        .instances = {{.rect = Snap(impl->buttonRect), .visible = visible && !config.recording,
                       .backgroundColor = enabled ? idleFill : WithAlpha(idleFill, kDisabledAlpha)}},
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(ctx.color("button_outline"), enabled ? 1.0f : kDisabledAlpha),
        .strokeFringe = true,
        .topLit = true,
    });
    impl->activeButton.update({
        .instances = {{.rect = Snap(impl->buttonRect), .visible = visible && config.recording,
                       .backgroundColor = WithAlpha(red, pressed ? kTintedFillPressed
                                                                 : (hovered ? kTintedFillHover : kTintedFillIdle))}},
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(red, hovered ? kTintedBorderHover : kTintedBorderIdle),
        .strokeFringe = true,
        .topLit = true,
    });

    const F32 dotSize = std::round(Px(ctx, kDotSize));
    const F32 stopSize = std::round(Px(ctx, kStopSize));
    const F32 centerX = impl->buttonRect.x + buttonSize * 0.5f;
    const F32 centerY = impl->buttonRect.y + buttonSize * 0.5f;
    impl->dot.update({
        .instances = {{.rect = Snap({centerX - dotSize * 0.5f, centerY - dotSize * 0.5f, dotSize, dotSize}),
                       .visible = visible && !config.recording,
                       .backgroundColor = enabled ? red : WithAlpha(red, kDisabledAlpha)}},
        .clip = bounds,
        .cornerRadius = dotSize * 0.5f,
    });
    impl->stop.update({
        .instances = {{.rect = Snap({centerX - stopSize * 0.5f, centerY - stopSize * 0.5f, stopSize, stopSize}),
                       .visible = visible && config.recording, .backgroundColor = red}},
        .clip = bounds,
        .cornerRadius = Px(ctx, kStopRounding),
    });

    struct Pill {
        std::string text;
        ColorRGBA<F32> color;
    };
    std::vector<Pill> pills;
    const bool live = config.recording && config.active;
    if (live && config.throughputMBs > 0.0f && std::isfinite(config.throughputMBs)) {
        pills.push_back({jst::fmt::format("{:.1f} MB/s", config.throughputMBs), ctx.color("text_secondary")});
    }
    pills.push_back({FormatBytes(config.bytesWritten), ctx.color("text_secondary")});
    const auto duration = config.dataBytes > 0 || live ? FormatDuration(impl->durationSeconds()) : std::nullopt;
    if (duration) {
        pills.push_back({*duration, live ? ctx.color("text_primary") : ctx.color("text_secondary")});
    }

    const F32 controlsRight = impl->buttonRect.right() + Px(ctx, kReadoutGap);
    const F32 padX = Px(ctx, kReadoutPadX);
    const F32 pillGap = Px(ctx, kPillGap);
    std::vector<Box::Instance> pillInstances;
    std::vector<Label::Instance> textInstances;
    F32 right = innerRight;
    for (auto it = pills.rbegin(); it != pills.rend(); ++it) {
        const F32 width = impl->metrics.measure(Typography::MonoFont, it->text, readoutSize) + 2.0f * padX;
        if (right - width < controlsRight) {
            break;
        }
        const Rect pillRect = {right - width, topY, width, buttonSize};
        pillInstances.push_back({.rect = Snap(pillRect), .visible = visible, .backgroundColor = ctx.color("node_background")});
        textInstances.push_back({.rect = pillRect, .str = it->text, .visible = visible, .color = it->color,
                                 .fontSize = readoutSize, .alignment = {1, 1}});
        right -= width + pillGap;
    }
    impl->readoutPills.update({
        .instances = std::move(pillInstances),
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
    });
    const F32 trackHeight = Px(ctx, kTrackHeight);
    const F32 trackRounding = Px(ctx, kTrackRounding);
    const Rect trackRect = Snap({innerX, topY + buttonSize + Px(ctx, kRowGap), std::max(0.0f, innerRight - innerX), trackHeight});
    const bool trackVisible = visible && !trackRect.empty();
    const std::string status = live ? "RECORDING" : (config.recording ? "ARMED" : (config.ready ? "READY" : "NO FILE PATH"));
    const ColorRGBA<F32> trackColor = config.recording ? BlendOver(ctx.color("node_background"), WithAlpha(red, kTrackTintAlpha))
                                                       : ctx.color("node_background");
    const F32 statusSize = readoutSize * kStatusScale;
    const F32 statusWidth = impl->metrics.measure(Typography::DisplayFont, status, statusSize);
    const F32 shadowSoftness = Px(ctx, kStatusShadowSoftness);
    const Extent2D<F32> trackCenter = {trackRect.x + trackRect.width * 0.5f, trackRect.y + trackRect.height * 0.5f};
    impl->statusShadow.update({
        .instances = {{.rect = {trackCenter.x - statusWidth * 0.5f - shadowSoftness, trackCenter.y - statusSize * 0.5f - shadowSoftness,
                                statusWidth + 2.0f * shadowSoftness, statusSize + 2.0f * shadowSoftness},
                       .visible = trackVisible, .backgroundColor = WithAlpha(trackColor, kStatusShadowAlpha)}},
        .clip = Intersect(bounds, trackRect),
        .cornerRadius = statusSize * 0.5f + shadowSoftness,
        .softness = shadowSoftness,
    });
    impl->status.update({
        .instances = {{.rect = trackRect, .str = status, .visible = trackVisible,
                       .color = config.recording ? red : ctx.color("text_secondary"), .fontSize = statusSize,
                       .alignment = {1, 1}}},
        .clip = Intersect(bounds, trackRect),
        .fontName = Typography::DisplayFont,
        .maxCharacters = 16,
    });
    impl->readout.update({
        .instances = std::move(textInstances),
        .clip = bounds,
        .fontName = Typography::MonoFont,
        .maxCharacters = 96,
    });

    const bool animate = trackVisible && live;
    impl->trackFill.update({
        .instances = {{.rect = trackRect, .visible = trackVisible,
                       .backgroundColor = trackColor}},
        .clip = bounds,
        .cornerRadius = trackRounding,
    });

    std::vector<Polyline::Instance> stripeInstances;
    if (trackVisible) {
        const F32 period = Px(ctx, kStripePeriod);
        const F32 stripeWidth = Px(ctx, kStripeWidth);
        const F32 travel = !animate ? 0.0f : static_cast<F32>(std::fmod(ctx.time * static_cast<F64>(Px(ctx, kStripeSpeed)), static_cast<F64>(period)));
        const F32 overshoot = stripeWidth;
        const F32 top = trackRect.y;
        const F32 bottom = trackRect.bottom();
        const ColorRGBA<F32> stripeColor = animate ? WithAlpha(red, kStripeAlpha)
                                                   : WithAlpha(ctx.color("text_secondary"), kIdleStripeAlpha);
        for (F32 x = trackRect.x - trackHeight - period + travel; x < trackRect.right(); x += period) {
            const F32 centerX = x + stripeWidth * 0.5f;
            stripeInstances.push_back({
                .points = {{centerX - overshoot, bottom + overshoot}, {centerX + trackHeight + overshoot, top - overshoot}},
                .color = stripeColor,
                .thickness = stripeWidth * std::numbers::sqrt2_v<F32> * 0.5f,
            });
        }
    }
    impl->stripes.update({
        .instances = std::move(stripeInstances),
        .clip = Intersect(bounds, trackRect),
        .fringe = Fringe(ctx),
    });
    auto cornerMasks = Polyline::CornerMasks(trackRect, trackRounding, ctx.color("card"), ctx.color("card"));
    for (auto& mask : cornerMasks) {
        mask.visible = trackVisible;
    }
    impl->trackCorners.update({
        .instances = std::move(cornerMasks),
        .clip = Intersect(bounds, trackRect),
        .fringe = Fringe(ctx),
    });
    impl->trackBorder.update({
        .instances = {{.rect = trackRect, .visible = trackVisible, .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
        .clip = bounds,
        .cornerRadius = trackRounding,
        .borderWidth = borderWidth,
        .borderColor = config.recording ? red : ctx.color("button_outline"),
        .strokeFringe = true,
    });

    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->idleButton, &impl->activeButton, &impl->readoutPills,
             &impl->dot, &impl->stop, &impl->trackFill, &impl->stripes, &impl->statusShadow, &impl->trackCorners,
             &impl->trackBorder, &impl->readout, &impl->status}) {
        layoutChild(ctx, *child, bounds);
    }
    if (animate && !Intersect(trackRect, clip()).empty()) {
        requestFrame();
    }
}

std::optional<SurfaceCursor> NodeRecorder::cursorAt(const Extent2D<F32>& point) const {
    if (!Intersect(frame(), clip()).contains(point.x, point.y)) {
        return std::nullopt;
    }
    if (impl->enabled() && impl->buttonRect.contains(point.x, point.y)) {
        return SurfaceCursor::Hand;
    }
    return std::nullopt;
}

bool NodeRecorder::mouseEvent(const MouseEvent& event) {
    const Rect visibleBounds = Intersect(frame(), clip());
    const Rect buttonHit = Intersect(impl->buttonRect, visibleBounds);

    if (event.type == MouseEventType::Click && event.button == MouseButton::Left) {
        if (impl->enabled() && impl->press.click(event, buttonHit)) {
            invalidate(Dirty::Layout);
            return true;
        }
        return false;
    }

    if (event.type == MouseEventType::Move || event.type == MouseEventType::Leave ||
        event.type == MouseEventType::Cancel) {
        bool changed = impl->pointer.track(event, visibleBounds, {buttonHit});
        if (event.type != MouseEventType::Move && impl->press.pressed) {
            impl->press.pressed = false;
            changed = true;
        }
        if (changed) {
            invalidate(Dirty::Layout);
        }
        return false;
    }

    if (event.type == MouseEventType::Release && event.button == MouseButton::Left && impl->press.pressed) {
        const bool inside = impl->press.release(event, buttonHit);
        invalidate(Dirty::Layout);
        if (inside && impl->enabled() && impl->config.onRecordingChange) {
            impl->config.onRecordingChange(!impl->config.recording);
        }
        return true;
    }

    return false;
}

}  // namespace Jetstream::Sakura
