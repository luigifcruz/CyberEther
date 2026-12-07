#include <jetstream/render/sakura/components/node/playback.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/tools/icons_lucide.hh>

#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"
#include "pointer.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kPaddingX = kNodeFramePadX;
constexpr F32 kPaddingTop = 6.0f;
constexpr F32 kPaddingBottom = 3.0f;
constexpr F32 kButtonSize = 22.0f;
constexpr F32 kButtonGap = 4.0f;
constexpr F32 kRowGap = 3.0f;
constexpr F32 kReadoutGap = 8.0f;
constexpr F32 kReadoutPadX = 8.0f;
constexpr F32 kTimelineHeight = 22.0f;
constexpr F32 kTrackHeight = 16.0f;
constexpr F32 kTrackRounding = 3.0f;
constexpr F32 kBracketThickness = 2.5f;
constexpr F32 kBracketActiveThickness = 3.0f;
constexpr F32 kBracketLipLength = 5.0f;
constexpr F32 kPlayheadWidth = 2.5f;
constexpr F32 kPlayheadCapWidth = 8.0f;
constexpr F32 kPlayheadCapHeight = 4.0f;
constexpr F32 kPlayheadRounding = 1.5f;
constexpr F32 kHandleHitHalfWidth = 7.0f;
constexpr F32 kMinBoundSpan = 0.01f;
constexpr F64 kMaxDurationSeconds = 1e14;
constexpr F32 kPlayIconScale = 0.86f;
constexpr F32 kIconScale = 0.88f;
constexpr F32 kResetIconScale = 0.90f;
constexpr F32 kReadoutScale = 0.86f;
constexpr F32 kTickMajorHeight = 8.0f;
constexpr F32 kTickMinorHeight = 4.0f;
constexpr F32 kTintedFillIdle = 0.10f;
constexpr F32 kTintedFillHover = 0.16f;
constexpr F32 kTintedFillPressed = 0.22f;
constexpr F32 kTintedBorderIdle = 0.26f;
constexpr F32 kTintedBorderHover = 0.45f;
constexpr F32 kSolidPlayIdle = 0.92f;
constexpr F32 kSolidPlayPressed = 0.85f;
constexpr F32 kSolidPlayRimAlpha = 0.55f;
constexpr F32 kSecondaryOutlineAlpha = 1.0f;
constexpr F32 kReadoutOutlineAlpha = 1.0f;
constexpr F32 kTickDisabledAlpha = 0.10f;
constexpr F32 kTickMajorInWindowAlpha = 0.20f;
constexpr F32 kTickMinorInWindowAlpha = 0.10f;
constexpr F32 kTickMajorOutsideAlpha = 0.10f;
constexpr F32 kTickMinorOutsideAlpha = 0.05f;
constexpr F32 kActiveWindowTrimmedAlpha = 0.08f;
constexpr F32 kActiveWindowFullAlpha = 0.0f;
constexpr F32 kProgressPlayingAlpha = 0.22f;
constexpr F32 kProgressPausedAlpha = 0.14f;
constexpr F32 kActiveRailTrimmedAlpha = 0.40f;
constexpr F32 kActiveRailFullAlpha = 0.0f;
constexpr F32 kHoverLineAlpha = 0.45f;
constexpr U64 kTickCount = 19;
constexpr U64 kMajorTickInterval = 5;
constexpr U64 kBytesPerKiB = 1024;
constexpr U64 kBytesPerMiB = 1024 * 1024;
constexpr U64 kBytesPerGiB = 1024 * 1024 * 1024;
constexpr U64 kTenthsPerSecond = 10;
constexpr U64 kSecondsPerMinute = 60;
constexpr U64 kMinutesPerHour = 60;

std::string FormatBytes(const U64 bytes) {
    if (bytes < kBytesPerKiB) {
        return jst::fmt::format("{} B", bytes);
    }
    if (bytes < kBytesPerMiB) {
        return jst::fmt::format("{} KiB", bytes / kBytesPerKiB);
    }
    if (bytes < kBytesPerGiB) {
        return jst::fmt::format("{} MiB", bytes / kBytesPerMiB);
    }
    return jst::fmt::format("{} GiB", bytes / kBytesPerGiB);
}

std::optional<std::string> FormatDuration(const F64 durationSeconds) {
    if (!std::isfinite(durationSeconds) || durationSeconds < 0.0 || durationSeconds > kMaxDurationSeconds) {
        return std::nullopt;
    }
    const F64 tenthsFloat = std::round(durationSeconds * static_cast<F64>(kTenthsPerSecond));
    if (!std::isfinite(tenthsFloat) || tenthsFloat < 0.0 ||
        tenthsFloat >= static_cast<F64>(std::numeric_limits<U64>::max())) {
        return std::nullopt;
    }
    const U64 totalTenths = static_cast<U64>(tenthsFloat);
    const U64 tenths = totalTenths % kTenthsPerSecond;
    const U64 totalSeconds = totalTenths / kTenthsPerSecond;
    const U64 seconds = totalSeconds % kSecondsPerMinute;
    const U64 totalMinutes = totalSeconds / kSecondsPerMinute;
    const U64 minutes = totalMinutes % kMinutesPerHour;
    const U64 hours = totalMinutes / kMinutesPerHour;
    if (hours > 0) {
        return jst::fmt::format("{}:{:02}:{:02}", hours, minutes, seconds);
    }
    return jst::fmt::format("{}:{:02}.{}", minutes, seconds, tenths);
}

enum class DragMode : U8 { None, Playhead, StartBound, EndBound };
enum ButtonIndex : U64 { Play = 0, Skip = 1, Loop = 2, Reset = 3, ButtonCount = 4 };

}  // namespace

struct NodePlayback::Impl {
    struct TransportButton {
        Rect rect;
        Pressable press;
    };

    Config config;
    Box card;
    Box playButton;
    Box secondaryButtons;
    Box disabledButtons;
    Box loopActiveButton;
    Box trackWell;
    Box readoutPills;
    Box trackShapes;
    Box windowShapes;
    Box startBracket;
    Box endBracket;
    Box playhead;
    Label icons;
    Label readout;
    TextMetrics metrics;
    Pointer pointer;
    std::array<TransportButton, ButtonCount> buttons;
    Rect trackRect;
    Rect timelineHitRect;
    Rect startHitRect;
    Rect endHitRect;
    Rect playheadHitRect;
    DragMode dragMode = DragMode::None;
    std::optional<F32> dragPosition;
    std::optional<F32> dragStart;
    std::optional<F32> dragEnd;
    std::optional<F32> hoverTrackX;

    std::pair<F32, F32> savedBounds() const {
        if (!std::isfinite(config.startPosition) || !std::isfinite(config.endPosition)) {
            return {0.0f, 1.0f};
        }
        const F32 s = std::clamp(config.startPosition, 0.0f, 1.0f);
        const F32 e = std::clamp(config.endPosition, 0.0f, 1.0f);
        if (s >= e) {
            return {0.0f, 1.0f};
        }
        return {s, e};
    }

    std::pair<F32, F32> effectiveBounds() const {
        const auto [savedStart, savedEnd] = savedBounds();
        const F32 s = dragStart.value_or(savedStart);
        const F32 e = dragEnd.value_or(savedEnd);
        if (s >= e) {
            return {savedStart, savedEnd};
        }
        return {s, e};
    }

    F32 effectiveStart() const {
        return effectiveBounds().first;
    }

    F32 effectiveEnd() const {
        return effectiveBounds().second;
    }

    F32 effectivePosition() const {
        const auto [start, end] = effectiveBounds();
        const F32 pos = dragPosition.value_or(config.position);
        return std::isfinite(pos) ? std::clamp(pos, start, end) : start;
    }

    bool isTrimmed() const {
        const auto [start, end] = effectiveBounds();
        return start > 0.0f || end < 1.0f;
    }

    bool seekEnabled() const {
        return config.loaded && !config.streaming;
    }

    DragMode classifyTimelineHit(const Extent2D<F32>& point) const {
        if (config.streaming || !timelineHitRect.contains(point.x, point.y)) {
            return DragMode::None;
        }
        const bool inStart = startHitRect.contains(point.x, point.y);
        const bool inEnd = endHitRect.contains(point.x, point.y);
        if (inStart && inEnd) {
            const F32 distStart = std::abs(point.x - (startHitRect.x + startHitRect.width * 0.5f));
            const F32 distEnd = std::abs(point.x - (endHitRect.x + endHitRect.width * 0.5f));
            return distStart <= distEnd ? DragMode::StartBound : DragMode::EndBound;
        }
        if (inStart) {
            return DragMode::StartBound;
        }
        if (inEnd) {
            return DragMode::EndBound;
        }
        return seekEnabled() ? DragMode::Playhead : DragMode::None;
    }

    F32 fractionAt(const F32 x) const {
        return trackRect.width > 0.0f ? std::clamp((x - trackRect.x) / trackRect.width, 0.0f, 1.0f) : 0.0f;
    }

    F64 totalDurationSeconds() const {
        if (config.sampleRate <= 0.0f || !std::isfinite(config.sampleRate) ||
            config.sampleSize == 0 || config.fileSize == 0) {
            return 0.0;
        }
        const F64 duration = static_cast<F64>(config.fileSize / config.sampleSize) /
                             static_cast<F64>(config.sampleRate);
        if (!std::isfinite(duration) || duration <= 0.0 || duration > kMaxDurationSeconds) {
            return 0.0;
        }
        return duration;
    }

    bool trackPointer(const MouseEvent& event, const Rect& area) {
        const bool timeline = !config.streaming;
        const bool seek = seekEnabled();
        return pointer.track(event, area, {
            Intersect(buttons[Play].rect, area),
            seek ? Intersect(buttons[Skip].rect, area) : Rect{},
            timeline ? Intersect(buttons[Loop].rect, area) : Rect{},
            (timeline && isTrimmed()) ? Intersect(buttons[Reset].rect, area) : Rect{},
            timeline ? Intersect(startHitRect, area) : Rect{},
            timeline ? Intersect(endHitRect, area) : Rect{},
            seek ? Intersect(playheadHitRect, area) : Rect{},
            seek ? Intersect(timelineHitRect, area) : Rect{},
        });
    }

    std::pair<std::string, std::string> buildReadout(const F32 position, const F32 start, const F32 end) const {
        if (config.streaming) {
            if (config.throughputMBs > 0.0f && std::isfinite(config.throughputMBs)) {
                return {jst::fmt::format("{:.1f} MB/s", config.throughputMBs), " LIVE"};
            }
            return {FormatBytes(config.currentBytes), " LIVE"};
        }
        const F64 duration = totalDurationSeconds();
        if (dragMode == DragMode::StartBound || dragMode == DragMode::EndBound) {
            const bool isStart = dragMode == DragMode::StartBound;
            const F32 value = isStart ? start : end;
            const std::string tag = isStart ? "IN " : "OUT ";
            const auto formatted = duration > 0.0 ? FormatDuration(static_cast<F64>(value) * duration)
                                                  : std::nullopt;
            return {tag, formatted.value_or(jst::fmt::format("{:.1f}%", value * 100.0f))};
        }
        if (!config.loaded) {
            return isTrimmed() ? std::pair{jst::fmt::format("{:.0f}-{:.0f}%", start * 100.0f, end * 100.0f), ""}
                               : std::pair<std::string, std::string>{"", "No file"};
        }
        if (duration > 0.0) {
            const auto currentText = FormatDuration(static_cast<F64>(position) * duration);
            const auto totalText = FormatDuration(duration);
            if (currentText && totalText) {
                return {*currentText, jst::fmt::format(" / {}", *totalText)};
            }
        }
        return {jst::fmt::format("{:.1f}%", position * 100.0f), ""};
    }

    void updateDrag(NodePlayback& self, const F32 x) {
        const F32 fraction = fractionAt(x);
        if (dragMode == DragMode::StartBound) {
            const F32 end = effectiveEnd();
            const F32 nextStart = std::clamp(fraction, 0.0f, std::max(0.0f, end - kMinBoundSpan));
            if (nextStart != effectiveStart()) {
                dragStart = nextStart;
                self.invalidate(Dirty::Layout);
                if (config.onBoundsChange) {
                    config.onBoundsChange(nextStart, end);
                }
            }
            return;
        }
        if (dragMode == DragMode::EndBound) {
            const F32 start = effectiveStart();
            const F32 nextEnd = std::clamp(fraction, std::min(1.0f, start + kMinBoundSpan), 1.0f);
            if (nextEnd != effectiveEnd()) {
                dragEnd = nextEnd;
                self.invalidate(Dirty::Layout);
                if (config.onBoundsChange) {
                    config.onBoundsChange(start, nextEnd);
                }
            }
            return;
        }
        if (dragMode == DragMode::Playhead) {
            const F32 nextPosition = std::clamp(fraction, effectiveStart(), effectiveEnd());
            if (nextPosition != effectivePosition()) {
                dragPosition = nextPosition;
                self.invalidate(Dirty::Layout);
                if (config.onSeek) {
                    config.onSeek(nextPosition);
                }
            }
        }
    }
};

NodePlayback::NodePlayback() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->playButton, &impl->secondaryButtons, &impl->disabledButtons,
             &impl->loopActiveButton, &impl->trackWell, &impl->readoutPills, &impl->trackShapes, &impl->windowShapes,
             &impl->startBracket, &impl->endBracket, &impl->playhead, &impl->icons, &impl->readout}) {
        addChild(*child);
    }
}

NodePlayback::~NodePlayback() = default;

void NodePlayback::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    const bool idChanged = config.id != impl->config.id;
    impl->config = std::move(config);

    const bool timelineEnabled = !impl->config.streaming;
    const bool seekEnabled = impl->seekEnabled();
    if (idChanged) {
        impl->dragMode = DragMode::None;
        impl->dragPosition.reset();
        impl->dragStart.reset();
        impl->dragEnd.reset();
        impl->hoverTrackX.reset();
        for (auto& button : impl->buttons) {
            button.press.pressed = false;
        }
    } else {
        if (!timelineEnabled) {
            impl->dragMode = DragMode::None;
            impl->dragPosition.reset();
            impl->dragStart.reset();
            impl->dragEnd.reset();
            impl->hoverTrackX.reset();
            impl->buttons[Skip].press.pressed = false;
            impl->buttons[Loop].press.pressed = false;
            impl->buttons[Reset].press.pressed = false;
        } else {
            if (!seekEnabled) {
                impl->buttons[Skip].press.pressed = false;
                impl->hoverTrackX.reset();
                if (impl->dragMode == DragMode::Playhead) {
                    impl->dragMode = DragMode::None;
                    impl->dragPosition.reset();
                }
            }
            if (!impl->isTrimmed()) {
                impl->buttons[Reset].press.pressed = false;
            }
            const auto [savedStart, savedEnd] = impl->savedBounds();
            if ((impl->dragStart.has_value() && *impl->dragStart >= savedEnd) ||
                (impl->dragEnd.has_value() && savedStart >= *impl->dragEnd)) {
                impl->dragMode = DragMode::None;
                impl->dragStart.reset();
                impl->dragEnd.reset();
                impl->dragPosition.reset();
            }
        }
    }
    if (impl->dragMode == DragMode::None &&
        (impl->dragPosition.has_value() || impl->dragStart.has_value() || impl->dragEnd.has_value())) {
        impl->dragPosition.reset();
        impl->dragStart.reset();
        impl->dragEnd.reset();
        invalidate(Dirty::Layout);
    }
}

Extent2D<F32> NodePlayback::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 height = Px(ctx, kPaddingTop + kPaddingBottom + kButtonSize + kRowGap + kTimelineHeight);
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodePlayback::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    const bool visible = !bounds.empty();
    impl->metrics.setWindow(ctx.render);

    const F32 paddingX = Px(ctx, kPaddingX);
    const F32 buttonSize = Px(ctx, kButtonSize);
    const F32 buttonGap = Px(ctx, kButtonGap);
    const F32 timelineHeight = Px(ctx, kTimelineHeight);
    const F32 trackHeight = Px(ctx, kTrackHeight);
    const F32 borderWidth = Px(ctx, 1.0f);
    const F32 hairline = Hairline(ctx);
    const F32 fontSize = Px(ctx, NodeFontOf(ctx));
    const F32 iconSize = fontSize * kIconScale;
    const F32 readoutSize = fontSize * kReadoutScale;

    const F32 start = impl->effectiveStart();
    const F32 end = impl->effectiveEnd();
    const F32 position = impl->effectivePosition();
    const bool trimmed = impl->isTrimmed();
    const bool timelineEnabled = !config.streaming;
    const bool seekEnabled = impl->seekEnabled();
    const bool showReset = timelineEnabled && trimmed;

    const F32 innerX = bounds.x + paddingX;
    const F32 innerRight = bounds.right() - paddingX;
    const F32 innerWidth = std::max(0.0f, innerRight - innerX);
    const F32 topY = bounds.y + Px(ctx, kPaddingTop);

    impl->buttons[Play].rect = {innerX, topY, buttonSize, buttonSize};
    impl->buttons[Skip].rect = {impl->buttons[Play].rect.right() + buttonGap, topY, buttonSize, buttonSize};
    impl->buttons[Loop].rect = {impl->buttons[Skip].rect.right() + buttonGap, topY, buttonSize, buttonSize};
    impl->buttons[Reset].rect = showReset
                                     ? Rect{impl->buttons[Loop].rect.right() + buttonGap, topY, buttonSize, buttonSize}
                                     : Rect{};

    const F32 timelineY = topY + buttonSize + Px(ctx, kRowGap);
    const F32 trackY = timelineY + std::floor((timelineHeight - trackHeight) * 0.5f);
    impl->trackRect = {innerX, trackY, innerWidth, trackHeight};
    impl->timelineHitRect = {innerX, timelineY, innerWidth, timelineHeight};

    const F32 startX = innerX + innerWidth * start;
    const F32 endX = innerX + innerWidth * end;
    const F32 positionX = innerX + innerWidth * position;
    const F32 hitHalf = Px(ctx, kHandleHitHalfWidth);
    const F32 innerHitHalf = std::min(hitHalf, std::max(0.0f, (endX - startX) * 0.25f));

    impl->startHitRect = timelineEnabled
                             ? Intersect(impl->timelineHitRect, {startX - hitHalf, timelineY, hitHalf + innerHitHalf, timelineHeight})
                             : Rect{};
    impl->endHitRect = timelineEnabled
                           ? Intersect(impl->timelineHitRect, {endX - innerHitHalf, timelineY, innerHitHalf + hitHalf, timelineHeight})
                           : Rect{};
    impl->playheadHitRect = seekEnabled
                                ? Intersect(impl->timelineHitRect, {positionX - hitHalf, timelineY, 2.0f * hitHalf, timelineHeight})
                                : Rect{};

    const ColorRGBA<F32> accent = ctx.color("node_outline");
    const bool playHovered = impl->pointer.inside(impl->buttons[Play].rect);
    const bool skipHovered = seekEnabled && impl->pointer.inside(impl->buttons[Skip].rect);
    const bool loopHovered = timelineEnabled && impl->pointer.inside(impl->buttons[Loop].rect);
    const bool resetHovered = showReset && impl->pointer.inside(impl->buttons[Reset].rect);

    impl->card.update({
        .instances = {
            {.rect = Snap(bounds), .visible = visible, .backgroundColor = ctx.color("card")},
            {.rect = Snap(impl->buttons[Play].rect), .visible = visible && config.playing, .backgroundColor = ctx.color("node_background")},
            {.rect = Snap(impl->buttons[Loop].rect), .visible = visible && timelineEnabled && config.loop,
             .backgroundColor = ctx.color("node_background")},
        },
        .clip = bounds,
        .cornerRadius = Px(ctx, kFrameRounding),
    });

    const ColorRGBA<F32> playFill = config.playing
                                        ? WithAlpha(accent, impl->buttons[Play].press.pressed
                                                                ? kTintedFillPressed
                                                                : (playHovered ? kTintedFillHover : kTintedFillIdle))
                                        : WithAlpha(accent, impl->buttons[Play].press.pressed
                                                                ? kSolidPlayPressed
                                                                : (playHovered ? 1.0f : kSolidPlayIdle));
    const ColorRGBA<F32> playBorder = config.playing
                                          ? WithAlpha(accent, playHovered ? kTintedBorderHover : kTintedBorderIdle)
                                          : WithAlpha(RimColor(playFill), kSolidPlayRimAlpha);
    impl->playButton.update({
        .instances = {{.rect = Snap(impl->buttons[Play].rect), .visible = visible, .backgroundColor = playFill}},
        .clip = bounds,
        .cornerRadius = Px(ctx, kFrameRounding),
        .borderWidth = borderWidth,
        .borderColor = playBorder,
        .strokeFringe = true,
        .topLit = true,
    });

    const auto secondaryFill = [&](const bool enabled, const bool hovered, const bool pressed) {
        const ColorRGBA<F32> color = ctx.color(pressed ? "pill_active_bg" : (hovered ? "pill_hover_bg" : "node_background"));
        return enabled ? color : WithAlpha(color, kDisabledAlpha);
    };
    std::vector<Box::Instance> secondaryInstances;
    std::vector<Box::Instance> disabledInstances;
    if (seekEnabled) {
        secondaryInstances.push_back({.rect = Snap(impl->buttons[Skip].rect), .visible = visible,
                                      .backgroundColor = secondaryFill(true, skipHovered, impl->buttons[Skip].press.pressed)});
    } else {
        disabledInstances.push_back({.rect = Snap(impl->buttons[Skip].rect), .visible = visible,
                                     .backgroundColor = secondaryFill(false, false, false)});
    }
    if (!timelineEnabled) {
        disabledInstances.push_back({.rect = Snap(impl->buttons[Loop].rect), .visible = visible,
                                     .backgroundColor = secondaryFill(false, false, false)});
    } else if (!config.loop) {
        secondaryInstances.push_back({.rect = Snap(impl->buttons[Loop].rect), .visible = visible,
                                      .backgroundColor = secondaryFill(true, loopHovered, impl->buttons[Loop].press.pressed)});
    }
    if (showReset) {
        secondaryInstances.push_back({.rect = Snap(impl->buttons[Reset].rect), .visible = visible,
                                      .backgroundColor = secondaryFill(true, resetHovered, impl->buttons[Reset].press.pressed)});
    }
    impl->secondaryButtons.update({
        .instances = std::move(secondaryInstances),
        .clip = bounds,
        .cornerRadius = Px(ctx, kFrameRounding),
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(ctx.color("button_outline"), kSecondaryOutlineAlpha),
        .strokeFringe = true,
        .topLit = true,
    });
    impl->disabledButtons.update({
        .instances = std::move(disabledInstances),
        .clip = bounds,
        .cornerRadius = Px(ctx, kFrameRounding),
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(ctx.color("button_outline"), kSecondaryOutlineAlpha * kDisabledAlpha),
        .strokeFringe = true,
        .topLit = true,
    });

    const F32 loopFillAlpha = impl->buttons[Loop].press.pressed
                                  ? kTintedFillPressed
                                  : (loopHovered ? kTintedFillHover : kTintedFillIdle);
    impl->loopActiveButton.update({
        .instances = {{.rect = Snap(impl->buttons[Loop].rect), .visible = visible && timelineEnabled && config.loop,
                       .backgroundColor = WithAlpha(accent, loopFillAlpha)}},
        .clip = bounds,
        .cornerRadius = Px(ctx, kFrameRounding),
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(accent, loopHovered ? kTintedBorderHover : kTintedBorderIdle),
        .strokeFringe = true,
        .topLit = true,
    });

    impl->trackWell.update({
        .instances = {{.rect = Snap(impl->trackRect), .visible = visible && innerWidth > 0.0f,
                       .backgroundColor = timelineEnabled ? ctx.color("node_background")
                                                          : WithAlpha(ctx.color("node_background"), kDisabledAlpha)}},
        .clip = bounds,
        .cornerRadius = Px(ctx, kTrackRounding),
        .borderWidth = hairline,
        .borderColor = ctx.color("tile_border"),
        .strokeFringe = true,
    });

    const bool startHovered = timelineEnabled && (impl->dragMode == DragMode::StartBound ||
                              (impl->dragMode == DragMode::None && impl->pointer.inside(impl->startHitRect)));
    const bool endHovered = timelineEnabled && (impl->dragMode == DragMode::EndBound ||
                            (impl->dragMode == DragMode::None && !startHovered && impl->pointer.inside(impl->endHitRect)));
    const bool playheadHovered = timelineEnabled && (impl->dragMode == DragMode::Playhead ||
                                 (impl->dragMode == DragMode::None && !startHovered && !endHovered &&
                                  impl->pointer.inside(impl->playheadHitRect)));

    std::vector<Box::Instance> shapes;
    shapes.reserve(kTickCount + 5);
    for (U64 i = 1; i <= kTickCount; ++i) {
        const F32 fraction = static_cast<F32>(i) / static_cast<F32>(kTickCount + 1);
        const bool major = (i % kMajorTickInterval == 0);
        const bool inWindow = timelineEnabled && fraction >= start && fraction <= end;
        const F32 tickHeight = Px(ctx, major ? kTickMajorHeight : kTickMinorHeight);
        const F32 alpha = !timelineEnabled
                              ? kTickDisabledAlpha
                              : (inWindow ? (major ? kTickMajorInWindowAlpha : kTickMinorInWindowAlpha)
                                          : (major ? kTickMajorOutsideAlpha : kTickMinorOutsideAlpha));
        shapes.push_back({
            .rect = Snap({innerX + innerWidth * fraction, trackY + (trackHeight - tickHeight) * 0.5f,
                          hairline, tickHeight}),
            .visible = visible && innerWidth > 0.0f,
            .backgroundColor = WithAlpha(ctx.color("text_secondary"), alpha),
        });
    }

    const F32 activeWidth = std::max(0.0f, endX - startX);
    const F32 windowRounding = Px(ctx, kTrackRounding);
    std::vector<Box::Instance> windowInstances;
    if (visible && timelineEnabled && activeWidth > 0.0f) {
        windowInstances.push_back({.rect = Snap({startX, trackY, activeWidth, trackHeight}), .visible = true,
                                   .backgroundColor = WithAlpha(accent, trimmed ? kActiveWindowTrimmedAlpha : kActiveWindowFullAlpha)});
        const F32 fillWidth = std::max(0.0f, positionX - startX);
        if (config.loaded && fillWidth > 0.0f) {
            windowInstances.push_back({.rect = Snap({startX, trackY, fillWidth, trackHeight}), .visible = true,
                                       .backgroundColor = WithAlpha(accent, config.playing ? kProgressPlayingAlpha : kProgressPausedAlpha)});
        }
        const ColorRGBA<F32> railColor = WithAlpha(accent, trimmed ? kActiveRailTrimmedAlpha : kActiveRailFullAlpha);
        const F32 railWidth = std::max(0.0f, activeWidth - 2.0f * windowRounding);
        shapes.push_back({.rect = Snap({startX + windowRounding, trackY, railWidth, hairline}),
                          .visible = true, .backgroundColor = railColor});
        shapes.push_back({.rect = Snap({startX + windowRounding, trackY + trackHeight - hairline, railWidth, hairline}),
                          .visible = true, .backgroundColor = railColor});
    }
    impl->windowShapes.update({.instances = std::move(windowInstances), .clip = impl->trackRect, .cornerRadius = windowRounding});
    if (visible && timelineEnabled && impl->dragMode == DragMode::None &&
        !startHovered && !endHovered && impl->hoverTrackX.has_value()) {
        const F32 hoverX = std::clamp(*impl->hoverTrackX, startX, endX);
        shapes.push_back({.rect = Snap({hoverX, trackY, hairline, trackHeight}),
                          .visible = true, .backgroundColor = WithAlpha(ctx.color("text_primary"), kHoverLineAlpha)});
    }
    impl->trackShapes.update({.instances = std::move(shapes), .clip = impl->trackRect});

    const F32 startThickness = std::max(1.0f, std::round(Px(ctx, startHovered ? kBracketActiveThickness : kBracketThickness)));
    const F32 endThickness = std::max(1.0f, std::round(Px(ctx, endHovered ? kBracketActiveThickness : kBracketThickness)));
    const F32 lipLength = Px(ctx, kBracketLipLength);
    const ColorRGBA<F32> startColor = startHovered ? ctx.color("text_primary") : accent;
    const ColorRGBA<F32> endColor = endHovered ? ctx.color("text_primary") : accent;
    const F32 startEdge = std::clamp(startX, innerX, std::max(innerX, innerX + innerWidth - startThickness));
    const F32 endEdge = std::clamp(endX - endThickness, innerX, std::max(innerX, innerX + innerWidth - endThickness));
    const bool bracketsVisible = visible && timelineEnabled && innerWidth > 0.0f;
    const F32 bracketRounding = Px(ctx, kTrackRounding);
    const F32 bracketSpan = 2.0f * lipLength;
    const F32 startOuterX = startEdge;
    const F32 endOuterRight = endEdge + endThickness;
    impl->startBracket.update({
        .instances = {{.rect = Snap({startOuterX, trackY, bracketSpan, trackHeight}), .visible = bracketsVisible,
                       .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
        .clip = Intersect(bounds, Snap({startOuterX - Px(ctx, 1.0f), trackY - Px(ctx, 1.0f), lipLength + Px(ctx, 1.0f), trackHeight + Px(ctx, 2.0f)})),
        .cornerRadius = bracketRounding,
        .borderWidth = startThickness,
        .borderColor = startColor,
        .strokeFringe = true,
    });
    impl->endBracket.update({
        .instances = {{.rect = Snap({endOuterRight - bracketSpan, trackY, bracketSpan, trackHeight}), .visible = bracketsVisible,
                       .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
        .clip = Intersect(bounds, Snap({endOuterRight - lipLength, trackY - Px(ctx, 1.0f), lipLength + Px(ctx, 1.0f), trackHeight + Px(ctx, 2.0f)})),
        .cornerRadius = bracketRounding,
        .borderWidth = endThickness,
        .borderColor = endColor,
        .strokeFringe = true,
    });

    const F32 needleWidth = std::max(1.0f, std::round(Px(ctx, kPlayheadWidth)));
    const F32 capWidth = std::max(1.0f, std::round(Px(ctx, playheadHovered ? kPlayheadCapWidth + 2.0f : kPlayheadCapWidth)));
    const F32 needleX = std::round(positionX - needleWidth * 0.5f);
    const F32 capX = std::round(needleX + (needleWidth - capWidth) * 0.5f);
    const F32 capHeight = Px(ctx, kPlayheadCapHeight);
    const bool headVisible = visible && timelineEnabled && config.loaded && innerWidth > 0.0f;
    const ColorRGBA<F32> headColor = ctx.color("text_primary");
    impl->playhead.update({
        .instances = {
            {.rect = Snap({needleX, timelineY + Px(ctx, 1.0f), needleWidth, timelineHeight - Px(ctx, 2.0f)}),
             .visible = headVisible, .backgroundColor = headColor},
            {.rect = Snap({capX, timelineY, capWidth, capHeight}),
             .visible = headVisible, .backgroundColor = headColor},
        },
        .clip = bounds,
        .cornerRadius = Px(ctx, kPlayheadRounding),
    });

    const ColorRGBA<F32> disabledIcon = WithAlpha(ctx.color("text_secondary"), kDisabledAlpha);
    std::vector<Label::Instance> iconInstances = {
        {.rect = impl->buttons[Play].rect, .str = config.playing ? ICON_LC_PAUSE : ICON_LC_PLAY, .visible = visible,
         .color = config.playing ? accent : ctx.color("contrast_btn_text"), .fontSize = fontSize * kPlayIconScale, .alignment = {1, 1}},
        {.rect = impl->buttons[Skip].rect, .str = ICON_LC_SKIP_BACK, .visible = visible,
         .color = !seekEnabled ? disabledIcon : (skipHovered ? ctx.color("text_primary") : ctx.color("text_secondary")),
         .fontSize = iconSize, .alignment = {1, 1}},
        {.rect = impl->buttons[Loop].rect, .str = ICON_LC_REPEAT, .visible = visible,
         .color = !timelineEnabled ? disabledIcon : (config.loop ? accent : (loopHovered ? ctx.color("text_primary") : ctx.color("text_secondary"))),
         .fontSize = iconSize, .alignment = {1, 1}},
    };
    if (showReset) {
        iconInstances.push_back({.rect = impl->buttons[Reset].rect, .str = ICON_LC_ROTATE_CCW, .visible = visible,
                                 .color = resetHovered ? ctx.color("text_primary") : ctx.color("text_secondary"),
                                 .fontSize = iconSize * kResetIconScale, .alignment = {1, 1}});
    }
    impl->icons.update({.instances = std::move(iconInstances), .clip = bounds, .fontName = Typography::IconFont, .maxCharacters = 16});

    const F32 readoutGap = Px(ctx, kReadoutGap);
    const F32 readoutPadX = Px(ctx, kReadoutPadX);
    const F32 controlsRight = (showReset ? impl->buttons[Reset].rect.right() : impl->buttons[Loop].rect.right()) + readoutGap;
    const F32 readoutWidth = std::max(0.0f, innerRight - controlsRight);
    const auto [primaryText, secondaryText] = impl->buildReadout(position, start, end);
    const F32 secondaryWidth = secondaryText.empty() ? 0.0f : impl->metrics.measure(Typography::MonoFont, secondaryText, readoutSize);
    const F32 primaryWidth = primaryText.empty() ? 0.0f : impl->metrics.measure(Typography::MonoFont, primaryText, readoutSize);
    const bool draggingBound = impl->dragMode == DragMode::StartBound || impl->dragMode == DragMode::EndBound;
    const std::string throughputText = (!config.streaming && config.loaded && !draggingBound &&
                                        config.throughputMBs > 0.0f && std::isfinite(config.throughputMBs))
                                           ? jst::fmt::format("{:.1f} MB/s", config.throughputMBs)
                                           : std::string{};
    const F32 throughputWidth = throughputText.empty() ? 0.0f : impl->metrics.measure(Typography::MonoFont, throughputText, readoutSize);
    const ColorRGBA<F32> primaryColor = draggingBound ? accent
                                                      : ((config.streaming || config.loaded) ? ctx.color("text_primary")
                                                                                             : ctx.color("text_secondary"));
    const ColorRGBA<F32> secondaryColor = draggingBound ? ctx.color("text_primary")
                                                        : (config.streaming ? accent : ctx.color("text_secondary"));
    const F32 maxTimeTextWidth = std::max(0.0f, readoutWidth - 2.0f * readoutPadX);
    bool showPrimary = !primaryText.empty();
    bool showSecondary = !secondaryText.empty();
    if (primaryWidth + secondaryWidth > maxTimeTextWidth) {
        if (draggingBound) {
            showPrimary = false;
            showSecondary = !secondaryText.empty() && secondaryWidth <= maxTimeTextWidth;
        } else if (!primaryText.empty()) {
            showSecondary = false;
            showPrimary = primaryWidth <= maxTimeTextWidth;
        } else {
            showSecondary = secondaryWidth <= maxTimeTextWidth;
        }
    }
    const F32 activeSecondaryWidth = showSecondary ? secondaryWidth : 0.0f;
    const F32 activePrimaryWidth = showPrimary ? primaryWidth : 0.0f;
    const bool showTimeWell = showPrimary || showSecondary;
    const F32 timeWellWidth = showTimeWell ? (activePrimaryWidth + activeSecondaryWidth + 2.0f * readoutPadX) : 0.0f;
    const F32 throughputWellWidth = throughputText.empty() ? 0.0f : (throughputWidth + 2.0f * readoutPadX);
    const bool showThroughput = !throughputText.empty() &&
                                showTimeWell &&
                                (throughputWellWidth + buttonGap + timeWellWidth <= readoutWidth);
    const F32 timeWellX = std::max(controlsRight, innerRight - timeWellWidth);
    const F32 secondaryRight = innerRight - readoutPadX;
    const F32 secondaryX = std::max(timeWellX + readoutPadX, secondaryRight - activeSecondaryWidth);
    const F32 primaryX = std::max(timeWellX + readoutPadX, secondaryX - activePrimaryWidth);
    const F32 throughputWellRight = std::max(controlsRight, timeWellX - buttonGap);
    const F32 throughputWellX = std::max(controlsRight, throughputWellRight - throughputWellWidth);
    std::vector<Box::Instance> pillInstances;
    if (visible && showTimeWell) {
        pillInstances.push_back({.rect = Snap({timeWellX, topY, innerRight - timeWellX, buttonSize}),
                                 .visible = true,
                                 .backgroundColor = ctx.color("node_background")});
    }
    if (visible && showThroughput) {
        pillInstances.push_back({.rect = Snap({throughputWellX, topY, throughputWellRight - throughputWellX, buttonSize}),
                                 .visible = true,
                                 .backgroundColor = ctx.color("node_background")});
    }
    impl->readoutPills.update({
        .instances = std::move(pillInstances),
        .clip = bounds,
        .cornerRadius = Px(ctx, kFrameRounding),
        .borderWidth = borderWidth,
        .borderColor = WithAlpha(ctx.color("button_outline"), kReadoutOutlineAlpha),
        .strokeFringe = true,
    });
    impl->readout.update({
        .instances = {
            {.rect = {throughputWellX + readoutPadX, topY, std::max(0.0f, throughputWellWidth - 2.0f * readoutPadX), buttonSize},
             .str = throughputText, .visible = visible && readoutWidth > 0.0f && showThroughput,
             .color = ctx.color("text_secondary"), .fontSize = readoutSize, .alignment = {2, 1}},
            {.rect = {primaryX, topY, std::max(0.0f, secondaryX - primaryX), buttonSize}, .str = primaryText,
             .visible = visible && readoutWidth > 0.0f && showPrimary, .color = primaryColor,
             .fontSize = readoutSize, .alignment = {2, 1}},
            {.rect = {secondaryX, topY, std::max(0.0f, secondaryRight - secondaryX), buttonSize}, .str = secondaryText,
             .visible = visible && readoutWidth > 0.0f && showSecondary, .color = secondaryColor,
             .fontSize = readoutSize, .alignment = {2, 1}},
        },
        .clip = Intersect(bounds, {controlsRight, topY, readoutWidth, buttonSize}),
        .fontName = Typography::MonoFont,
        .maxCharacters = 96,
    });

    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->playButton, &impl->secondaryButtons, &impl->disabledButtons,
             &impl->loopActiveButton, &impl->trackWell, &impl->trackShapes, &impl->windowShapes,
             &impl->startBracket, &impl->endBracket, &impl->playhead, &impl->icons, &impl->readout}) {
        layoutChild(ctx, *child, bounds);
    }
}

std::optional<SurfaceCursor> NodePlayback::cursorAt(const Extent2D<F32>& point) const {
    if (!Intersect(frame(), clip()).contains(point.x, point.y)) {
        return std::nullopt;
    }
    if (impl->dragMode == DragMode::StartBound || impl->dragMode == DragMode::EndBound) {
        return SurfaceCursor::ResizeEW;
    }
    if (impl->dragMode == DragMode::Playhead || impl->buttons[Play].rect.contains(point.x, point.y)) {
        return SurfaceCursor::Hand;
    }
    if (!impl->config.streaming) {
        if ((impl->seekEnabled() && impl->buttons[Skip].rect.contains(point.x, point.y)) ||
            impl->buttons[Loop].rect.contains(point.x, point.y) ||
            impl->buttons[Reset].rect.contains(point.x, point.y)) {
            return SurfaceCursor::Hand;
        }
        const DragMode hit = impl->classifyTimelineHit(point);
        if (hit == DragMode::StartBound || hit == DragMode::EndBound) {
            return SurfaceCursor::ResizeEW;
        }
        if (hit == DragMode::Playhead) {
            return SurfaceCursor::Hand;
        }
    }
    return std::nullopt;
}

bool NodePlayback::mouseEvent(const MouseEvent& event) {
    const Rect visibleBounds = Intersect(frame(), clip());
    const bool timelineEnabled = !impl->config.streaming;
    const bool seekEnabled = impl->seekEnabled();

    if (event.type == MouseEventType::Click && event.button == MouseButton::Left) {
        const std::array<bool, ButtonCount> enabled = {true, seekEnabled, timelineEnabled, timelineEnabled && impl->isTrimmed()};
        for (U64 i = 0; i < ButtonCount; ++i) {
            const Rect buttonHit = Intersect(impl->buttons[i].rect, visibleBounds);
            if (enabled[i] && impl->buttons[i].press.click(event, buttonHit)) {
                invalidate(Dirty::Layout);
                return true;
            }
        }
        if (!visibleBounds.contains(event.position.x, event.position.y)) {
            return false;
        }
        const DragMode hit = impl->classifyTimelineHit(event.position);
        if (hit == DragMode::StartBound || hit == DragMode::EndBound) {
            if (event.clicks >= 2) {
                impl->dragMode = DragMode::None;
                impl->dragStart.reset();
                impl->dragEnd.reset();
                invalidate(Dirty::Layout);
                if (impl->config.onBoundsChange) {
                    impl->config.onBoundsChange(0.0f, 1.0f);
                }
                return true;
            }
            impl->dragMode = hit;
            impl->hoverTrackX.reset();
            invalidate(Dirty::Layout);
            requestCursor(SurfaceCursor::ResizeEW);
            return true;
        }
        if (hit == DragMode::Playhead) {
            impl->dragMode = DragMode::Playhead;
            impl->hoverTrackX.reset();
            impl->updateDrag(*this, event.position.x);
            invalidate(Dirty::Layout);
            requestCursor(SurfaceCursor::Hand);
            return true;
        }
        return false;
    }

    if (event.type == MouseEventType::Move) {
        if (impl->dragMode != DragMode::None) {
            impl->updateDrag(*this, event.position.x);
            requestCursor(impl->dragMode == DragMode::Playhead ? SurfaceCursor::Hand : SurfaceCursor::ResizeEW);
            return true;
        }
        const bool moved = impl->trackPointer(event, visibleBounds);
        std::optional<F32> nextHoverX;
        if (visibleBounds.contains(event.position.x, event.position.y) &&
            impl->classifyTimelineHit(event.position) == DragMode::Playhead) {
            nextHoverX = std::round(event.position.x);
        }
        const bool hoverChanged = nextHoverX != impl->hoverTrackX;
        impl->hoverTrackX = nextHoverX;
        if (moved || hoverChanged) {
            invalidate(Dirty::Layout);
        }
        return false;
    }

    if (event.type == MouseEventType::Leave || event.type == MouseEventType::Cancel) {
        bool changed = impl->trackPointer(event, visibleBounds);
        if (impl->hoverTrackX.has_value()) {
            impl->hoverTrackX.reset();
            changed = true;
        }
        for (auto& button : impl->buttons) {
            if (button.press.pressed) {
                button.press.pressed = false;
                changed = true;
            }
        }
        if (event.type == MouseEventType::Cancel && impl->dragMode != DragMode::None) {
            impl->dragMode = DragMode::None;
            impl->dragPosition.reset();
            impl->dragStart.reset();
            impl->dragEnd.reset();
            changed = true;
        }
        if (changed) {
            invalidate(Dirty::Layout);
        }
        return false;
    }

    if (event.type == MouseEventType::Release && event.button == MouseButton::Left) {
        if (impl->dragMode != DragMode::None) {
            impl->dragMode = DragMode::None;
            impl->dragPosition.reset();
            impl->dragStart.reset();
            impl->dragEnd.reset();
            invalidate(Dirty::Layout);
            return true;
        }
        for (U64 i = 0; i < ButtonCount; ++i) {
            if (!impl->buttons[i].press.pressed) {
                continue;
            }
            const Rect buttonHit = Intersect(impl->buttons[i].rect, visibleBounds);
            const bool inside = impl->buttons[i].press.release(event, buttonHit);
            invalidate(Dirty::Layout);
            if (!inside) {
                return true;
            }
            if (i == Play && impl->config.onPlayingChange) {
                impl->config.onPlayingChange(!impl->config.playing);
            } else if (i == Skip && seekEnabled && impl->config.onSeek) {
                impl->config.onSeek(impl->effectiveStart());
            } else if (i == Loop && timelineEnabled && impl->config.onLoopChange) {
                impl->config.onLoopChange(!impl->config.loop);
            } else if (i == Reset && timelineEnabled && impl->config.onBoundsChange) {
                impl->config.onBoundsChange(0.0f, 1.0f);
            }
            return true;
        }
    }

    return false;
}

}  // namespace Jetstream::Sakura
