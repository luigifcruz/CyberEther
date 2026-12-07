#include <jetstream/render/sakura/components/node/level_meter.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>

#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kChannelLabelGap = 4.0f;
constexpr F32 kWellInset = 5.0f;
constexpr F32 kSegmentWidth = 2.5f;
constexpr F32 kSegmentGap = 1.5f;
constexpr F32 kSegmentRounding = 1.0f;
constexpr F32 kSegmentLitAlpha = 0.9f;
constexpr F32 kSegmentDimAlpha = 0.10f;
constexpr F32 kLegendGap = 3.0f;
constexpr F32 kTextScale = 0.86f;
constexpr F32 kMeterFloorDb = -60.0f;
constexpr F32 kMeterWarnDb = -12.0f;
constexpr F32 kMeterHotDb = -3.0f;
constexpr F32 kReleaseDbPerSecond = 24.0f;
constexpr F32 kPeakHoldSeconds = 1.0f;
constexpr F64 kMaxFrameSeconds = 0.1;
constexpr std::array<F32, 6> kLegendDb = {-48.0f, -36.0f, -24.0f, -12.0f, -6.0f, 0.0f};

F32 ToDb(const F32 linear) {
    return linear > 0.0f && std::isfinite(linear) ? std::max(20.0f * std::log10(linear), kMeterFloorDb) : kMeterFloorDb;
}

F32 MeterFraction(const F32 db) {
    return std::clamp((db - kMeterFloorDb) / -kMeterFloorDb, 0.0f, 1.0f);
}

}  // namespace

struct NodeLevelMeter::Impl {
    struct Ballistics {
        F32 shownDb = kMeterFloorDb;
        F32 peakDb = kMeterFloorDb;
        F64 peakTime = 0.0;

        void advance(const F32 level, const F32 peak, const F64 now, const F32 elapsed) {
            shownDb = std::max(ToDb(level), std::max(shownDb - kReleaseDbPerSecond * elapsed, kMeterFloorDb));
            const F32 incoming = ToDb(peak);
            if (incoming >= peakDb) {
                peakDb = incoming;
                peakTime = now;
            } else if (now - peakTime > kPeakHoldSeconds) {
                peakDb = std::max(incoming, std::max(peakDb - kReleaseDbPerSecond * elapsed, kMeterFloorDb));
            }
        }

        bool settled(const F32 level, const F32 peak) const {
            return shownDb <= ToDb(level) && peakDb <= ToDb(peak);
        }
    };

    Config config;
    Box well;
    Box segments;
    Label scale;
    TextMetrics metrics;
    std::array<Ballistics, 2> meters;
    F64 lastTime = -1.0;

    U64 channels() const {
        return std::clamp<U64>(config.channels, 1, 2);
    }
};

NodeLevelMeter::NodeLevelMeter() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{&impl->well, &impl->segments, &impl->scale}) {
        addChild(*child);
    }
}

NodeLevelMeter::~NodeLevelMeter() = default;

void NodeLevelMeter::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    if (config.id != impl->config.id) {
        impl->meters = {};
        impl->lastTime = -1.0;
    }
    impl->config = std::move(config);
}

Extent2D<F32> NodeLevelMeter::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 height = 2.0f * std::round(Px(ctx, kWellInset)) + 3.0f * std::round(Px(ctx, NodeFontOf(ctx) * kTextScale)) +
                       2.0f * std::round(Px(ctx, kLegendGap));
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodeLevelMeter::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    const bool visible = !bounds.empty();
    impl->metrics.setWindow(ctx.render);

    const F32 elapsed = impl->lastTime < 0.0 ? 0.0f
                                             : static_cast<F32>(std::clamp(ctx.time - impl->lastTime, 0.0, kMaxFrameSeconds));
    impl->lastTime = ctx.time;
    const std::array<F32, 2> levels = {config.levelLeft, config.levelRight};
    const std::array<F32, 2> peaks = {config.peakLeft, config.peakRight};
    for (U64 c = 0; c < 2; ++c) {
        impl->meters[c].advance(levels[c], peaks[c], ctx.time, elapsed);
    }

    const F32 textSize = std::round(Px(ctx, NodeFontOf(ctx) * kTextScale));
    const F32 inset = std::round(Px(ctx, kWellInset));
    const F32 legendGap = std::round(Px(ctx, kLegendGap));
    const F32 labelGap = std::round(Px(ctx, kChannelLabelGap));
    const U64 channels = impl->channels();
    const ColorRGBA<F32> secondary = ctx.color("text_secondary");

    const Rect wellRect = Snap({bounds.x, bounds.y, bounds.width, 2.0f * inset + 3.0f * textSize + 2.0f * legendGap});
    const bool wellVisible = visible && !wellRect.empty();

    impl->well.update({
        .instances = {{.rect = wellRect, .visible = wellVisible, .backgroundColor = ctx.color("node_background")}},
        .clip = bounds,
        .cornerRadius = Px(ctx, kFrameRounding),
        .borderWidth = Px(ctx, 1.0f),
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
    });

    const F32 segmentWidth = std::max(1.0f, std::round(Px(ctx, kSegmentWidth)));
    const F32 segmentGap = std::max(1.0f, std::round(Px(ctx, kSegmentGap)));
    const F32 labelColumn = std::round(impl->metrics.measure(Typography::DisplayFont, "dB", textSize) + labelGap);
    const F32 ladderWidth = std::max(0.0f, wellRect.width - 2.0f * inset - labelColumn);
    const U64 count = static_cast<U64>(std::max(0.0f, std::floor((ladderWidth + segmentGap) / (segmentWidth + segmentGap))));
    const F32 usedWidth = count > 0 ? static_cast<F32>(count) * (segmentWidth + segmentGap) - segmentGap : 0.0f;
    const F32 ladderX = std::round(wellRect.x + inset + labelColumn + (ladderWidth - usedWidth) * 0.5f);
    const F32 middleY = wellRect.y + inset + textSize + legendGap;
    const F32 barHeight = channels == 2 ? textSize : 2.0f * textSize;
    const F32 scaleY = channels == 2 ? middleY : wellRect.y + inset + barHeight + legendGap;

    std::vector<Box::Instance> segmentInstances;
    segmentInstances.reserve(count * channels);
    std::vector<Label::Instance> textInstances;
    for (U64 c = 0; c < channels; ++c) {
        const F32 rowY = c == 0 ? wellRect.y + inset : middleY + textSize + legendGap;
        const auto& meter = impl->meters[c];
        const U64 peakIndex = count > 0 && meter.peakDb > kMeterFloorDb
                                  ? std::min<U64>(count - 1, static_cast<U64>(MeterFraction(meter.peakDb) * static_cast<F32>(count)))
                                  : count;
        for (U64 i = 0; i < count; ++i) {
            const F32 db = kMeterFloorDb + (static_cast<F32>(i) + 0.5f) / static_cast<F32>(count) * -kMeterFloorDb;
            const bool lit = db <= meter.shownDb || i == peakIndex;
            const ColorRGBA<F32> hue = ctx.color(db > kMeterHotDb ? "error_red" : (db > kMeterWarnDb ? "status_warning" : "success_green"));
            segmentInstances.push_back({
                .rect = Snap({ladderX + static_cast<F32>(i) * (segmentWidth + segmentGap), rowY, segmentWidth, barHeight}),
                .visible = wellVisible,
                .backgroundColor = lit ? WithAlpha(hue, kSegmentLitAlpha) : WithAlpha(secondary, kSegmentDimAlpha),
            });
        }
        if (channels == 2) {
            textInstances.push_back({.rect = {wellRect.x + inset, rowY, labelColumn - labelGap, barHeight}, .str = c == 0 ? "L" : "R",
                                     .visible = wellVisible, .color = secondary, .fontSize = textSize, .alignment = {1, 1}});
        }
    }
    impl->segments.update({
        .instances = std::move(segmentInstances),
        .clip = wellRect,
        .cornerRadius = Px(ctx, kSegmentRounding),
    });

    for (const F32 db : kLegendDb) {
        const F32 x = std::round(ladderX + usedWidth * MeterFraction(db));
        const std::string label = jst::fmt::format("{:.0f}", db);
        const F32 width = impl->metrics.measure(Typography::DisplayFont, label, textSize);
        const F32 labelX = db == 0.0f ? x - width : x - width * 0.5f;
        textInstances.push_back({.rect = {labelX, scaleY, width, textSize}, .str = label, .visible = wellVisible && count > 0,
                                 .color = secondary, .fontSize = textSize, .alignment = {0, 1}});
    }
    textInstances.push_back({.rect = {wellRect.x + inset, scaleY, labelColumn - labelGap, textSize}, .str = "dB",
                             .visible = wellVisible, .color = secondary, .fontSize = textSize, .alignment = {1, 1}});
    impl->scale.update({
        .instances = std::move(textInstances),
        .clip = bounds,
        .fontName = Typography::DisplayFont,
        .maxCharacters = 64,
    });

    for (Component* child : std::initializer_list<Component*>{&impl->well, &impl->segments, &impl->scale}) {
        layoutChild(ctx, *child, bounds);
    }
    bool settling = false;
    for (U64 c = 0; c < channels; ++c) {
        settling = settling || !impl->meters[c].settled(levels[c], peaks[c]);
    }
    if (wellVisible && settling && !Intersect(wellRect, clip()).empty()) {
        requestFrame();
    }
}

}  // namespace Jetstream::Sakura
