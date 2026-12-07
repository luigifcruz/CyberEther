#include <jetstream/render/sakura/components/node/level_meter.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>

#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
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
constexpr F32 kMonoBarScale = 1.5f;
constexpr F32 kMarkerWidth = 2.5f;
constexpr F32 kMarkerCapWidth = 8.0f;
constexpr F32 kMarkerCapHeight = 4.0f;
constexpr F32 kMarkerRounding = 1.5f;
constexpr F32 kMarkerOverhang = 4.0f;
constexpr F32 kMarkerShadowSoftness = 6.0f;
constexpr F32 kMarkerShadowAlpha = 0.6f;
constexpr F32 kMeterWarnDb = -12.0f;
constexpr F32 kMeterHotDb = -3.0f;
constexpr F32 kReleaseDbPerSecond = 24.0f;
constexpr F32 kPeakHoldSeconds = 1.0f;
constexpr F64 kMaxFrameSeconds = 0.1;

F32 ToDb(const F32 linear, const F32 floorDb) {
    return linear > 0.0f && std::isfinite(linear) ? std::max(20.0f * std::log10(linear), floorDb) : floorDb;
}

}  // namespace

struct NodeLevelMeter::Impl {
    struct Ballistics {
        F32 shownDb = -std::numeric_limits<F32>::infinity();
        F32 peakDb = -std::numeric_limits<F32>::infinity();
        F64 peakTime = 0.0;

        void advance(const F32 level, const F32 peak, const F32 floorDb, const F64 now, const F32 elapsed) {
            shownDb = std::max(ToDb(level, floorDb), std::max(shownDb - kReleaseDbPerSecond * elapsed, floorDb));
            const F32 incoming = ToDb(peak, floorDb);
            if (incoming >= peakDb) {
                peakDb = incoming;
                peakTime = now;
            } else if (now - peakTime > kPeakHoldSeconds) {
                peakDb = std::max(incoming, std::max(peakDb - kReleaseDbPerSecond * elapsed, floorDb));
            }
        }

        bool settled(const F32 level, const F32 peak, const F32 floorDb) const {
            return shownDb <= ToDb(level, floorDb) && peakDb <= ToDb(peak, floorDb);
        }
    };

    Config config;
    Box well;
    Box segments;
    Box markerShadow;
    Box marker;
    Label scale;
    TextMetrics metrics;
    std::array<Ballistics, 2> meters;
    F64 lastTime = -1.0;
    F32 ladderX = 0.0f;
    F32 ladderWidth = 0.0f;

    U64 channels() const {
        return std::clamp<U64>(config.channels, 1, 2);
    }

    F32 span() const {
        return std::max(config.ceilingDb - config.floorDb, 1e-3f);
    }

    F32 fraction(const F32 db) const {
        return std::clamp((db - config.floorDb) / span(), 0.0f, 1.0f);
    }
};

NodeLevelMeter::NodeLevelMeter() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{&impl->well, &impl->segments, &impl->markerShadow, &impl->marker, &impl->scale}) {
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

F32 NodeLevelMeter::levelAt(const F32 x) const {
    const F32 fraction = impl->ladderWidth > 0.0f ? std::clamp((x - impl->ladderX) / impl->ladderWidth, 0.0f, 1.0f) : 0.0f;
    return std::pow(10.0f, (impl->config.floorDb + fraction * impl->span()) / 20.0f);
}

Extent2D<F32> NodeLevelMeter::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 overhang = impl->config.marker ? std::round(Px(ctx, kMarkerOverhang)) : 0.0f;
    const F32 text = std::round(Px(ctx, NodeFontOf(ctx) * kTextScale));
    const F32 bars = impl->channels() == 2 ? 2.0f * text : std::round(text * kMonoBarScale);
    const F32 gaps = impl->channels() == 2 ? 2.0f : 1.0f;
    const F32 height = overhang + 2.0f * std::round(Px(ctx, kWellInset)) + bars + text + gaps * std::round(Px(ctx, kLegendGap));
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
        if (config.hold) {
            impl->meters[c].advance(levels[c], peaks[c], config.floorDb, ctx.time, elapsed);
        } else {
            impl->meters[c].shownDb = ToDb(levels[c], config.floorDb);
            impl->meters[c].peakDb = config.floorDb;
        }
    }

    const F32 textSize = std::round(Px(ctx, NodeFontOf(ctx) * kTextScale));
    const F32 inset = std::round(Px(ctx, kWellInset));
    const F32 legendGap = std::round(Px(ctx, kLegendGap));
    const F32 labelGap = std::round(Px(ctx, kChannelLabelGap));
    const U64 channels = impl->channels();
    const ColorRGBA<F32> secondary = ctx.color("text_secondary");

    const F32 overhang = config.marker ? std::round(Px(ctx, kMarkerOverhang)) : 0.0f;
    const F32 barHeight = channels == 2 ? textSize : std::round(textSize * kMonoBarScale);
    const F32 bars = channels == 2 ? 2.0f * barHeight : barHeight;
    const F32 gaps = channels == 2 ? 2.0f : 1.0f;
    const Rect wellRect = Snap({bounds.x, bounds.y + overhang, bounds.width, 2.0f * inset + bars + textSize + gaps * legendGap});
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
    impl->ladderX = ladderX;
    impl->ladderWidth = usedWidth;
    const F32 middleY = wellRect.y + inset + textSize + legendGap;
    const F32 scaleY = channels == 2 ? middleY : wellRect.y + inset + barHeight + legendGap;

    std::vector<Box::Instance> segmentInstances;
    segmentInstances.reserve(count * channels);
    std::vector<Label::Instance> textInstances;
    for (U64 c = 0; c < channels; ++c) {
        const F32 rowY = c == 0 ? wellRect.y + inset : middleY + textSize + legendGap;
        const auto& meter = impl->meters[c];
        const U64 peakIndex = count > 0 && meter.peakDb > config.floorDb
                                  ? std::min<U64>(count - 1, static_cast<U64>(impl->fraction(meter.peakDb) * static_cast<F32>(count)))
                                  : count;
        for (U64 i = 0; i < count; ++i) {
            const F32 db = config.floorDb + (static_cast<F32>(i) + 0.5f) / static_cast<F32>(count) * impl->span();
            const bool lit = db <= meter.shownDb || i == peakIndex;
            const ColorRGBA<F32> hue = !config.litColorKey.empty()
                                           ? ctx.color(config.litColorKey)
                                           : ctx.color(db > kMeterHotDb ? "error_red" : (db > kMeterWarnDb ? "status_warning" : "success_green"));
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

    const F32 markerWidth = std::max(1.0f, std::round(Px(ctx, kMarkerWidth)));
    const F32 capWidth = std::max(1.0f, std::round(Px(ctx, kMarkerCapWidth)));
    const F32 markerCenter = config.marker ? ladderX + usedWidth * impl->fraction(ToDb(*config.marker, config.floorDb)) : 0.0f;
    const F32 needleX = std::round(markerCenter - markerWidth * 0.5f);
    const F32 capX = std::round(needleX + (markerWidth - capWidth) * 0.5f);
    const F32 needleTop = wellRect.y - overhang;
    const F32 needleBottom = channels == 2 ? wellRect.bottom() - inset : wellRect.y + inset + barHeight + inset;
    const bool markerVisible = wellVisible && config.marker.has_value() && count > 0;
    const F32 shadowSoftness = Px(ctx, kMarkerShadowSoftness);
    impl->markerShadow.update({
        .instances = {{.rect = {capX - shadowSoftness, needleTop - shadowSoftness, capWidth + 2.0f * shadowSoftness,
                                needleBottom - needleTop + 2.0f * shadowSoftness},
                       .visible = markerVisible,
                       .backgroundColor = WithAlpha(ctx.color("node_background"), kMarkerShadowAlpha)}},
        .clip = wellRect,
        .cornerRadius = capWidth * 0.5f + shadowSoftness,
        .softness = shadowSoftness,
    });
    impl->marker.update({
        .instances = {
            {.rect = Snap({needleX, needleTop, markerWidth, needleBottom - needleTop}), .visible = markerVisible,
             .backgroundColor = ctx.color("text_primary")},
            {.rect = Snap({capX, needleTop, capWidth, std::round(Px(ctx, kMarkerCapHeight))}), .visible = markerVisible,
             .backgroundColor = ctx.color("text_primary")},
        },
        .clip = bounds,
        .cornerRadius = Px(ctx, kMarkerRounding),
    });

    for (const F32 db : config.legendDb) {
        const F32 x = std::round(ladderX + usedWidth * impl->fraction(db));
        const std::string label = db > 0.0f ? jst::fmt::format("+{:.0f}", db) : jst::fmt::format("{:.0f}", db);
        const F32 width = impl->metrics.measure(Typography::DisplayFont, label, textSize);
        const F32 labelX = db >= config.ceilingDb ? x - width : (db <= config.floorDb ? x : x - width * 0.5f);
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

    for (Component* child : std::initializer_list<Component*>{&impl->well, &impl->segments, &impl->markerShadow, &impl->marker, &impl->scale}) {
        layoutChild(ctx, *child, bounds);
    }
    bool settling = false;
    for (U64 c = 0; c < channels; ++c) {
        settling = settling || !impl->meters[c].settled(levels[c], peaks[c], config.floorDb);
    }
    if (wellVisible && settling && !Intersect(wellRect, clip()).empty()) {
        requestFrame();
    }
}

}  // namespace Jetstream::Sakura
