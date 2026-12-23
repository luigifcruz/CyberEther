#include <jetstream/render/sakura/components/node/stream_scope.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>

#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"
#include "pointer.hh"

#include <algorithm>
#include <cmath>
#include <tuple>
#include <utility>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kScopeHeight = 46.0f;
constexpr F32 kCompactScopeHeight = 38.0f;
constexpr F32 kScopeInset = 4.0f;
constexpr F32 kGutterPadX = 12.0f;
constexpr F32 kCaptionGap = 2.0f;
constexpr F32 kBarPitch = 4.0f;
constexpr F32 kReadoutHeight = 28.0f;
constexpr F32 kCompactReadoutHeight = 22.0f;
constexpr F32 kReadoutPadX = 8.0f;
constexpr F32 kTextScale = 0.86f;
constexpr F32 kLabelScale = 0.93f;
constexpr F32 kQuietBarAlpha = 0.55f;
constexpr F32 kIdleBarAlpha = 0.28f;
constexpr F32 kIdleBarHeight = 2.0f;
constexpr F32 kTickBarHeight = 5.0f;
constexpr U64 kTickEvery = 16;
constexpr F32 kDashLength = 4.0f;
constexpr F32 kDashGap = 3.0f;
constexpr U64 kMaxDashes = 96;
constexpr F32 kThresholdLabelScale = 0.72f;
constexpr F32 kThresholdShadowSoftness = 5.0f;
constexpr F32 kThresholdShadowAlpha = 0.7f;
constexpr F32 kToneFillAlpha = 0.12f;
constexpr U64 kTextCharacters = 64;
constexpr U64 kThresholdCharacters = 8;
constexpr const char* kWidestFill = "100%";
constexpr const char* kWidestCompactFill = "100.0%";
constexpr const char* kWidestLoss = "100.0%";
constexpr F32 kLabelColumnShare = 0.25f;
constexpr F32 kLossValuePadX = 16.0f;

}  // namespace

struct NodeStreamScope::Impl {
    struct Plan {
        F32 scopeHeight = 0.0f;
        F32 readoutHeight = 0.0f;
        F32 gutterWidth = 0.0f;
        F32 labelWidth = 0.0f;
        F32 lossWidth = 0.0f;
        bool stacked = false;
        bool rate = false;
        bool loss = false;
        bool rateCompact = false;
        bool lossCompact = false;

        U64 rows() const {
            if (stacked) {
                return (rate ? 1 : 0) + (loss ? 1 : 0);
            }
            return rate || loss ? 1 : 0;
        }
    };

    Config config;
    Box panel;
    Box bars;
    Box thresholdShadow;
    Box threshold;
    Box tones;
    Box divider;
    Label fill;
    Label thresholdLabel;
    Label caption;
    Label readoutTexts;
    Label readoutLabels;
    TextMetrics metrics;
    Rect scopeRect;
    Rect rateRect;
    Rect lossRect;
    Pointer pointer;

    Plan plan(const Context& ctx, const F32 available) {
        metrics.setWindow(ctx.render);
        const F32 width = std::floor(available);
        const F32 fontSize = Px(ctx, NodeFontOf(ctx));
        const F32 textSize = std::round(fontSize * kTextScale);
        const F32 labelSize = std::round(fontSize * kLabelScale);
        const F32 hairline = Hairline(ctx);
        const F32 readoutPad = std::round(Px(ctx, kReadoutPadX));
        const auto* widest = config.compact ? kWidestCompactFill : kWidestFill;
        const F32 gutterText = std::max({metrics.measure(Typography::MonoFont, widest, fontSize),
                                         metrics.measure(Typography::MonoFont, config.fill.text, fontSize),
                                         metrics.measure(Typography::DisplayFont, config.caption, labelSize)});

        Plan plan;
        plan.scopeHeight = std::round(Px(ctx, config.compact ? kCompactScopeHeight : kScopeHeight));
        plan.readoutHeight = std::round(Px(ctx, config.compact ? kCompactReadoutHeight : kReadoutHeight));
        plan.gutterWidth = std::min(width, std::round(gutterText + 2.0f * std::round(Px(ctx, kGutterPadX))));
        const auto fits = [&](const Readout& readout, const std::string& text, const F32 cellWidth) {
            if (readout.label.empty()) {
                return metrics.measure(Typography::MonoFont, text, textSize) + 2.0f * readoutPad <= cellWidth;
            }
            const F32 labelText = metrics.measure(Typography::DisplayFont, readout.label, labelSize);
            const F32 valueText = metrics.measure(Typography::MonoFont, text, textSize);
            return labelText + readoutPad <= plan.labelWidth &&
                   valueText + 2.0f * readoutPad <= cellWidth - plan.labelWidth - hairline;
        };
        const auto pick = [&](const Readout& readout, const F32 cellWidth, bool& compact) {
            compact = false;
            if (fits(readout, readout.text, cellWidth)) {
                return true;
            }
            compact = !readout.compact.empty() && fits(readout, readout.compact, cellWidth);
            return compact;
        };

        const bool hasRate = !config.rate.text.empty();
        const bool hasLoss = !config.loss.text.empty();
        if (hasRate && hasLoss) {
            plan.labelWidth = std::max(0.0f, std::min(plan.gutterWidth, width * kLabelColumnShare));
            const F32 lossValueWidth = std::max(metrics.measure(Typography::MonoFont, kWidestLoss, textSize),
                                                metrics.measure(Typography::MonoFont, config.loss.text, textSize));
            plan.lossWidth = std::round(plan.labelWidth + hairline + lossValueWidth +
                                        2.0f * std::round(Px(ctx, kLossValuePadX)));
            if (width - plan.lossWidth >= plan.labelWidth && pick(config.rate, width - plan.lossWidth, plan.rateCompact) &&
                pick(config.loss, plan.lossWidth, plan.lossCompact)) {
                plan.rate = true;
                plan.loss = true;
                return plan;
            }
            plan.stacked = true;
        }
        F32 labelsWidth = 0.0f;
        for (const auto* readout : {&config.rate, &config.loss}) {
            if (!readout->text.empty() && !readout->label.empty()) {
                labelsWidth = std::max(labelsWidth, metrics.measure(Typography::DisplayFont, readout->label, labelSize));
            }
        }
        for (const F32 labelWidth : {plan.gutterWidth, std::ceil(labelsWidth + readoutPad)}) {
            plan.labelWidth = std::max(0.0f, labelWidth);
            plan.rate = hasRate && pick(config.rate, width, plan.rateCompact);
            plan.loss = hasLoss && pick(config.loss, width, plan.lossCompact);
            if (plan.rate == hasRate && plan.loss == hasLoss) {
                break;
            }
        }
        return plan;
    }
};

NodeStreamScope::NodeStreamScope() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{
             &impl->panel, &impl->tones, &impl->bars, &impl->thresholdShadow, &impl->threshold, &impl->divider,
             &impl->fill, &impl->thresholdLabel, &impl->caption, &impl->readoutTexts, &impl->readoutLabels}) {
        addChild(*child);
    }
}

NodeStreamScope::~NodeStreamScope() = default;

void NodeStreamScope::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    impl->config = std::move(config);
}

Extent2D<F32> NodeStreamScope::measure(const Context& ctx, Extent2D<F32> available) {
    const auto plan = impl->plan(ctx, available.x);
    const F32 height = plan.scopeHeight + static_cast<F32>(plan.rows()) * plan.readoutHeight;
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodeStreamScope::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    const bool visible = !bounds.empty();
    const auto plan = impl->plan(ctx, bounds.width);

    const F32 rounding = Px(ctx, kFrameRounding);
    const F32 borderWidth = Px(ctx, 1.0f);
    const F32 hairline = Hairline(ctx);
    const F32 fontSize = Px(ctx, NodeFontOf(ctx));
    const F32 textSize = std::round(fontSize * kTextScale);
    const F32 labelSize = std::round(fontSize * kLabelScale);
    const ColorRGBA<F32> primary = ctx.color("text_primary");
    const ColorRGBA<F32> secondary = ctx.color("text_secondary");
    const auto textColor = [&](const std::string& key) {
        return key.empty() ? primary : ctx.color(key);
    };

    const Rect card = Snap(bounds);
    const Rect well = Snap({bounds.x, bounds.y, bounds.width, std::min(bounds.height, plan.scopeHeight)});
    const bool wellVisible = visible && !well.empty();
    impl->scopeRect = Intersect(well, Intersect(bounds, clip()));
    impl->panel.update({
        .instances = {{.rect = card, .visible = visible, .backgroundColor = ctx.color("node_background")}},
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = borderWidth,
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
    });

    const F32 gutterRight = std::min(well.right(), well.x + plan.gutterWidth);
    const F32 captionGap = std::round(Px(ctx, kCaptionGap));
    const F32 blockTop = std::round(well.y + (well.height - fontSize - captionGap - labelSize) * 0.5f);
    impl->fill.update({
        .instances = {{.rect = {well.x, blockTop, gutterRight - well.x, fontSize},
                       .str = config.fill.text,
                       .visible = wellVisible,
                       .color = textColor(config.fill.textColorKey),
                       .fontSize = fontSize,
                       .alignment = {1, 1}}},
        .clip = well,
        .fontName = Typography::MonoFont,
        .maxCharacters = kTextCharacters,
        .capacity = 1,
    });
    impl->caption.update({
        .instances = {{.rect = {well.x, blockTop + fontSize + captionGap, gutterRight - well.x, labelSize},
                       .str = config.caption,
                       .visible = wellVisible,
                       .color = secondary,
                       .fontSize = labelSize,
                       .alignment = {1, 1}}},
        .clip = well,
        .fontName = Typography::DisplayFont,
        .maxCharacters = kTextCharacters,
        .capacity = 1,
    });
    std::vector<Box::Instance> dividers = {
        {.rect = Snap({gutterRight, well.y, hairline, well.height}),
         .visible = wellVisible,
         .backgroundColor = ctx.color("button_outline")},
    };

    const F32 inset = std::round(Px(ctx, kScopeInset));
    const Rect plot = {gutterRight + inset,
                       well.y + inset,
                       std::max(0.0f, well.right() - inset - gutterRight - inset),
                       std::max(0.0f, well.height - 2.0f * inset)};
    const auto levelY = [&](const F32 fraction) {
        return std::round(plot.bottom() - plot.height * std::clamp(fraction, 0.0f, 1.0f));
    };

    const F32 pitch = std::max(1.0f, std::round(Px(ctx, kBarPitch)));
    const U64 slots = std::clamp<U64>(static_cast<U64>(plot.width / pitch), 1, HistoryCapacity);
    const U64 shown = std::min<U64>(slots, config.history.size());
    const U64 first = config.history.size() - shown;
    const U64 oldest = config.samples - std::min<U64>(config.samples, config.history.size());
    const F32 barWidth = std::max(1.0f, pitch - hairline);
    const F32 idleHeight = std::round(Px(ctx, kIdleBarHeight));
    const F32 tickHeight = std::round(Px(ctx, kTickBarHeight));
    std::vector<Box::Instance> bars;
    for (U64 i = 0; i < shown; ++i) {
        const auto& sample = config.history[first + i];
        const bool tick = (oldest + first + i) % kTickEvery == 0;
        const F32 floor = plot.bottom() - (tick ? tickHeight : idleHeight);
        const F32 top = std::min(levelY(std::isfinite(sample.fill) ? sample.fill : 0.0f), floor);
        const F32 x = std::round(plot.right() - static_cast<F32>(shown - i) * pitch);
        const bool quiet = top >= floor;
        bars.push_back({
            .rect = Snap({x, top, barWidth, plot.bottom() - top}),
            .visible = wellVisible,
            .backgroundColor = !sample.colorKey.empty() ? ctx.color(sample.colorKey)
                             : quiet                    ? WithAlpha(secondary, kIdleBarAlpha)
                                                        : WithAlpha(secondary, kQuietBarAlpha),
        });
    }
    impl->bars.update({
        .instances = std::move(bars),
        .clip = plot,
        .capacity = HistoryCapacity,
    });

    const bool ruled = wellVisible && config.threshold.has_value();
    const F32 ruleY = ruled ? levelY(*config.threshold) : plot.y;
    const ColorRGBA<F32> ruleColor = textColor(config.thresholdColorKey);
    const std::string ruleText = ruled ? jst::fmt::format("{:.0f}%", *config.threshold * 100.0f) : std::string{};
    const F32 ruleSize = std::round(fontSize * kThresholdLabelScale);
    const F32 ruleTextWidth = impl->metrics.measure(Typography::MonoFont, ruleText, ruleSize);
    std::vector<Box::Instance> dashes;
    if (ruled) {
        const F32 dash = std::round(Px(ctx, kDashLength));
        const F32 dashPitch = std::max(dash + std::round(Px(ctx, kDashGap)), plot.width / static_cast<F32>(kMaxDashes));
        for (F32 x = plot.x; x < plot.right() && dashes.size() < kMaxDashes; x += dashPitch) {
            dashes.push_back({.rect = Snap({x, ruleY, std::min(dash, plot.right() - x), hairline}),
                              .backgroundColor = ruleColor});
        }
    }
    const F32 softness = Px(ctx, kThresholdShadowSoftness);
    const ColorRGBA<F32> shadowColor = WithAlpha(ctx.color("node_background"), kThresholdShadowAlpha);
    impl->thresholdShadow.update({
        .instances = {
            {.rect = Snap({plot.x, ruleY - softness, plot.width, hairline + 2.0f * softness}),
             .visible = ruled,
             .backgroundColor = shadowColor},
            {.rect = Snap({plot.right() - ruleTextWidth - softness, ruleY - ruleSize - hairline - softness,
                           ruleTextWidth + 2.0f * softness, ruleSize + 2.0f * softness}),
             .visible = ruled,
             .backgroundColor = shadowColor},
        },
        .clip = well,
        .cornerRadius = softness,
        .softness = softness,
        .capacity = 2,
    });
    impl->threshold.update({
        .instances = std::move(dashes),
        .clip = well,
        .capacity = kMaxDashes,
    });
    impl->thresholdLabel.update({
        .instances = {{.rect = {plot.x, ruleY - ruleSize - hairline, plot.width, ruleSize},
                       .str = ruleText,
                       .visible = ruled,
                       .color = ruleColor,
                       .fontSize = ruleSize,
                       .alignment = {2, 1}}},
        .clip = well,
        .fontName = Typography::MonoFont,
        .maxCharacters = kThresholdCharacters,
        .capacity = 1,
    });

    const Rect row = {card.x, well.bottom(), card.width, std::max(0.0f, card.bottom() - well.bottom())};
    const bool rowVisible = visible && !row.empty();
    const F32 labelWidth = plan.labelWidth;
    const F32 readoutPad = std::round(Px(ctx, kReadoutPadX));
    Rect rateRect;
    Rect lossRect;
    if (plan.stacked) {
        const F32 rowHeight = plan.rows() > 0 ? row.height / static_cast<F32>(plan.rows()) : 0.0f;
        F32 y = row.y;
        for (const auto& [shown, rect] : {std::pair{plan.rate, &rateRect}, std::pair{plan.loss, &lossRect}}) {
            if (shown) {
                *rect = {row.x, y, row.width, rowHeight};
                y += rowHeight;
            }
        }
    } else if (plan.rate && plan.loss) {
        const F32 split = std::max(row.x + labelWidth, row.right() - plan.lossWidth);
        rateRect = {row.x, row.y, split - row.x, row.height};
        lossRect = {split, row.y, row.right() - split, row.height};
    } else if (plan.rate) {
        rateRect = row;
    } else if (plan.loss) {
        lossRect = row;
    }
    impl->rateRect = Intersect(rateRect, Intersect(bounds, clip()));
    impl->lossRect = Intersect(lossRect, Intersect(bounds, clip()));
    const bool extendGutter = plan.rows() > 0 && labelWidth == plan.gutterWidth;
    if (extendGutter) {
        dividers.front().rect = Snap({gutterRight, card.y, hairline, card.height});
    }
    for (const auto& [shown, rect] : {std::pair{plan.rate, rateRect}, std::pair{plan.loss, lossRect}}) {
        if (!shown) {
            continue;
        }
        if (plan.stacked || rect.x <= row.x) {
            dividers.push_back({.rect = Snap({row.x, rect.y, row.width, hairline}),
                                .visible = rowVisible,
                                .backgroundColor = ctx.color("button_outline")});
        }
        const bool leading = rect.x <= row.x;
        if (!leading) {
            dividers.push_back({.rect = Snap({rect.x, rect.y, hairline, rect.height}),
                                .visible = rowVisible,
                                .backgroundColor = ctx.color("button_outline")});
        }
        if (labelWidth > 0.0f && !(leading && extendGutter)) {
            dividers.push_back({.rect = Snap({rect.x + labelWidth, rect.y, hairline, rect.height}),
                                .visible = rowVisible,
                                .backgroundColor = ctx.color("button_outline")});
        }
    }
    impl->divider.update({
        .instances = std::move(dividers),
        .clip = card,
        .capacity = 5,
    });

    std::vector<Box::Instance> tones;
    std::vector<Label::Instance> labels;
    std::vector<Label::Instance> texts;
    const U8 bottomCorners = Box::BottomLeft | Box::BottomRight;
    const auto cornersOf = [&](const Rect& rect) -> U8 {
        if (rect.bottom() < row.bottom()) {
            return 0;
        }
        U8 corners = 0;
        if (rect.x <= row.x) {
            corners |= Box::BottomLeft;
        }
        if (rect.right() >= row.right()) {
            corners |= Box::BottomRight;
        }
        return corners & bottomCorners;
    };
    for (const auto& [shown, readout, rect, compact] : {std::tuple{plan.rate, &config.rate, rateRect, plan.rateCompact},
                                                        std::tuple{plan.loss, &config.loss, lossRect, plan.lossCompact}}) {
        if (!shown) {
            continue;
        }
        const Rect cell = Snap({rect.x, rect.y + hairline, rect.width, std::max(0.0f, rect.height - hairline)});
        if (!readout->colorKey.empty()) {
            const F32 left = cell.x <= card.x ? borderWidth : 0.0f;
            const F32 right = cell.right() >= card.right() ? borderWidth : 0.0f;
            const U8 corners = cornersOf(rect);
            tones.push_back({
                .rect = {cell.x + left, cell.y, std::max(0.0f, cell.width - left - right),
                         std::max(0.0f, cell.height - (corners ? borderWidth : 0.0f))},
                .visible = rowVisible,
                .backgroundColor = WithAlpha(ctx.color(readout->colorKey), kToneFillAlpha),
                .corners = corners,
            });
        }
        const F32 lead = readout->label.empty() ? 0.0f : labelWidth + hairline;
        if (lead > 0.0f) {
            labels.push_back({
                .rect = {cell.x, cell.y, labelWidth, cell.height},
                .str = readout->label,
                .visible = rowVisible && labelWidth > 0.0f,
                .color = secondary,
                .fontSize = labelSize,
                .alignment = {1, 1},
            });
        }
        const Rect value = {cell.x + lead, cell.y, std::max(0.0f, cell.width - lead), cell.height};
        texts.push_back({
            .rect = value,
            .str = impl->metrics.ellipsize(Typography::MonoFont, compact ? readout->compact : readout->text, textSize,
                                           std::max(0.0f, value.width - 2.0f * readoutPad)),
            .visible = rowVisible && !value.empty(),
            .color = textColor(readout->textColorKey),
            .fontSize = textSize,
            .alignment = {1, 1},
        });
    }
    impl->tones.update({
        .instances = std::move(tones),
        .clip = card,
        .cornerRadius = std::max(0.0f, rounding - borderWidth),
        .capacity = 2,
    });
    impl->readoutLabels.update({
        .instances = std::move(labels),
        .clip = card,
        .fontName = Typography::DisplayFont,
        .maxCharacters = kTextCharacters,
        .capacity = 2,
    });
    impl->readoutTexts.update({
        .instances = std::move(texts),
        .clip = card,
        .fontName = Typography::MonoFont,
        .maxCharacters = kTextCharacters,
        .capacity = 2,
    });

    for (Component* child : std::initializer_list<Component*>{
             &impl->panel, &impl->tones, &impl->bars, &impl->thresholdShadow, &impl->threshold, &impl->divider,
             &impl->fill, &impl->thresholdLabel, &impl->caption, &impl->readoutTexts, &impl->readoutLabels}) {
        layoutChild(ctx, *child, bounds);
    }

    impl->pointer.following = false;
    for (const auto& [anchor, tooltip] : {std::pair{impl->scopeRect, &config.fill.tooltip},
                                          std::pair{impl->rateRect, &config.rate.tooltip},
                                          std::pair{impl->lossRect, &config.loss.tooltip}}) {
        if (impl->pointer.inside(anchor) && *tooltip && !impl->pointer.tooltip(ctx, anchor, (*tooltip)())) {
            requestFrame();
        }
    }
}

bool NodeStreamScope::mouseEvent(const MouseEvent& event) {
    const auto& config = impl->config;
    const bool tooltips = config.fill.tooltip || config.rate.tooltip || config.loss.tooltip;
    if (impl->pointer.track(event, Intersect(frame(), clip()), {impl->scopeRect, impl->rateRect, impl->lossRect}) &&
        tooltips) {
        invalidate(Dirty::Layout);
    }
    return false;
}

}  // namespace Jetstream::Sakura
