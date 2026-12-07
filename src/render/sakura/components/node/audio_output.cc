#include <jetstream/render/sakura/components/node/audio_output.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/label.hh>

#include "../../detail/helpers.hh"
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
constexpr F32 kKnobWidth = 8.0f;
constexpr F32 kKnobOutlineAlpha = 0.6f;
constexpr F32 kValuePadX = kNodeFramePadX;

}  // namespace

struct NodeAudioOutput::Impl {
    Config config;
    Box card;
    NodeLevelMeter meter;
    Box trackWell;
    Box trackFill;
    Box knob;
    Box outline;
    Label value;
    Rect sliderRect;
    bool dragging = false;
    std::optional<F32> dragVolume;

    F32 range() const {
        return std::max(config.maxVolume - config.minVolume, 1e-6f);
    }

    F32 volume() const {
        return std::clamp(dragVolume.value_or(config.volume), config.minVolume, config.maxVolume);
    }

    F32 volumeAt(const F32 x) const {
        const F32 fraction = sliderRect.width > 0.0f ? std::clamp((x - sliderRect.x) / sliderRect.width, 0.0f, 1.0f) : 0.0f;
        return config.minVolume + fraction * range();
    }

    void setVolume(NodeAudioOutput& self, const F32 next) {
        const F32 clamped = std::clamp(next, config.minVolume, config.maxVolume);
        if (clamped == volume()) {
            return;
        }
        dragVolume = clamped;
        self.invalidate(Dirty::Layout);
        if (config.onVolumeChange) {
            config.onVolumeChange(clamped);
        }
    }
};

NodeAudioOutput::NodeAudioOutput() {
    this->impl = std::make_unique<Impl>();
    for (Component* child : std::initializer_list<Component*>{
             &impl->card, &impl->meter, &impl->trackWell, &impl->trackFill, &impl->outline, &impl->knob, &impl->value}) {
        addChild(*child);
    }
}

NodeAudioOutput::~NodeAudioOutput() = default;

void NodeAudioOutput::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    if (config.id != impl->config.id) {
        impl->dragging = false;
        impl->dragVolume.reset();
    }
    impl->meter.update(config.meter);
    impl->config = std::move(config);
    if (!impl->dragging) {
        impl->dragVolume.reset();
    }
}

Extent2D<F32> NodeAudioOutput::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 inner = std::isfinite(available.x) ? std::max(0.0f, available.x - 2.0f * Px(ctx, kPaddingX)) : available.x;
    const F32 meterHeight = measureChild(impl->meter, ctx, {inner, std::numeric_limits<F32>::infinity()}).y;
    const F32 height = Px(ctx, kPaddingTop + kRowGap + kRowHeight + kPaddingBottom) + meterHeight;
    return {FillLength(available.x), FitLength(height, available.y)};
}

void NodeAudioOutput::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    const bool visible = !bounds.empty();

    const F32 rounding = Px(ctx, kFrameRounding);
    const F32 innerX = bounds.x + Px(ctx, kPaddingX);
    const F32 innerRight = bounds.right() - Px(ctx, kPaddingX);
    const F32 innerWidth = std::max(0.0f, innerRight - innerX);

    impl->card.update({
        .instances = {{.rect = Snap(bounds), .visible = visible, .backgroundColor = ctx.color("card")}},
        .clip = bounds,
        .cornerRadius = rounding,
    });

    const F32 meterY = bounds.y + Px(ctx, kPaddingTop);
    const F32 meterHeight = measureChild(impl->meter, ctx, {innerWidth, std::numeric_limits<F32>::infinity()}).y;
    const Rect meterRect = Snap({innerX, meterY, innerWidth, meterHeight});

    const F32 rowHeight = Px(ctx, kRowHeight);
    const F32 rowY = meterRect.bottom() + Px(ctx, kRowGap);
    const F32 volume = impl->volume();
    impl->sliderRect = Snap({innerX, rowY, innerWidth, rowHeight});
    const bool sliderVisible = visible && !impl->sliderRect.empty();

    const F32 fraction = std::clamp((volume - config.minVolume) / impl->range(), 0.0f, 1.0f);
    const Rect& slider = impl->sliderRect;
    const F32 knobWidth = std::round(std::max(Px(ctx, kKnobWidth), rounding * 2.0f));
    const F32 knobX = std::round(std::clamp(slider.x + slider.width * fraction - knobWidth * 0.5f, slider.x,
                                            std::max(slider.x, slider.right() - knobWidth)));
    impl->trackWell.update({
        .instances = {{.rect = slider, .visible = sliderVisible, .backgroundColor = ctx.color("node_background")}},
        .clip = bounds,
        .cornerRadius = rounding,
    });
    impl->trackFill.update({
        .instances = {{.rect = Snap({slider.x, slider.y, knobX + knobWidth - slider.x, slider.height}),
                       .visible = sliderVisible, .backgroundColor = ctx.color("frame_bg_hovered")}},
        .clip = bounds,
        .cornerRadius = rounding,
    });
    impl->knob.update({
        .instances = {{.rect = Snap({knobX, slider.y, knobWidth, slider.height}), .visible = sliderVisible,
                       .backgroundColor = ctx.color("frame_bg_active")}},
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = Px(ctx, 1.0f),
        .borderColor = WithAlpha(ctx.color("text_secondary"), kKnobOutlineAlpha),
        .strokeFringe = true,
    });

    impl->outline.update({
        .instances = {{.rect = slider, .visible = sliderVisible, .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
        .clip = bounds,
        .cornerRadius = rounding,
        .borderWidth = Px(ctx, 1.0f),
        .borderColor = ctx.color("button_outline"),
        .strokeFringe = true,
    });

    const F32 valuePad = Px(ctx, kValuePadX);
    impl->value.update({
        .instances = {{.rect = {slider.x + valuePad, slider.y, std::max(0.0f, slider.width - 2.0f * valuePad), slider.height},
                       .str = jst::fmt::format("{:.0f}%", impl->dragVolume.value_or(config.volume) * 100.0f),
                       .visible = sliderVisible,
                       .color = ctx.color("text_primary"),
                       .fontSize = Px(ctx, NodeFontOf(ctx)), .alignment = {0, 1}}},
        .clip = bounds,
        .fontName = Typography::MonoFont,
        .maxCharacters = 16,
    });

    layoutChild(ctx, impl->card, bounds);
    layoutChild(ctx, impl->meter, meterRect);
    for (Component* child : std::initializer_list<Component*>{
             &impl->trackWell, &impl->trackFill, &impl->outline, &impl->knob, &impl->value}) {
        layoutChild(ctx, *child, bounds);
    }
}

std::optional<SurfaceCursor> NodeAudioOutput::cursorAt(const Extent2D<F32>& point) const {
    if (!Intersect(frame(), clip()).contains(point.x, point.y)) {
        return std::nullopt;
    }
    if (impl->dragging || impl->sliderRect.contains(point.x, point.y)) {
        return SurfaceCursor::ResizeEW;
    }
    return std::nullopt;
}

bool NodeAudioOutput::mouseEvent(const MouseEvent& event) {
    const Rect visibleBounds = Intersect(frame(), clip());
    const Rect sliderHit = Intersect(impl->sliderRect, visibleBounds);

    if (event.type == MouseEventType::Click && event.button == MouseButton::Left) {
        if (!sliderHit.contains(event.position.x, event.position.y)) {
            return false;
        }
        impl->dragging = true;
        impl->setVolume(*this, impl->volumeAt(event.position.x));
        requestCursor(SurfaceCursor::ResizeEW);
        return true;
    }

    if (event.type == MouseEventType::Move) {
        if (impl->dragging) {
            impl->setVolume(*this, impl->volumeAt(event.position.x));
            requestCursor(SurfaceCursor::ResizeEW);
            return true;
        }
        return false;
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
