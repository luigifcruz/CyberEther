#include <jetstream/render/sakura/components/chat.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/chat_composer.hh>

#include "../context.hh"
#include "../metrics.hh"
#include "../detail/chat_transcript.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kSurfacePadding = 8.0f;
constexpr F32 kUnbounded = std::numeric_limits<F32>::infinity();

}  // namespace

struct Chat::Impl {
    Config config;
    Box background;
    ChatTranscript transcript;
    Box cover;
    ChatComposer composer;
    std::vector<Component*> mounted;

    bool empty() const {
        return config.snapshot.messages.empty() && !config.snapshot.streaming && config.pending.empty();
    }

    F32 padding(const Context& ctx) const {
        return Px(ctx, kSurfacePadding * config.fontSize / Typography::FontSize);
    }

    F32 column(const Context& ctx, F32 width) const {
        F32 column = std::max(0.0f, width - 2.0f * padding(ctx));
        if (config.maxContentWidth > 0.0f) {
            column = std::min(column, Px(ctx, config.maxContentWidth));
        }
        return column;
    }

    Context surface(const Context& ctx) const {
        Context inner = ctx;
        inner.backdropColorKey = config.surfaceColorKey;
        inner.backdropTopColorKey.clear();
        return inner;
    }
};

Chat::Chat() {
    impl = std::make_unique<Impl>();
    setClipsChildren(true);
    addChild(impl->background);
    addChild(impl->transcript);
    addChild(impl->cover);
    addChild(impl->composer);
}

Chat::~Chat() = default;

void Chat::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    impl->config = std::move(config);
    const auto& current = impl->config;
    std::vector<Component*> children = {&impl->background};
    if (current.transcriptOpacity > 0.0f) {
        children.push_back(&impl->transcript);
    }
    children.push_back(&impl->cover);
    if (current.accessory) {
        children.push_back(current.accessory);
    }
    children.push_back(&impl->composer);
    if (current.placeholder && impl->empty()) {
        children.push_back(current.placeholder);
    }
    const bool owned = std::all_of(children.begin(), children.end(), [this](const Component* child) {
        return hasChild(*child);
    });
    if (children != impl->mounted || !owned) {
        mountChildren(children);
        impl->mounted = std::move(children);
    }
    impl->transcript.update({
        .id = current.id + ":transcript",
        .snapshot = current.snapshot,
        .pending = current.pending,
        .pendingPaused = current.pendingPaused,
        .fontSize = current.fontSize,
        .surfaceColorKey = current.surfaceColorKey,
        .tailRequest = current.clearRequest,
        .onWithdraw = current.onWithdraw,
        .onResume = current.onResume,
    });
    impl->composer.update({
        .id = current.id + ":composer",
        .style = current.composer,
        .busy = current.snapshot.streaming,
        .steering = current.steering,
        .selector = current.selector,
        .usage = current.usage,
        .onSubmit = current.onSubmit,
        .onCancel = current.onCancel,
        .onClear = current.onClear,
        .onVoice = current.onVoice,
        .voiceHint = current.voiceHint,
        .onFocusChange = current.onFocusChange,
        .focusRequest = current.focusRequest,
        .clearRequest = current.clearRequest,
    });
}

Extent2D<F32> Chat::measure(const Context& ctx, Extent2D<F32> available) {
    const F32 pad = impl->padding(ctx);
    const auto composer = measureChild(impl->composer, impl->surface(ctx), {impl->column(ctx, available.x), kUnbounded});
    return {FillLength(available.x, composer.x + 2.0f * pad), FitLength(composer.y + 2.0f * pad, available.y)};
}

void Chat::layout(const Context& ctx) {
    auto& state = *impl;
    const auto& config = state.config;
    const Rect bounds = frame();
    const Context inner = state.surface(ctx);
    const F32 pad = state.padding(ctx);

    const auto background = ctx.color(config.backgroundColorKey);
    state.background.update({
        .instances = {{.rect = bounds, .visible = !bounds.empty() && background.a > 0.0f,
                       .backgroundColor = background}},
        .clip = bounds,
    });
    layoutChild(ctx, state.background, bounds);

    const F32 column = state.column(ctx, bounds.width);
    const F32 columnX = bounds.x + std::round((bounds.width - column) * 0.5f);
    const F32 composerHeight = measureChild(state.composer, inner, {column, kUnbounded}).y;
    const Rect composerRect = {columnX, bounds.bottom() - pad - composerHeight, column, composerHeight};
    const F32 top = bounds.y + pad;
    F32 transcriptBottom = composerRect.y - pad;
    if (config.accessory && hasChild(*config.accessory)) {
        const F32 limit = std::max(0.0f, transcriptBottom - top);
        const F32 height = std::min(measureChild(*config.accessory, inner, {column, kUnbounded}).y, limit);
        transcriptBottom -= height;
        const Rect accessoryRect = {columnX, transcriptBottom, column, height};
        layoutChild(inner, *config.accessory, accessoryRect, accessoryRect);
        transcriptBottom -= pad;
    }
    const Rect transcriptRect = {columnX, top, column, std::max(0.0f, transcriptBottom - top)};
    const F32 opacity = std::clamp(config.transcriptOpacity, 0.0f, 1.0f);
    const bool shown = opacity > 0.0f;
    layoutChild(inner, state.transcript, transcriptRect);

    state.cover.update({
        .instances = {{.rect = transcriptRect, .visible = shown && opacity < 1.0f && !transcriptRect.empty(),
                       .backgroundColor = WithAlpha(ctx.color(config.surfaceColorKey), 1.0f - opacity)}},
        .clip = transcriptRect,
    });
    layoutChild(ctx, state.cover, transcriptRect);
    if (config.placeholder && hasChild(*config.placeholder) && config.placeholder->visible()) {
        const F32 height = std::min(measureChild(*config.placeholder, inner, {column, kUnbounded}).y, transcriptRect.height);
        layoutChild(inner, *config.placeholder,
                    {columnX, transcriptRect.y + std::round((transcriptRect.height - height) * 0.5f), column, height},
                    transcriptRect);
    }
    layoutChild(inner, state.composer, composerRect);
}

}  // namespace Jetstream::Sakura
