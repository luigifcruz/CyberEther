#include <algorithm>
#include <cmath>
#include <mutex>

#include <jetstream/detail/module_surface_impl.hh>
#include <jetstream/surface.hh>

namespace Jetstream {

namespace {

F32 ClampPanOffsetLimit(const F32 zoom) {
    return std::max(0.0f, 0.5f * (1.0f - (1.0f / zoom)));
}

}  // namespace

SurfaceInteractionState ProcessSurfaceInteraction(SurfaceInteractionState state,
                                                   std::vector<SurfaceEvent>&& surfaceEvents,
                                                   std::vector<InputEvent>&& inputEvents,
                                                   const SurfaceInteractionConfig& config) {
    // Reset change flags.

    state.viewChanged = false;
    state.cursorMoved = false;

    // Process surface events.

    for (const auto& event : surfaceEvents) {
        if (event.type == SurfaceEventType::Resize) {
            const bool validSize = event.size.x > 0 && event.size.y > 0;
            const bool sizeChanged = validSize && event.size != state.viewSize;
            const bool scaleChanged = std::abs(event.scale - state.scale) > 1e-6f;
            const bool placementChanged = event.placement != state.placement;

            if (sizeChanged) {
                state.viewSize = event.size;
            }
            if (scaleChanged) {
                state.scale = event.scale;
            }
            state.theme = event.theme;
            state.placement = event.placement;

            if (sizeChanged || scaleChanged || placementChanged) {
                state.viewChanged = true;
            }
        }
    }

    // Process mouse events.

    for (const auto& input : inputEvents) {
        const auto mouse = SurfaceMouseEvent(input);
        if (!mouse) continue;
        const auto& event = *mouse;
        switch (event.type) {
            case MouseEventType::Scroll:
            case MouseEventType::Zoom: {
                if (!config.enableZoom) break;
                if (event.type == MouseEventType::Zoom && (!std::isfinite(event.zoom) || event.zoom <= 0.0f)) break;

                const F32 oldZoom = state.zoom;
                state.zoom = std::clamp(
                    event.type == MouseEventType::Zoom ? state.zoom * event.zoom
                                                      : state.zoom + event.scroll.y * config.zoomSpeed,
                    config.minZoom,
                    config.maxZoom
                );

                if (state.zoom != oldZoom) {
                    const F32 cursor = event.position.x;
                    const F32 zoomDelta = (1.0f / state.zoom) - (1.0f / oldZoom);
                    const F32 newOffset = state.offset - (cursor - 0.5f) * zoomDelta;

                    const F32 maxOffset = ClampPanOffsetLimit(state.zoom);
                    state.offset = std::clamp(newOffset, -maxOffset, maxOffset);
                    state.viewChanged = true;
                }
                break;
            }
            case MouseEventType::Click: {
                if (event.button == MouseButton::Left && config.enablePan) {
                    state.dragging = true;
                    state.dragAnchor = (event.position.x / state.zoom) + state.offset;
                }
                if (event.button == MouseButton::Right && config.enableZoom) {
                    const F32 resetZoom = std::clamp(1.0f, config.minZoom, config.maxZoom);
                    if (std::abs(state.zoom - resetZoom) > 1e-6f || std::abs(state.offset) > 1e-6f) {
                        state.zoom = resetZoom;
                        state.offset = 0.0f;
                        state.viewChanged = true;
                    }
                }
                break;
            }
            case MouseEventType::Release: {
                if (event.button == MouseButton::Left) {
                    state.dragging = false;
                }
                break;
            }
            case MouseEventType::Move: {
                if (config.enableCursor) {
                    state.cursorNormalized = event.position;
                    state.cursorMoved = true;
                }

                if (state.dragging && config.enablePan) {
                    const F32 newOffset = state.dragAnchor - (event.position.x / state.zoom);
                    const F32 maxOffset = ClampPanOffsetLimit(state.zoom);
                    state.offset = std::clamp(newOffset, -maxOffset, maxOffset);
                    state.viewChanged = true;
                }
                break;
            }
            case MouseEventType::Enter: {
                break;
            }
            case MouseEventType::Leave:
            case MouseEventType::Cancel: {
                state.dragging = false;
                break;
            }
        }
    }

    return state;
}

Module::Surface::Surface() {
    impl = std::make_shared<Impl>();
}

Module::Surface::~Surface() {
    impl.reset();
}

std::vector<SurfaceManifest> Module::Surface::manifests() const {
    std::lock_guard<std::mutex> lock(impl->manifestMutex);
    auto manifests = impl->manifests;
    if (!impl->scope.empty()) {
        for (auto& manifest : manifests) {
            manifest.id = manifest.id == "default" ? impl->scope : impl->scope + ":" + manifest.id;
        }
    }
    return manifests;
}

SurfaceCursor Module::Surface::cursor() const {
    return impl->cursor.load(std::memory_order_relaxed);
}

void Module::Surface::pushInputEvent(const InputEvent& event) {
    std::lock_guard<std::mutex> lock(impl->eventMutex);
    impl->eventBuffer.pushInput(event);
}

void Module::Surface::pushSurfaceEvent(const SurfaceEvent& event) {
    std::lock_guard<std::mutex> lock(impl->eventMutex);
    impl->eventBuffer.pushSurface(event);
}

}  // namespace Jetstream
