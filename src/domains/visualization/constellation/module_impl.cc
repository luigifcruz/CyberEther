#include "module_impl.hh"

#include <algorithm>
#include <cmath>
#include <limits>

#include "jetstream/render/utils.hh"

namespace Jetstream::Modules {

namespace {

// Conservatively covers the largest per-point allocation in Shapes.
constexpr U64 kShapeInstanceAllocationBytes = 32 * sizeof(F32);

}  // namespace

Result ConstellationImpl::validate() {
    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.rank() == 0) {
        JST_ERROR("[MODULE_CONSTELLATION] Input buffer rank is 0.");
        return Result::ERROR;
    }

    if (inputTensor.rank() > 2) {
        JST_ERROR("[MODULE_CONSTELLATION] Invalid input rank ({}), expected 1 or 2.",
                  inputTensor.rank());
        return Result::ERROR;
    }

    const U64 maxPointCount = std::min({
        static_cast<U64>(std::numeric_limits<U32>::max()),
        static_cast<U64>(std::numeric_limits<std::size_t>::max()) /
            kShapeInstanceAllocationBytes,
        static_cast<U64>(std::numeric_limits<std::ptrdiff_t>::max()) /
            kShapeInstanceAllocationBytes,
    });
    if (inputTensor.size() > maxPointCount) {
        JST_ERROR("[MODULE_CONSTELLATION] Point count exceeds the supported rendering range.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result ConstellationImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::SURFACE));

    JST_CHECK(defineInterfaceInput("signal"));

    return Result::SUCCESS;
}

Result ConstellationImpl::create() {
    // Get input tensor.

    input = inputs().at("signal").tensor;

    // Calculate number of points.

    numberOfPoints = input.size();
    samples.clear();
    displayedSamples.clear();
    samples.reserve(numberOfPoints);
    displayedSamples.reserve(numberOfPoints);
    updateSamplesFlag = false;

    return Result::SUCCESS;
}

Result ConstellationImpl::destroy() {
    JST_CHECK(destroyPresent());
    return Result::SUCCESS;
}

Result ConstellationImpl::createPresent() {
    auto& window = render();

    if (!window) {
        JST_DEBUG("[MODULE_CONSTELLATION] No render window available, "
                  "skipping present creation.");
        return Result::SUCCESS;
    }

    appliedTheme.reset();

    JST_DEBUG("[MODULE_CONSTELLATION] Creating present resources...");

    if (!window->hasFont("default_mono")) {
        JST_ERROR("[MODULE_CONSTELLATION] Font 'default_mono' not found.");
        return Result::ERROR;
    }

    // Create axis component.

    {
        Render::Components::Axis::Config cfg;
        cfg.showFrameTicks = true;
        cfg.font = window->font("default_mono");
        cfg.xTitle = xLabel;
        cfg.yTitle = yLabel;
        cfg.yLabelOnRight = true;
        JST_CHECK(window->build(axis, cfg));
        JST_CHECK(window->bind(axis));
    }

    // Create shapes component.

    {
        Render::Components::Shapes::Config cfg;
        cfg.pixelSize = {
            2.0f / interaction.viewSize.x,
            2.0f / interaction.viewSize.y,
        };
        cfg.elements["constellation_points"] = {
            .type = Render::Components::Shapes::Type::CIRCLE,
            .numberOfInstances = numberOfPoints,
            .size = {kConstellationPointSize, kConstellationPointSize},
        };

        JST_CHECK(window->build(shapes, cfg));
        JST_CHECK(window->bind(shapes));
    }

    // Framebuffer texture.

    {
        Render::Texture::Config cfg;
        cfg.size = interaction.viewSize;
        JST_CHECK(window->build(framebufferTexture, cfg));
    }

    // Surface.

    {
        Render::Surface::Config cfg;
        cfg.framebuffer = framebufferTexture;
        cfg.retained = true;
        cfg.clearColor = interaction.theme.background;
        JST_CHECK(axis->surfaceUnderlay(cfg));
        JST_CHECK(shapes->surface(cfg));
        JST_CHECK(axis->surfaceOverlay(cfg));
        JST_CHECK(window->build(renderSurface, cfg));
        JST_CHECK(window->bind(renderSurface));
    }

    JST_CHECK(updateAxisState());
    updatePositionsFlag = true;

    // Register surface manifest.

    JST_CHECK(surfaceCreateManifest({
        .id = "default",
        .size = interaction.viewSize,
        .surface = framebufferTexture,
    }));

    return Result::SUCCESS;
}

Result ConstellationImpl::destroyPresent() {
    auto& window = render();

    if (!window) {
        return Result::SUCCESS;
    }

    JST_CHECK(window->unbind(renderSurface));
    JST_CHECK(window->unbind(axis));
    JST_CHECK(window->unbind(shapes));

    return Result::SUCCESS;
}

Result ConstellationImpl::applyTheme() {
    const auto& theme = interaction.theme;
    if (appliedTheme == theme) {
        return Result::SUCCESS;
    }
    if (renderSurface) {
        renderSurface->clearColor(theme.background);
    }
    if (axis) {
        JST_CHECK(axis->updateColors(theme.grid, theme.majorGrid, theme.foreground));
    }
    std::span<ColorRGBA<F32>> colors;
    JST_CHECK(shapes->getColors("constellation_points", colors));
    std::fill(colors.begin(), colors.end(), theme.foreground);
    JST_CHECK(shapes->updateColors("constellation_points"));
    appliedTheme = theme;
    return Result::SUCCESS;
}

Result ConstellationImpl::capture() {
    if (!updateSamplesFlag) {
        return Result::SUCCESS;
    }

    samples.swap(displayedSamples);
    updateSamplesFlag = false;
    updatePositionsFlag = true;

    return Result::SUCCESS;
}

Result ConstellationImpl::present() {
    if (!shapes) {
        return Result::SUCCESS;
    }

    // Process surface interaction events.

    auto surfaceEvents = surfaceConsumeSurfaceEvents();
    auto inputEvents = surfaceConsumeInputEvents();
    bool redraw = !surfaceEvents.empty() || !inputEvents.empty();

    interaction = ProcessSurfaceInteraction(interaction,
                                            std::move(surfaceEvents),
                                            {},
                                            {.enableZoom = false,
                                             .enablePan = false,
                                             .enableCursor = false});
    interaction.offset = 0.0f;

    for (const auto& input : inputEvents) {
        const auto mouse = SurfaceMouseEvent(input);
        if (!mouse) continue;
        const auto& event = *mouse;
        if (event.type == MouseEventType::Scroll || event.type == MouseEventType::Zoom) {
            const F32 factor = event.type == MouseEventType::Zoom ? event.zoom
                                                                 : std::exp(event.scroll.y * kConstellationZoomSpeed);
            const F32 newZoom = interaction.zoom * factor;

            if (std::isfinite(newZoom) && newZoom > std::numeric_limits<F32>::min()) {
                interaction.viewChanged = interaction.viewChanged ||
                                          std::abs(newZoom - interaction.zoom) > 1e-6f;
                interaction.zoom = newZoom;
            }
        }

        if (event.type == MouseEventType::Click && event.button == MouseButton::Right) {
            interaction.viewChanged = interaction.viewChanged || std::abs(interaction.zoom - 1.0f) > 1e-6f;
            interaction.zoom = 1.0f;
        }
    }

    JST_CHECK(applyTheme());

    if (interaction.viewChanged) {
        renderSurface->size(interaction.viewSize);
        surfaceUpdateManifestSize("default", interaction.viewSize);
        JST_CHECK(updateAxisState());
        updatePositionsFlag = true;
    }

    // Process update flags.

    if (updatePositionsFlag) {
        JST_CHECK(updatePointPositions());
        JST_CHECK(shapes->updatePositions());
        updatePositionsFlag = false;
        redraw = true;
    }

    JST_CHECK(shapes->present());
    JST_CHECK(axis->present());

    if (redraw) {
        renderSurface->invalidate();
    }

    return Result::SUCCESS;
}

Result ConstellationImpl::updateAxisState() {
    if (!axis || !shapes) {
        return Result::SUCCESS;
    }

    const Extent2D<F32> pixelSize = {
        (2.0f * interaction.scale) / interaction.viewSize.x,
        (2.0f * interaction.scale) / interaction.viewSize.y,
    };
    JST_CHECK(axis->updatePixelSize(pixelSize));
    JST_CHECK(shapes->updatePixelSize(pixelSize));

    const auto& paddingScale = axis->paddingScale();
    auto formatter = [zoom = interaction.zoom](const F32 position) {
        return jst::fmt::format("{:.2f}", position / zoom);
    };

    JST_CHECK(axis->setMinorTicks(interaction.placement == SurfacePlacementType::Attached
        ? Render::Components::Axis::AttachedMinorTicks
        : Render::Components::Axis::DetachedMinorTicks));
    JST_CHECK(axis->updateTickFormatters(formatter, formatter));

    const auto& vs = interaction.viewSize;
    Render::ScissorRect plotRect;
    plotRect.x = static_cast<U32>((1.0f - paddingScale.x) / 2.0f * vs.x);
    plotRect.y = static_cast<U32>((1.0f - paddingScale.y) / 2.0f * vs.y);
    plotRect.width = static_cast<U32>(paddingScale.x * vs.x);
    plotRect.height = static_cast<U32>(paddingScale.y * vs.y);
    JST_CHECK(shapes->updateScissorRect(plotRect));

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
