#include "module_impl.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>

#include "common.hh"
#include "jetstream/constants.hh"
#include "jetstream/render/base.hh"
#include "resources/shaders/frame_shaders.hh"
#include "tools/annotations.hh"

namespace Jetstream::Modules {

namespace {

constexpr ColorRGBA<F32> kBlack = {0.0f, 0.0f, 0.0f, 1.0f};

constexpr F32 kSelectionFillAlpha = 0.15f;
constexpr F32 kSelectionEdgeAlpha = 0.9f;

bool IsValidFit(const std::string& fit) {
    return fit == "contain" || fit == "cover" || fit == "stretch";
}

bool IsValidInterpolation(const std::string& interpolation) {
    return interpolation == "nearest" ||
           interpolation == "bilinear" ||
           interpolation == "bicubic";
}

const char* ChannelLabel(const U64 channels) {
    switch (channels) {
        case 3: return "RGB";
        case 4: return "RGBA";
        default: return "Scalar";
    }
}

}  // namespace

Result FrameImpl::validate() {
    const auto& config = *candidate();

    if (!IsValidFit(config.fit)) {
        JST_ERROR("[MODULE_FRAME] Invalid fit mode '{}', expected contain, cover, or stretch.",
                  config.fit);
        return Result::ERROR;
    }

    if (!Render::Colormap::Valid(config.colormap)) {
        JST_ERROR("[MODULE_FRAME] Invalid colormap '{}'.", config.colormap);
        return Result::ERROR;
    }

    if (!IsValidInterpolation(config.interpolation)) {
        JST_ERROR("[MODULE_FRAME] Invalid interpolation '{}', expected nearest, bilinear, or bicubic.",
                  config.interpolation);
        return Result::ERROR;
    }

    if (config.overlayCount > detail::kFrameMaxOverlays) {
        JST_ERROR("[MODULE_FRAME] Overlay count must be between 0 and {} (got {}).",
                  detail::kFrameMaxOverlays,
                  config.overlayCount);
        return Result::ERROR;
    }

    if (!inputs().contains("frame")) {
        return Result::SUCCESS;
    }

    const U64 inputCount = layers.empty() ? config.overlayCount + 1 : layers.size();
    if (inputs().size() > inputCount) {
        JST_ERROR("[MODULE_FRAME] Expected {} inputs, got {}.", inputCount, inputs().size());
        return Result::ERROR;
    }

    const U64 maxElementCount = std::min({
        static_cast<U64>(std::numeric_limits<I32>::max()),
        static_cast<U64>(std::numeric_limits<std::size_t>::max()) / sizeof(F32),
        static_cast<U64>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(F32),
    });
    const Tensor& base = inputs().at("frame").tensor;
    for (U64 i = 0; i < inputCount; ++i) {
        const auto port = detail::FrameInputPortName(i);
        if (!inputs().contains(port)) {
            return Result::SUCCESS;
        }
        const Tensor& tensor = inputs().at(port).tensor;
        if (!tensor.validShape() || tensor.size() == 0) {
            return Result::SUCCESS;
        }

        if (tensor.rank() < 2 || tensor.rank() > 3) {
            JST_ERROR("[MODULE_FRAME] Invalid input rank ({}) on '{}', expected 2 or 3.", tensor.rank(), port);
            return Result::ERROR;
        }
        if (tensor.size() > maxElementCount) {
            JST_ERROR("[MODULE_FRAME] Frame size on '{}' exceeds the supported rendering range.", port);
            return Result::ERROR;
        }
        if (tensor.shape(0) != base.shape(0) || tensor.shape(1) != base.shape(1)) {
            JST_ERROR("[MODULE_FRAME] Input '{}' shape {} must match the rows and columns of {}.",
                      port,
                      tensor.shape(),
                      base.shape());
            return Result::ERROR;
        }

        const U64 channels = tensor.rank() == 3 ? tensor.shape(2) : 1;
        if (i > 0 && channels != 4) {
            JST_ERROR("[MODULE_FRAME] Overlay '{}' requires four RGBA channels (got {}).", port, channels);
            return Result::ERROR;
        }
        if (channels != 1 && channels != 3 && channels != 4) {
            JST_ERROR("[MODULE_FRAME] Invalid channel count ({}) on '{}', expected 1, 3, or 4.", channels, port);
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result FrameImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::SURFACE));

    for (U64 i = 0; i <= overlayCount; ++i) {
        JST_CHECK(defineInterfaceInput(detail::FrameInputPortName(i)));
    }

    return Result::SUCCESS;
}

Result FrameImpl::create() {
    pendingRange = {0.0f, 1.0f};
    capturedRange = pendingRange;
    layers.resize(inputs().size());
    for (U64 i = 0; i < layers.size(); ++i) {
        auto& layer = layers[i];
        const auto& link = inputs().at(detail::FrameInputPortName(i));
        layer.input = link.tensor;
        layer.channels = layer.input.rank() == 3 ? layer.input.shape(2) : 1;
        layer.producer.reset();
        if (link.producer) {
            layer.producer = link.producer->module;
        }
        layer.lastFrameSequence.reset();
        if (overlay || layers.size() > 1) {
            layer.pixels.resize(layer.input.size());
        }
        layer.pendingPixels.resize(layer.input.size());
    }

    const auto& base = layers.front();
    height = base.input.shape(0);
    width = base.input.shape(1);
    frameLabel = jst::fmt::format("{} x {}  {}", width, height, ChannelLabel(base.channels));

    pendingEntries.clear();
    entries.clear();
    pendingContours = {};
    contours = {};
    warnedAnnotations.clear();
    updateFrameFlag = false;
    annotationsStaged = false;

    return Result::SUCCESS;
}

Result FrameImpl::destroy() {
    JST_CHECK(destroyPresent());
    layers.clear();
    overlayCount = 0;
    candidate()->overlayCount = 0;

    return Result::SUCCESS;
}

Result FrameImpl::reconfigure() {
    const auto& config = *candidate();
    if (config.overlay != overlay || config.overlayCount != overlayCount) {
        return Result::RECREATE;
    }

    if (config.autoRange != autoRange) {
        layers.front().lastFrameSequence.reset();
    }

    fit = config.fit;
    colormap = config.colormap;
    autoRange = config.autoRange;
    interpolation = config.interpolation;
    xLabel = config.xLabel;
    yLabel = config.yLabel;
    redrawFlag = true;

    return Result::SUCCESS;
}

Result FrameImpl::createPresent() {
    auto& window = render();

    if (!window) {
        JST_DEBUG("[MODULE_FRAME] No render window available, skipping present creation.");
        return Result::SUCCESS;
    }

    appliedTheme.reset();

    JST_DEBUG("[MODULE_FRAME] Creating present resources...");

    if (!window->hasFont("default_mono")) {
        JST_ERROR("[MODULE_FRAME] Font 'default_mono' not found.");
        return Result::ERROR;
    }

    {
        Render::Buffer::Config cfg;
        cfg.buffer = &FillScreenVertices;
        cfg.elementByteSize = sizeof(F32);
        cfg.size = 12;
        cfg.target = Render::Buffer::Target::VERTEX;
        JST_CHECK(window->build(fillScreenVerticesBuffer, cfg));
    }

    {
        Render::Buffer::Config cfg;
        cfg.buffer = &FillScreenTextureVertices;
        cfg.elementByteSize = sizeof(F32);
        cfg.size = 8;
        cfg.target = Render::Buffer::Target::VERTEX;
        JST_CHECK(window->build(fillScreenTextureVerticesBuffer, cfg));
    }

    {
        Render::Buffer::Config cfg;
        cfg.buffer = &FillScreenIndices;
        cfg.elementByteSize = sizeof(U32);
        cfg.size = 6;
        cfg.target = Render::Buffer::Target::VERTEX_INDICES;
        JST_CHECK(window->build(fillScreenIndicesBuffer, cfg));
    }

    JST_CHECK(lut.create(window, colormap));
    for (auto& layer : layers) {
        JST_CHECK(createLayer(layer));
    }

    if (overlay) {
        Render::Components::Axis::Config cfg;
        cfg.showInteriorGrid = false;
        cfg.showFrameTicks = false;
        cfg.yLabelOnRight = true;
        cfg.yLabelOutside = true;
        cfg.font = window->font("default_mono");
        cfg.xTitle = xLabel;
        cfg.yTitle = yLabel;
        JST_CHECK(window->build(axis, cfg));
        JST_CHECK(window->bind(axis));
    }

    if (overlay) {
        Render::Components::Text::Config cfg;
        cfg.maxCharacters = 256;
        cfg.color = {1.0f, 1.0f, 1.0f, 1.0f};
        cfg.font = window->font("default_mono");
        cfg.elements = {
            {"header",
             {.scale = 0.85f,
              .position = {-1.0f, 1.0f},
              .alignment = {0, 0}}},
            {"readout",
             {.scale = 0.85f,
              .position = {1.0f, 1.0f},
              .alignment = {2, 0}}},
        };
        JST_CHECK(window->build(text, cfg));
        JST_CHECK(window->bind(text));
    }

    {
        Render::Components::Shapes::Config cfg;
        cfg.pixelSize = {
            2.0f / interaction.viewSize.x,
            2.0f / interaction.viewSize.y,
        };
        cfg.elements["selection"] = {
            .type = Render::Components::Shapes::Type::RECT,
            .numberOfInstances = 1,
            .color = {1.0f, 1.0f, 1.0f, 0.15f},
            .position = {-2.0f, -2.0f},
            .size = {0.0f, 0.0f},
            .borderWidth = 1.0f,
            .borderColor = {1.0f, 1.0f, 1.0f, 0.9f},
        };
        JST_CHECK(window->build(selection, cfg));
        JST_CHECK(window->bind(selection));
    }

    {
        Annotations::Config config;
        if (layers.front().channels == 1) {
            config.field = layers.front().buffer;
        }
        JST_CHECK(window->build(annotations, config));
        JST_CHECK(window->bind(annotations));
    }

    {
        Render::Texture::Config cfg;
        cfg.size = interaction.viewSize;
        JST_CHECK(window->build(framebufferTexture, cfg));
    }

    {
        Render::Surface::Config surfaceConfig;
        surfaceConfig.framebuffer = framebufferTexture;
        surfaceConfig.multisampled = false;
        surfaceConfig.retained = true;
        surfaceConfig.clearColor = overlay ? interaction.theme.background : kBlack;
        for (const auto& layer : layers) {
            surfaceConfig.programs.push_back(layer.program);
        }
        if (axis) {
            JST_CHECK(axis->surfaceUnderlay(surfaceConfig));
        }
        JST_CHECK(annotations->surface(surfaceConfig));
        if (axis) {
            JST_CHECK(axis->surfaceOverlay(surfaceConfig));
        }
        if (text) {
            JST_CHECK(text->surface(surfaceConfig));
        }
        JST_CHECK(selection->surface(surfaceConfig));
        JST_CHECK(window->build(renderSurface, surfaceConfig));
        JST_CHECK(window->bind(renderSurface));
    }

    JST_CHECK(updateViewGeometry());
    JST_CHECK(updateAxisState());

    JST_CHECK(surfaceCreateManifest({
        .id = "default",
        .size = interaction.viewSize,
        .surface = framebufferTexture,
    }));

    return Result::SUCCESS;
}

Result FrameImpl::createLayer(Layer& layer) {
    auto& window = render();
    std::shared_ptr<Render::Vertex> vertex;
    std::shared_ptr<Render::Draw> drawVertex;

    {
        Render::Vertex::Config config;
        config.vertices = {
            {fillScreenVerticesBuffer, 3},
            {fillScreenTextureVerticesBuffer, 2},
        };
        config.indices = fillScreenIndicesBuffer;
        JST_CHECK(window->build(vertex, config));
    }

    {
        Render::Draw::Config config;
        config.buffer = vertex;
        config.mode = Render::Draw::Mode::TRIANGLES;
        JST_CHECK(window->build(drawVertex, config));
    }

    {
        auto& pixels = layer.pixels.empty() ? layer.pendingPixels : layer.pixels;
        Render::Buffer::Config config;
        config.buffer = pixels.data();
        config.size = pixels.size();
        config.elementByteSize = sizeof(F32);
        config.target = Render::Buffer::Target::STORAGE;
        config.enableZeroCopy = false;
        JST_CHECK(window->build(layer.buffer, config));
    }

    {
        Render::Buffer::Config config;
        config.buffer = &layer.uniforms;
        config.elementByteSize = sizeof(layer.uniforms);
        config.size = 1;
        config.target = Render::Buffer::Target::UNIFORM;
        JST_CHECK(window->build(layer.uniformBuffer, config));
    }

    {
        Render::Program::Config config;
        config.shaders = ShadersPackage["signal"];
        config.draws = {drawVertex};
        config.textures = {lut.texture()};
        config.buffers = {
            {layer.uniformBuffer, Render::Program::Target::VERTEX |
                                 Render::Program::Target::FRAGMENT},
            {layer.buffer, Render::Program::Target::FRAGMENT},
        };
        config.enableAlphaBlending = true;
        JST_CHECK(window->build(layer.program, config));
    }

    return Result::SUCCESS;
}

Result FrameImpl::destroyPresent() {
    auto& window = render();

    if (!window) {
        return Result::SUCCESS;
    }

    JST_CHECK(window->unbind(renderSurface));
    renderSurface.reset();
    JST_CHECK(window->unbind(selection));
    JST_CHECK(window->unbind(annotations));
    annotations.reset();
    if (text) {
        JST_CHECK(window->unbind(text));
        text.reset();
    }
    if (axis) {
        JST_CHECK(window->unbind(axis));
        axis.reset();
    }

    return Result::SUCCESS;
}

Result FrameImpl::applyTheme() {
    const auto& theme = interaction.theme;
    if (appliedTheme == theme) {
        return Result::SUCCESS;
    }
    if (renderSurface) {
        renderSurface->clearColor(overlay ? theme.background : kBlack);
    }
    if (axis) {
        JST_CHECK(axis->updateColors(theme.grid, theme.majorGrid, theme.foreground));
    }
    if (text) {
        JST_CHECK(text->updateColor(theme.foreground));
    }
    if (selection) {
        std::span<ColorRGBA<F32>> colors;
        JST_CHECK(selection->getColors("selection", colors));
        std::fill(colors.begin(), colors.end(), SurfaceAlpha(theme.foreground, kSelectionFillAlpha));
        JST_CHECK(selection->updateColors("selection"));
        JST_CHECK(selection->updateProperties("selection", 0.0f, interaction.scale,
                                              SurfaceAlpha(theme.foreground, kSelectionEdgeAlpha)));
    }
    appliedTheme = theme;
    return Result::SUCCESS;
}

Result FrameImpl::capture() {
    if (!updateFrameFlag) {
        return Result::SUCCESS;
    }

    entries.swap(pendingEntries);
    contours = std::move(pendingContours);
    updateFrameFlag = false;
    redrawFlag = true;

    capturedRange = pendingRange;
    for (auto& layer : layers) {
        if (layer.buffer) {
            if (!layer.pixels.empty()) {
                std::copy(layer.pendingPixels.begin(), layer.pendingPixels.end(), layer.pixels.begin());
            }
            JST_CHECK(layer.buffer->update());
        }
    }

    return Result::SUCCESS;
}

std::pair<F32, F32> FrameImpl::displayRange() const {
    if (!autoRange) {
        return {0.0f, 1.0f};
    }
    auto [lower, upper] = capturedRange;
    if (!std::isfinite(lower) || !std::isfinite(upper) || upper <= lower) {
        lower = std::isfinite(lower) ? lower : 0.0f;
        upper = lower + 1.0f;
    }
    return {lower, upper};
}

Result FrameImpl::present() {
    auto inputEvents = surfaceConsumeInputEvents();
    auto surfaceEvents = surfaceConsumeSurfaceEvents();
    const bool redraw = !inputEvents.empty() || !surfaceEvents.empty() ||
                        std::exchange(redrawFlag, false);

    interaction = ProcessSurfaceInteraction(interaction,
                                            std::move(surfaceEvents),
                                            {},
                                            {.enableZoom = false,
                                             .enablePan = false,
                                             .enableCursor = false});

    JST_CHECK(updateViewGeometry());
    processInputEvents(inputEvents);

    if (!renderSurface) {
        return Result::SUCCESS;
    }

    JST_CHECK(applyTheme());

    if (interaction.viewChanged) {
        renderSurface->size(interaction.viewSize);
        surfaceUpdateManifestSize("default", interaction.viewSize);
    }

    JST_CHECK(lut.update(colormap));

    JST_CHECK(updateAxisState());
    if (text) {
        updateCursorReadout();
    }
    JST_CHECK(updateTextState());
    JST_CHECK(updateSelectionState());
    JST_CHECK(updateAnnotations());

    const Extent2D<F32> padding = axis ? axis->paddingScale() : Extent2D<F32>{1.0f, 1.0f};
    const auto [lower, upper] = displayRange();
    for (U64 i = 0; i < layers.size(); ++i) {
        auto& layer = layers[i];
        const bool base = i == 0;
        auto& uniforms = layer.uniforms;
        uniforms.width = static_cast<I32>(width);
        uniforms.height = static_cast<I32>(height);
        uniforms.channels = static_cast<I32>(layer.channels);
        uniforms.useLut = base && colormap != "grayscale";
        uniforms.interpolate = interpolation == "bilinear" ? 1 : (interpolation == "bicubic" ? 2 : 0);
        uniforms.premultiplyForFilter = !base && uniforms.interpolate != 0;
        uniforms.rangeMin = base ? lower : 0.0f;
        uniforms.rangeScale = base && upper > lower ? 1.0f / (upper - lower) : 1.0f;
        uniforms.zoom = view.zoom;
        uniforms.centerX = view.center.x;
        uniforms.centerY = view.center.y;
        uniforms.fitScaleX = view.fitScale.x;
        uniforms.fitScaleY = view.fitScale.y;
        uniforms.paddingScaleX = padding.x;
        uniforms.paddingScaleY = padding.y;

        if (uniforms != layer.uploaded) {
            JST_CHECK(layer.uniformBuffer->update());
            layer.uploaded = uniforms;
        }
    }

    if (axis) {
        JST_CHECK(axis->present());
    }
    if (text) {
        JST_CHECK(text->present());
    }
    JST_CHECK(selection->present());
    JST_CHECK(annotations->present());

    if (redraw) {
        renderSurface->invalidate();
    }

    return Result::SUCCESS;
}

Extent2D<F32> FrameImpl::surfaceToPlot(const Extent2D<F32>& position) const {
    const Extent2D<F32> padding = axis ? axis->paddingScale() : Extent2D<F32>{1.0f, 1.0f};
    return {
        (position.x - 0.5f) / std::max(padding.x, 1e-6f) + 0.5f,
        (position.y - 0.5f) / std::max(padding.y, 1e-6f) + 0.5f,
    };
}

Extent2D<F32> FrameImpl::plotToImage(const Extent2D<F32>& plot) const {
    return {
        ((plot.x - 0.5f) / view.zoom + view.center.x - 0.5f) * view.fitScale.x + 0.5f,
        ((plot.y - 0.5f) / view.zoom + view.center.y - 0.5f) * view.fitScale.y + 0.5f,
    };
}

Extent2D<F32> FrameImpl::clampToFrame(const Extent2D<F32>& plot) const {
    const auto clampAxis = [zoom = view.zoom](const F32 position, const F32 center, const F32 fitScale) {
        // Project the image edges into plot coordinates and intersect them
        // with the viewport so selections exclude letterboxing and cropping.
        const F32 lower = 0.5f + (0.5f - center - 0.5f / fitScale) * zoom;
        const F32 upper = 0.5f + (0.5f - center + 0.5f / fitScale) * zoom;
        return std::clamp(position, std::clamp(lower, 0.0f, 1.0f), std::clamp(upper, 0.0f, 1.0f));
    };
    return {
        clampAxis(plot.x, view.center.x, view.fitScale.x),
        clampAxis(plot.y, view.center.y, view.fitScale.y),
    };
}

void FrameImpl::clampViewCenter() {
    // In view coordinates, the image spans 1 / fitScale and the viewport
    // spans 1 / zoom. Keep smaller images centered and larger ones in bounds.
    const auto limit = [zoom = view.zoom](const F32 fitScale) {
        return std::max(0.0f, 0.5f * ((1.0f / fitScale) - (1.0f / zoom)));
    };
    const F32 limitX = limit(view.fitScale.x);
    const F32 limitY = limit(view.fitScale.y);
    view.center.x = std::clamp(view.center.x, 0.5f - limitX, 0.5f + limitX);
    view.center.y = std::clamp(view.center.y, 0.5f - limitY, 0.5f + limitY);
}

Extent2D<F32> FrameImpl::plotToView(const Extent2D<F32>& plot) const {
    return {
        (plot.x - 0.5f) / view.zoom + view.center.x,
        (plot.y - 0.5f) / view.zoom + view.center.y,
    };
}

Extent2D<F32> FrameImpl::imageToPlot(const Extent2D<F32>& image) const {
    return {
        ((image.x - 0.5f) / view.fitScale.x - view.center.x + 0.5f) * view.zoom + 0.5f,
        ((image.y - 0.5f) / view.fitScale.y - view.center.y + 0.5f) * view.zoom + 0.5f,
    };
}

bool FrameImpl::hasAnnotations() const {
    if (layers.front().input.hasAttribute("contours")) {
        return true;
    }

    return std::any_of(layers.begin(), layers.end(), [](const Layer& layer) {
        return std::any_of(Value::AnnotationAttributes.begin(),
                           Value::AnnotationAttributes.end(),
                           [&](const auto& attribute) { return layer.input.hasAttribute(attribute.key); });
    });
}

void FrameImpl::stageAnnotations() {
    pendingEntries.clear();
    pendingContours = {};
    for (U64 i = 0; i < layers.size(); ++i) {
        const auto& input = layers[i].input;
        for (const auto& attribute : Value::AnnotationAttributes) {
            if (!input.hasAttribute(attribute.key)) {
                continue;
            }

            const U64 rejected = Value::ParseAnnotations(attribute.kind,
                                                         input.attribute(attribute.key),
                                                         Annotations::Space::Pixels,
                                                         pendingEntries);
            if (rejected && warnedAnnotations.insert(attribute.key).second) {
                JST_WARN("[MODULE_FRAME] Ignored {} {} in the '{}' attribute on '{}'. "
                         "Expected maps with {}, up to {} shapes including {} boxes across all inputs.",
                         rejected,
                         rejected == 1 ? "entry" : "entries",
                         attribute.key,
                         detail::FrameInputPortName(i),
                         attribute.pixelFields,
                         Annotations::MaxEntries,
                         Value::MaxAnnotationBoxes);
            }
        }
    }

    const auto& base = layers.front();
    if (!base.input.hasAttribute("contours")) {
        return;
    }
    if (base.channels != 1) {
        if (warnedAnnotations.insert("contours").second) {
            JST_WARN("[MODULE_FRAME] Ignored the 'contours' attribute on 'frame' because it requires "
                     "a single channel and the input has {}.", base.channels);
        }
        return;
    }

    const auto attribute = base.input.attribute("contours");
    if (const auto* map = std::any_cast<Parser::Map>(&attribute); map && map->empty()) {
        return;
    }
    pendingContours = Value::ParseContours(attribute);
    if (pendingContours.levels.empty() && warnedAnnotations.insert("contours").second) {
        JST_WARN("[MODULE_FRAME] Ignored the 'contours' attribute on 'frame'. "
                 "Expected a map with 1 to {} finite values in 'levels' and a valid line style.",
                 Annotations::MaxLevels);
    }
}

Result FrameImpl::updateAnnotations() {
    const auto padding = axis ? axis->paddingScale() : Extent2D<F32>{1, 1};
    const auto size = interaction.viewSize;
    const auto scale = interaction.scale;
    const Annotations::Screen pixelSize{2 * scale / size.x, 2 * scale / size.y};
    if (padding.x <= 0 || padding.y <= 0) {
        // The axes consume the whole plot. Clear the previous frame's batches.
        return annotations->begin({pixelSize, scale, {0, 0}});
    }
    const auto origin = imageToPlot({0, 0});
    const Annotations::Point corner{(2 * origin.x - 1) * padding.x, (1 - 2 * origin.y) * padding.y};
    const Annotations::Point span{2 * view.zoom * padding.x / view.fitScale.x,
                                  -2 * view.zoom * padding.y / view.fitScale.y};
    JST_CHECK(annotations->begin({
        .pixelSize = pixelSize,
        .scale = scale,
        .clip = {std::min(padding.x, static_cast<F32>(span.x * 0.5)),
                 std::min(padding.y, static_cast<F32>(-span.y * 0.5))},
    }));
    JST_CHECK(annotations->contours(contours, {.size = {width, height}, .origin = corner, .span = span}));
    return annotations->draw(entries, [&](Annotations::Point point) {
        return Annotations::Screen{static_cast<F32>(corner.x + span.x * point.x / width),
                                   static_cast<F32>(corner.y + span.y * point.y / height)};
    });
}

F32 FrameImpl::plotDistancePx(const Extent2D<F32>& a, const Extent2D<F32>& b) const {
    const Extent2D<F32> padding = axis ? axis->paddingScale() : Extent2D<F32>{1.0f, 1.0f};
    const F32 dx = (a.x - b.x) * static_cast<F32>(interaction.viewSize.x) * padding.x;
    const F32 dy = (a.y - b.y) * static_cast<F32>(interaction.viewSize.y) * padding.y;
    return std::sqrt(dx * dx + dy * dy);
}

void FrameImpl::zoomToSelection() {
    const auto anchor = clampToFrame(view.selectAnchor);
    const auto current = clampToFrame(view.selectCurrent);

    const F32 padding = axis ? axis->paddingScale().x : 1.0f;
    const F32 widthPx = std::abs(current.x - anchor.x) * static_cast<F32>(interaction.viewSize.x) * padding;
    const F32 heightPx = std::abs(current.y - anchor.y) * static_cast<F32>(interaction.viewSize.y) *
                         (axis ? axis->paddingScale().y : 1.0f);
    if (widthPx < kFrameDragThresholdPx || heightPx < kFrameDragThresholdPx) {
        return;
    }

    const auto a = plotToView(anchor);
    const auto b = plotToView(current);
    const F32 width = std::abs(b.x - a.x);
    const F32 height = std::abs(b.y - a.y);
    if (width < 1e-6f || height < 1e-6f) {
        return;
    }

    view.zoom = std::clamp(std::min(1.0f / width, 1.0f / height), 1.0f, kFrameMaxZoom);
    view.center = {(a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f};
    clampViewCenter();
}

Result FrameImpl::updateSelectionState() {
    if (!selection) {
        return Result::SUCCESS;
    }

    JST_CHECK(selection->updatePixelSize({
        2.0f / interaction.viewSize.x,
        2.0f / interaction.viewSize.y,
    }));

    std::span<Extent2D<F32>> positions;
    JST_CHECK(selection->getPositions("selection", positions));
    std::span<Extent2D<F32>> sizes;
    JST_CHECK(selection->getSizes("selection", sizes));

    if (!view.selecting) {
        positions[0] = {-2.0f, -2.0f};
        sizes[0] = {0.0f, 0.0f};
    } else {
        const Extent2D<F32> padding = axis ? axis->paddingScale() : Extent2D<F32>{1.0f, 1.0f};
        const auto anchor = clampToFrame(view.selectAnchor);
        const auto current = clampToFrame(view.selectCurrent);
        const Extent2D<F32> center = {(anchor.x + current.x) * 0.5f, (anchor.y + current.y) * 0.5f};
        positions[0] = {(center.x * 2.0f - 1.0f) * padding.x,
                        (1.0f - center.y * 2.0f) * padding.y};
        sizes[0] = {std::abs(current.x - anchor.x) * static_cast<F32>(interaction.viewSize.x) * padding.x,
                    std::abs(current.y - anchor.y) * static_cast<F32>(interaction.viewSize.y) * padding.y};
    }

    JST_CHECK(selection->updatePositions("selection"));
    JST_CHECK(selection->updateSizes("selection"));
    JST_CHECK(selection->updateProperties("selection", 0.0f, interaction.scale,
                                          SurfaceAlpha(interaction.theme.foreground, kSelectionEdgeAlpha)));

    return Result::SUCCESS;
}

void FrameImpl::processInputEvents(const std::vector<InputEvent>& events) {
    for (const auto& input : events) {
        const auto mouse = SurfaceMouseEvent(input);
        if (!mouse) continue;
        const auto& event = *mouse;
        switch (event.type) {
            case MouseEventType::Scroll:
            case MouseEventType::Zoom: {
                if (event.type == MouseEventType::Zoom && (!std::isfinite(event.zoom) || event.zoom <= 0.0f)) break;
                const F32 oldZoom = view.zoom;
                const F32 factor = event.type == MouseEventType::Zoom ? event.zoom
                                                                     : std::exp(event.scroll.y * kFrameZoomSpeed);
                const F32 newZoom = std::clamp(oldZoom * factor, 1.0f, kFrameMaxZoom);
                if (!std::isfinite(newZoom) || std::abs(newZoom - oldZoom) < 1e-6f) {
                    break;
                }
                const auto plot = surfaceToPlot(event.position);
                const Extent2D<F32> anchor = {
                    (plot.x - 0.5f) / oldZoom + view.center.x,
                    (plot.y - 0.5f) / oldZoom + view.center.y,
                };
                view.zoom = newZoom;
                view.center = {
                    anchor.x - (plot.x - 0.5f) / newZoom,
                    anchor.y - (plot.y - 0.5f) / newZoom,
                };
                clampViewCenter();
                break;
            }
            case MouseEventType::Click: {
                const auto plot = surfaceToPlot(event.position);
                if (event.button == MouseButton::Left) {
                    view.dragging = true;
                    view.dragAnchor = plot;
                    view.dragCenter = view.center;
                }
                if (event.button == MouseButton::Right) {
                    view.selecting = true;
                    view.selectAnchor = plot;
                    view.selectCurrent = plot;
                }
                break;
            }
            case MouseEventType::Release: {
                if (event.button == MouseButton::Left) {
                    view.dragging = false;
                }
                if (event.button == MouseButton::Right && view.selecting) {
                    view.selectCurrent = surfaceToPlot(event.position);
                    view.selecting = false;
                    if (plotDistancePx(view.selectCurrent, view.selectAnchor) <= kFrameDragThresholdPx) {
                        view.zoom = 1.0f;
                        view.center = {0.5f, 0.5f};
                    } else {
                        zoomToSelection();
                    }
                }
                break;
            }
            case MouseEventType::Move: {
                const auto plot = surfaceToPlot(event.position);
                view.cursor = plot;
                view.hasCursor = true;
                if (view.selecting) {
                    view.selectCurrent = plot;
                }
                if (view.dragging) {
                    view.center = {
                        view.dragCenter.x - (plot.x - view.dragAnchor.x) / view.zoom,
                        view.dragCenter.y - (plot.y - view.dragAnchor.y) / view.zoom,
                    };
                    clampViewCenter();
                }
                break;
            }
            case MouseEventType::Enter: {
                break;
            }
            case MouseEventType::Leave:
            case MouseEventType::Cancel: {
                view.dragging = false;
                view.selecting = false;
                view.hasCursor = false;
                break;
            }
        }
    }
}

void FrameImpl::updateFitScale() {
    const Extent2D<F32> padding = axis ? axis->paddingScale() : Extent2D<F32>{1.0f, 1.0f};
    const F32 plotWidth = std::max(static_cast<F32>(interaction.viewSize.x) * padding.x, 1.0f);
    const F32 plotHeight = std::max(static_cast<F32>(interaction.viewSize.y) * padding.y, 1.0f);
    const F32 viewRatio = plotWidth / plotHeight;
    const F32 imageRatio = static_cast<F32>(std::max<U64>(width, 1)) /
                           static_cast<F32>(std::max<U64>(height, 1));

    if (fit == "stretch") {
        view.fitScale = {1.0f, 1.0f};
        return;
    }

    const bool viewWider = viewRatio > imageRatio;
    if (fit == "cover") {
        view.fitScale = viewWider ? Extent2D<F32>{1.0f, imageRatio / viewRatio}
                                  : Extent2D<F32>{viewRatio / imageRatio, 1.0f};
        return;
    }

    view.fitScale = viewWider ? Extent2D<F32>{viewRatio / imageRatio, 1.0f}
                              : Extent2D<F32>{1.0f, imageRatio / viewRatio};
}

Result FrameImpl::updateViewGeometry() {
    if (axis) {
        const Extent2D<F32> pixelSize = {
            (2.0f * interaction.scale) / interaction.viewSize.x,
            (2.0f * interaction.scale) / interaction.viewSize.y,
        };
        JST_CHECK(axis->updatePixelSize(pixelSize));
    }

    updateFitScale();
    clampViewCenter();

    return Result::SUCCESS;
}

Result FrameImpl::updateAxisState() {
    if (!axis) {
        return Result::SUCCESS;
    }

    JST_CHECK(axis->updateTitles(xLabel, yLabel));

    const auto image = [this](const Extent2D<F32>& plot) {
        return plotToImage(plot);
    };

    auto xFormatter = [image, width = width](const F32 position) {
        const F32 x = image({(position + 1.0f) * 0.5f, 0.5f}).x;
        if (x < 0.0f || x > 1.0f) {
            return std::string(" ");
        }
        return jst::fmt::format("{:.0f}", x * static_cast<F32>(width));
    };

    auto yFormatter = [image, height = height](const F32 position) {
        const F32 y = image({0.5f, (1.0f - position) * 0.5f}).y;
        if (y < 0.0f || y > 1.0f) {
            return std::string(" ");
        }
        return jst::fmt::format("{:.0f}", y * static_cast<F32>(height));
    };

    JST_CHECK(axis->updateTickFormatters(std::move(xFormatter), std::move(yFormatter)));

    return Result::SUCCESS;
}

void FrameImpl::updateCursorReadout() {
    std::string label = "n/a";

    const auto& base = layers.front();
    const U64 channels = base.channels;
    if (view.hasCursor && !base.pixels.empty()) {
        const auto image = plotToImage(view.cursor);
        if (image.x >= 0.0f && image.x < 1.0f && image.y >= 0.0f && image.y < 1.0f) {
            const U64 x = std::min(static_cast<U64>(image.x * static_cast<F32>(width)), width - 1);
            const U64 y = std::min(static_cast<U64>(image.y * static_cast<F32>(height)), height - 1);
            const F32* data = base.pixels.data() + ((y * width) + x) * channels;

            if (channels == 1) {
                label = jst::fmt::format("X {}  Y {}  {:.4g}", x, y, data[0]);
            } else if (channels == 3) {
                label = jst::fmt::format("X {}  Y {}  R {:.3g}  G {:.3g}  B {:.3g}",
                                         x, y, data[0], data[1], data[2]);
            } else {
                label = jst::fmt::format("X {}  Y {}  R {:.3g}  G {:.3g}  B {:.3g}  A {:.3g}",
                                         x, y, data[0], data[1], data[2], data[3]);
            }
        }
    }

    cursorLabel = std::move(label);
}

Result FrameImpl::updateTextState() {
    if (!text || !axis) {
        return Result::SUCCESS;
    }

    const Extent2D<F32> pixelSize = {
        (2.0f * interaction.scale) / interaction.viewSize.x,
        (2.0f * interaction.scale) / interaction.viewSize.y,
    };
    text->updatePixelSize(pixelSize);

    const auto& padding = axis->paddingScale();
    const F32 tickOffset = axis->getConfig().majorTickLengthPx + 4.0f;
    const bool attached = interaction.placement == SurfacePlacementType::Attached;

    auto header = text->get("header");
    header.position = {-padding.x + pixelSize.x * tickOffset,
                       padding.y - pixelSize.y * tickOffset};
    const bool zoomed = std::abs(view.zoom - 1.0f) > 0.01f;
    if (attached) {
        header.fill = zoomed ? jst::fmt::format("ZOOM {:.1f}x", view.zoom) : " ";
    } else if (zoomed) {
        header.fill = jst::fmt::format("{}   ZOOM {:.1f}x", frameLabel, view.zoom);
    } else {
        header.fill = frameLabel;
    }
    JST_CHECK(text->update("header", header));

    auto readout = text->get("readout");
    readout.position = {padding.x - pixelSize.x * tickOffset,
                        padding.y - pixelSize.y * tickOffset};
    readout.alignment = {2, 0};
    if (attached || !view.hasCursor) {
        readout.fill = " ";
    } else {
        readout.fill = cursorLabel;
    }
    JST_CHECK(text->update("readout", readout));

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
