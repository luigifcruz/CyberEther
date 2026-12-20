#include "module_impl.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <optional>
#include <span>

#include "common.hh"
#include "jetstream/constants.hh"
#include "jetstream/parser.hh"
#include "jetstream/render/base.hh"
#include "resources/shaders/frame_shaders.hh"

namespace Jetstream::Modules {

namespace {

constexpr ColorRGBA<F32> kBlack = {0.0f, 0.0f, 0.0f, 1.0f};

constexpr F32 kSelectionFillAlpha = 0.15f;
constexpr F32 kSelectionEdgeAlpha = 0.9f;

}  // namespace

namespace {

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

template<typename... Ts>
std::optional<F64> AnyCastNumber(const std::any& value) {
    std::optional<F64> result;
    const auto cast = [&]<typename T>() {
        if (const auto* typed = std::any_cast<T>(&value)) {
            result = static_cast<F64>(*typed);
            return true;
        }
        return false;
    };
    (cast.template operator()<Ts>() || ...);
    return result;
}

std::optional<F64> AnyNumber(const std::any& value) {
    return AnyCastNumber<F64, F32, I64, U64, I32, U32, I16, U16, I8, U8>(value);
}

template<typename T>
std::optional<std::vector<F64>> TypedVectorNumbers(const std::any& value) {
    const auto* typed = std::any_cast<std::vector<T>>(&value);
    if (!typed) {
        return std::nullopt;
    }
    return std::vector<F64>(typed->begin(), typed->end());
}

std::optional<std::vector<F64>> AnyNumbers(const std::any& value) {
    if (auto numbers = TypedVectorNumbers<F64>(value)) {
        return numbers;
    }
    if (auto numbers = TypedVectorNumbers<F32>(value)) {
        return numbers;
    }
    if (auto numbers = TypedVectorNumbers<U64>(value)) {
        return numbers;
    }
    if (auto numbers = TypedVectorNumbers<I64>(value)) {
        return numbers;
    }
    if (const auto* sequence = std::any_cast<Parser::Sequence>(&value)) {
        std::vector<F64> numbers;
        numbers.reserve(sequence->size());
        for (const auto& item : *sequence) {
            const auto number = AnyNumber(item);
            if (!number) {
                return std::nullopt;
            }
            numbers.push_back(*number);
        }
        return numbers;
    }
    return std::nullopt;
}

std::optional<ColorRGBA<F32>> ParseHexColor(const std::string& text) {
    if ((text.size() != 7 && text.size() != 9) || text[0] != '#') {
        return std::nullopt;
    }
    std::array<F32, 4> channels = {0.0f, 0.0f, 0.0f, 1.0f};
    for (std::size_t i = 0; i * 2 + 1 < text.size(); ++i) {
        unsigned int byte = 0;
        for (std::size_t j = 1 + i * 2; j < 3 + i * 2; ++j) {
            const char c = text[j];
            byte <<= 4;
            if (c >= '0' && c <= '9') {
                byte |= static_cast<unsigned int>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                byte |= static_cast<unsigned int>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                byte |= static_cast<unsigned int>(c - 'A' + 10);
            } else {
                return std::nullopt;
            }
        }
        channels[i] = static_cast<F32>(byte) / 255.0f;
    }
    return ColorRGBA<F32>{channels[0], channels[1], channels[2], channels[3]};
}

std::optional<ColorRGBA<F32>> ParseBoxColor(const std::any& value) {
    if (const auto* text = std::any_cast<std::string>(&value)) {
        return ParseHexColor(*text);
    }
    const auto numbers = AnyNumbers(value);
    if (!numbers || (numbers->size() != 3 && numbers->size() != 4)) {
        return std::nullopt;
    }
    std::array<F32, 4> channels = {0.0f, 0.0f, 0.0f, 1.0f};
    for (std::size_t i = 0; i < numbers->size(); ++i) {
        const F64 channel = (*numbers)[i];
        if (!std::isfinite(channel)) {
            return std::nullopt;
        }
        channels[i] = std::clamp(static_cast<F32>(channel), 0.0f, 1.0f);
    }
    return ColorRGBA<F32>{channels[0], channels[1], channels[2], channels[3]};
}

std::optional<FrameBox> ParseFrameBox(const std::any& value) {
    const auto* entry = std::any_cast<Parser::Map>(&value);
    if (!entry) {
        return std::nullopt;
    }

    FrameBox box;
    const std::array<std::pair<const char*, F32*>, 4> geometry = {{
        {"x", &box.x}, {"y", &box.y}, {"width", &box.width}, {"height", &box.height},
    }};
    for (const auto& [key, target] : geometry) {
        if (!entry->contains(key)) {
            return std::nullopt;
        }
        const auto number = AnyNumber(entry->at(key));
        if (!number || !std::isfinite(*number) ||
            std::abs(*number) > std::numeric_limits<F32>::max()) {
            return std::nullopt;
        }
        *target = static_cast<F32>(*number);
    }
    if (box.width < 0.0f || box.height < 0.0f) {
        return std::nullopt;
    }

    if (entry->contains("label")) {
        const auto* label = std::any_cast<std::string>(&entry->at("label"));
        if (!label) {
            return std::nullopt;
        }
        using Unicode = Render::Components::Text::Unicode;
        const auto end = Unicode::Advance(*label, 0, kFrameMaxBoxLabelCharacters);
        box.label = label->substr(0, end);
    }

    if (entry->contains("color")) {
        const auto color = ParseBoxColor(entry->at("color"));
        if (!color) {
            return std::nullopt;
        }
        box.color = *color;
    }

    return box;
}

}  // namespace

std::vector<FrameBox> ParseFrameBoxes(const std::any& value, U64& rejected) {
    std::vector<FrameBox> boxes;
    rejected = 0;

    if (!value.has_value()) {
        return boxes;
    }

    const auto* sequence = std::any_cast<Parser::Sequence>(&value);
    if (!sequence) {
        if (auto box = ParseFrameBox(value)) {
            boxes.push_back(std::move(*box));
        } else {
            rejected = 1;
        }
        return boxes;
    }

    for (const auto& item : *sequence) {
        auto box = ParseFrameBox(item);
        if (!box) {
            ++rejected;
            continue;
        }
        if (boxes.size() == kFrameMaxBoxes) {
            ++rejected;
            continue;
        }
        boxes.push_back(std::move(*box));
    }

    return boxes;
}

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
        layer.input = inputs().at(detail::FrameInputPortName(i)).tensor;
        layer.channels = layer.input.rank() == 3 ? layer.input.shape(2) : 1;
        layer.pixels.resize(layer.input.size());
        layer.pendingPixels.resize(layer.input.size());
    }

    const auto& base = layers.front();
    height = base.input.shape(0);
    width = base.input.shape(1);
    frameLabel = jst::fmt::format("{} x {}  {}", width, height, ChannelLabel(base.channels));

    pendingBoxes.clear();
    boxes.clear();
    warnedBoxes = false;
    updateFrameFlag = false;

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
        Render::Components::Shapes::Config cfg;
        cfg.pixelSize = {
            2.0f / interaction.viewSize.x,
            2.0f / interaction.viewSize.y,
        };
        cfg.elements["outlines"] = {
            .type = Render::Components::Shapes::Type::RECT,
            .numberOfInstances = kFrameMaxBoxes * 4,
            .color = {1.0f, 1.0f, 1.0f, 1.0f},
            .position = {-2.0f, -2.0f},
            .size = {0.0f, 0.0f},
        };
        JST_CHECK(window->build(boxOutlines, cfg));
        JST_CHECK(window->bind(boxOutlines));
        drawnBoxes = 0;
        boxesChanged = true;
    }

    {
        Render::Components::Text::Config cfg;
        cfg.maxCharacters = kFrameMaxBoxLabelCharacters;
        cfg.color = {1.0f, 1.0f, 1.0f, 1.0f};
        cfg.font = window->font("default_mono");
        for (U64 i = 0; i < kFrameMaxBoxes; ++i) {
            cfg.elements[jst::fmt::format("box{}", i)] = {
                .scale = 0.8f,
                .position = {-2.0f, -2.0f},
                .alignment = {0, 0},
                .fill = " ",
            };
        }
        JST_CHECK(window->build(boxLabels, cfg));
        JST_CHECK(window->bind(boxLabels));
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
        JST_CHECK(boxOutlines->surface(surfaceConfig));
        JST_CHECK(boxLabels->surface(surfaceConfig));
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
        Render::Buffer::Config config;
        config.buffer = layer.pixels.data();
        config.size = layer.pixels.size();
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
    JST_CHECK(window->unbind(boxLabels));
    JST_CHECK(window->unbind(boxOutlines));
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

    if (boxes != pendingBoxes) {
        boxes = pendingBoxes;
        boxesChanged = true;
    }
    updateFrameFlag = false;
    redrawFlag = true;

    capturedRange = pendingRange;
    for (auto& layer : layers) {
        if (layer.buffer) {
            std::copy(layer.pendingPixels.begin(), layer.pendingPixels.end(), layer.pixels.begin());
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
    JST_CHECK(updateBoxState());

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
    JST_CHECK(boxOutlines->present());
    JST_CHECK(boxLabels->present());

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

void FrameImpl::stageBoxes() {
    pendingBoxes.clear();

    const std::string key(kFrameBoxesAttribute);
    U64 rejected = 0;
    for (const auto& layer : layers) {
        if (!layer.input.hasAttribute(key)) {
            continue;
        }
        U64 invalid = 0;
        auto entries = ParseFrameBoxes(layer.input.attribute(key), invalid);
        const U64 count = std::min<U64>(entries.size(), kFrameMaxBoxes - pendingBoxes.size());
        rejected += invalid + entries.size() - count;
        std::move(entries.begin(), entries.begin() + count, std::back_inserter(pendingBoxes));
    }
    if (rejected > 0 && !warnedBoxes) {
        warnedBoxes = true;
        JST_WARN("[MODULE_FRAME] Ignored {} entries of the '{}' attribute. Expected up to {} maps "
                 "with numeric x, y, width, and height, and an optional label string and color.",
                 rejected, key, kFrameMaxBoxes);
    }
}

Result FrameImpl::updateBoxState() {
    if (!boxOutlines || !boxLabels) {
        return Result::SUCCESS;
    }

    const auto& viewSize = interaction.viewSize;
    const Extent2D<F32> padding = axis ? axis->paddingScale() : Extent2D<F32>{1.0f, 1.0f};
    const U64 count = (width > 0 && height > 0) ? boxes.size() : 0;

    if (count == 0 && drawnBoxes == 0) {
        boxesChanged = false;
        return Result::SUCCESS;
    }

    const std::array<F32, 13> layout = {
        static_cast<F32>(viewSize.x), static_cast<F32>(viewSize.y), interaction.scale,
        padding.x, padding.y, view.zoom, view.center.x, view.center.y,
        view.fitScale.x, view.fitScale.y, static_cast<F32>(width), static_cast<F32>(height),
        static_cast<F32>(count),
    };
    if (!boxesChanged && layout == boxLayout) {
        return Result::SUCCESS;
    }
    boxesChanged = false;
    boxLayout = layout;

    JST_CHECK(boxOutlines->updatePixelSize({2.0f / viewSize.x, 2.0f / viewSize.y}));
    const Extent2D<F32> textPixelSize = {
        (2.0f * interaction.scale) / viewSize.x,
        (2.0f * interaction.scale) / viewSize.y,
    };
    JST_CHECK(boxLabels->updatePixelSize(textPixelSize));

    std::span<Extent2D<F32>> positions;
    std::span<Extent2D<F32>> sizes;
    std::span<ColorRGBA<F32>> colors;
    JST_CHECK(boxOutlines->getPositions("outlines", positions));
    JST_CHECK(boxOutlines->getSizes("outlines", sizes));
    JST_CHECK(boxOutlines->getColors("outlines", colors));
    std::fill(positions.begin(), positions.end(), Extent2D<F32>{-2.0f, -2.0f});
    std::fill(sizes.begin(), sizes.end(), Extent2D<F32>{0.0f, 0.0f});

    const F32 plotWidth = static_cast<F32>(viewSize.x) * padding.x;
    const F32 plotHeight = static_cast<F32>(viewSize.y) * padding.y;
    const F32 thickness = std::max(1.0f, 1.5f * interaction.scale);
    const auto toNdc = [&](const F32 x, const F32 y) {
        return Extent2D<F32>{(x * 2.0f - 1.0f) * padding.x, (1.0f - y * 2.0f) * padding.y};
    };

    const auto lower = clampToFrame({0.0f, 0.0f});
    const auto upper = clampToFrame({1.0f, 1.0f});
    constexpr F32 kEdgeEpsilon = 1e-6f;

    const F32 frameWidth = static_cast<F32>(std::max<U64>(width, 1));
    const F32 frameHeight = static_cast<F32>(std::max<U64>(height, 1));

    const U64 labelCount = std::max(count, drawnBoxes);
    for (U64 i = 0; i < labelCount; ++i) {
        auto label = boxLabels->get(jst::fmt::format("box{}", i));
        label.fill = " ";

        if (i < count) {
            const auto& box = boxes[i];
            const auto a = imageToPlot({box.x / frameWidth, box.y / frameHeight});
            const auto b = imageToPlot({(box.x + box.width) / frameWidth,
                                        (box.y + box.height) / frameHeight});
            const F32 x0 = std::max(a.x, lower.x);
            const F32 x1 = std::min(b.x, upper.x);
            const F32 y0 = std::max(a.y, lower.y);
            const F32 y1 = std::min(b.y, upper.y);

            if (x0 <= x1 && y0 <= y1) {
                const F32 boxWidthPx = (x1 - x0) * plotWidth;
                const F32 boxHeightPx = (y1 - y0) * plotHeight;
                const F32 midX = (x0 + x1) * 0.5f;
                const F32 midY = (y0 + y1) * 0.5f;
                const U64 base = i * 4;

                if (a.y >= lower.y - kEdgeEpsilon) {
                    positions[base + 0] = toNdc(midX, y0);
                    sizes[base + 0] = {boxWidthPx + thickness, thickness};
                }
                if (b.y <= upper.y + kEdgeEpsilon) {
                    positions[base + 1] = toNdc(midX, y1);
                    sizes[base + 1] = {boxWidthPx + thickness, thickness};
                }
                if (a.x >= lower.x - kEdgeEpsilon) {
                    positions[base + 2] = toNdc(x0, midY);
                    sizes[base + 2] = {thickness, boxHeightPx + thickness};
                }
                if (b.x <= upper.x + kEdgeEpsilon) {
                    positions[base + 3] = toNdc(x1, midY);
                    sizes[base + 3] = {thickness, boxHeightPx + thickness};
                }
                std::fill_n(colors.begin() + static_cast<std::ptrdiff_t>(base), 4, box.color);

                if (!box.label.empty()) {
                    const auto corner = toNdc(x0, y0);
                    label.fill = box.label;
                    label.color = box.color;
                    label.position = {corner.x + textPixelSize.x * 3.0f,
                                      corner.y - textPixelSize.y * 3.0f};
                }
            }
        }

        JST_CHECK(boxLabels->update(jst::fmt::format("box{}", i), label));
    }

    JST_CHECK(boxOutlines->updatePositions("outlines"));
    JST_CHECK(boxOutlines->updateSizes("outlines"));
    JST_CHECK(boxOutlines->updateColors("outlines"));
    drawnBoxes = count;

    return Result::SUCCESS;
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
