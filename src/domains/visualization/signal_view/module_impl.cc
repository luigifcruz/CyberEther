#include "module_impl.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include "jetstream/memory/axis.hh"
#include "jetstream/tools/numeric.hh"

namespace Jetstream::Modules {

Result SignalViewImpl::validate() {
    const auto& config = *candidate();
    const bool hasLineplot = detail::SignalViewHasLineplot(config.mode);
    const bool hasWaterfall = detail::SignalViewHasWaterfall(config.mode);
    const bool hasWaterfall3D = detail::SignalViewHasWaterfall3D(config.mode);
    const bool hasDensity = detail::SignalViewHasDensity(config);

    validatedNumberOfElements = 0;
    validatedNumberOfBatches = 0;
    validatedInputElementStride = 0;
    validatedInputBatchStride = 0;
    validatedNormalizationFactor = 0.0f;
    validatedLineplotEnabled = false;
    validatedWaterfallEnabled = false;
    validatedWaterfall3dEnabled = false;
    validatedDensityEnabled = false;

    if (!hasLineplot && !hasWaterfall) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Invalid mode '{}'.", config.mode);
        return Result::ERROR;
    }

    if (config.lineplotAveraging == 0) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Lineplot averaging must be at least 1.");
        return Result::ERROR;
    }

    if (config.waterfallAveraging == 0) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Waterfall averaging must be at least 1.");
        return Result::ERROR;
    }

    if (!std::isfinite(config.rangeMin) || !std::isfinite(config.rangeMax)) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Display range must be finite.");
        return Result::ERROR;
    }

    if (!Render::Colormap::Valid(config.colormap)) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Invalid colormap '{}'.", config.colormap);
        return Result::ERROR;
    }

    if (config.amplitudeScale != "compressed" && config.amplitudeScale != "log") {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Invalid amplitude scale '{}'.", config.amplitudeScale);
        return Result::ERROR;
    }

    if (config.markers.size() > detail::MaxMarkers) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] At most {} markers are supported.", detail::MaxMarkers);
        return Result::ERROR;
    }
    for (const auto marker : config.markers) {
        if (!std::isfinite(marker) || marker < -1.0f || marker > 1.0f) {
            JST_ERROR("[MODULE_SIGNAL_VIEW] Marker positions must be between -1 and 1.");
            return Result::ERROR;
        }
    }
    for (const auto index : config.pins) {
        if (index >= config.markers.size()) {
            JST_ERROR("[MODULE_SIGNAL_VIEW] Pinned marker indices must refer to a marker.");
            return Result::ERROR;
        }
    }
    for (const auto center : config.bandCenters) {
        if (!std::isfinite(center)) {
            JST_ERROR("[MODULE_SIGNAL_VIEW] Band center frequencies must be finite.");
            return Result::ERROR;
        }
    }
    if (!std::isfinite(config.bandBandwidth) || config.bandBandwidth < 0.0f) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Band bandwidth must be finite and non-negative.");
        return Result::ERROR;
    }
    if (!std::isfinite(config.bandSampleRate) || config.bandSampleRate < 0.0f) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Band sample rate must be finite and non-negative.");
        return Result::ERROR;
    }

    if (!std::isfinite(config.splitRatio) ||
        config.splitRatio < detail::MinSplitRatio || config.splitRatio > detail::MaxSplitRatio) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Split ratio must be between 0.1 and 0.9.");
        return Result::ERROR;
    }

    if (hasWaterfall &&
        (config.waterfallHeight == 0 || config.waterfallHeight > 8192)) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Invalid waterfall height value '{}', "
                  "must be between 1 and 8192.",
                  config.waterfallHeight);
        return Result::ERROR;
    }

    if (hasWaterfall3D && config.waterfallHeight < 2) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] 3D waterfall needs at least 2 rows.");
        return Result::ERROR;
    }

    if (hasDensity && config.persistence == 0) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Density persistence must be at least 1.");
        return Result::ERROR;
    }

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    SignalAxes axes;
    if (MapSignalAxes(inputTensor, IdentityAxisMap(inputTensor.rank()), axes) !=
        Result::SUCCESS) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Input must contain valid signal axis "
                  "metadata.");
        return Result::ERROR;
    }

    if (axes.sample && axes.channel) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Input cannot contain both sampleAxis "
                  "and channelAxis.");
        return Result::ERROR;
    }

    const auto elementAxis = axes.sample ? axes.sample : axes.channel;
    if (!elementAxis) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Input must contain sampleAxis or "
                  "channelAxis.");
        return Result::ERROR;
    }

    for (Index axis = 0; axis < inputTensor.rank(); ++axis) {
        if (axis != *elementAxis && (!axes.batch || axis != *axes.batch)) {
            JST_ERROR("[MODULE_SIGNAL_VIEW] Unsupported auxiliary input axis {}. "
                      "Every dimension must be the element axis or batchAxis.",
                      axis);
            return Result::ERROR;
        }
    }

    const U64 numberOfElements = inputTensor.shape(*elementAxis);
    if ((hasLineplot || hasWaterfall3D) && numberOfElements < 2) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Invalid number of elements ({}), need "
                  "at least 2.",
                  numberOfElements);
        return Result::ERROR;
    }

    if (hasLineplot) {
        const U64 maxRenderScalarCount =
            std::min(static_cast<U64>(std::numeric_limits<std::size_t>::max()) /
                         sizeof(F32),
                     static_cast<U64>(std::numeric_limits<std::ptrdiff_t>::max()) /
                         sizeof(F32));
        U64 signalPointScalarCount = 0;
        U64 signalVertexScalarCount = 0;
        U64 signalVertexCount = 0;
        U64 fillVertexScalarCount = 0;
        if (!Jetstream::detail::CheckedMultiply(numberOfElements, 2,
                                                signalPointScalarCount) ||
            !Jetstream::detail::CheckedMultiply(numberOfElements - 1, 16,
                                                signalVertexScalarCount) ||
            !Jetstream::detail::CheckedMultiply(numberOfElements - 1, 4,
                                                signalVertexCount) ||
            !Jetstream::detail::CheckedMultiply(numberOfElements, 4,
                                                fillVertexScalarCount) ||
            numberOfElements > std::numeric_limits<U32>::max() ||
            signalVertexCount > std::numeric_limits<U32>::max() ||
            signalPointScalarCount > maxRenderScalarCount ||
            signalVertexScalarCount > maxRenderScalarCount ||
            fillVertexScalarCount > maxRenderScalarCount) {
            JST_ERROR("[MODULE_SIGNAL_VIEW] Line geometry exceeds the supported "
                      "rendering range.");
            return Result::ERROR;
        }
    }

    if (hasWaterfall) {
        U64 waterfallElementCount = 0;
        const U64 maxWaterfallElementCount = std::min({
            static_cast<U64>(std::numeric_limits<I32>::max()),
            static_cast<U64>(std::numeric_limits<std::size_t>::max()) /
                sizeof(F32),
            static_cast<U64>(std::numeric_limits<std::ptrdiff_t>::max()) /
                sizeof(F32),
        });
        if (!Jetstream::detail::CheckedMultiply(numberOfElements,
                                                config.waterfallHeight,
                                                waterfallElementCount) ||
            waterfallElementCount > maxWaterfallElementCount) {
            JST_ERROR("[MODULE_SIGNAL_VIEW] Waterfall geometry exceeds the "
                      "supported rendering range.");
            return Result::ERROR;
        }
    }

    if (hasDensity) {
        const auto columns = detail::PlanDensityColumns(numberOfElements);
        U64 cellCount = 0;
        U64 historyCount = 0;
        if (!Jetstream::detail::CheckedMultiply(columns.columns,
                                                detail::kDensityLevels,
                                                cellCount) ||
            !Jetstream::detail::CheckedMultiply(numberOfElements,
                                                detail::kDensityHistoryRows,
                                                historyCount) ||
            numberOfElements > std::numeric_limits<U32>::max() ||
            cellCount > static_cast<U64>(std::numeric_limits<I32>::max()) ||
            historyCount > static_cast<U64>(std::numeric_limits<I32>::max())) {
            JST_ERROR("[MODULE_SIGNAL_VIEW] Density geometry exceeds the "
                      "supported rendering range.");
            return Result::ERROR;
        }
    }

    if (hasWaterfall3D) {
        U64 slotCount = 0;
        if (!Jetstream::detail::CheckedMultiply(numberOfElements - 1, 6, slotCount) ||
            slotCount > static_cast<U64>(std::numeric_limits<I32>::max())) {
            JST_ERROR("[MODULE_SIGNAL_VIEW] 3D waterfall geometry exceeds the "
                      "supported rendering range.");
            return Result::ERROR;
        }
    }

    SignalViewFrequency frequency;
    JST_CHECK(frequency.read(inputTensor));

    const U64 numberOfBatches = axes.batch
        ? inputTensor.shape(*axes.batch)
        : 1;
    validatedNumberOfElements = numberOfElements;
    validatedNumberOfBatches = numberOfBatches;
    validatedInputElementStride = inputTensor.stride(*elementAxis);
    validatedInputBatchStride = axes.batch
        ? inputTensor.stride(*axes.batch)
        : 0;
    validatedNormalizationFactor =
        1.0f / (0.5f * static_cast<F32>(numberOfBatches));
    validatedLineplotEnabled = hasLineplot;
    validatedWaterfallEnabled = hasWaterfall;
    validatedWaterfall3dEnabled = hasWaterfall3D;
    validatedDensityEnabled = hasDensity;

    return Result::SUCCESS;
}

Result SignalViewImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::SURFACE));

    JST_CHECK(defineInterfaceInput("signal"));

    return Result::SUCCESS;
}

Result SignalViewImpl::create() {
    canvas.reset(*this);
    updateLayoutFlag = false;

    // Get input tensor.

    input = inputs().at("signal").tensor;

    SignalViewFrequency frequency;
    JST_CHECK(frequency.read(input));
    if (frequency.valid) {
        JST_DEBUG("[MODULE_SIGNAL_VIEW] Input frequency: {:.02f} MHz",
                  frequency.center / 1e6f);
        JST_DEBUG("[MODULE_SIGNAL_VIEW] Input sample rate: {:.02f} MHz",
                  frequency.sampleRate / 1e6f);
    }

    numberOfElements = validatedNumberOfElements;
    numberOfBatches = validatedNumberOfBatches;
    inputElementStride = validatedInputElementStride;
    inputBatchStride = validatedInputBatchStride;
    normalizationFactor = validatedNormalizationFactor;
    lineplotEnabled = validatedLineplotEnabled;
    waterfallEnabled = validatedWaterfallEnabled;
    waterfall3dEnabled = validatedWaterfall3dEnabled;
    densityEnabled = validatedDensityEnabled;
    waterfallAveragingCount = 0;
    maxHoldWarmupBlocks = 0;
    lineplotAveragingInitialized = false;
    waterfallHistory = {};
    densityHistory = {};
    updateSignalPointsFlag = false;
    updateHoldPointsFlag = false;

    lineplot.configure({
        .numberOfElements = numberOfElements,
        .fill = fill && !densityEnabled,
        .maxHold = maxHold,
        .overlay = densityEnabled,
    });
    waterfall.configure({
        .width = numberOfElements,
        .height = waterfallHeight,
    });
    densityMap.configure({
        .width = numberOfElements,
        .history = detail::kDensityHistoryRows,
        .persistence = persistence,
    });

    const Buffer::Config renderStateConfig = renderStateBufferConfig();

    if (lineplotEnabled) {
        JST_CHECK(signalPoints.create(device(), DataType::F32,
                                      {numberOfElements, 2},
                                      renderStateConfig));
        JST_CHECK(signalVertices.create(device(), DataType::F32,
                                        {numberOfElements - 1, 4, 4},
                                        renderStateConfig));
        if (fill) {
            JST_CHECK(fillVertices.create(device(), DataType::F32,
                                          {numberOfElements * 2, 2},
                                          renderStateConfig));
        }

        JST_CHECK(maxHoldPoints.create(device(), DataType::F32,
                                       {numberOfElements, 2},
                                       renderStateConfig));
        JST_CHECK(maxHoldVertices.create(device(), DataType::F32,
                                         {numberOfElements - 1, 4, 4},
                                         renderStateConfig));
    }

    if (waterfallEnabled) {
        JST_CHECK(waterfallBins.create(device(), DataType::F32,
                                       {waterfallHeight, numberOfElements},
                                       renderStateConfig));
    }

    if (densityEnabled) {
        JST_CHECK(densityBins.create(device(), DataType::F32,
                                     {detail::kDensityHistoryRows, numberOfElements},
                                     renderStateConfig));
    }

    return Result::SUCCESS;
}

Result SignalViewImpl::destroy() {
    JST_CHECK(destroyPresent());
    return Result::SUCCESS;
}

Result SignalViewImpl::reconfigure() {
    const auto& config = *candidate();

    if (config.mode == mode &&
        config.maxHold == maxHold &&
        config.fill == fill &&
        config.waterfallHeight == waterfallHeight &&
        config.density == density &&
        config.amplitudeScale == amplitudeScale &&
        config.xLabel == xLabel &&
        config.amplitudeLabel == amplitudeLabel &&
        config.waterfallLabel == waterfallLabel &&
        config.clipIndicator == clipIndicator) {
        const bool lineplotAveragingChanged = config.lineplotAveraging != lineplotAveraging;
        const bool waterfallAveragingChanged = config.waterfallAveraging != waterfallAveraging;
        const bool rangeChanged =
            config.rangeMin != rangeMin || config.rangeMax != rangeMax;

        if (rangeChanged) {
            JST_CHECK(resetHistoryState());
        } else if (lineplotAveragingChanged) {
            JST_CHECK(resetLineplotHistory());
        }

        updateLayoutFlag |= config.splitRatio != splitRatio;
        splitRatio = config.splitRatio;
        canvas.updateMarkersFlag |= config.markers != markers || config.pins != pins;
        canvas.updateBandsFlag |= config.bandCenters != bandCenters ||
                                  config.bandBandwidth != bandBandwidth ||
                                  config.bandSampleRate != bandSampleRate;
        redrawFlag = true;
        markers = config.markers;
        pins = config.pins;
        bandCenters = config.bandCenters;
        bandCount = config.bandCount;
        bandBandwidth = config.bandBandwidth;
        bandSampleRate = config.bandSampleRate;
        lineplotAveraging = config.lineplotAveraging;
        waterfallAveraging = config.waterfallAveraging;
        rangeMin = config.rangeMin;
        rangeMax = config.rangeMax;
        colormap = config.colormap;
        if (densityEnabled && config.persistence != persistence) {
            densityMap.persistence(config.persistence);
        }
        persistence = config.persistence;
        if (waterfallAveragingChanged) {
            waterfallAveragingCount = 0;
        }
        return Result::SUCCESS;
    }

    return Result::RECREATE;
}

Result SignalViewImpl::resetLineplotHistory() {
    if (lineplotEnabled) {
        Tensor hostMaxHold;
        JST_CHECK(hostMaxHold.create(DeviceType::CPU, DataType::F32, maxHoldPoints.shape()));
        detail::InitializeMaxHoldPoints(hostMaxHold.data<F32>(), numberOfElements);
        JST_CHECK(maxHoldPoints.copyFrom(hostMaxHold));
        maxHoldWarmupBlocks = 0;
        updateHoldPointsFlag = true;
    }

    lineplotAveragingInitialized = false;

    return Result::SUCCESS;
}

Result SignalViewImpl::resetHistoryState() {
    Tensor hostMaxHold;
    if (lineplotEnabled) {
        JST_CHECK(hostMaxHold.create(DeviceType::CPU, DataType::F32, maxHoldPoints.shape()));
        detail::InitializeMaxHoldPoints(hostMaxHold.data<F32>(), numberOfElements);
    }

    Tensor hostWaterfall;
    if (waterfallEnabled) {
        JST_CHECK(hostWaterfall.create(DeviceType::CPU, DataType::F32, waterfallBins.shape()));
        std::fill(hostWaterfall.data<F32>(),
                  hostWaterfall.data<F32>() + hostWaterfall.size(),
                  0.0f);
    }

    if (lineplotEnabled) {
        JST_CHECK(maxHoldPoints.copyFrom(hostMaxHold));
    }
    if (waterfallEnabled) {
        JST_CHECK(waterfallBins.copyFrom(hostWaterfall));
    }

    if (lineplotEnabled) {
        maxHoldWarmupBlocks = 0;
        updateHoldPointsFlag = true;
    }
    lineplotAveragingInitialized = false;

    if (waterfallEnabled) {
        waterfallHistory = {};
        waterfallHistory.dirtyRows = waterfallHeight;
        waterfallAveragingCount = 0;
    }

    if (densityEnabled) {
        densityHistory.clearDirty();
        densityMap.reset();
    }

    return Result::SUCCESS;
}

Result SignalViewImpl::createPresent() {
    JST_CHECK(inputFrequency.read(input));
    auto& window = render();

    if (!window) {
        JST_DEBUG("[MODULE_SIGNAL_VIEW] No render window available, skipping "
                  "present creation.");
        return Result::SUCCESS;
    }

    JST_DEBUG("[MODULE_SIGNAL_VIEW] Creating present resources...");

    if (!window->hasFont("default_mono")) {
        JST_ERROR("[MODULE_SIGNAL_VIEW] Font 'default_mono' not found.");
        return Result::ERROR;
    }

    if (waterfall3dEnabled) {
        JST_CHECK(waterfall3d.create(window, numberOfElements, waterfallHeight, colormap));
        waterfallHistory.dirtyRows = waterfallHeight;
        JST_CHECK(surfaceCreateManifest({
            .id = "default",
            .size = waterfall3d.viewSize(),
            .surface = waterfall3d.framebuffer(),
        }));
        return Result::SUCCESS;
    }

    if (lineplotEnabled) {
        JST_CHECK(lineplot.create(window, {
            .signalPoints = signalPoints,
            .signalVertices = signalVertices,
            .fillVertices = fillVertices,
            .maxHoldPoints = maxHoldPoints,
            .maxHoldVertices = maxHoldVertices,
        }));
    }

    if (waterfallEnabled) {
        JST_CHECK(waterfall.create(window, waterfallBins, colormap));
    }

    if (densityEnabled) {
        JST_CHECK(densityMap.create(window, densityBins));
    }

    JST_CHECK(canvas.create(window, canvasContext()));

    JST_CHECK(surfaceCreateManifest({
        .id = "default",
        .size = canvas.interaction.viewSize,
        .surface = canvas.framebufferTexture,
    }));

    return Result::SUCCESS;
}

Result SignalViewImpl::destroyPresent() {
    auto& window = render();

    if (!window) {
        return Result::SUCCESS;
    }

    if (waterfall3dEnabled) {
        return waterfall3d.destroy(window);
    }

    return canvas.destroy(window);
}

Result SignalViewImpl::capture() {
    JST_CHECK(inputFrequency.read(input));

    if (clipIndicator) {
        inputOverload.read(input);
    }

    if (waterfall3dEnabled) {
        if (!waterfall3d.held()) {
            JST_CHECK(waterfall3d.capture(waterfallFrame()));
            waterfallHistory.clearDirty();
        }
        return Result::SUCCESS;
    }

    if (!canvas.renderSurface || canvas.displayHeld) {
        return Result::SUCCESS;
    }

    if (waterfallEnabled) {
        const auto frame = waterfallFrame();
        redrawFlag |= frame.dirty.firstRowCount + frame.dirty.secondRowCount > 0;
        JST_CHECK(waterfall.update(frame));
        waterfallHistory.clearDirty();
    }

    if (densityEnabled) {
        const auto frame = densityFrame();
        redrawFlag |= frame.dirty.firstRowCount + frame.dirty.secondRowCount > 0 ||
                      frame.elapsedRows > 0;
        JST_CHECK(densityMap.update(frame));
        densityHistory.clearDirty();
    }

    if (lineplotEnabled && updateSignalPointsFlag) {
        JST_CHECK(lineplot.upload(signalPoints, updateHoldPointsFlag));
        updateSignalPointsFlag = false;
        redrawFlag = true;
    }

    return Result::SUCCESS;
}

Result SignalViewImpl::present() {
    if (waterfall3dEnabled) {
        bool viewChanged = false;
        JST_CHECK(waterfall3d.present(surfaceConsumeSurfaceEvents(),
                                      surfaceConsumeInputEvents(),
                                      waterfall3dLabels(), colormap,
                                      viewChanged));
        if (viewChanged) {
            surfaceUpdateManifestSize("default", waterfall3d.viewSize());
        }
        return Result::SUCCESS;
    }

    if (!canvas.renderSurface) {
        return Result::SUCCESS;
    }

    const auto context = canvasContext();
    auto surfaceEvents = surfaceConsumeSurfaceEvents();
    auto inputEvents = surfaceConsumeInputEvents();
    const bool redraw = !surfaceEvents.empty() || !inputEvents.empty() ||
                        std::exchange(redrawFlag, false);

    JST_CHECK(canvas.processSurfaceEvents(std::move(surfaceEvents)));
    surfaceSetCursor(canvas.processInputEvents(std::move(inputEvents), context, {
        .splitEnabled = lineplotEnabled && waterfallEnabled && configChangeEnabled("splitRatio"),
        .pending = [this] { return configChangePending(); },
        .enabled = [this](const std::string& name) { return configChangeEnabled(name); },
        .request = [this](const Parser::Map& edit) { return requestConfigChange(edit); },
    }));

    if (canvas.interaction.viewChanged || updateLayoutFlag) {
        canvas.resize();
        surfaceUpdateManifestSize("default", canvas.interaction.viewSize);
        canvas.updateState(context);
        updateLayoutFlag = false;
    }

    if (waterfallEnabled) {
        JST_CHECK(waterfall.present(canvas.interaction, colormap));
    }

    if (densityEnabled) {
        JST_CHECK(densityMap.present(canvas.interaction));
    }

    if (lineplotEnabled) {
        JST_CHECK(lineplot.present());
    }

    JST_CHECK(canvas.present(context));
    if (redraw || std::exchange(canvas.redrawOverloadFlag, false)) {
        canvas.renderSurface->invalidate();
    }

    return Result::SUCCESS;
}

SignalViewCanvas::Context SignalViewImpl::canvasContext() {
    return {
        .config = *this,
        .frequency = inputFrequency,
        .numberOfElements = numberOfElements,
        .lineplot = lineplotEnabled ? &lineplot : nullptr,
        .waterfall = waterfallEnabled ? &waterfall : nullptr,
        .density = densityEnabled ? &densityMap : nullptr,
        .overload = inputOverload,
        .interfaceScale = render() ? render()->getConfig().scale : 1.0f,
    };
}

WaterfallFrame SignalViewImpl::waterfallFrame() const {
    return {
        .bins = waterfallBins.data<F32>(),
        .writeIndex = waterfallHistory.writeIndex,
        .dirty = waterfallHistory.dirtyPlan(waterfallHeight),
    };
}

WaterfallFrame SignalViewImpl::densityFrame() const {
    return {
        .writeIndex = densityHistory.writeIndex,
        .dirty = densityHistory.dirtyPlan(detail::kDensityHistoryRows),
        .elapsedRows = densityHistory.elapsedRows,
    };
}

SignalViewWaterfall3DLabels SignalViewImpl::waterfall3dLabels() const {
    const auto& frequency = inputFrequency;
    SignalViewWaterfall3DLabels labels;
    labels.frequency = xLabel;
    labels.time = waterfallLabel;
    labels.amplitude = amplitudeLabel;
    labels.hasFrequency = frequency.valid;
    labels.centerFrequency = frequency.center;
    labels.sampleRate = frequency.sampleRate;
    labels.rangeMin = rangeMin;
    labels.rangeMax = rangeMax;
    return labels;
}

}  // namespace Jetstream::Modules
