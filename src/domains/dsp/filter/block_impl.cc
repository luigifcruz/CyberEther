#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <string>

#include <jetstream/domains/dsp/filter/block.hh>
#include <jetstream/detail/block_impl.hh>
#include <jetstream/tools/numeric.hh>

#include <jetstream/domains/dsp/filter_taps/module.hh>
#include <jetstream/domains/core/cast/module.hh>
#include <jetstream/domains/core/expand_dims/module.hh>
#include <jetstream/domains/core/pad/module.hh>
#include <jetstream/domains/core/reshape/module.hh>
#include <jetstream/domains/core/unpad/module.hh>
#include <jetstream/domains/core/multiply/module.hh>
#include <jetstream/domains/core/multiply_constant/module.hh>
#include <jetstream/domains/core/range/module.hh>
#include <jetstream/domains/dsp/amplitude/module.hh>
#include <jetstream/domains/dsp/fft/module.hh>
#include <jetstream/domains/dsp/fold/module.hh>
#include <jetstream/domains/dsp/invert/module.hh>
#include <jetstream/domains/dsp/overlap_add/module.hh>
#include <jetstream/domains/dsp/phase_correction/module.hh>
#include <jetstream/domains/visualization/signal_view/module.hh>
#include <jetstream/memory/attributes.hh>
#include <jetstream/memory/axis.hh>

namespace Jetstream::Blocks {

namespace {

constexpr F32 kPreviewRangeMin = -100.0f;
constexpr F32 kPreviewRangeMax = 0.0f;
constexpr U64 kPreviewAveraging = 8;
constexpr U64 kPreviewMinimumSize = 2;

struct FilterCandidatePlan {
    bool resample = false;
    SignalAxes outputAxes;
    U64 convolutionSize = 0;
    U64 padSize = 0;
    std::vector<U64> resamplerOffsets;
    U64 resamplerSize = 0;
    F32 resampledSampleRate = 0.0f;
    bool preview = false;
};

bool NeedsPhaseCorrection(const FilterCandidatePlan& plan) {
    return plan.resample && std::any_of(plan.resamplerOffsets.begin(),
                                        plan.resamplerOffsets.end(),
                                        [](const U64 offset) { return offset != 0; });
}

Result CalculateCandidatePlan(const Blocks::Filter& config,
                               F32 sampleRate,
                               U64 signalSize,
                               FilterCandidatePlan& candidatePlan) {
    const U64 filterSize = config.taps;
    candidatePlan.padSize = filterSize - 1;

    U64 convolutionSize = 0;
    if (!detail::CheckedAdd(filterSize, signalSize - 1, convolutionSize)) {
        JST_ERROR("[BLOCK_FILTER] Combined signal and filter extent exceeds "
                  "the supported range.");
        return Result::ERROR;
    }
    candidatePlan.convolutionSize = convolutionSize;

    const F64 sr = sampleRate;
    const F64 bw = config.bandwidth;
    const F64 resamplerRatio = sr / bw;

    const F64 u64Limit = std::ldexp(1.0, std::numeric_limits<U64>::digits);
    if (!std::isfinite(resamplerRatio) || resamplerRatio <= 0.0 ||
        resamplerRatio >= u64Limit) {
        return Result::SUCCESS;
    }

    if (resamplerRatio != std::floor(resamplerRatio)) {
        JST_WARN("[BLOCK_FILTER] Bypassing resampling because "
                 "filter bandwidth ({:.2f} MHz) is not a multiple "
                 "of the signal sample rate ({:.2f} MHz).",
                 bw / 1e6, sr / 1e6);
        return Result::SUCCESS;
    }

    const U64 resamplerRatioInteger = static_cast<U64>(resamplerRatio);
    if (candidatePlan.padSize % resamplerRatioInteger != 0) {
        JST_WARN("[BLOCK_FILTER] Bypassing resampling because "
                 "filter tap size minus one ({}) is not a multiple "
                 "of the resampler ratio ({}).",
                 candidatePlan.padSize,
                 resamplerRatioInteger);
        return Result::SUCCESS;
    }

    if (convolutionSize % resamplerRatioInteger != 0) {
        JST_WARN("[BLOCK_FILTER] Bypassing resampling because "
                 "filter tap size minus one ({}) plus signal "
                 "size ({}) is not a multiple of the resampler "
                 "ratio ({}).",
                 candidatePlan.padSize, signalSize,
                 resamplerRatioInteger);
        return Result::SUCCESS;
    }

    try {
        candidatePlan.resamplerOffsets.assign(config.heads, 0);
    } catch (const std::exception&) {
        JST_ERROR("[BLOCK_FILTER] Failed to allocate resampler offsets for {} heads.",
                  config.heads);
        return Result::ERROR;
    }

    const F64 frequencyPerBin = sr / static_cast<F64>(convolutionSize);
    for (U64 head = 0; head < config.heads; ++head) {
        const F64 ct = head < config.center.size() ? config.center[head] : 0.0;
        if (ct == 0.0) {
            continue;
        }
        const F64 centerBin = ct / frequencyPerBin;

        if (!std::isfinite(centerBin)) {
            JST_ERROR("[BLOCK_FILTER] Center frequency ({}) cannot be mapped "
                      "to a finite resampler bin.", ct);
            return Result::ERROR;
        }

        const F64 roundedCenterBin = std::round(centerBin);

        if (centerBin != roundedCenterBin) {
            JST_WARN("[BLOCK_FILTER] Output will be shifted by "
                     "{} MHz because filter center frequency "
                     "({:.2f} MHz) is not a multiple of the "
                     "frequency per bin ({} MHz).",
                     (centerBin - roundedCenterBin) *
                         frequencyPerBin / 1e6,
                     ct / 1e6,
                     frequencyPerBin / 1e6);
        }

        const F64 foldOffsetBin = -roundedCenterBin;
        if (foldOffsetBin < 0.0) {
            const F64 centerBinMagnitude = -foldOffsetBin;
            if (!std::isfinite(centerBinMagnitude) ||
                centerBinMagnitude >= u64Limit) {
                JST_ERROR("[BLOCK_FILTER] Center frequency ({}) cannot be mapped "
                          "to a representable resampler bin.", ct);
                return Result::ERROR;
            }

            const U64 centerBinMagnitudeInteger =
                static_cast<U64>(centerBinMagnitude);
            const U64 remainder = centerBinMagnitudeInteger % convolutionSize;
            candidatePlan.resamplerOffsets[head] =
                remainder == 0 ? 0 : convolutionSize - remainder;
        } else {
            const long double convolutionExtent =
                static_cast<long double>(convolutionSize);
            const long double wrappedCenterBin = std::fmod(
                static_cast<long double>(foldOffsetBin), convolutionExtent);
            const long double u64LimitLongDouble =
                std::ldexp(1.0L, std::numeric_limits<U64>::digits);
            if (!std::isfinite(wrappedCenterBin) || wrappedCenterBin < 0.0L ||
                wrappedCenterBin >= u64LimitLongDouble) {
                JST_ERROR("[BLOCK_FILTER] Center frequency ({}) cannot be mapped "
                          "to a representable resampler bin.", ct);
                return Result::ERROR;
            }

            candidatePlan.resamplerOffsets[head] =
                static_cast<U64>(wrappedCenterBin);
        }
    }

    candidatePlan.resamplerSize = convolutionSize / resamplerRatioInteger;
    candidatePlan.padSize /= resamplerRatioInteger;
    candidatePlan.resampledSampleRate = static_cast<F32>(
        sr / static_cast<F64>(resamplerRatioInteger));
    candidatePlan.resample = true;

    return Result::SUCCESS;
}

}  // namespace

struct FilterImpl : public Block::Impl,
                    public DynamicConfig<Blocks::Filter> {
    Result validate() override;
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::optional<F32> inputRate() const;

    std::shared_ptr<Modules::FilterTaps> filterTapsConfig =
        std::make_shared<Modules::FilterTaps>();
    std::shared_ptr<Modules::Cast> castSignalConfig =
        std::make_shared<Modules::Cast>();
    std::shared_ptr<Modules::ExpandDims> expandSignalConfig =
        std::make_shared<Modules::ExpandDims>();
    std::shared_ptr<Modules::Pad> padSignalConfig =
        std::make_shared<Modules::Pad>();
    std::shared_ptr<Modules::Pad> padFilterConfig =
        std::make_shared<Modules::Pad>();
    std::shared_ptr<Modules::Fft> fftSignalConfig =
        std::make_shared<Modules::Fft>();
    std::shared_ptr<Modules::Fft> fftFilterConfig =
        std::make_shared<Modules::Fft>();
    std::shared_ptr<Modules::Reshape> reshapeFilterConfig =
        std::make_shared<Modules::Reshape>();
    std::shared_ptr<Modules::Multiply> multiplyConfig =
        std::make_shared<Modules::Multiply>();
    std::shared_ptr<Modules::Fold> foldConfig =
        std::make_shared<Modules::Fold>();
    std::shared_ptr<Modules::Fft> ifftConfig =
        std::make_shared<Modules::Fft>();
    std::shared_ptr<Modules::MultiplyConstant> normalizeConfig =
        std::make_shared<Modules::MultiplyConstant>();
    std::shared_ptr<Modules::PhaseCorrection> phaseCorrectionConfig =
        std::make_shared<Modules::PhaseCorrection>();
    std::shared_ptr<Modules::Unpad> unpadConfig =
        std::make_shared<Modules::Unpad>();
    std::shared_ptr<Modules::OverlapAdd> overlapConfig =
        std::make_shared<Modules::OverlapAdd>();
    std::shared_ptr<Modules::Invert> invertPreviewConfig =
        std::make_shared<Modules::Invert>();
    std::shared_ptr<Modules::Fft> fftPreviewConfig =
        std::make_shared<Modules::Fft>();
    std::shared_ptr<Modules::Amplitude> amplitudePreviewConfig =
        std::make_shared<Modules::Amplitude>();
    std::shared_ptr<Modules::Range> rangePreviewConfig =
        std::make_shared<Modules::Range>();
    std::shared_ptr<Modules::SignalView> signalViewConfig =
        std::make_shared<Modules::SignalView>();

 private:
    FilterCandidatePlan candidatePlan;
    std::optional<SignalAxes> candidateSignalAxes;
    U64 candidateSignalSize = 0;
    std::optional<bool> appliedPhaseCorrection;
};

std::optional<F32> FilterImpl::inputRate() const {
    std::optional<F32> rate;
    if (inputs().contains("signal") &&
        ReadAttribute(inputs().at("signal").tensor, "sampleRate", rate) != Result::SUCCESS) {
        rate.reset();
    }
    return rate;
}

Result FilterImpl::validate() {
    const auto& config = *candidate();
    candidatePlan = {};
    candidateSignalAxes.reset();
    candidateSignalSize = 0;

    if (config.heads == 0) {
        JST_ERROR("[BLOCK_FILTER] Heads must be greater than 0.");
        return Result::ERROR;
    }

    const auto signal = inputs().find("signal");
    if (signal != inputs().end() && signal->second.tensor.validShape()) {
        const Tensor& signalTensor = signal->second.tensor;
        if (signalTensor.dtype() != DataType::F32 &&
            signalTensor.dtype() != DataType::CF32) {
            JST_ERROR("[BLOCK_FILTER] Signal input must have data type F32 or CF32.");
            return Result::ERROR;
        }
        SignalAxes axes;
        if (ResolveSignalAxes(signalTensor, axes) != Result::SUCCESS) {
            JST_ERROR("[BLOCK_FILTER] Signal axis metadata is invalid.");
            return Result::ERROR;
        }
        if (axes.channel) {
            JST_ERROR("[BLOCK_FILTER] Signal already has channelAxis. Generated "
                      "filter channels cannot be nested.");
            return Result::ERROR;
        }
        candidateSignalAxes = axes;

        const Index signalSampleAxis = *axes.sample;
        const U64 signalSize = signalTensor.shape(signalSampleAxis);
        if (signalSize == 0) {
            JST_ERROR("[BLOCK_FILTER] Signal input's sample dimension cannot be zero.");
            return Result::ERROR;
        }
        candidateSignalSize = signalSize;
        candidatePlan.preview = signalSize >= kPreviewMinimumSize;
        for (Index dimension = 0; dimension < signalTensor.rank(); ++dimension) {
            const bool batch = axes.batch && dimension == *axes.batch;
            candidatePlan.preview &= dimension == signalSampleAxis || batch;
        }

        // Filter Taps remains responsible for rejecting an invalid tap count.
        if (config.taps != 0) {
            JST_CHECK(CalculateCandidatePlan(config,
                                             inputRate().value_or(config.sampleRate),
                                             signalSize,
                                             candidatePlan));
        }

        candidatePlan.outputAxes.sample = signalSampleAxis + 1;
        candidatePlan.outputAxes.channel = signalSampleAxis;
        if (axes.batch) {
            candidatePlan.outputAxes.batch = *axes.batch >= signalSampleAxis
                                                 ? *axes.batch + 1
                                                 : *axes.batch;
        }
    }

    if (heads != config.heads) {
        return Result::RECREATE;
    }

    if (sampleRate != config.sampleRate) {
        return Result::RECREATE;
    }

    if (bandwidth != config.bandwidth) {
        return Result::RECREATE;
    }

    if (taps != config.taps) {
        return Result::RECREATE;
    }

    if (appliedPhaseCorrection && *appliedPhaseCorrection != NeedsPhaseCorrection(candidatePlan)) {
        return Result::RECREATE;
    }

    return Result::SUCCESS;
}

Result FilterImpl::configure() {
    if (heads > center.max_size() ||
        heads > filterTapsConfig->center.max_size()) {
        JST_ERROR("[BLOCK_FILTER] Heads ({}) exceed the supported configuration size.",
                  heads);
        return Result::ERROR;
    }

    try {
        center.resize(heads);
        filterTapsConfig->center.resize(center.size());
    } catch (const std::exception&) {
        JST_ERROR("[BLOCK_FILTER] Failed to allocate configuration for {} heads.", heads);
        return Result::ERROR;
    }

    castSignalConfig->outputType = "CF32";

    const F32 signalRate = inputRate().value_or(sampleRate);
    filterTapsConfig->sampleRate = signalRate;
    filterTapsConfig->bandwidth = bandwidth;
    for (U64 i = 0; i < center.size(); ++i) {
        filterTapsConfig->center[i] = center[i];
    }
    filterTapsConfig->taps = taps;

    if (candidatePlan.resample) {
        foldConfig->offsets = candidatePlan.resamplerOffsets;
        foldConfig->size = candidatePlan.resamplerSize;

        phaseCorrectionConfig->phaseIncrements.resize(candidatePlan.resamplerOffsets.size());
        for (U64 head = 0; head < candidatePlan.resamplerOffsets.size(); ++head) {
            phaseCorrectionConfig->phaseIncrements[head] = std::remainder(
                2.0 * JST_PI * static_cast<F64>(candidatePlan.resamplerOffsets[head]) *
                    static_cast<F64>(candidateSignalSize) /
                    static_cast<F64>(candidatePlan.convolutionSize),
                2.0 * JST_PI);
        }
    }

    fftPreviewConfig->forward = true;

    rangePreviewConfig->min = kPreviewRangeMin;
    rangePreviewConfig->max = kPreviewRangeMax;

    signalViewConfig->mode = "lineplot";
    signalViewConfig->lineplotAveraging = kPreviewAveraging;
    signalViewConfig->fill = true;
    signalViewConfig->rangeMin = kPreviewRangeMin;
    signalViewConfig->rangeMax = kPreviewRangeMax;
    signalViewConfig->bandCenters = center;
    signalViewConfig->bandCount = heads;
    signalViewConfig->bandBandwidth = bandwidth;
    signalViewConfig->bandSampleRate = signalRate;

    return Result::SUCCESS;
}

Result FilterImpl::define() {
    JST_CHECK(defineInterfaceInput("signal",
                                   "Signal",
                                   "Input signal to filter."));
    JST_CHECK(defineInterfaceOutput("buffer",
                                    "Output",
                                    "Filtered output signal."));

    JST_CHECK(defineInterfaceConfig("bandwidth",
                                    "Bandwidth",
                                    "The passband bandwidth of the filter.",
                                    {{"type", "float"}, {"unit", "MHz"}, {"scale", 1.0e6f}, {"precision", 3}}));

    JST_CHECK(defineInterfaceConfig("heads",
                                    "Heads",
                                    "Number of filter heads.",
                                    {{"type", "uint"}, {"unit", "heads"}}));

    if (!inputRate()) {
        JST_CHECK(defineInterfaceConfig("sampleRate",
                                        "Sample Rate",
                                        "Sample rate of an input that carries none.",
                                        {{"type", "float"}, {"unit", "MHz"}, {"scale", 1.0e6f}, {"precision", 3}, {"advanced", true}}));
    }

    JST_CHECK(defineInterfaceConfig("center",
                                    "Center",
                                    "The center frequency offset(s) of the filter.",
                                    {{"type", "vector"}, {"value_type", "float"}, {"unit", "MHz"}, {"scale", 1.0e6f}, {"precision", 3}, {"advanced", true}}));

    JST_CHECK(defineInterfaceConfig("taps",
                                    "Taps",
                                    "Number of filter coefficients (must be odd).",
                                    {{"type", "uint"}, {"unit", "taps"}, {"advanced", true}}));

    return Result::SUCCESS;
}

Result FilterImpl::create() {
    const auto& signalPort = inputs().at("signal");
    const Tensor& signalTensor = signalPort.tensor;

    if (!candidateSignalAxes) {
        JST_ERROR("[BLOCK_FILTER] Input validation plan is unavailable.");
        return Result::ERROR;
    }

    const Index signalSampleAxis = *candidateSignalAxes->sample;
    const Index headAxis = signalSampleAxis;
    const Index sampleAxis = signalSampleAxis + 1;
    const SignalAxes& outputAxes = candidatePlan.outputAxes;
    const U64 signalSize = signalTensor.shape(signalSampleAxis);

    // Create filter taps.

    JST_CHECK(moduleCreate("filter_taps", filterTapsConfig, {}));

    auto filterPort = moduleGetOutput({"filter_taps", "coeffs"});
    JST_CHECK(SetSignalAxes(filterPort.tensor, {
        .sample = Index{1},
        .channel = Index{0},
    }));
    const Tensor& filterTensor = filterPort.tensor;
    const U64 filterSize = filterTensor.shape(1);

    // Calculate resampling parameters.

    const bool resample = candidatePlan.resample;
    const U64 padSize = candidatePlan.padSize;
    const U64 resamplerSize = candidatePlan.resamplerSize;
    const bool applyPhaseCorrection = NeedsPhaseCorrection(candidatePlan);
    appliedPhaseCorrection = applyPhaseCorrection;

    // Promote real inputs before entering the complex convolution pipeline.

    JST_CHECK(moduleCreate("cast_signal", castSignalConfig, {
        {"buffer", signalPort}
    }));
    const auto complexSignal = moduleGetOutput({"cast_signal", "buffer"});
    if (complexSignal.tensor.dtype() != DataType::CF32 ||
        filterPort.tensor.dtype() != DataType::CF32) {
        JST_ERROR("[BLOCK_FILTER] Internal convolution inputs must be CF32.");
        return Result::ERROR;
    }

    // Insert the generated filter head immediately before the sample axis.

    expandSignalConfig->axis = static_cast<I64>(headAxis);

    JST_CHECK(moduleCreate("expand_signal", expandSignalConfig, {
        {"buffer", complexSignal}
    }));

    auto signalInput = moduleGetOutput({"expand_signal", "buffer"});
    JST_CHECK(SetSignalAxes(signalInput.tensor, outputAxes));

    // Pad signal.

    padSignalConfig->size = filterSize - 1;
    padSignalConfig->axis = static_cast<I64>(sampleAxis);

    JST_CHECK(moduleCreate("padSignal", padSignalConfig, {
        {"unpadded", signalInput}
    }));

    // Pad filter.

    padFilterConfig->size = signalSize - 1;
    padFilterConfig->axis = 1;

    JST_CHECK(moduleCreate("padFilter", padFilterConfig, {
        {"unpadded", filterPort}
    }));

    // Forward FFT signal.

    fftSignalConfig->forward = true;

    JST_CHECK(moduleCreate("fftSignal", fftSignalConfig, {
        {"signal", moduleGetOutput({"padSignal", "padded"})}
    }));

    // Forward FFT filter.

    fftFilterConfig->forward = true;

    JST_CHECK(moduleCreate("fftFilter", fftFilterConfig, {
        {"signal", moduleGetOutput({"padFilter", "padded"})}
    }));

    const auto signalFftOutput = moduleGetOutput({"fftSignal", "signal"});
    const auto filterFftOutput = moduleGetOutput({"fftFilter", "signal"});
    if (signalFftOutput.tensor.dtype() != DataType::CF32 ||
        filterFftOutput.tensor.dtype() != DataType::CF32 ||
        signalFftOutput.tensor.shape(sampleAxis) != candidatePlan.convolutionSize ||
        filterFftOutput.tensor.shape(1) != candidatePlan.convolutionSize) {
        JST_ERROR("[BLOCK_FILTER] The FFT operands must use full-length CF32 spectra.");
        return Result::ERROR;
    }
    Shape filterSpectrumShape(signalInput.tensor.rank(), 1);
    filterSpectrumShape[headAxis] = filterTensor.shape(0);
    filterSpectrumShape[sampleAxis] = filterFftOutput.tensor.shape(1);

    reshapeFilterConfig->shape = "[";
    for (Index dimension = 0; dimension < filterSpectrumShape.size(); ++dimension) {
        if (dimension > 0) {
            reshapeFilterConfig->shape += ", ";
        }
        reshapeFilterConfig->shape += std::to_string(filterSpectrumShape[dimension]);
    }
    reshapeFilterConfig->shape += "]";

    JST_CHECK(moduleCreate("reshape_filter", reshapeFilterConfig, {
        {"buffer", filterFftOutput}
    }));
    auto alignedFilterSpectrum = moduleGetOutput({"reshape_filter", "buffer"});
    JST_CHECK(SetSignalAxes(alignedFilterSpectrum.tensor, {
        .sample = sampleAxis,
        .channel = headAxis,
    }));

    // Multiply spectra.

    JST_CHECK(moduleCreate("multiply", multiplyConfig, {
        {"a", signalFftOutput},
        {"b", alignedFilterSpectrum}
    }));
    auto product = moduleGetOutput({"multiply", "product"});
    if (product.tensor.dtype() != DataType::CF32 ||
        product.tensor.shape(sampleAxis) != candidatePlan.convolutionSize) {
        JST_ERROR("[BLOCK_FILTER] Spectral product must remain full-length CF32.");
        return Result::ERROR;
    }
    JST_CHECK(SetSignalAxes(product.tensor, outputAxes));

    // Optional fold for resampling.

    auto ifftInput = product;

    if (resample) {
        JST_CHECK(moduleCreate("fold", foldConfig, {
            {"buffer", product}
        }));

        ifftInput = moduleGetOutput({"fold", "buffer"});
    }

    // Inverse FFT.

    ifftConfig->forward = false;

    JST_CHECK(moduleCreate("ifft", ifftConfig, {
        {"signal", ifftInput}
    }));

    // Normalize the unscaled inverse FFT.

    const auto& ifftOutput = moduleGetOutput({"ifft", "signal"});
    const U64 expectedIfftSize =
        resample ? resamplerSize : candidatePlan.convolutionSize;
    if (ifftOutput.tensor.dtype() != DataType::CF32 ||
        ifftOutput.tensor.shape(sampleAxis) != expectedIfftSize) {
        JST_ERROR("[BLOCK_FILTER] Inverse FFT must consume the complete CF32 spectrum.");
        return Result::ERROR;
    }
    normalizeConfig->constant =
        1.0f / static_cast<F32>(ifftOutput.tensor.shape(sampleAxis));

    JST_CHECK(moduleCreate("normalize", normalizeConfig, {
        {"factor", ifftOutput}
    }));

    auto normalizedOutput = moduleGetOutput({"normalize", "product"});
    if (applyPhaseCorrection) {
        JST_CHECK(moduleCreate("phase_correction", phaseCorrectionConfig, {
            {"signal", normalizedOutput}
        }));
        normalizedOutput = moduleGetOutput({"phase_correction", "signal"});
    }

    if (padSize == 0) {
        if (applyPhaseCorrection) {
            JST_CHECK(moduleExposeOutput("buffer", {"phase_correction", "signal"}));
        } else {
            JST_CHECK(moduleExposeOutput("buffer", {"normalize", "product"}));
        }
    } else {
        // Unpad.

        unpadConfig->size = padSize;
        unpadConfig->axis = static_cast<I64>(sampleAxis);

        JST_CHECK(moduleCreate("unpad", unpadConfig, {
            {"padded", normalizedOutput}
        }));

        // Overlap-add.

        JST_CHECK(moduleCreate("overlap", overlapConfig, {
            {"buffer", moduleGetOutput({"unpad", "unpadded"})},
            {"overlap", moduleGetOutput({"unpad", "pad"})}
        }));

        JST_CHECK(moduleExposeOutput("buffer", {"overlap", "buffer"}));
    }
    JST_CHECK(SetSignalAxes(outputs().at("buffer").tensor, outputAxes));
    if (resample) {
        JST_CHECK(outputs().at("buffer").tensor.setAttribute(
            "sampleRate", candidatePlan.resampledSampleRate));
    }

    if (candidatePlan.preview) {
        JST_CHECK(moduleCreate("invert_preview", invertPreviewConfig, {
            {"signal", complexSignal}
        }));

        JST_CHECK(moduleCreate("fft_preview", fftPreviewConfig, {
            {"signal", moduleGetOutput({"invert_preview", "signal"})}
        }));
        auto previewSpectrum = moduleGetOutput({"fft_preview", "signal"});
        if (!signalTensor.hasAttribute("frequency")) {
            JST_CHECK(previewSpectrum.tensor.setAttribute("frequency", 0.0f));
        }
        if (!signalTensor.hasAttribute("sampleRate")) {
            JST_CHECK(previewSpectrum.tensor.setAttribute("sampleRate", sampleRate));
        }

        JST_CHECK(moduleCreate("amplitude_preview", amplitudePreviewConfig, {
            {"signal", previewSpectrum}
        }));

        JST_CHECK(moduleCreate("range_preview", rangePreviewConfig, {
            {"signal", moduleGetOutput({"amplitude_preview", "signal"})}
        }));

        JST_CHECK(moduleCreate("signal_view", signalViewConfig, {
            {"signal", moduleGetOutput({"range_preview", "signal"})}
        }));
        JST_CHECK(moduleBindConfigEdit("signal_view", "bandCenters", "center"));
        JST_CHECK(moduleBindConfigEdit("signal_view", "bandCount", "heads"));
        JST_CHECK(moduleBindConfigEdit("signal_view", "bandBandwidth", "bandwidth"));
    }

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(FilterImpl,
                   {"filter_taps"},
                   {"cast"},
                   {"expand_dims"},
                   {"pad"},
                   {"fft"},
                   {"reshape"},
                   {"multiply"},
                   {"multiply_constant"},
                   {"phase_correction", true},
                   {"unpad", true},
                   {"overlap_add", true},
                   {"fold", true},
                   {"invert", true},
                   {"amplitude", true},
                   {"range", true},
                   {"signal_view", true});

}  // namespace Jetstream::Blocks
