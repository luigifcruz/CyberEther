#include <exception>
#include <optional>
#include <string>

#include <jetstream/domains/dsp/filter/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/cast/module.hh>
#include <jetstream/domains/core/range/module.hh>
#include <jetstream/domains/dsp/amplitude/module.hh>
#include <jetstream/domains/dsp/fft/module.hh>
#include <jetstream/domains/dsp/filter/module.hh>
#include <jetstream/domains/dsp/invert/module.hh>
#include <jetstream/domains/visualization/signal_view/module.hh>
#include <jetstream/memory/attributes.hh>
#include <jetstream/memory/axis.hh>

namespace Jetstream::Blocks {

namespace {

constexpr F32 kPreviewRangeMin = -100.0f;
constexpr F32 kPreviewRangeMax = 0.0f;
constexpr U64 kPreviewAveraging = 8;
constexpr U64 kPreviewMinimumSize = 2;

}  // namespace

struct FilterImpl : public Block::Impl,
                    public DynamicConfig<Blocks::Filter> {
    Result validate() override;
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::optional<F32> inputRate() const;

    std::shared_ptr<Modules::Filter> filterConfig =
        std::make_shared<Modules::Filter>();
    std::shared_ptr<Modules::Cast> castSignalConfig =
        std::make_shared<Modules::Cast>();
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
    bool candidatePreview = false;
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
    candidatePreview = false;

    if (config.heads == 0) {
        JST_ERROR("[BLOCK_FILTER] Heads must be greater than 0.");
        return Result::ERROR;
    }

    if (config.heads > center.max_size() ||
        config.heads > filterConfig->center.max_size()) {
        JST_ERROR("[BLOCK_FILTER] Heads ({}) exceed the supported configuration size.",
                  config.heads);
        return Result::ERROR;
    }

    const auto signal = inputs().find("signal");
    if (signal != inputs().end() && signal->second.tensor.validShape()) {
        const Tensor& signalTensor = signal->second.tensor;
        SignalAxes axes;
        if (ResolveSignalAxes(signalTensor, axes) != Result::SUCCESS) {
            JST_ERROR("[BLOCK_FILTER] Signal axis metadata is invalid.");
            return Result::ERROR;
        }
        const Index signalSampleAxis = *axes.sample;
        const U64 signalSize = signalTensor.shape(signalSampleAxis);
        if (signalSize == 0) {
            JST_ERROR("[BLOCK_FILTER] Signal input's sample dimension cannot be zero.");
            return Result::ERROR;
        }
        bool canPreview = signalSize >= kPreviewMinimumSize;
        for (Index dimension = 0; dimension < signalTensor.rank(); ++dimension) {
            const bool batch = axes.batch && dimension == *axes.batch;
            canPreview &= dimension == signalSampleAxis || batch;
        }
        candidatePreview = canPreview;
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

    return Result::SUCCESS;
}

Result FilterImpl::configure() {
    try {
        center.resize(heads);
        filterConfig->center.resize(center.size());
    } catch (const std::exception&) {
        JST_ERROR("[BLOCK_FILTER] Failed to allocate configuration for {} heads.", heads);
        return Result::ERROR;
    }

    const F32 signalRate = inputRate().value_or(sampleRate);
    filterConfig->sampleRate = signalRate;
    filterConfig->bandwidth = bandwidth;
    for (U64 head = 0; head < center.size(); ++head) {
        filterConfig->center[head] = center[head];
    }
    filterConfig->taps = taps;

    castSignalConfig->outputType = "CF32";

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

    JST_CHECK(moduleCreate("filter", filterConfig, {
        {"signal", signalPort}
    }));
    JST_CHECK(moduleExposeOutput("buffer", {"filter", "buffer"}));

    if (candidatePreview) {
        JST_CHECK(moduleCreate("cast_signal", castSignalConfig, {
            {"buffer", signalPort}
        }));
        const auto complexSignal = moduleGetOutput({"cast_signal", "buffer"});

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
                   {"filter"},
                   {"cast", true},
                   {"invert", true},
                   {"fft", true},
                   {"amplitude", true},
                   {"range", true},
                   {"signal_view", true});

}  // namespace Jetstream::Blocks
