#include "module_impl.hh"

#include <any>
#include <cmath>

#include <jetstream/memory/axis.hh>

namespace Jetstream::Modules {

namespace {

constexpr F64 kMinimumSampleRate = 6000000.0;
constexpr F64 kMaximumSampleRate = 40000000.0;
constexpr U64 kMinimumConstellationPoints = 256;
constexpr U64 kMaximumConstellationPoints = 16384;
constexpr U64 kSpareSegmentRows = 2;

}  // namespace

Result Atsc1DemodImpl::validate() {
    const auto& config = *candidate();

    if (!std::isfinite(config.sampleRate) || config.sampleRate < kMinimumSampleRate ||
        config.sampleRate > kMaximumSampleRate) {
        JST_ERROR("[MODULE_ATSC1_DEMOD] Sample rate ({}) must be between {} and {} Hz.",
                  config.sampleRate, kMinimumSampleRate, kMaximumSampleRate);
        return Result::ERROR;
    }

    if (config.constellationPoints < kMinimumConstellationPoints ||
        config.constellationPoints > kMaximumConstellationPoints) {
        JST_ERROR("[MODULE_ATSC1_DEMOD] Constellation points ({}) must be between {} and {}.",
                  config.constellationPoints, kMinimumConstellationPoints, kMaximumConstellationPoints);
        return Result::ERROR;
    }

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& signalTensor = inputs().at("signal").tensor;
    if (!signalTensor.validShape() || signalTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (signalTensor.rank() != 1) {
        JST_ERROR("[MODULE_ATSC1_DEMOD] Input 'signal' must have rank 1 ({}).", signalTensor.rank());
        return Result::ERROR;
    }

    const F64 minimumStep = (config.sampleRate / kSymbolRate) * (1.0 - kMaxTimingDrift) - kMaxTimingNudge;
    validatedMaxSymbols = static_cast<U64>(static_cast<F64>(signalTensor.size() + kHistorySamples) / minimumStep) + 1;
    validatedSegmentRows = (validatedMaxSymbols + kSegmentSymbols - 1) / kSegmentSymbols + kSpareSegmentRows;

    return Result::SUCCESS;
}

Result Atsc1DemodImpl::define() {
    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("segments"));
    JST_CHECK(defineInterfaceOutput("constellation"));

    JST_CHECK(defineReadout("locked", [this]() -> std::any { return locked.get(); }));
    JST_CHECK(defineReadout("snr", [this]() -> std::any { return snr.get(); }));

    return Result::SUCCESS;
}

Result Atsc1DemodImpl::create() {
    signal = inputs().at("signal").tensor;
    segmentRows = validatedSegmentRows;
    maxSymbolsPerTick = validatedMaxSymbols;

    JST_CHECK(segments.create(device(), DataType::F32, {segmentRows, kSegmentSymbols}));
    JST_CHECK(segments.propagateAttributes(signal));
    JST_CHECK(SetSignalAxes(segments, {.sample = Index{1}, .batch = Index{0}}));
    JST_CHECK(segments.setAttribute("sampleRate", static_cast<F32>(kSymbolRate)));

    segmentState = std::make_shared<Atsc1SegmentState>();
    JST_CHECK(segments.setDerivedAttribute("segmentCount", [state = segmentState]() -> std::any {
        return state->segmentCount.load(std::memory_order_relaxed);
    }));
    JST_CHECK(segments.setDerivedAttribute("firstFieldSegment", [state = segmentState]() -> std::any {
        return state->firstFieldSegment.load(std::memory_order_relaxed);
    }));
    outputs()["segments"].produced(name(), "segments", segments);

    JST_CHECK(constellation.create(device(), DataType::CF32, {constellationPoints}));
    outputs()["constellation"].produced(name(), "constellation", constellation);

    locked.publish(false);
    snr.publish(0.0f);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
