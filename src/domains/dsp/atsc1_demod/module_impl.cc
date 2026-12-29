#include "module_impl.hh"

#include <algorithm>
#include <any>
#include <cmath>

#include <pocketfft_hdronly.h>

#include <jetstream/memory/axis.hh>

namespace Jetstream::Modules {

namespace {

constexpr F64 kMinimumSampleRate = 6000000.0;
constexpr F64 kMaximumSampleRate = 40000000.0;
constexpr U64 kMinimumConstellationPoints = 256;
constexpr U64 kMaximumConstellationPoints = 16384;
constexpr U64 kSpareSegmentRows = 2;

constexpr U64 kPilotBlocks = 8;
constexpr F64 kPilotSearchHz = 250000.0;
constexpr I64 kPilotMinimumSearchBins = 16;
constexpr I64 kPilotInnerGuardBins = 5;
constexpr I64 kPilotOuterGuardBins = 24;
constexpr F64 kPilotMinimumRatio = 6.0;
constexpr F64 kMinimumPower = 1e-12;

inline CF32 FiniteSample(const CF32 value) {
    return std::isfinite(value.real() + value.imag()) ? value : CF32{0.0f, 0.0f};
}

}  // namespace

Result Atsc1DemodImpl::validate() {
    validatedSegmentRows = 0;
    validatedMaxSymbols = 0;
    validatedSampleAxis = 0;
    validatedBatchAxis.reset();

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

    SignalAxes axes;
    if (ResolveSignalAxes(signalTensor, axes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_ATSC1_DEMOD] Input 'signal' must contain valid signal axis metadata.");
        return Result::ERROR;
    }

    if (axes.channel) {
        JST_ERROR("[MODULE_ATSC1_DEMOD] Input 'signal' cannot have a channel axis.");
        return Result::ERROR;
    }

    const Index expectedRank = axes.batch ? 2 : 1;
    if (signalTensor.rank() != expectedRank) {
        JST_ERROR("[MODULE_ATSC1_DEMOD] Input 'signal' must have only a sample axis and an optional batch axis ({}).",
                  signalTensor.rank());
        return Result::ERROR;
    }

    validatedSampleAxis = *axes.sample;
    validatedBatchAxis = axes.batch;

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
    sampleAxis = validatedSampleAxis;
    batchAxis = validatedBatchAxis;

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

    pilotBlock.resize(kPilotFftSize);
    acquisitionSamples.clear();
    acquisitionSamples.reserve(kPilotBlocks * kPilotFftSize);
    pilotSpectrum.resize(kPilotFftSize);

    locked.publish(false);
    snr.publish(0.0f);

    return Result::SUCCESS;
}

std::optional<I64> Atsc1DemodImpl::findPilot(const CF32* samples, const U64 sampleCount) {
    const U64 target = kPilotBlocks * kPilotFftSize;
    for (U64 index = 0; index < sampleCount && acquisitionSamples.size() < target; ++index) {
        acquisitionSamples.push_back(FiniteSample(samples[index]));
    }
    if (acquisitionSamples.size() < target) {
        return std::nullopt;
    }

    std::fill(pilotSpectrum.begin(), pilotSpectrum.end(), 0.0);
    const pocketfft::shape_t shape = {kPilotFftSize};
    const pocketfft::stride_t stride = {static_cast<std::ptrdiff_t>(sizeof(CF32))};
    for (U64 block = 0; block < kPilotBlocks; ++block) {
        pocketfft::c2c(shape,
                       stride,
                       stride,
                       {0},
                       pocketfft::FORWARD,
                       acquisitionSamples.data() + block * kPilotFftSize,
                       pilotBlock.data(),
                       1.0f);
        for (U64 bin = 0; bin < kPilotFftSize; ++bin) {
            pilotSpectrum[bin] += static_cast<F64>(std::norm(pilotBlock[bin]));
        }
    }

    const F64 binHz = sampleRate / static_cast<F64>(kPilotFftSize);
    const I64 nominalBin = static_cast<I64>(std::llround(-kSymbolRate * kPilotOffsetFraction / binHz));
    const I64 searchRadius = std::max(kPilotMinimumSearchBins, static_cast<I64>(kPilotSearchHz / binHz));
    constexpr F64 kNeighborBins = 2.0 * static_cast<F64>(kPilotOuterGuardBins - kPilotInnerGuardBins + 1);

    const auto wrapBin = [](const I64 bin) {
        constexpr I64 kSize = static_cast<I64>(kPilotFftSize);
        return static_cast<U64>(((bin % kSize) + kSize) % kSize);
    };

    F64 bestPower = 0.0;
    I64 bestBin = nominalBin;
    bool found = false;
    for (I64 bin = nominalBin - searchRadius; bin <= nominalBin + searchRadius; ++bin) {
        F64 neighbors = 0.0;
        for (I64 distance = kPilotInnerGuardBins; distance <= kPilotOuterGuardBins; ++distance) {
            neighbors += pilotSpectrum[wrapBin(bin - distance)] + pilotSpectrum[wrapBin(bin + distance)];
        }
        const F64 power = pilotSpectrum[wrapBin(bin)];
        const F64 ratio = power / (neighbors / kNeighborBins + kMinimumPower);
        if (ratio > kPilotMinimumRatio && (!found || power > bestPower)) {
            bestPower = power;
            bestBin = bin;
            found = true;
        }
    }

    acquisitionSamples.clear();

    return found ? std::optional(bestBin) : std::nullopt;
}

}  // namespace Jetstream::Modules
