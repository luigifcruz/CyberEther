#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <vector>

#include <pocketfft_hdronly.h>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

CF32 FiniteSample(const CF32 value) {
    return (std::isfinite(value.real()) && std::isfinite(value.imag())) ? value : CF32{0.0f, 0.0f};
}

constexpr F64 kTwoPi = 2.0 * std::numbers::pi;
constexpr F64 kPilotOffsetFraction = 0.25;

constexpr std::array<U8, 511> kPn511 = {
    0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1,1,1,0,0,1,0,1,0,1,0,1,0,1,1,1,0,0,1,1,0,0,1,1,0,1,0,0,0,1,0,0,0,1,0,0,1,1,1,1,0,0,0,0,1,1,1,0,1,
    0,1,1,1,1,1,0,1,0,0,1,1,0,1,0,1,0,0,1,1,1,0,1,1,0,0,1,1,1,0,1,0,0,1,0,0,0,1,0,1,1,0,0,0,1,1,1,1,0,0,1,0,0,0,0,1,0,1,0,0,0,1,1,1,
    1,1,0,0,1,1,1,1,0,1,0,1,0,0,0,1,0,1,0,0,1,1,0,0,0,0,1,1,0,0,0,1,0,0,0,0,0,1,0,0,0,0,1,1,1,1,1,1,0,0,0,0,0,1,0,1,0,1,0,0,0,0,0,0,
    1,1,0,0,1,1,1,1,1,1,1,0,1,1,1,0,1,0,1,0,1,0,0,1,0,1,1,0,0,1,1,0,0,0,1,1,0,1,1,1,0,1,1,1,1,0,1,1,0,1,0,0,1,0,1,0,0,1,0,0,1,1,1,0,
    0,1,1,1,0,0,0,1,0,1,1,1,0,1,0,0,0,0,1,1,0,1,0,0,1,1,1,1,1,0,1,1,0,0,0,1,0,1,0,1,1,0,1,1,1,1,0,0,1,1,0,1,1,0,1,0,1,1,1,0,1,1,0,1,
    1,0,0,1,0,1,1,0,1,1,0,1,1,1,0,0,1,0,0,1,0,0,1,0,1,1,1,0,0,0,1,1,1,0,0,1,0,1,1,1,1,0,1,0,0,0,1,1,0,1,0,1,1,0,0,0,0,1,0,0,1,1,0,1,
    1,1,1,1,0,0,0,1,0,0,1,0,1,0,1,1,1,1,0,0,0,1,1,0,0,1,0,1,0,0,0,0,1,0,0,0,1,1,0,0,0,0,0,1,1,1,1,0,1,1,1,1,1,1,0,1,0,1,1,0,1,0,1,0,
    1,1,0,0,1,0,0,1,1,0,0,1,0,0,0,1,1,1,0,1,1,1,0,0,0,0,1,0,1,1,0,1,0,0,0,0,0,1,1,0,1,1,0,0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,1,1,1,0,
};

constexpr std::array<U8, 63> kPn63 = {
    1,1,1,0,0,1,0,0,1,0,1,1,0,1,1,1,0,1,1,0,0,1,1,0,1,0,1,0,1,1,1,1,
    1,1,0,0,0,0,0,1,0,0,0,0,1,1,0,0,0,1,0,1,0,0,1,1,1,1,0,1,0,0,0,
};

constexpr U64 kSegmentSyncSymbols = 4;
constexpr U64 kTrainingSymbols = kSegmentSyncSymbols + kPn511.size() + 3 * kPn63.size();
constexpr U64 kSegmentsPerField = 313;
constexpr F64 kPilotRetryFields = 2.0;
constexpr F32 kSyncLevel = 5.0f;
constexpr F32 kMeanSymbolPower = 21.0f;

constexpr U64 kPilotFftSize = 8192;
constexpr U64 kPilotBlocks = 8;
constexpr F64 kPilotSearchHz = 250000.0;
constexpr I64 kPilotMinimumSearchBins = 16;
constexpr I64 kPilotInnerGuardBins = 5;
constexpr I64 kPilotOuterGuardBins = 24;
constexpr F64 kPilotMinimumRatio = 6.0;
constexpr F64 kMinimumPower = 1e-12;

constexpr F32 kPilotLowpass = 0.001f;
constexpr U64 kPilotUpdateSamples = 16;
constexpr U64 kTimingUpdateSymbols = 16;
constexpr F64 kPilotFrequencyGain = 2e-7;
constexpr F64 kPilotPhaseGain = 1e-3;

constexpr F32 kDcLowpass = 0.001f;
constexpr F32 kAgcRate = 1e-5f;
constexpr F32 kMinimumGain = 0.1f;
constexpr F32 kMaximumGain = 500.0f;
constexpr F32 kMaximumTimingError = 10.0f;
constexpr F64 kTimingFrequencyGain = 1e-9;
constexpr F64 kTimingPhaseGain = 2e-5;

constexpr U64 kSyncSegments = 250;
constexpr U64 kSyncSkipSegments = 100;
constexpr F64 kSyncMinimumLevel = 6.0;
constexpr F64 kSyncMinimumContrast = 8.0;
constexpr F64 kFieldSyncAcquireThreshold = 3500.0;
constexpr F64 kFieldSyncTrackThreshold = 2000.0;

constexpr U64 kFeedforwardTaps = 65;
constexpr U64 kFeedforwardCenter = 32;
constexpr U64 kFeedbackTaps = 32;
constexpr F32 kTrainingFeedforwardStep = 1.5e-4f;
constexpr F32 kTrainingFeedbackStep = 1e-4f;
constexpr F32 kTrackingFeedforwardStep = 1.5e-5f;
constexpr F32 kTrackingFeedbackStep = 1e-5f;

constexpr U64 kConstellationStride = 4;
constexpr F32 kConstellationScale = 1.0f / 8.0f;
constexpr F32 kConstellationErrorScale = 0.15f;
constexpr F64 kMinimumSquaredError = 1e-6;
constexpr F64 kSnrSmoothing = 0.8;

F32 Slice8Vsb(const F32 value) {
    constexpr std::array<F32, 7> kThresholds = {-6.0f, -4.0f, -2.0f, 0.0f, 2.0f, 4.0f, 6.0f};
    const auto level = std::upper_bound(kThresholds.begin(), kThresholds.end(), value) - kThresholds.begin();
    return static_cast<F32>(2 * level) - 7.0f;
}

F32 SyncSymbol(const U8 bit) {
    return bit ? kSyncLevel : -kSyncLevel;
}

F64 WrapPhase(const F64 phase) {
    return phase - kTwoPi * std::floor((phase + std::numbers::pi) / kTwoPi);
}

F32 WrapDelta(const F32 delta) {
    constexpr F32 kTwoPiF = 2.0f * std::numbers::pi_v<F32>;
    return delta - kTwoPiF * std::rint(delta / kTwoPiF);
}

CF32 Phasor(const F32 phase) {
    constexpr F32 kInverseHalfPi = 2.0f / std::numbers::pi_v<F32>;
    constexpr F32 kHalfPiHigh = 1.5707963705062866211f;
    constexpr F32 kHalfPiLow = -4.3711388286737928865e-08f;
    const F32 quadrant = std::rint(phase * kInverseHalfPi);
    const F32 reduced = (phase - quadrant * kHalfPiHigh) - quadrant * kHalfPiLow;
    const F32 square = reduced * reduced;
    const F32 sine = reduced + reduced * square *
                     (-1.6666654611e-1f + square * (8.3321608736e-3f + square * -1.9515295891e-4f));
    const F32 cosine = 1.0f + square * (-0.5f + square * (4.166664568298827e-2f +
                       square * (-1.388731625493765e-3f + square * 2.443315711809948e-5f)));
    switch (static_cast<I32>(quadrant) & 3) {
        case 0: return {cosine, sine};
        case 1: return {-sine, cosine};
        case 2: return {-cosine, -sine};
        default: return {sine, -cosine};
    }
}

U64 WrapBin(const I64 bin) {
    const I64 size = static_cast<I64>(kPilotFftSize);
    return static_cast<U64>(((bin % size) + size) % size);
}

}  // namespace

struct Atsc1DemodImplNativeCpu : public Atsc1DemodImpl,
                                 public NativeCpuRuntimeContext,
                                 public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    void acquirePilot(const CF32* samples, U64 sampleCount);
    void trackPilot(const CF32* samples, U64 sampleCount);
    F32 interpolate(F64 position) const;
    void recoverTiming();
    void appendSymbol(F32 symbol);
    void compactSymbols();
    void acquireSegmentSync();
    F32 equalize(const F32* segment, U64 index) const;
    void adapt(const F32* segment, U64 index, F32 error, F32 feedforwardStep, F32 feedbackStep);
    void pushDecision(F32 decision);
    bool detectFieldSync(const F32* segment);
    void trainOnFieldSync(const F32* segment);
    void demodulateSegment(const F32* segment, F32* output, U64& constellationWritten);
    void processSegments();

    std::vector<CF32> history;
    std::vector<F32> historyPhases;
    std::vector<F32> symbols;
    std::vector<CF32> pilotBlock;
    std::vector<CF32> acquisitionSamples;
    std::vector<F64> pilotSpectrum;
    std::array<F32, kTrainingSymbols> fieldSyncTraining = {};

    bool pilotAcquired = false;
    U64 unlockedSamples = 0;
    F64 pilotPhase = 0.0;
    F64 pilotFrequency = 0.0;
    F32 pilotInPhase = 0.0f;
    F32 pilotQuadrature = 0.0f;

    F64 samplePosition = 0.0;
    F64 nominalStep = 0.0;
    F64 currentStep = 0.0;
    F32 dcLevel = 0.0f;
    F32 gain = 1.0f;
    F32 previousSymbol = 0.0f;

    U64 symbolCount = 0;
    U64 symbolHead = 0;
    U64 syncWindow = 0;
    bool segmentLocked = false;
    bool fieldLocked = false;
    F32 segmentSign = 1.0f;
    U64 segmentInField = 0;
    std::array<F32, kFeedforwardTaps> feedforward = {};
    std::array<F32, kFeedbackTaps> feedback = {};
    std::array<F32, 2 * kFeedbackTaps> decisions = {};
    U64 decisionHead = 0;
    F64 smoothedSnr = 0.0;

    U64 emittedSegments = 0;
    I64 firstFieldSegment = -1;
    bool fieldStartPending = false;
    F64 squaredErrorSum = 0.0;
    U64 errorCount = 0;
};

Result Atsc1DemodImplNativeCpu::validate() {
    JST_CHECK(Atsc1DemodImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& signalTensor = inputs().at("signal").tensor;
    if (signalTensor.validShape() && signalTensor.size() > 0 && signalTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_ATSC1_DEMOD_NATIVE_CPU] Unsupported 'signal' data type: {}.", signalTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result Atsc1DemodImplNativeCpu::create() {
    JST_CHECK(Atsc1DemodImpl::create());

    history.assign(kHistorySamples + signal.size(), CF32{0.0f, 0.0f});
    historyPhases.assign(history.size(), 0.0f);
    pilotBlock.resize(kPilotFftSize);
    acquisitionSamples.clear();
    acquisitionSamples.reserve(kPilotBlocks * kPilotFftSize);
    pilotSpectrum.resize(kPilotFftSize);

    syncWindow = kFeedforwardCenter + kSyncSegments * kSegmentSymbols + kSegmentSymbols + kSegmentSyncSymbols;
    symbols.resize(kFeedforwardCenter + syncWindow + maxSymbolsPerTick + 2 * kSegmentSymbols + kFeedforwardTaps);

    fieldSyncTraining[0] = kSyncLevel;
    fieldSyncTraining[1] = -kSyncLevel;
    fieldSyncTraining[2] = -kSyncLevel;
    fieldSyncTraining[3] = kSyncLevel;
    for (U64 index = 0; index < kPn511.size(); ++index) {
        fieldSyncTraining[kSegmentSyncSymbols + index] = SyncSymbol(kPn511[index]);
    }

    pilotAcquired = false;
    unlockedSamples = 0;
    pilotPhase = 0.0;
    pilotFrequency = kTwoPi * (kSymbolRate * kPilotOffsetFraction / sampleRate);
    pilotInPhase = 0.0f;
    pilotQuadrature = 0.0f;
    nominalStep = sampleRate / kSymbolRate;
    currentStep = nominalStep;
    samplePosition = static_cast<F64>(kHistorySamples);
    dcLevel = 0.0f;
    gain = 1.0f;
    previousSymbol = 0.0f;
    symbolCount = 0;
    symbolHead = 0;
    segmentLocked = false;
    fieldLocked = false;
    fieldStartPending = false;
    segmentSign = 1.0f;
    segmentInField = 0;
    feedforward.fill(0.0f);
    feedforward[kFeedforwardCenter] = 1.0f;
    feedback.fill(0.0f);
    decisions.fill(0.0f);
    decisionHead = 0;
    smoothedSnr = 0.0;

    std::fill(segments.data<F32>(), segments.data<F32>() + segments.size(), 0.0f);
    std::fill(constellation.data<CF32>(), constellation.data<CF32>() + constellation.size(), CF32{0.0f, 0.0f});

    return Result::SUCCESS;
}

void Atsc1DemodImplNativeCpu::acquirePilot(const CF32* samples, const U64 sampleCount) {
    const U64 target = kPilotBlocks * kPilotFftSize;
    for (U64 index = 0; index < sampleCount && acquisitionSamples.size() < target; ++index) {
        acquisitionSamples.push_back(FiniteSample(samples[index]));
    }
    if (acquisitionSamples.size() < target) {
        return;
    }

    std::fill(pilotSpectrum.begin(), pilotSpectrum.end(), 0.0);
    const pocketfft::shape_t shape = {kPilotFftSize};
    const pocketfft::stride_t stride = {static_cast<std::ptrdiff_t>(sizeof(CF32))};
    for (U64 block = 0; block < kPilotBlocks; ++block) {
        pocketfft::c2c(shape, stride, stride, {0}, pocketfft::FORWARD,
                       acquisitionSamples.data() + block * kPilotFftSize, pilotBlock.data(), 1.0f);
        for (U64 bin = 0; bin < kPilotFftSize; ++bin) {
            pilotSpectrum[bin] += static_cast<F64>(std::norm(pilotBlock[bin]));
        }
    }

    const F64 binHz = sampleRate / static_cast<F64>(kPilotFftSize);
    const I64 nominalBin = static_cast<I64>(std::llround(-kSymbolRate * kPilotOffsetFraction / binHz));
    const I64 searchRadius = std::max(kPilotMinimumSearchBins, static_cast<I64>(kPilotSearchHz / binHz));
    constexpr F64 kNeighborBins = 2.0 * static_cast<F64>(kPilotOuterGuardBins - kPilotInnerGuardBins + 1);

    F64 bestPower = 0.0;
    I64 bestBin = nominalBin;
    bool found = false;
    for (I64 bin = nominalBin - searchRadius; bin <= nominalBin + searchRadius; ++bin) {
        F64 neighbors = 0.0;
        for (I64 distance = kPilotInnerGuardBins; distance <= kPilotOuterGuardBins; ++distance) {
            neighbors += pilotSpectrum[WrapBin(bin - distance)] + pilotSpectrum[WrapBin(bin + distance)];
        }
        const F64 power = pilotSpectrum[WrapBin(bin)];
        const F64 ratio = power / (neighbors / kNeighborBins + kMinimumPower);
        if (ratio > kPilotMinimumRatio && (!found || power > bestPower)) {
            bestPower = power;
            bestBin = bin;
            found = true;
        }
    }

    acquisitionSamples.clear();
    if (found) {
        pilotFrequency = kTwoPi * (-static_cast<F64>(bestBin) * binHz / sampleRate);
        pilotAcquired = true;
    }
}

void Atsc1DemodImplNativeCpu::trackPilot(const CF32* samples, const U64 sampleCount) {
    std::copy(history.end() - kHistorySamples, history.end(), history.begin());
    std::copy(historyPhases.end() - kHistorySamples, historyPhases.end(), historyPhases.begin());

    for (U64 start = 0; start < sampleCount; start += kPilotUpdateSamples) {
        const U64 count = std::min(kPilotUpdateSamples, sampleCount - start);
        const F32 phase = static_cast<F32>(pilotPhase);
        const F32 step = static_cast<F32>(pilotFrequency);
        const CF32 advance = Phasor(step);
        CF32 rotator = Phasor(phase);
        for (U64 offset = 0; offset < count; ++offset) {
            const U64 index = start + offset;
            const CF32 sample = FiniteSample(samples[index]);
            history[kHistorySamples + index] = sample;
            historyPhases[kHistorySamples + index] = phase + static_cast<F32>(offset) * step;

            const CF32 mixed = sample * rotator;
            pilotInPhase += kPilotLowpass * (mixed.real() - pilotInPhase);
            pilotQuadrature += kPilotLowpass * (mixed.imag() - pilotQuadrature);
            rotator *= advance;
        }

        const F64 error = -static_cast<F64>(std::atan2(pilotQuadrature, pilotInPhase));
        const F64 samples64 = static_cast<F64>(count);
        pilotPhase = WrapPhase(pilotPhase + samples64 * pilotFrequency +
                               kPilotFrequencyGain * error * samples64 * (samples64 + 1.0) / 2.0 +
                               kPilotPhaseGain * error * samples64);
        pilotFrequency += kPilotFrequencyGain * error * samples64;
    }
}

F32 Atsc1DemodImplNativeCpu::interpolate(const F64 position) const {
    const U64 index = static_cast<U64>(position);
    const F32 fraction = static_cast<F32>(position - static_cast<F64>(index));
    const CF32 y0 = history[index - 1];
    const CF32 y1 = history[index];
    const CF32 y2 = history[index + 1];
    const CF32 y3 = history[index + 2];
    const CF32 a0 = -0.5f * y0 + 1.5f * y1 - 1.5f * y2 + 0.5f * y3;
    const CF32 a1 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
    const CF32 a2 = -0.5f * y0 + 0.5f * y2;
    const CF32 value = ((a0 * fraction + a1) * fraction + a2) * fraction + y1;
    const F32 phase = historyPhases[index] + fraction * WrapDelta(historyPhases[index + 1] - historyPhases[index]);

    const CF32 rotation = Phasor(phase);
    return value.real() * rotation.real() - value.imag() * rotation.imag();
}

void Atsc1DemodImplNativeCpu::recoverTiming() {
    const F64 lastPosition = static_cast<F64>(history.size()) - 3.0;
    std::array<F32, kTimingUpdateSymbols> middles = {};
    std::array<F32, kTimingUpdateSymbols> currents = {};
    while (samplePosition < lastPosition) {
        const U64 available = static_cast<U64>(std::ceil((lastPosition - samplePosition) / currentStep));
        const U64 count = std::clamp<U64>(available, 1, kTimingUpdateSymbols);
        for (U64 symbol = 0; symbol < count; ++symbol) {
            const F64 position = samplePosition + static_cast<F64>(symbol) * currentStep;
            middles[symbol] = interpolate(position - 0.5 * currentStep);
            currents[symbol] = interpolate(position);
        }

        F64 errorSum = 0.0;
        for (U64 symbol = 0; symbol < count; ++symbol) {
            dcLevel += kDcLowpass * (currents[symbol] - dcLevel);
            const F32 middle = (middles[symbol] - dcLevel) * gain;
            const F32 current = (currents[symbol] - dcLevel) * gain;
            gain = std::clamp(gain + kAgcRate * (kMeanSymbolPower - current * current) * gain, kMinimumGain, kMaximumGain);

            errorSum += static_cast<F64>(std::clamp(middle * (current - previousSymbol),
                                                    -kMaximumTimingError, kMaximumTimingError));
            appendSymbol(current);
            previousSymbol = current;
        }

        const F64 symbols64 = static_cast<F64>(count);
        samplePosition += symbols64 * currentStep - kTimingPhaseGain * errorSum;
        currentStep = std::clamp(currentStep - kTimingFrequencyGain * errorSum,
                                 nominalStep * (1.0 - kMaxTimingDrift),
                                 nominalStep * (1.0 + kMaxTimingDrift));
    }

    samplePosition -= static_cast<F64>(history.size() - kHistorySamples);
}

void Atsc1DemodImplNativeCpu::appendSymbol(const F32 symbol) {
    if (symbolCount == symbols.size()) {
        symbolCount = 0;
        symbolHead = 0;
        segmentLocked = false;
        fieldLocked = false;
    }
    symbols[symbolCount++] = symbol;
}

void Atsc1DemodImplNativeCpu::compactSymbols() {
    if (symbolHead <= kFeedforwardCenter) {
        return;
    }

    const U64 first = symbolHead - kFeedforwardCenter;
    std::copy(symbols.begin() + static_cast<std::ptrdiff_t>(first),
              symbols.begin() + static_cast<std::ptrdiff_t>(symbolCount),
              symbols.begin());
    symbolCount -= first;
    symbolHead = kFeedforwardCenter;
}

void Atsc1DemodImplNativeCpu::acquireSegmentSync() {
    while (!segmentLocked && symbolCount - symbolHead >= syncWindow) {
        const U64 base = symbolHead + kFeedforwardCenter;
        std::array<F64, kSegmentSymbols> correlation = {};
        for (U64 segment = 0; segment < kSyncSegments; ++segment) {
            const F32* start = symbols.data() + base + segment * kSegmentSymbols;
            for (U64 offset = 0; offset < kSegmentSymbols; ++offset) {
                correlation[offset] += static_cast<F64>(start[offset] - start[offset + 1] -
                                                        start[offset + 2] + start[offset + 3]);
            }
        }

        U64 bestOffset = 0;
        F64 bestLevel = 0.0;
        F64 levelSum = 0.0;
        for (U64 offset = 0; offset < kSegmentSymbols; ++offset) {
            const F64 level = std::abs(correlation[offset]) / static_cast<F64>(kSyncSegments);
            levelSum += level;
            if (level > bestLevel) {
                bestLevel = level;
                bestOffset = offset;
            }
        }

        const F64 meanLevel = levelSum / static_cast<F64>(kSegmentSymbols) + kMinimumSquaredError;
        if (bestLevel > kSyncMinimumLevel && bestLevel > meanLevel * kSyncMinimumContrast) {
            segmentLocked = true;
            segmentSign = (correlation[bestOffset] >= 0.0) ? 1.0f : -1.0f;
            symbolHead = base + bestOffset;
        } else {
            symbolHead += kSyncSkipSegments * kSegmentSymbols;
        }
    }
}

F32 Atsc1DemodImplNativeCpu::equalize(const F32* segment, const U64 index) const {
    constexpr U64 kLanes = 8;
    const F32* window = segment + index - kFeedforwardCenter;
    const F32* recent = decisions.data() + decisionHead;

    std::array<F32, kLanes> forward = {};
    U64 tap = 0;
    for (; tap + kLanes <= kFeedforwardTaps; tap += kLanes) {
        for (U64 lane = 0; lane < kLanes; ++lane) {
            forward[lane] += feedforward[tap + lane] * window[tap + lane];
        }
    }
    F32 forwardSum = 0.0f;
    for (; tap < kFeedforwardTaps; ++tap) {
        forwardSum += feedforward[tap] * window[tap];
    }

    std::array<F32, kLanes> backward = {};
    for (U64 base = 0; base < kFeedbackTaps; base += kLanes) {
        for (U64 lane = 0; lane < kLanes; ++lane) {
            backward[lane] += feedback[base + lane] * recent[base + lane];
        }
    }

    F32 backwardSum = 0.0f;
    for (U64 lane = 0; lane < kLanes; ++lane) {
        forwardSum += forward[lane];
        backwardSum += backward[lane];
    }

    return forwardSum * segmentSign - backwardSum;
}

void Atsc1DemodImplNativeCpu::adapt(const F32* segment,
                                    const U64 index,
                                    const F32 error,
                                    const F32 feedforwardStep,
                                    const F32 feedbackStep) {
    const F32* window = segment + index - kFeedforwardCenter;
    const F32* recent = decisions.data() + decisionHead;
    const F32 forwardScale = feedforwardStep * error * segmentSign;
    const F32 backwardScale = feedbackStep * error;
    for (U64 tap = 0; tap < kFeedforwardTaps; ++tap) {
        feedforward[tap] += forwardScale * window[tap];
    }
    for (U64 tap = 0; tap < kFeedbackTaps; ++tap) {
        feedback[tap] -= backwardScale * recent[tap];
    }
}

void Atsc1DemodImplNativeCpu::pushDecision(const F32 decision) {
    decisionHead = (decisionHead + kFeedbackTaps - 1) % kFeedbackTaps;
    decisions[decisionHead] = decision;
    decisions[decisionHead + kFeedbackTaps] = decision;
}

bool Atsc1DemodImplNativeCpu::detectFieldSync(const F32* segment) {
    if (fieldLocked && segmentInField != 0) {
        return false;
    }

    F64 correlation = 0.0;
    for (U64 index = 0; index < kPn511.size(); ++index) {
        correlation += static_cast<F64>(segment[kSegmentSyncSymbols + index] * segmentSign * SyncSymbol(kPn511[index]));
    }

    if (correlation > (fieldLocked ? kFieldSyncTrackThreshold : kFieldSyncAcquireThreshold)) {
        fieldLocked = true;
        segmentInField = 0;
        return true;
    }

    if (fieldLocked) {
        segmentLocked = false;
    }
    fieldLocked = false;

    return false;
}

void Atsc1DemodImplNativeCpu::trainOnFieldSync(const F32* segment) {
    const U64 middleStart = kSegmentSyncSymbols + kPn511.size() + kPn63.size();
    F64 middleCorrelation = 0.0;
    for (U64 index = 0; index < kPn63.size(); ++index) {
        middleCorrelation += static_cast<F64>(segment[middleStart + index] * segmentSign * SyncSymbol(kPn63[index]));
    }
    const F32 middleSign = (middleCorrelation >= 0.0) ? 1.0f : -1.0f;

    for (U64 index = 0; index < kPn63.size(); ++index) {
        const F32 symbol = SyncSymbol(kPn63[index]);
        fieldSyncTraining[kSegmentSyncSymbols + kPn511.size() + index] = symbol;
        fieldSyncTraining[middleStart + index] = symbol * middleSign;
        fieldSyncTraining[middleStart + kPn63.size() + index] = symbol;
    }

    for (U64 index = 0; index < kTrainingSymbols; ++index) {
        const F32 error = fieldSyncTraining[index] - equalize(segment, index);
        adapt(segment, index, error, kTrainingFeedforwardStep, kTrainingFeedbackStep);
        pushDecision(fieldSyncTraining[index]);
    }
    for (U64 index = kTrainingSymbols; index < kSegmentSymbols; ++index) {
        pushDecision(Slice8Vsb(equalize(segment, index)));
    }
}

void Atsc1DemodImplNativeCpu::demodulateSegment(const F32* segment, F32* output, U64& constellationWritten) {
    CF32* points = constellation.data<CF32>();
    for (U64 index = 0; index < kSegmentSymbols; ++index) {
        const F32 value = equalize(segment, index);
        output[index] = value;

        F32 decision = (index == 0 || index == kSegmentSyncSymbols - 1) ? kSyncLevel : -kSyncLevel;
        if (index >= kSegmentSyncSymbols) {
            decision = Slice8Vsb(value);
            const F32 error = decision - value;
            squaredErrorSum += static_cast<F64>(error * error);
            ++errorCount;
            adapt(segment, index, error, kTrackingFeedforwardStep, kTrackingFeedbackStep);
            if (constellationWritten < constellationPoints && index % kConstellationStride == 0) {
                points[constellationWritten++] = {value * kConstellationScale, error * kConstellationErrorScale};
            }
        }
        pushDecision(decision);
    }
}

void Atsc1DemodImplNativeCpu::processSegments() {
    F32* allSegments = segments.data<F32>();
    U64 constellationWritten = 0;

    while (segmentLocked && emittedSegments < segmentRows &&
           symbolHead + kSegmentSymbols + kFeedforwardTaps <= symbolCount) {
        const F32* segment = symbols.data() + symbolHead;
        symbolHead += kSegmentSymbols;

        if (detectFieldSync(segment)) {
            trainOnFieldSync(segment);
            fieldStartPending = true;
            segmentInField = 1;
            continue;
        }

        if (!fieldLocked) {
            continue;
        }

        if (fieldStartPending) {
            if (firstFieldSegment < 0) {
                firstFieldSegment = static_cast<I64>(emittedSegments);
            }
            fieldStartPending = false;
        }

        demodulateSegment(segment, allSegments + emittedSegments * kSegmentSymbols, constellationWritten);
        ++emittedSegments;
        segmentInField = (segmentInField + 1) % kSegmentsPerField;
    }
}

Result Atsc1DemodImplNativeCpu::computeSubmit() {
    const CF32* samples = signal.data<CF32>();
    const U64 sampleCount = signal.size();

    if (!pilotAcquired) {
        acquirePilot(samples, sampleCount);
    }
    if (pilotAcquired && !fieldLocked) {
        unlockedSamples += sampleCount;
        const F64 retrySamples = kPilotRetryFields * static_cast<F64>(kSegmentsPerField * kSegmentSymbols) * nominalStep;
        if (static_cast<F64>(unlockedSamples) > retrySamples) {
            pilotAcquired = false;
            unlockedSamples = 0;
        }
    } else {
        unlockedSamples = 0;
    }
    compactSymbols();
    trackPilot(samples, sampleCount);
    recoverTiming();
    acquireSegmentSync();

    emittedSegments = 0;
    firstFieldSegment = -1;
    squaredErrorSum = 0.0;
    errorCount = 0;
    processSegments();

    if (errorCount > 0) {
        const F64 meanSquaredError = std::max(squaredErrorSum / static_cast<F64>(errorCount), kMinimumSquaredError);
        const F64 currentSnr = 10.0 * std::log10(static_cast<F64>(kMeanSymbolPower) / meanSquaredError);
        smoothedSnr = (smoothedSnr == 0.0) ? currentSnr : kSnrSmoothing * smoothedSnr + (1.0 - kSnrSmoothing) * currentSnr;
    }

    segmentState->segmentCount.store(emittedSegments, std::memory_order_relaxed);
    segmentState->firstFieldSegment.store(firstFieldSegment, std::memory_order_relaxed);
    locked.publish(fieldLocked);
    snr.publish(static_cast<F32>(smoothedSnr));

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(Atsc1DemodImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
