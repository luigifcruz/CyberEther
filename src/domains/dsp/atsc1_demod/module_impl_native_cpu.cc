#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <vector>

#include <pocketfft_hdronly.h>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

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
constexpr F32 kMaximumLevel = 7.0f;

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
constexpr U64 kFeedforwardVectorTaps = 64;
constexpr U64 kFeedforwardChunk = 16;
constexpr U64 kFeedforwardCenter = 32;
constexpr U64 kFeedbackTaps = 32;
constexpr U64 kFeedbackVectorTaps = 24;
constexpr U64 kEqualizerBlock = 16;
constexpr U64 kDotLanes = 4;
constexpr F64 kFixedPointScale = 4294967296.0;
constexpr F32 kInverseFixedPointScale = 1.0f / 4294967296.0f;
constexpr U64 kTrigTableBits = 10;
constexpr U64 kTrigTableSize = 1ull << kTrigTableBits;
constexpr U32 kTrigIndexShift = 32u - static_cast<U32>(kTrigTableBits);
constexpr U32 kTrigFracMask = (1u << kTrigIndexShift) - 1u;
constexpr F32 kTrigFracScale = 1.0f / static_cast<F32>(1u << kTrigIndexShift);
constexpr F64 kRadiansToPhaseU32 = 4294967296.0 / kTwoPi;
constexpr F32 kTrainingFeedforwardStep = 1.5e-4f;
constexpr F32 kTrainingFeedbackStep = 1e-4f;
constexpr F32 kTrackingFeedforwardStep = 1.5e-5f;
constexpr F32 kTrackingFeedbackStep = 1e-5f;

constexpr U64 kConstellationStride = 4;
constexpr F32 kConstellationScale = 1.0f / 8.0f;
constexpr F32 kConstellationErrorScale = 0.15f;
constexpr F64 kMinimumSquaredError = 1e-6;
constexpr F64 kSnrSmoothing = 0.8;

struct TrigEntry {
    F32 cosValue;
    F32 sinValue;
    F32 cosSlope;
    F32 sinSlope;
};

std::array<TrigEntry, kTrigTableSize> BuildTrigTable() {
    std::array<TrigEntry, kTrigTableSize> table = {};
    for (U64 index = 0; index < kTrigTableSize; ++index) {
        const F64 angle0 = kTwoPi * static_cast<F64>(index) / static_cast<F64>(kTrigTableSize);
        const F64 angle1 = kTwoPi * static_cast<F64>(index + 1) / static_cast<F64>(kTrigTableSize);
        const F32 cos0 = static_cast<F32>(std::cos(angle0));
        const F32 sin0 = static_cast<F32>(std::sin(angle0));
        const F32 cos1 = static_cast<F32>(std::cos(angle1));
        const F32 sin1 = static_cast<F32>(std::sin(angle1));
        table[index] = {cos0, sin0, cos1 - cos0, sin1 - sin0};
    }

    return table;
}

std::array<F32, kPilotUpdateSamples> BuildPilotWeights(F32& decayOut) {
    std::array<F32, kPilotUpdateSamples> weights = {};
    const F64 beta = 1.0 - static_cast<F64>(kPilotLowpass);
    F64 power = 1.0;
    for (U64 index = kPilotUpdateSamples; index-- > 0;) {
        weights[index] = static_cast<F32>(static_cast<F64>(kPilotLowpass) * power);
        power *= beta;
    }
    decayOut = static_cast<F32>(power);

    return weights;
}

inline CF32 FiniteSample(const CF32 value) {
    return std::isfinite(value.real() + value.imag()) ? value : CF32{0.0f, 0.0f};
}

inline F32 Slice8Vsb(const F32 value) {
    const F32 quantized = 2.0f * std::ceil(value * 0.5f) - 1.0f;
    return std::fmin(std::fmax(quantized, -kMaximumLevel), kMaximumLevel);
}

inline F32 SyncSymbol(const U8 bit) {
    return bit ? kSyncLevel : -kSyncLevel;
}

inline F64 WrapPhase(const F64 phase) {
    return phase - kTwoPi * std::floor((phase + std::numbers::pi) / kTwoPi);
}

inline U32 RadiansToPhaseU32(const F64 radians) {
    return static_cast<U32>(static_cast<I64>(std::llround(radians * kRadiansToPhaseU32)));
}

inline void PhasorU32(const TrigEntry* table, const U32 phase, F32& cosOut, F32& sinOut) {
    const TrigEntry& entry = table[phase >> kTrigIndexShift];
    const F32 fraction = static_cast<F32>(phase & kTrigFracMask) * kTrigFracScale;
    cosOut = entry.cosValue + fraction * entry.cosSlope;
    sinOut = entry.sinValue + fraction * entry.sinSlope;
}

inline F32 DotProduct(const F32* first, const F32* second, const U64 count) {
    alignas(16) F32 sums[kDotLanes] = {};
    U64 index = 0;
    for (; index + kDotLanes <= count; index += kDotLanes) {
        for (U64 lane = 0; lane < kDotLanes; ++lane) {
            sums[lane] += first[index + lane] * second[index + lane];
        }
    }
    F32 total = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (; index < count; ++index) {
        total += first[index] * second[index];
    }

    return total;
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
    void recoverTiming();
    void compactSymbols();
    void acquireSegmentSync();
    bool detectFieldSync(const F32* segment);
    void trainOnFieldSync(const F32* segment);
    void demodulateSegment(const F32* segment, F32* output, U64& constellationWritten);
    void processSegments();

    std::vector<F32> historyReal;
    std::vector<F32> historyImag;
    std::vector<U32> historyPhases;
    std::vector<F32> symbols;
    std::vector<CF32> pilotBlock;
    std::vector<CF32> acquisitionSamples;
    std::vector<F64> pilotSpectrum;
    std::array<F32, kTrainingSymbols> fieldSyncTraining = {};
    std::array<TrigEntry, kTrigTableSize> trigTable = {};
    alignas(16) std::array<F32, kPilotUpdateSamples> pilotWeights = {};
    F32 pilotDecay = 1.0f;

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
    alignas(16) std::array<F32, kFeedforwardTaps> feedforward = {};
    alignas(16) std::array<F32, kFeedbackTaps> feedbackReversed = {};
    alignas(16) std::array<F32, kFeedbackTaps + kSegmentSymbols> decisionHistory = {};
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

    const U64 historyLength = kHistorySamples + signal.size();
    historyReal.assign(historyLength, 0.0f);
    historyImag.assign(historyLength, 0.0f);
    historyPhases.assign(historyLength, 0u);
    pilotBlock.resize(kPilotFftSize);
    acquisitionSamples.clear();
    acquisitionSamples.reserve(kPilotBlocks * kPilotFftSize);
    pilotSpectrum.resize(kPilotFftSize);

    syncWindow = kFeedforwardCenter + kSyncSegments * kSegmentSymbols + kSegmentSymbols + kSegmentSyncSymbols;
    symbols.resize(kFeedforwardCenter + syncWindow + maxSymbolsPerTick + 2 * kSegmentSymbols + kFeedforwardTaps);
    trigTable = BuildTrigTable();
    pilotWeights = BuildPilotWeights(pilotDecay);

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
    feedbackReversed.fill(0.0f);
    decisionHistory.fill(0.0f);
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
    F32* realData = historyReal.data();
    F32* imagData = historyImag.data();
    U32* phaseData = historyPhases.data();
    const U64 historyLength = historyReal.size();

    std::memmove(realData, realData + historyLength - kHistorySamples, kHistorySamples * sizeof(F32));
    std::memmove(imagData, imagData + historyLength - kHistorySamples, kHistorySamples * sizeof(F32));
    std::memmove(phaseData, phaseData + historyLength - kHistorySamples, kHistorySamples * sizeof(U32));

    F32* realOut = realData + kHistorySamples;
    F32* imagOut = imagData + kHistorySamples;
    U32* phaseOut = phaseData + kHistorySamples;
    const F32* weights = pilotWeights.data();
    const F32 decay = pilotDecay;

    F64 localPhase = pilotPhase;
    F64 localFrequency = pilotFrequency;
    F32 inPhase = pilotInPhase;
    F32 quadrature = pilotQuadrature;

    const TrigEntry* trigData = trigTable.data();
    for (U64 start = 0; start < sampleCount; start += kPilotUpdateSamples) {
        const U64 count = std::min(kPilotUpdateSamples, sampleCount - start);
        const U32 phaseStart = RadiansToPhaseU32(localPhase);
        const U32 phaseStep = RadiansToPhaseU32(localFrequency);

        if (count == kPilotUpdateSamples) {
            alignas(16) F32 rotatorReal[kDotLanes];
            alignas(16) F32 rotatorImag[kDotLanes];
            U32 phaseInit = phaseStart;
            for (U64 lane = 0; lane < kDotLanes; ++lane) {
                PhasorU32(trigData, phaseInit, rotatorReal[lane], rotatorImag[lane]);
                phaseInit += phaseStep;
            }
            F32 advance4Real = 0.0f;
            F32 advance4Imag = 0.0f;
            PhasorU32(trigData, phaseStep * static_cast<U32>(kDotLanes), advance4Real, advance4Imag);

            alignas(16) F32 sumReal[kDotLanes] = {};
            alignas(16) F32 sumImag[kDotLanes] = {};
            U32 currentPhase = phaseStart;
            for (U64 group = 0; group < kPilotUpdateSamples; group += kDotLanes) {
                alignas(16) F32 sampleReal[kDotLanes];
                alignas(16) F32 sampleImag[kDotLanes];
                for (U64 lane = 0; lane < kDotLanes; ++lane) {
                    const U64 index = start + group + lane;
                    const CF32 raw = samples[index];
                    const bool finite = std::isfinite(raw.real() + raw.imag());
                    const F32 realValue = finite ? raw.real() : 0.0f;
                    const F32 imagValue = finite ? raw.imag() : 0.0f;
                    sampleReal[lane] = realValue;
                    sampleImag[lane] = imagValue;
                    realOut[index] = realValue;
                    imagOut[index] = imagValue;
                    phaseOut[index] = currentPhase;
                    currentPhase += phaseStep;
                }
                const F32* groupWeights = weights + group;
                for (U64 lane = 0; lane < kDotLanes; ++lane) {
                    const F32 mixedReal = sampleReal[lane] * rotatorReal[lane] - sampleImag[lane] * rotatorImag[lane];
                    const F32 mixedImag = sampleReal[lane] * rotatorImag[lane] + sampleImag[lane] * rotatorReal[lane];
                    sumReal[lane] += groupWeights[lane] * mixedReal;
                    sumImag[lane] += groupWeights[lane] * mixedImag;

                    const F32 nextReal = rotatorReal[lane] * advance4Real - rotatorImag[lane] * advance4Imag;
                    const F32 nextImag = rotatorReal[lane] * advance4Imag + rotatorImag[lane] * advance4Real;
                    rotatorReal[lane] = nextReal;
                    rotatorImag[lane] = nextImag;
                }
            }
            inPhase = decay * inPhase + ((sumReal[0] + sumReal[1]) + (sumReal[2] + sumReal[3]));
            quadrature = decay * quadrature + ((sumImag[0] + sumImag[1]) + (sumImag[2] + sumImag[3]));
        } else {
            F32 advanceReal = 0.0f;
            F32 advanceImag = 0.0f;
            F32 rotatorReal = 0.0f;
            F32 rotatorImag = 0.0f;
            PhasorU32(trigData, phaseStep, advanceReal, advanceImag);
            PhasorU32(trigData, phaseStart, rotatorReal, rotatorImag);

            U32 currentPhase = phaseStart;
            for (U64 offset = 0; offset < count; ++offset) {
                const U64 index = start + offset;
                const CF32 raw = samples[index];
                const bool finite = std::isfinite(raw.real() + raw.imag());
                const F32 sampleReal = finite ? raw.real() : 0.0f;
                const F32 sampleImag = finite ? raw.imag() : 0.0f;

                realOut[index] = sampleReal;
                imagOut[index] = sampleImag;
                phaseOut[index] = currentPhase;
                currentPhase += phaseStep;

                const F32 mixedReal = sampleReal * rotatorReal - sampleImag * rotatorImag;
                const F32 mixedImag = sampleReal * rotatorImag + sampleImag * rotatorReal;
                inPhase += kPilotLowpass * (mixedReal - inPhase);
                quadrature += kPilotLowpass * (mixedImag - quadrature);

                const F32 nextReal = rotatorReal * advanceReal - rotatorImag * advanceImag;
                const F32 nextImag = rotatorReal * advanceImag + rotatorImag * advanceReal;
                rotatorReal = nextReal;
                rotatorImag = nextImag;
            }
        }

        const F64 error = -static_cast<F64>(std::atan2(quadrature, inPhase));
        const F64 samples64 = static_cast<F64>(count);
        localPhase = WrapPhase(localPhase + samples64 * localFrequency +
                               kPilotFrequencyGain * error * samples64 * (samples64 + 1.0) / 2.0 +
                               kPilotPhaseGain * error * samples64);
        localFrequency += kPilotFrequencyGain * error * samples64;
    }

    pilotPhase = localPhase;
    pilotFrequency = localFrequency;
    pilotInPhase = inPhase;
    pilotQuadrature = quadrature;
}

void Atsc1DemodImplNativeCpu::recoverTiming() {
    const F32* realData = historyReal.data();
    const F32* imagData = historyImag.data();
    const U32* phaseData = historyPhases.data();
    const TrigEntry* trigData = trigTable.data();
    F32* symbolData = symbols.data();
    const U64 symbolCapacity = symbols.size();
    const F64 lastPosition = static_cast<F64>(historyReal.size()) - 3.0;
    const F64 minStep = nominalStep * (1.0 - kMaxTimingDrift);
    const F64 maxStep = nominalStep * (1.0 + kMaxTimingDrift);

    F64 localPosition = samplePosition;
    F64 localStep = currentStep;
    F32 localDc = dcLevel;
    F32 localGain = gain;
    F32 localPrevious = previousSymbol;
    U64 localSymbolCount = symbolCount;

    alignas(16) F32 middles[kTimingUpdateSymbols];
    alignas(16) F32 currents[kTimingUpdateSymbols];
    while (localPosition < lastPosition) {
        const U64 available = static_cast<U64>(std::ceil((lastPosition - localPosition) / localStep));
        const U64 count = std::clamp<U64>(available, 1, kTimingUpdateSymbols);
        const U64 stepFixed = static_cast<U64>(localStep * kFixedPointScale);
        const U64 halfStepFixed = stepFixed >> 1;
        U64 positionFixed = static_cast<U64>(localPosition * kFixedPointScale);
        for (U64 symbol = 0; symbol < count; ++symbol) {
            const U64 middleFixed = positionFixed - halfStepFixed;

            {
                const U64 index = middleFixed >> 32;
                const F32 fraction = static_cast<F32>(static_cast<U32>(middleFixed)) * kInverseFixedPointScale;
                const F32 realValue = realData[index] + fraction * (realData[index + 1] - realData[index]);
                const F32 imagValue = imagData[index] + fraction * (imagData[index + 1] - imagData[index]);
                const U32 basePhase = phaseData[index];
                const I32 delta = static_cast<I32>(phaseData[index + 1] - basePhase);
                const U32 phase = basePhase + static_cast<U32>(static_cast<I32>(fraction * static_cast<F32>(delta)));
                F32 cosPhase = 0.0f;
                F32 sinPhase = 0.0f;
                PhasorU32(trigData, phase, cosPhase, sinPhase);
                middles[symbol] = realValue * cosPhase - imagValue * sinPhase;
            }

            {
                const U64 index = positionFixed >> 32;
                const F32 fraction = static_cast<F32>(static_cast<U32>(positionFixed)) * kInverseFixedPointScale;
                const F32 fraction2 = fraction * fraction;
                const F32 fraction3 = fraction2 * fraction;
                const F32 weight0 = -0.5f * fraction3 + fraction2 - 0.5f * fraction;
                const F32 weight1 = 1.5f * fraction3 - 2.5f * fraction2 + 1.0f;
                const F32 weight2 = -1.5f * fraction3 + 2.0f * fraction2 + 0.5f * fraction;
                const F32 weight3 = 0.5f * fraction3 - 0.5f * fraction2;
                const F32* realBase = realData + index - 1;
                const F32* imagBase = imagData + index - 1;
                const F32 realValue = weight0 * realBase[0] + weight1 * realBase[1] +
                                      weight2 * realBase[2] + weight3 * realBase[3];
                const F32 imagValue = weight0 * imagBase[0] + weight1 * imagBase[1] +
                                      weight2 * imagBase[2] + weight3 * imagBase[3];
                const U32 basePhase = phaseData[index];
                const I32 delta = static_cast<I32>(phaseData[index + 1] - basePhase);
                const U32 phase = basePhase + static_cast<U32>(static_cast<I32>(fraction * static_cast<F32>(delta)));
                F32 cosPhase = 0.0f;
                F32 sinPhase = 0.0f;
                PhasorU32(trigData, phase, cosPhase, sinPhase);
                currents[symbol] = realValue * cosPhase - imagValue * sinPhase;
            }

            positionFixed += stepFixed;
        }

        if (localSymbolCount + count > symbolCapacity) {
            localSymbolCount = 0;
            symbolHead = 0;
            segmentLocked = false;
            fieldLocked = false;
        }

        const F32 blockDc = localDc;
        const F32 blockGain = localGain;
        F32 sumCurrent = 0.0f;
        F32 sumPower = 0.0f;
        F32 errorSumFloat = 0.0f;
        for (U64 symbol = 0; symbol < count; ++symbol) {
            const F32 rawCurrent = currents[symbol];
            sumCurrent += rawCurrent;
            const F32 middle = (middles[symbol] - blockDc) * blockGain;
            const F32 current = (rawCurrent - blockDc) * blockGain;
            sumPower += current * current;
            const F32 timingError = std::fmin(std::fmax(middle * (current - localPrevious),
                                                        -kMaximumTimingError), kMaximumTimingError);
            errorSumFloat += timingError;
            symbolData[localSymbolCount++] = current;
            localPrevious = current;
        }

        const F32 countFloat = static_cast<F32>(count);
        localDc += kDcLowpass * (sumCurrent - countFloat * localDc);
        localGain = std::clamp(localGain + kAgcRate * (countFloat * kMeanSymbolPower - sumPower) * localGain,
                               kMinimumGain, kMaximumGain);

        const F64 errorSum = static_cast<F64>(errorSumFloat);
        const F64 symbols64 = static_cast<F64>(count);
        localPosition += symbols64 * localStep - kTimingPhaseGain * errorSum;
        localStep = std::clamp(localStep - kTimingFrequencyGain * errorSum, minStep, maxStep);
    }

    samplePosition = localPosition - static_cast<F64>(historyReal.size() - kHistorySamples);
    currentStep = localStep;
    dcLevel = localDc;
    gain = localGain;
    previousSymbol = localPrevious;
    symbolCount = localSymbolCount;
}

void Atsc1DemodImplNativeCpu::compactSymbols() {
    if (symbolHead <= kFeedforwardCenter) {
        return;
    }

    const U64 first = symbolHead - kFeedforwardCenter;
    std::memmove(symbols.data(), symbols.data() + first, (symbolCount - first) * sizeof(F32));
    symbolCount -= first;
    symbolHead = kFeedforwardCenter;
}

void Atsc1DemodImplNativeCpu::acquireSegmentSync() {
    const F32* symbolData = symbols.data();
    while (!segmentLocked && symbolCount - symbolHead >= syncWindow) {
        const U64 base = symbolHead + kFeedforwardCenter;
        std::array<F64, kSegmentSymbols> correlation = {};
        for (U64 segment = 0; segment < kSyncSegments; ++segment) {
            const F32* start = symbolData + base + segment * kSegmentSymbols;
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

bool Atsc1DemodImplNativeCpu::detectFieldSync(const F32* segment) {
    if (fieldLocked && segmentInField != 0) {
        return false;
    }

    F64 correlation = 0.0;
    const F32* syncStart = segment + kSegmentSyncSymbols;
    const U8* pnData = kPn511.data();
    for (U64 index = 0; index < kPn511.size(); ++index) {
        correlation += static_cast<F64>(syncStart[index] * segmentSign * SyncSymbol(pnData[index]));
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

    alignas(16) F32 feedforwardScaled[kFeedforwardTaps];
    for (U64 tap = 0; tap < kFeedforwardTaps; ++tap) {
        feedforwardScaled[tap] = feedforward[tap] * segmentSign;
    }
    alignas(16) F32 feedbackTaps[kFeedbackTaps];
    std::memcpy(feedbackTaps, feedbackReversed.data(), kFeedbackTaps * sizeof(F32));

    F32* decisions = decisionHistory.data();
    for (U64 index = 0; index < kTrainingSymbols; ++index) {
        const F32* window = segment + index - kFeedforwardCenter;
        const F32* recent = decisions + index;
        const F32 equalized = DotProduct(feedforwardScaled, window, kFeedforwardTaps) -
                              DotProduct(feedbackTaps, recent, kFeedbackTaps);
        const F32 target = fieldSyncTraining[index];
        const F32 error = target - equalized;
        const F32 forwardScale = kTrainingFeedforwardStep * error;
        const F32 backwardScale = kTrainingFeedbackStep * error;
        for (U64 tap = 0; tap < kFeedforwardVectorTaps; ++tap) {
            feedforwardScaled[tap] += forwardScale * window[tap];
        }
        feedforwardScaled[kFeedforwardVectorTaps] += forwardScale * window[kFeedforwardVectorTaps];
        for (U64 tap = 0; tap < kFeedbackTaps; ++tap) {
            feedbackTaps[tap] -= backwardScale * recent[tap];
        }
        decisions[kFeedbackTaps + index] = target;
    }

    for (U64 index = kTrainingSymbols; index < kSegmentSymbols; ++index) {
        const F32* window = segment + index - kFeedforwardCenter;
        const F32* recent = decisions + index;
        const F32 equalized = DotProduct(feedforwardScaled, window, kFeedforwardTaps) -
                              DotProduct(feedbackTaps, recent, kFeedbackTaps);
        decisions[kFeedbackTaps + index] = Slice8Vsb(equalized);
    }

    for (U64 tap = 0; tap < kFeedforwardTaps; ++tap) {
        feedforward[tap] = feedforwardScaled[tap] * segmentSign;
    }
    std::memcpy(feedbackReversed.data(), feedbackTaps, kFeedbackTaps * sizeof(F32));
    std::memmove(decisions, decisions + kSegmentSymbols, kFeedbackTaps * sizeof(F32));
}

void Atsc1DemodImplNativeCpu::demodulateSegment(const F32* segment, F32* output, U64& constellationWritten) {
    CF32* points = constellation.data<CF32>();
    F32* decisions = decisionHistory.data();
    U64 localConstellationWritten = constellationWritten;
    const U64 localConstellationPoints = constellationPoints;
    const bool recordConstellation = localConstellationWritten < localConstellationPoints;

    alignas(16) F32 feedforwardScaled[kFeedforwardTaps];
    for (U64 tap = 0; tap < kFeedforwardTaps; ++tap) {
        feedforwardScaled[tap] = feedforward[tap] * segmentSign;
    }
    alignas(16) F32 feedbackTaps[kFeedbackTaps];
    std::memcpy(feedbackTaps, feedbackReversed.data(), kFeedbackTaps * sizeof(F32));

    F32 localSquaredError = 0.0f;
    U64 localErrorCount = 0;

    for (U64 blockStart = 0; blockStart < kSegmentSymbols; blockStart += kEqualizerBlock) {
        alignas(16) F32 sums0[kDotLanes] = {};
        alignas(16) F32 sums1[kDotLanes] = {};
        alignas(16) F32 sums2[kDotLanes] = {};
        alignas(16) F32 sums3[kDotLanes] = {};
        const F32* blockWindow = segment + blockStart - kFeedforwardCenter;
        for (U64 tap = 0; tap < kFeedforwardTaps; ++tap) {
            const F32 coefficient = feedforwardScaled[tap];
            const F32* source = blockWindow + tap;
            for (U64 lane = 0; lane < kDotLanes; ++lane) {
                sums0[lane] += coefficient * source[0 * kDotLanes + lane];
                sums1[lane] += coefficient * source[1 * kDotLanes + lane];
                sums2[lane] += coefficient * source[2 * kDotLanes + lane];
                sums3[lane] += coefficient * source[3 * kDotLanes + lane];
            }
        }

        alignas(16) F32 forwardOut[kEqualizerBlock];
        std::memcpy(forwardOut + 0 * kDotLanes, sums0, sizeof(sums0));
        std::memcpy(forwardOut + 1 * kDotLanes, sums1, sizeof(sums1));
        std::memcpy(forwardOut + 2 * kDotLanes, sums2, sizeof(sums2));
        std::memcpy(forwardOut + 3 * kDotLanes, sums3, sizeof(sums3));

        alignas(16) F32 forwardScale[kEqualizerBlock];
        alignas(16) F32 backwardScale[kEqualizerBlock];
        const F32 feedback24 = feedbackTaps[24];
        const F32 feedback25 = feedbackTaps[25];
        const F32 feedback26 = feedbackTaps[26];
        const F32 feedback27 = feedbackTaps[27];
        const F32 feedback28 = feedbackTaps[28];
        const F32 feedback29 = feedbackTaps[29];
        const F32 feedback30 = feedbackTaps[30];
        const F32 feedback31 = feedbackTaps[31];
        F32 decision0 = decisions[blockStart + 24];
        F32 decision1 = decisions[blockStart + 25];
        F32 decision2 = decisions[blockStart + 26];
        F32 decision3 = decisions[blockStart + 27];
        F32 decision4 = decisions[blockStart + 28];
        F32 decision5 = decisions[blockStart + 29];
        F32 decision6 = decisions[blockStart + 30];
        F32 decision7 = decisions[blockStart + 31];
        for (U64 offset = 0; offset < kEqualizerBlock; ++offset) {
            const U64 index = blockStart + offset;
            const F32* recent = decisions + index;
            alignas(16) F32 dot0[kDotLanes] = {};
            alignas(16) F32 dot1[kDotLanes] = {};
            for (U64 base = 0; base < kFeedbackVectorTaps; base += 2 * kDotLanes) {
                for (U64 lane = 0; lane < kDotLanes; ++lane) {
                    dot0[lane] += feedbackTaps[base + lane] * recent[base + lane];
                    dot1[lane] += feedbackTaps[base + kDotLanes + lane] * recent[base + kDotLanes + lane];
                }
            }
            const F32 olderSum = ((dot0[0] + dot1[0]) + (dot0[1] + dot1[1])) +
                                 ((dot0[2] + dot1[2]) + (dot0[3] + dot1[3]));
            const F32 recentSum = ((feedback24 * decision0 + feedback25 * decision1) +
                                   (feedback26 * decision2 + feedback27 * decision3)) +
                                  ((feedback28 * decision4 + feedback29 * decision5) +
                                   (feedback30 * decision6 + feedback31 * decision7));
            const F32 value = forwardOut[offset] - (olderSum + recentSum);
            output[index] = value;

            F32 decision = 0.0f;
            if (blockStart == 0 && offset < kSegmentSyncSymbols) {
                forwardScale[offset] = 0.0f;
                backwardScale[offset] = 0.0f;
                decision = (offset == 0 || offset == kSegmentSyncSymbols - 1) ? kSyncLevel : -kSyncLevel;
            } else {
                decision = Slice8Vsb(value);
                const F32 error = decision - value;
                forwardScale[offset] = kTrackingFeedforwardStep * error;
                backwardScale[offset] = kTrackingFeedbackStep * error;
                localSquaredError += error * error;
                ++localErrorCount;
                if (recordConstellation && localConstellationWritten < localConstellationPoints &&
                    (offset & (kConstellationStride - 1)) == 0) {
                    points[localConstellationWritten++] = {
                        value * kConstellationScale,
                        error * kConstellationErrorScale,
                    };
                }
            }
            decisions[kFeedbackTaps + index] = decision;
            decision0 = decision1;
            decision1 = decision2;
            decision2 = decision3;
            decision3 = decision4;
            decision4 = decision5;
            decision5 = decision6;
            decision6 = decision7;
            decision7 = decision;
        }

        for (U64 tapBase = 0; tapBase < kFeedforwardVectorTaps; tapBase += kFeedforwardChunk) {
            alignas(16) F32 block0[kDotLanes];
            alignas(16) F32 block1[kDotLanes];
            alignas(16) F32 block2[kDotLanes];
            alignas(16) F32 block3[kDotLanes];
            std::memcpy(block0, feedforwardScaled + tapBase + 0 * kDotLanes, sizeof(block0));
            std::memcpy(block1, feedforwardScaled + tapBase + 1 * kDotLanes, sizeof(block1));
            std::memcpy(block2, feedforwardScaled + tapBase + 2 * kDotLanes, sizeof(block2));
            std::memcpy(block3, feedforwardScaled + tapBase + 3 * kDotLanes, sizeof(block3));
            for (U64 offset = 0; offset < kEqualizerBlock; ++offset) {
                const F32 scale = forwardScale[offset];
                const F32* window = blockWindow + tapBase + offset;
                for (U64 lane = 0; lane < kDotLanes; ++lane) {
                    block0[lane] += scale * window[0 * kDotLanes + lane];
                    block1[lane] += scale * window[1 * kDotLanes + lane];
                    block2[lane] += scale * window[2 * kDotLanes + lane];
                    block3[lane] += scale * window[3 * kDotLanes + lane];
                }
            }
            std::memcpy(feedforwardScaled + tapBase + 0 * kDotLanes, block0, sizeof(block0));
            std::memcpy(feedforwardScaled + tapBase + 1 * kDotLanes, block1, sizeof(block1));
            std::memcpy(feedforwardScaled + tapBase + 2 * kDotLanes, block2, sizeof(block2));
            std::memcpy(feedforwardScaled + tapBase + 3 * kDotLanes, block3, sizeof(block3));
        }
        {
            F32 lastTap = feedforwardScaled[kFeedforwardVectorTaps];
            const F32* lastWindow = blockWindow + kFeedforwardVectorTaps;
            for (U64 offset = 0; offset < kEqualizerBlock; ++offset) {
                lastTap += forwardScale[offset] * lastWindow[offset];
            }
            feedforwardScaled[kFeedforwardVectorTaps] = lastTap;
        }

        for (U64 tapBase = 0; tapBase < kFeedbackTaps; tapBase += kFeedforwardChunk) {
            alignas(16) F32 block0[kDotLanes];
            alignas(16) F32 block1[kDotLanes];
            alignas(16) F32 block2[kDotLanes];
            alignas(16) F32 block3[kDotLanes];
            std::memcpy(block0, feedbackTaps + tapBase + 0 * kDotLanes, sizeof(block0));
            std::memcpy(block1, feedbackTaps + tapBase + 1 * kDotLanes, sizeof(block1));
            std::memcpy(block2, feedbackTaps + tapBase + 2 * kDotLanes, sizeof(block2));
            std::memcpy(block3, feedbackTaps + tapBase + 3 * kDotLanes, sizeof(block3));
            for (U64 offset = 0; offset < kEqualizerBlock; ++offset) {
                const F32 scale = backwardScale[offset];
                const F32* recent = decisions + blockStart + tapBase + offset;
                for (U64 lane = 0; lane < kDotLanes; ++lane) {
                    block0[lane] -= scale * recent[0 * kDotLanes + lane];
                    block1[lane] -= scale * recent[1 * kDotLanes + lane];
                    block2[lane] -= scale * recent[2 * kDotLanes + lane];
                    block3[lane] -= scale * recent[3 * kDotLanes + lane];
                }
            }
            std::memcpy(feedbackTaps + tapBase + 0 * kDotLanes, block0, sizeof(block0));
            std::memcpy(feedbackTaps + tapBase + 1 * kDotLanes, block1, sizeof(block1));
            std::memcpy(feedbackTaps + tapBase + 2 * kDotLanes, block2, sizeof(block2));
            std::memcpy(feedbackTaps + tapBase + 3 * kDotLanes, block3, sizeof(block3));
        }
    }

    for (U64 tap = 0; tap < kFeedforwardTaps; ++tap) {
        feedforward[tap] = feedforwardScaled[tap] * segmentSign;
    }
    std::memcpy(feedbackReversed.data(), feedbackTaps, kFeedbackTaps * sizeof(F32));
    std::memmove(decisions, decisions + kSegmentSymbols, kFeedbackTaps * sizeof(F32));

    constellationWritten = localConstellationWritten;
    squaredErrorSum += localSquaredError;
    errorCount += localErrorCount;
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
