#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include <pocketfft_hdronly.h>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr F64 kPi = std::numbers::pi;
constexpr U64 kZcLength = 1499;
constexpr U64 kZcRoot = 137;
constexpr U64 kHalfCarriers = 749;
constexpr U32 kPnSeed = 0x019D;
constexpr U64 kCodebookValues = 256;
constexpr U64 kCodebookBits = 11;
constexpr U64 kCodebookDataBits = 8;
constexpr std::array<U64, 4> kCyclicPrefixOffsets = {0, 3576, 6648, 9720};
constexpr std::array<U64, 4> kBodyOffsets = {520, 4096, 7168, 10240};
constexpr U64 kBootstrapRateSteps = 8;
constexpr U64 kSearchWindow = 500000;
constexpr U64 kMaximumCandidates = 4;
constexpr F64 kMinimumBootstrapMetric = 0.5;
constexpr I64 kMaximumIntegerOffset = 80;
constexpr I64 kMaximumShiftError = 3;
constexpr F64 kMaximumTerminationError = 0.30;
constexpr U64 kRateCodeMask = 0x7F;
constexpr F64 kRateCodeUnit = 384000.0;
constexpr I64 kRateCodeBase = 16;
constexpr I64 kTimingMargin = 256;
constexpr I64 kMinimumTimingShift = 128;
constexpr I64 kMaximumTimingShift = 384;
constexpr U64 kRefinementTail = 512;
constexpr F64 kMinimumCyclicPrefixMetric = 0.5;
constexpr F64 kTinyPower = 1e-30;
constexpr U64 kBasicModes = 5;
constexpr U64 kStableFrames = 3;

struct PreambleStructure {
    U64 fftSize;
    U64 guardInterval;
    U64 pilotSpacing;
};

constexpr std::array<PreambleStructure, 32> kPreambleStructures = {{
    {8192, 192, 16},   {8192, 384, 8},    {8192, 512, 6},    {8192, 768, 4},    {8192, 1024, 3},
    {8192, 1536, 4},   {8192, 2048, 3},   {16384, 192, 32},  {16384, 384, 16},  {16384, 512, 12},
    {16384, 768, 8},   {16384, 1024, 6},  {16384, 1536, 4},  {16384, 2048, 3},  {16384, 2432, 3},
    {16384, 3072, 4},  {16384, 3648, 4},  {16384, 4096, 3},  {32768, 192, 32},  {32768, 384, 32},
    {32768, 512, 24},  {32768, 768, 16},  {32768, 1024, 12}, {32768, 1536, 8},  {32768, 2048, 6},
    {32768, 2432, 6},  {32768, 3072, 8},  {32768, 3072, 3},  {32768, 3648, 8},  {32768, 3648, 3},
    {32768, 4096, 3},  {32768, 4864, 3},
}};

U64 WrapIndex(const I64 index, const U64 size) {
    const I64 length = static_cast<I64>(size);
    return static_cast<U64>(((index % length) + length) % length);
}

void Transform(std::vector<CF64>& data, const bool forward) {
    const pocketfft::shape_t shape = {data.size()};
    const pocketfft::stride_t stride = {static_cast<std::ptrdiff_t>(sizeof(CF64))};
    pocketfft::c2c(shape, stride, stride, {0}, forward, data.data(), data.data(), 1.0);
}

}  // namespace

struct Atsc3FrameSyncImplNativeCpu : public Atsc3FrameSyncImpl,
                                     public NativeCpuRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    U64 scaled(U64 samples) const;
    CF64 sampleAt(U64 position) const;
    void buildReferences();
    void appendSamples(const CF32* data, U64 count);
    bool searchBootstrap(U64 position);
    bool decodeBootstrap(U64 start, F64 fractionalOffset, F64& totalOffset);
    bool readSignaling(U64 start, F64 offset);
    std::optional<Parser::Map> publishPreamble();
    Result notifyLayout(const std::optional<Parser::Map>& layout);
    void loadBody(U64 start, F64 offset, std::vector<CF64>& body) const;
    bool refineTiming(F64 postStart, I64& timingShift, F64& residualOffset);

    U64 rateSteps = 0;
    I64 expectedRateCode = 0;
    U64 bootstrapFft = 0;
    U64 bootstrapCyclicPrefix = 0;
    U64 bootstrapSamples = 0;

    std::vector<CF32> samples;
    U64 bufferStart = 0;
    U64 bufferSize = 0;

    std::vector<CF64> cumulativeProduct;
    std::vector<F64> cumulativeEarly;
    std::vector<F64> cumulativeLate;
    std::vector<F64> metrics;
    std::array<std::vector<CF64>, kBootstrapSymbols> references;
    std::array<std::vector<CF64>, kBootstrapSymbols> channels;
    std::vector<CF64> body;
    std::vector<CF64> product;
    std::vector<CF64> shiftGrid;
    std::vector<CF64> refinement;
    std::array<I64, kCodebookValues> codebook = {};
    std::array<U64, kBootstrapSymbols - 1> fields = {};
    Parser::Map layoutCandidate;
    U64 layoutFrames = 0;
    Parser::Map layoutNotified;

    bool isLocked = false;
    F64 frameStart = 0.0;
    F64 bootstrapOffset = 0.0;
    U64 searchPosition = 0;
};

Result Atsc3FrameSyncImplNativeCpu::validate() {
    JST_CHECK(Atsc3FrameSyncImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& signalTensor = inputs().at("signal").tensor;
    if (signalTensor.validShape() && signalTensor.size() > 0 && signalTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC_NATIVE_CPU] Unsupported 'signal' data type: {}.", signalTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

U64 Atsc3FrameSyncImplNativeCpu::scaled(const U64 samples) const {
    return samples * rateSteps / kBootstrapRateSteps;
}

CF64 Atsc3FrameSyncImplNativeCpu::sampleAt(const U64 position) const {
    const CF32 value = samples[position - bufferStart];
    return {value.real(), value.imag()};
}

void Atsc3FrameSyncImplNativeCpu::buildReferences() {
    std::vector<CF64> sequence(kZcLength);
    for (U64 index = 0; index < kZcLength; ++index) {
        const F64 phase = -kPi * static_cast<F64>(kZcRoot * index * (index + 1)) / static_cast<F64>(kZcLength);
        sequence[index] = std::polar(1.0, phase);
    }

    std::vector<U8> chips(kBootstrapSymbols * kHalfCarriers);
    U32 state = kPnSeed;
    for (U8& chip : chips) {
        chip = static_cast<U8>(state & 1u);
        const U32 feedback = (state ^ (state >> 1) ^ (state >> 14) ^ (state >> 15)) & 1u;
        state = (state >> 1) | (feedback << 15);
    }

    for (U64 symbol = 0; symbol < kBootstrapSymbols; ++symbol) {
        references[symbol].assign(bootstrapFft, CF64{0.0, 0.0});
        const U8* symbolChips = chips.data() + symbol * kHalfCarriers;
        for (U64 carrier = 0; carrier < kHalfCarriers; ++carrier) {
            const F64 lower = 1.0 - 2.0 * symbolChips[carrier];
            const F64 upper = 1.0 - 2.0 * symbolChips[kHalfCarriers - 1 - carrier];
            references[symbol][bootstrapFft - kHalfCarriers + carrier] = sequence[carrier] * lower;
            references[symbol][1 + carrier] = sequence[kHalfCarriers + 1 + carrier] * upper;
        }
    }

    for (U64 value = 0; value < kCodebookValues; ++value) {
        std::array<U64, kCodebookBits> bits = {};
        bits[2] = 1;
        for (U64 bit = 3; bit < kCodebookBits; ++bit) {
            for (U64 tap = 0; tap < kCodebookBits - bit; ++tap) {
                bits[bit] ^= (value >> (kCodebookDataBits - 1 - tap)) & 1u;
            }
        }
        I64 shift = 0;
        for (U64 bit = 0; bit < kCodebookBits; ++bit) {
            shift |= static_cast<I64>(bits[bit] << bit);
        }
        codebook[value] = shift;
    }
}

Result Atsc3FrameSyncImplNativeCpu::create() {
    JST_CHECK(Atsc3FrameSyncImpl::create());

    rateSteps = static_cast<U64>(sampleRate) / kRateStep;
    expectedRateCode = static_cast<I64>(sampleRate / kRateCodeUnit) - kRateCodeBase;
    bootstrapFft = scaled(kBootstrapFftSize);
    bootstrapCyclicPrefix = scaled(kBootstrapCyclicPrefix);
    bootstrapSamples = scaled(kBootstrapSymbols * kBootstrapSymbolSamples);

    const U64 refinementSamples = guardInterval + fftSize + kRefinementTail;
    samples.assign(kSearchWindow + bootstrapSamples + frameSamples + refinementSamples + 2 * signal.size(),
                   CF32{0.0f, 0.0f});
    bufferStart = 0;
    bufferSize = 0;

    cumulativeProduct.resize(kSearchWindow + 1);
    cumulativeEarly.resize(kSearchWindow + 1);
    cumulativeLate.resize(kSearchWindow + 1);
    metrics.resize(kSearchWindow);
    body.resize(bootstrapFft);
    product.resize(bootstrapFft);
    shiftGrid.resize(kBootstrapFftSize);
    refinement.resize(refinementSamples);
    for (auto& channel : channels) {
        channel.resize(bootstrapFft);
    }
    buildReferences();

    isLocked = false;
    frameStart = 0.0;
    bootstrapOffset = 0.0;
    searchPosition = 0;

    return Result::SUCCESS;
}

void Atsc3FrameSyncImplNativeCpu::appendSamples(const CF32* data, const U64 count) {
    const U64 keepFrom = isLocked ? static_cast<U64>(std::max<F64>(std::floor(frameStart) - kTimingMargin, 0.0))
                                  : searchPosition;
    if (keepFrom > bufferStart) {
        const U64 dropped = std::min(keepFrom - bufferStart, bufferSize);
        std::copy(samples.begin() + static_cast<std::ptrdiff_t>(dropped),
                  samples.begin() + static_cast<std::ptrdiff_t>(bufferSize),
                  samples.begin());
        bufferStart += dropped;
        bufferSize -= dropped;
    }

    if (bufferSize + count > samples.size()) {
        bufferStart += bufferSize;
        bufferSize = 0;
        isLocked = false;
        searchPosition = bufferStart;
    }

    std::copy(data, data + count, samples.begin() + static_cast<std::ptrdiff_t>(bufferSize));
    bufferSize += count;
}

void Atsc3FrameSyncImplNativeCpu::loadBody(const U64 start, const F64 offset, std::vector<CF64>& destination) const {
    for (U64 index = 0; index < bootstrapFft; ++index) {
        const F64 phase = -2.0 * kPi * offset * static_cast<F64>(start + index) / sampleRate;
        destination[index] = sampleAt(start + index) * std::polar(1.0, phase);
    }
    Transform(destination, true);
}

bool Atsc3FrameSyncImplNativeCpu::decodeBootstrap(const U64 start, const F64 fractionalOffset, F64& totalOffset) {
    loadBody(start + scaled(kBodyOffsets[0]), fractionalOffset, body);

    F64 bestScore = -1.0;
    I64 integerOffset = 0;
    for (I64 candidate = -kMaximumIntegerOffset; candidate <= kMaximumIntegerOffset; ++candidate) {
        F64 activePower = 0.0;
        for (U64 bin = 0; bin < bootstrapFft; ++bin) {
            const CF64 value = body[WrapIndex(static_cast<I64>(bin) + candidate, bootstrapFft)];
            product[bin] = value * std::conj(references[0][bin]);
            if (std::abs(references[0][bin]) > 0.0) {
                activePower += std::norm(value);
            }
        }
        Transform(product, false);

        F64 peak = 0.0;
        for (const CF64& value : product) {
            peak = std::max(peak, std::abs(value));
        }
        const F64 score = peak / (std::sqrt(activePower / (2.0 * kHalfCarriers)) + kTinyPower);
        if (score > bestScore) {
            bestScore = score;
            integerOffset = candidate;
        }
    }

    const F64 carrierSpacing = sampleRate / static_cast<F64>(bootstrapFft);
    totalOffset = fractionalOffset + carrierSpacing * static_cast<F64>(integerOffset);
    return readSignaling(start, totalOffset);
}

bool Atsc3FrameSyncImplNativeCpu::readSignaling(const U64 start, const F64 offset) {
    for (U64 symbol = 0; symbol < kBootstrapSymbols; ++symbol) {
        loadBody(start + scaled(kBodyOffsets[symbol]), offset, channels[symbol]);
        for (U64 bin = 0; bin < bootstrapFft; ++bin) {
            channels[symbol][bin] *= std::conj(references[symbol][bin]);
        }
    }

    std::array<U64, kBootstrapSymbols - 1> decoded = {};
    std::array<CF64, kBootstrapSymbols - 1> peaks = {};
    I64 worstError = 0;
    for (U64 symbol = 1; symbol < kBootstrapSymbols; ++symbol) {
        std::fill(shiftGrid.begin(), shiftGrid.end(), CF64{0.0, 0.0});
        for (I64 carrier = -static_cast<I64>(kHalfCarriers); carrier <= static_cast<I64>(kHalfCarriers); ++carrier) {
            const U64 bin = WrapIndex(carrier, bootstrapFft);
            shiftGrid[WrapIndex(carrier, kBootstrapFftSize)] =
                channels[symbol][bin] * std::conj(channels[symbol - 1][bin]);
        }
        Transform(shiftGrid, false);

        const auto peak = std::max_element(shiftGrid.begin(), shiftGrid.end(),
                                           [](const CF64& a, const CF64& b) { return std::abs(a) < std::abs(b); });
        const U64 peakIndex = static_cast<U64>(peak - shiftGrid.begin());
        const I64 rawShift = static_cast<I64>((kBootstrapFftSize - peakIndex) % kBootstrapFftSize);

        I64 bestError = static_cast<I64>(kBootstrapFftSize);
        for (U64 value = 0; value < kCodebookValues; ++value) {
            const I64 half = static_cast<I64>(kBootstrapFftSize / 2);
            const I64 error = static_cast<I64>(WrapIndex(rawShift - codebook[value] + half, kBootstrapFftSize)) - half;
            if (std::abs(error) < std::abs(bestError)) {
                bestError = error;
                decoded[symbol - 1] = value;
            }
        }
        worstError = std::max(worstError, std::abs(bestError));
        peaks[symbol - 1] = *peak;
    }

    const F64 terminationError = std::abs(kPi - std::abs(std::arg(peaks[2] * std::conj(peaks[1]))));
    const I64 rateCode = static_cast<I64>(decoded[1] & kRateCodeMask);
    if (worstError > kMaximumShiftError || terminationError > kMaximumTerminationError ||
        rateCode != expectedRateCode) {
        return false;
    }

    fields = decoded;
    return true;
}

std::optional<Parser::Map> Atsc3FrameSyncImplNativeCpu::publishPreamble() {
    const U64 structure = fields[2];
    if (structure >= kPreambleStructures.size() * kBasicModes) {
        preambleFftSize.publish(0);
        preambleGuardInterval.publish(0);
        preamblePilotSpacing.publish(0);
        l1BasicMode.publish(0);
        return std::nullopt;
    }

    const PreambleStructure& preamble = kPreambleStructures[structure / kBasicModes];
    const U64 mode = structure % kBasicModes + 1;
    preambleFftSize.publish(preamble.fftSize);
    preambleGuardInterval.publish(preamble.guardInterval);
    preamblePilotSpacing.publish(preamble.pilotSpacing);
    l1BasicMode.publish(mode);

    return Parser::Map{
        {"preambleFftSize", preamble.fftSize},
        {"preambleGuardInterval", preamble.guardInterval},
        {"preamblePilotSpacing", preamble.pilotSpacing},
        {"l1BasicMode", mode},
    };
}

bool Atsc3FrameSyncImplNativeCpu::searchBootstrap(const U64 position) {
    const U64 pairs = kSearchWindow - bootstrapFft;
    cumulativeProduct[0] = {0.0, 0.0};
    cumulativeEarly[0] = 0.0;
    cumulativeLate[0] = 0.0;
    const auto finiteSample = [this](const U64 index) {
        const CF64 value = sampleAt(index);
        return (std::isfinite(value.real()) && std::isfinite(value.imag())) ? value : CF64{0.0, 0.0};
    };
    for (U64 index = 0; index < pairs; ++index) {
        const CF64 early = finiteSample(position + index);
        const CF64 late = finiteSample(position + index + bootstrapFft);
        cumulativeProduct[index + 1] = cumulativeProduct[index] + std::conj(early) * late;
        cumulativeEarly[index + 1] = cumulativeEarly[index] + std::norm(early);
        cumulativeLate[index + 1] = cumulativeLate[index] + std::norm(late);
    }

    const U64 metricCount = pairs - bootstrapCyclicPrefix + 1;
    for (U64 index = 0; index < metricCount; ++index) {
        const U64 end = index + bootstrapCyclicPrefix;
        const CF64 correlation = cumulativeProduct[end] - cumulativeProduct[index];
        const F64 energy = (cumulativeEarly[end] - cumulativeEarly[index]) * (cumulativeLate[end] - cumulativeLate[index]);
        metrics[index] = std::norm(correlation) / (energy + kTinyPower);
    }

    const U64 lastOffset = scaled(kCyclicPrefixOffsets.back());
    const auto score = [&](const U64 index) {
        F64 sum = 0.0;
        for (const U64 offset : kCyclicPrefixOffsets) {
            sum += metrics[index + scaled(offset)];
        }
        return sum / static_cast<F64>(kCyclicPrefixOffsets.size());
    };

    U64 searchFrom = 0;
    for (U64 attempt = 0; attempt < kMaximumCandidates; ++attempt) {
        U64 firstCrossing = metricCount;
        for (U64 index = searchFrom; index + lastOffset < metricCount; ++index) {
            if (score(index) >= kMinimumBootstrapMetric) {
                firstCrossing = index;
                break;
            }
        }
        if (firstCrossing == metricCount) {
            return false;
        }

        U64 bestStart = firstCrossing;
        F64 bestScore = score(firstCrossing);
        for (U64 index = firstCrossing; index < firstCrossing + bootstrapCyclicPrefix && index + lastOffset < metricCount;
             ++index) {
            const F64 candidate = score(index);
            if (candidate > bestScore) {
                bestScore = candidate;
                bestStart = index;
            }
        }

        if (bestStart + bootstrapSamples > kSearchWindow) {
            return false;
        }

        CF64 sum = {0.0, 0.0};
        for (const U64 offset : kCyclicPrefixOffsets) {
            const U64 first = bestStart + scaled(offset);
            const CF64 correlation = cumulativeProduct[first + bootstrapCyclicPrefix] - cumulativeProduct[first];
            sum += correlation / std::max(std::abs(correlation), kTinyPower);
        }
        const F64 fractionalOffset = std::arg(sum) * sampleRate / (2.0 * kPi * static_cast<F64>(bootstrapFft));

        F64 totalOffset = 0.0;
        if (decodeBootstrap(position + bestStart, fractionalOffset, totalOffset)) {
            frameStart = static_cast<F64>(position + bestStart);
            bootstrapOffset = totalOffset;
            return true;
        }
        searchFrom = bestStart + bootstrapCyclicPrefix;
    }

    return false;
}

Result Atsc3FrameSyncImplNativeCpu::notifyLayout(const std::optional<Parser::Map>& layout) {
    if (!layout) {
        layoutCandidate.clear();
        layoutFrames = 0;
        return Result::SUCCESS;
    }

    layoutFrames = (*layout == layoutCandidate) ? layoutFrames + 1 : 1;
    layoutCandidate = *layout;
    if (layoutFrames < kStableFrames || layoutCandidate == layoutNotified) {
        return Result::SUCCESS;
    }

    for (const auto& [key, value] : layoutCandidate) {
        JST_CHECK(notifyBlock(key, value));
    }
    layoutNotified = layoutCandidate;

    return Result::SUCCESS;
}

bool Atsc3FrameSyncImplNativeCpu::refineTiming(const F64 postStart, I64& timingShift, F64& residualOffset) {
    const U64 first = static_cast<U64>(std::floor(postStart)) - kTimingMargin;
    for (U64 index = 0; index < refinement.size(); ++index) {
        const F64 phase = -2.0 * kPi * bootstrapOffset * static_cast<F64>(first + index) / sampleRate;
        const CF64 value = sampleAt(first + index);
        const bool finite = std::isfinite(value.real()) && std::isfinite(value.imag());
        refinement[index] = (finite ? value : CF64{0.0, 0.0}) * std::polar(1.0, phase);
    }

    CF64 correlation = {0.0, 0.0};
    F64 earlyEnergy = 0.0;
    F64 lateEnergy = 0.0;
    for (U64 index = kMinimumTimingShift; index < kMinimumTimingShift + guardInterval; ++index) {
        correlation += std::conj(refinement[index]) * refinement[index + fftSize];
        earlyEnergy += std::norm(refinement[index]);
        lateEnergy += std::norm(refinement[index + fftSize]);
    }

    F64 bestMetric = -1.0;
    I64 bestShift = kMinimumTimingShift;
    CF64 bestCorrelation = correlation;
    for (I64 shift = kMinimumTimingShift; shift <= kMaximumTimingShift; ++shift) {
        const F64 metric = std::norm(correlation) / (earlyEnergy * lateEnergy + kTinyPower);
        if (metric > bestMetric) {
            bestMetric = metric;
            bestShift = shift;
            bestCorrelation = correlation;
        }
        if (shift == kMaximumTimingShift) {
            break;
        }

        const U64 leaving = static_cast<U64>(shift);
        const U64 entering = leaving + guardInterval;
        correlation += std::conj(refinement[entering]) * refinement[entering + fftSize] -
                       std::conj(refinement[leaving]) * refinement[leaving + fftSize];
        earlyEnergy += std::norm(refinement[entering]) - std::norm(refinement[leaving]);
        lateEnergy += std::norm(refinement[entering + fftSize]) - std::norm(refinement[leaving + fftSize]);
    }

    if (bestMetric < kMinimumCyclicPrefixMetric) {
        return false;
    }

    timingShift = bestShift - kTimingMargin;
    residualOffset = std::arg(bestCorrelation) * sampleRate / (2.0 * kPi * static_cast<F64>(fftSize));

    return true;
}

Result Atsc3FrameSyncImplNativeCpu::computeSubmit() {
    appendSamples(signal.data<CF32>(), signal.size());
    const U64 bufferEnd = bufferStart + bufferSize;

    while (!isLocked && bufferEnd >= searchPosition + kSearchWindow) {
        if (searchBootstrap(searchPosition)) {
            isLocked = true;
            break;
        }
        searchPosition += kSearchWindow - bootstrapSamples;
    }

    if (!isLocked) {
        locked.publish(false);
        return Result::SKIP;
    }

    const F64 postStart = frameStart + static_cast<F64>(bootstrapSamples);
    const U64 refinementEnd = static_cast<U64>(std::floor(postStart)) - kTimingMargin + refinement.size();
    const U64 frameEnd = static_cast<U64>(std::floor(postStart)) + kMaximumTimingShift + frameSamples;
    if (bufferEnd < std::max(refinementEnd, frameEnd)) {
        return Result::SKIP;
    }

    std::optional<Parser::Map> layout;
    if (readSignaling(static_cast<U64>(std::floor(frameStart)), bootstrapOffset)) {
        layout = publishPreamble();
    }
    JST_CHECK(notifyLayout(layout));

    I64 timingShift = 0;
    F64 residualOffset = 0.0;
    if (!refineTiming(postStart, timingShift, residualOffset)) {
        isLocked = false;
        searchPosition = static_cast<U64>(std::floor(frameStart)) + bootstrapSamples;
        locked.publish(false);
        return Result::SKIP;
    }

    const F64 correctedStart = frameStart + static_cast<F64>(timingShift);
    const U64 first = static_cast<U64>(std::floor(correctedStart + static_cast<F64>(bootstrapSamples)));
    std::copy(samples.begin() + static_cast<std::ptrdiff_t>(first - bufferStart),
              samples.begin() + static_cast<std::ptrdiff_t>(first - bufferStart + frameSamples),
              frame.data<CF32>());

    bootstrapOffset += residualOffset;
    const F64 totalOffset = bootstrapOffset;
    frameState->phaseIncrement.store(-2.0 * kPi * totalOffset / sampleRate, std::memory_order_relaxed);
    locked.publish(true);
    carrierOffset.publish(static_cast<F32>(totalOffset));

    frameStart = correctedStart + static_cast<F64>(bootstrapSamples + frameSamples);

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(Atsc3FrameSyncImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
