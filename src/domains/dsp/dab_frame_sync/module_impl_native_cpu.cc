#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <numbers>
#include <vector>

#include <pocketfft_hdronly.h>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr F64 kPi = std::numbers::pi;
constexpr I64 kLowestCarrier = -768;
constexpr I64 kHighestCarrier = 768;
constexpr U64 kBlockCarriers = 32;
constexpr I64 kMaximumCarrierShift = 32;
constexpr F64 kMaximumNullRatio = 0.5;
constexpr F64 kMinimumPeakRatio = 15.0;
constexpr F64 kEarliestPathRatio = 0.1;
constexpr I64 kTimingMargin = 256;
constexpr U64 kMaximumMisses = 3;
constexpr F64 kTinyPower = 1e-30;

constexpr std::array<std::array<U8, kBlockCarriers>, 4> kPhaseCodes = {{
    {0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 2, 2, 1, 1, 0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 2, 2, 1, 1},
    {0, 3, 2, 3, 0, 1, 3, 0, 2, 1, 2, 3, 2, 3, 3, 0, 0, 3, 2, 3, 0, 1, 3, 0, 2, 1, 2, 3, 2, 3, 3, 0},
    {0, 0, 0, 2, 0, 2, 1, 3, 2, 2, 0, 2, 2, 0, 1, 3, 0, 0, 0, 2, 0, 2, 1, 3, 2, 2, 0, 2, 2, 0, 1, 3},
    {0, 1, 2, 1, 0, 3, 3, 2, 2, 3, 2, 1, 2, 1, 3, 2, 0, 1, 2, 1, 0, 3, 3, 2, 2, 3, 2, 1, 2, 1, 3, 2},
}};

struct PrsBlock {
    I64 firstCarrier;
    U8 code;
    U8 offset;
};

constexpr std::array<PrsBlock, 48> kPrsBlocks = {{
    {-768, 0, 1}, {-736, 1, 2}, {-704, 2, 0}, {-672, 3, 1}, {-640, 0, 3}, {-608, 1, 2},
    {-576, 2, 2}, {-544, 3, 3}, {-512, 0, 2}, {-480, 1, 1}, {-448, 2, 2}, {-416, 3, 3},
    {-384, 0, 1}, {-352, 1, 2}, {-320, 2, 3}, {-288, 3, 3}, {-256, 0, 2}, {-224, 1, 2},
    {-192, 2, 2}, {-160, 3, 1}, {-128, 0, 1}, {-96, 1, 3}, {-64, 2, 1}, {-32, 3, 2},
    {1, 0, 3}, {33, 3, 1}, {65, 2, 1}, {97, 1, 1}, {129, 0, 2}, {161, 3, 2},
    {193, 2, 1}, {225, 1, 0}, {257, 0, 2}, {289, 3, 2}, {321, 2, 3}, {353, 1, 3},
    {385, 0, 0}, {417, 3, 2}, {449, 2, 1}, {481, 1, 3}, {513, 0, 3}, {545, 3, 3},
    {577, 2, 3}, {609, 1, 0}, {641, 0, 3}, {673, 3, 0}, {705, 2, 1}, {737, 1, 1},
}};

F64 FinitePower(const CF32 value) {
    const F64 power = std::norm(value);
    return std::isfinite(power) ? power : 0.0;
}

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

struct DabFrameSyncImplNativeCpu : public DabFrameSyncImpl,
                                   public NativeCpuRuntimeContext,
                                   public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    static constexpr U64 kAcquireSamples = kTransmissionSamples + kNullSamples + kFrameSamples + kTimingMargin;

    void appendSamples(const CF32* data, U64 count);
    F64 fineIncrement(U64 start) const;
    bool alignReference(U64 start, F64 increment, I64& carrierShift, I64& timing);
    bool acquire();

    std::vector<CF32> samples;
    U64 bufferStart = 0;
    U64 bufferSize = 0;

    std::vector<CF64> reference;
    std::vector<CF64> spectrum;
    std::vector<CF64> impulse;

    bool isLocked = false;
    U64 frameStart = 0;
    U64 searchPosition = 0;
    U64 misses = 0;
    I64 lockedShift = 0;
    F64 lockedIncrement = 0.0;
};

Result DabFrameSyncImplNativeCpu::validate() {
    JST_CHECK(DabFrameSyncImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& signalTensor = inputs().at("signal").tensor;
    if (signalTensor.validShape() && signalTensor.size() > 0 && signalTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_DAB_FRAME_SYNC_NATIVE_CPU] Unsupported 'signal' data type: {}.", signalTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DabFrameSyncImplNativeCpu::create() {
    JST_CHECK(DabFrameSyncImpl::create());

    samples.assign(kAcquireSamples + kTransmissionSamples + 2 * signal.size(), CF32{0.0f, 0.0f});
    bufferStart = 0;
    bufferSize = 0;

    reference.assign(kFftSize, CF64{0.0, 0.0});
    for (const auto& block : kPrsBlocks) {
        for (U64 carrier = 0; carrier < kBlockCarriers; ++carrier) {
            const U64 quadrant = (kPhaseCodes[block.code][carrier] + block.offset) % 4;
            reference[WrapIndex(block.firstCarrier + static_cast<I64>(carrier), kFftSize)] =
                std::polar(1.0, kPi / 2.0 * static_cast<F64>(quadrant));
        }
    }
    spectrum.resize(kFftSize);
    impulse.resize(kFftSize);

    isLocked = false;
    frameStart = 0;
    searchPosition = 0;
    misses = 0;
    lockedShift = 0;
    lockedIncrement = 0.0;

    return Result::SUCCESS;
}

void DabFrameSyncImplNativeCpu::appendSamples(const CF32* data, const U64 count) {
    const U64 keepFrom = isLocked ? frameStart - std::min<U64>(frameStart, kTimingMargin) : searchPosition;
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

F64 DabFrameSyncImplNativeCpu::fineIncrement(const U64 start) const {
    CF64 correlation{0.0, 0.0};
    for (U64 symbol = 0; symbol < kSymbols; ++symbol) {
        const CF32* prefix = samples.data() + (start - bufferStart) + symbol * kSymbolSamples;
        for (U64 index = 0; index < kGuardInterval; ++index) {
            const CF32 early = prefix[index];
            const CF32 late = prefix[index + kFftSize];
            const CF64 product = CF64{early.real(), early.imag()} * std::conj(CF64{late.real(), late.imag()});
            if (std::isfinite(product.real()) && std::isfinite(product.imag())) {
                correlation += product;
            }
        }
    }

    return std::arg(correlation) / static_cast<F64>(kFftSize);
}

bool DabFrameSyncImplNativeCpu::alignReference(const U64 start, const F64 increment, I64& carrierShift, I64& timing) {
    const CF32* body = samples.data() + (start - bufferStart) + kGuardInterval;
    for (U64 index = 0; index < kFftSize; ++index) {
        spectrum[index] = CF64{body[index].real(), body[index].imag()} * std::polar(1.0, increment * static_cast<F64>(index));
    }
    Transform(spectrum, true);

    F64 bestScore = -1.0;
    for (I64 shift = -kMaximumCarrierShift; shift <= kMaximumCarrierShift; ++shift) {
        CF64 correlation{0.0, 0.0};
        for (I64 carrier = kLowestCarrier + 1; carrier <= kHighestCarrier; ++carrier) {
            if (carrier == 0 || carrier == 1) {
                continue;
            }
            const CF64 received = spectrum[WrapIndex(carrier + shift, kFftSize)] *
                                  std::conj(spectrum[WrapIndex(carrier - 1 + shift, kFftSize)]);
            const CF64 expected = reference[WrapIndex(carrier, kFftSize)] *
                                  std::conj(reference[WrapIndex(carrier - 1, kFftSize)]);
            correlation += received * std::conj(expected);
        }
        if (std::abs(correlation) > bestScore) {
            bestScore = std::abs(correlation);
            carrierShift = shift;
        }
    }

    for (U64 index = 0; index < kFftSize; ++index) {
        impulse[index] = spectrum[WrapIndex(static_cast<I64>(index) + carrierShift, kFftSize)] * std::conj(reference[index]);
    }
    Transform(impulse, false);

    F64 peak = 0.0;
    F64 total = 0.0;
    U64 peakIndex = 0;
    for (U64 index = 0; index < kFftSize; ++index) {
        const F64 power = std::norm(impulse[index]);
        total += power;
        if (power > peak) {
            peak = power;
            peakIndex = index;
        }
    }
    const F64 floor = kMinimumPeakRatio * (total / static_cast<F64>(kFftSize) + kTinyPower);
    const F64 pathThreshold = std::max(kEarliestPathRatio * peak, floor);
    U64 earliestIndex = peakIndex;
    for (U64 back = kGuardInterval; back > 0; --back) {
        const U64 index = WrapIndex(static_cast<I64>(peakIndex) - static_cast<I64>(back), kFftSize);
        if (std::norm(impulse[index]) >= pathThreshold) {
            earliestIndex = index;
            break;
        }
    }
    timing = (earliestIndex <= kFftSize / 2) ? static_cast<I64>(earliestIndex)
                                             : static_cast<I64>(earliestIndex) - static_cast<I64>(kFftSize);

    return peak > floor;
}

bool DabFrameSyncImplNativeCpu::acquire() {
    const CF32* window = samples.data() + (searchPosition - bufferStart);
    F64 energy = 0.0;
    for (U64 index = 0; index < kNullSamples; ++index) {
        energy += FinitePower(window[index]);
    }

    F64 lowest = energy;
    F64 total = energy;
    U64 nullStart = 0;
    for (U64 index = 1; index < kTransmissionSamples; ++index) {
        energy += FinitePower(window[index + kNullSamples - 1]) - FinitePower(window[index - 1]);
        total += energy;
        if (energy < lowest) {
            lowest = energy;
            nullStart = index;
        }
    }

    const F64 mean = total / static_cast<F64>(kTransmissionSamples);
    if (mean <= kTinyPower || lowest > kMaximumNullRatio * mean) {
        searchPosition += kTransmissionSamples;
        return false;
    }

    const U64 estimate = searchPosition + nullStart + kNullSamples;
    I64 carrierShift = 0;
    I64 timing = 0;
    const F64 fine = fineIncrement(estimate);
    if (!alignReference(estimate, fine, carrierShift, timing) ||
        static_cast<I64>(estimate) + timing < static_cast<I64>(searchPosition)) {
        searchPosition += kTransmissionSamples / 2;
        return false;
    }

    frameStart = static_cast<U64>(static_cast<I64>(estimate) + timing);
    lockedShift = carrierShift;
    lockedIncrement = fine - 2.0 * kPi * static_cast<F64>(lockedShift) / static_cast<F64>(kFftSize);
    misses = 0;
    isLocked = true;

    return true;
}

Result DabFrameSyncImplNativeCpu::computeSubmit() {
    appendSamples(signal.data<CF32>(), signal.size());
    const U64 bufferEnd = bufferStart + bufferSize;

    while (!isLocked && bufferEnd >= searchPosition + kAcquireSamples) {
        acquire();
    }

    if (!isLocked) {
        locked.publish(false);
        return Result::SKIP;
    }

    if (bufferEnd < frameStart + kFrameSamples + kTimingMargin) {
        return Result::SKIP;
    }

    I64 carrierShift = lockedShift;
    I64 timing = 0;
    const F64 fine = fineIncrement(frameStart);
    const bool aligned = alignReference(frameStart, fine, carrierShift, timing) &&
                         std::abs(timing) <= kTimingMargin;
    if (aligned) {
        misses = 0;
        lockedShift = carrierShift;
        lockedIncrement = fine - 2.0 * kPi * static_cast<F64>(lockedShift) / static_cast<F64>(kFftSize);
    } else if (++misses >= kMaximumMisses) {
        isLocked = false;
        searchPosition = frameStart;
        locked.publish(false);
        return Result::SKIP;
    } else {
        timing = 0;
    }

    const U64 start = static_cast<U64>(static_cast<I64>(frameStart) + timing);
    const F64 increment = lockedIncrement;
    std::copy_n(samples.begin() + static_cast<std::ptrdiff_t>(start - bufferStart), kFrameSamples, frame.data<CF32>());

    frameState->phaseIncrement.store(increment, std::memory_order_relaxed);
    locked.publish(true);
    carrierOffset.publish(static_cast<F32>(-increment * kSampleRate / (2.0 * kPi)));

    frameStart = start + kTransmissionSamples;

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(DabFrameSyncImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
