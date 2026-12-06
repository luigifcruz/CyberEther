#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kEncoders = 12;
constexpr U64 kStates = 8;
constexpr U64 kInputs = 4;
constexpr U64 kTracebackDepth = 16;
constexpr U64 kSyncSymbols = 4;
constexpr U64 kDataSymbols = 828;
constexpr U64 kDecoderDelay = kDataSymbols - (kTracebackDepth - 1);
constexpr U64 kEncoderShift = 4;
constexpr U64 kBitsPerDibit = 2;
constexpr U64 kDibitsPerByte = 4;
constexpr U64 kShiftBits = 3;
constexpr U64 kShiftMask = (1u << kShiftBits) - 1;
constexpr U8 kDibitMask = 0x03;
constexpr I64 kFieldSegments = 312;
constexpr F32 kInfiniteMetric = 1e30f;
constexpr F32 kSymbolLimit = 16.0f;

constexpr std::array<U8, kStates * kInputs> kNextState = {
    0, 1, 4, 5, 2, 3, 6, 7, 1, 0, 5, 4, 3, 2, 7, 6,
    4, 5, 0, 1, 6, 7, 2, 3, 5, 4, 1, 0, 7, 6, 3, 2,
};

constexpr std::array<U8, kStates * kInputs> kOutputSymbol = {
    0, 2, 4, 6, 1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7,
    4, 6, 0, 2, 5, 7, 1, 3, 4, 6, 0, 2, 5, 7, 1, 3,
};

F32 SymbolLevel(const U8 symbol) {
    return static_cast<F32>(2 * static_cast<I32>(symbol) - 7);
}

struct SymbolMap {
    std::array<std::array<U16, kDataSymbols>, kEncoders> symbols = {};
    std::array<std::array<U16, kDataSymbols>, kEncoders> dibits = {};
};

SymbolMap BuildSymbolMap(const U64 groupBytes) {
    SymbolMap map;
    std::array<U64, kEncoders> encoderBytes = {};
    std::array<U64, kEncoders> encoderCounts = {};
    U64 encoder = kEncoders - kEncoderShift;
    bool skipShift = false;
    U64 symbolPosition = 0;
    U64 nextSegment = 0;

    for (U64 chunk = 0; chunk < groupBytes; chunk += kEncoders) {
        if (symbolPosition >= nextSegment) {
            encoder = (encoder + kEncoderShift) % kEncoders;
            skipShift = true;
        }
        for (U64 index = 0; index < kEncoders; ++index) {
            encoderBytes[encoder] = chunk + index;
            encoder = (encoder + 1) % kEncoders;
        }

        for (U64 dibit = 0; dibit < kDibitsPerByte; ++dibit) {
            const U64 shift = (kDibitsPerByte - 1 - dibit) * kBitsPerDibit;
            if (symbolPosition >= nextSegment) {
                symbolPosition += kSyncSymbols;
                nextSegment = symbolPosition + kDataSymbols;
                if (!skipShift) {
                    encoder = (encoder + kEncoderShift) % kEncoders;
                }
                skipShift = false;
            }
            for (U64 index = 0; index < kEncoders; ++index) {
                const U64 slot = encoderCounts[encoder]++;
                map.symbols[encoder][slot] = static_cast<U16>(symbolPosition++);
                map.dibits[encoder][slot] = static_cast<U16>((encoderBytes[encoder] << kShiftBits) | shift);
                encoder = (encoder + 1) % kEncoders;
            }
        }
    }

    return map;
}

class TrellisViterbi {
 public:
    void reset() {
        metrics.fill(0.0f);
        position = 0;
    }

    U8 decode(const F32 sample) {
        const F32 symbol = std::isfinite(sample) ? std::clamp(sample, -kSymbolLimit, kSymbolLimit) : 0.0f;
        std::array<F32, kStates> next;
        next.fill(kInfiniteMetric);
        for (U64 state = 0; state < kStates; ++state) {
            for (U64 input = 0; input < kInputs; ++input) {
                const U64 branch = state * kInputs + input;
                const U8 nextState = kNextState[branch];
                const F32 distance = symbol - SymbolLevel(kOutputSymbol[branch]);
                const F32 metric = metrics[state] + distance * distance;
                if (metric < next[nextState]) {
                    next[nextState] = metric;
                    previousStates[position][nextState] = static_cast<U8>(state);
                    inputs[position][nextState] = static_cast<U8>(input);
                }
            }
        }

        const auto best = std::min_element(next.begin(), next.end());
        const F32 bestMetric = *best;
        for (U64 state = 0; state < kStates; ++state) {
            metrics[state] = next[state] - bestMetric;
        }

        U64 state = static_cast<U64>(best - next.begin());
        U64 step = position;
        U8 decoded = 0;
        for (U64 depth = 0; depth < kTracebackDepth; ++depth) {
            decoded = inputs[step][state];
            state = previousStates[step][state];
            step = (step + kTracebackDepth - 1) % kTracebackDepth;
        }
        position = (position + 1) % kTracebackDepth;

        return decoded;
    }

 private:
    std::array<F32, kStates> metrics = {};
    std::array<std::array<U8, kStates>, kTracebackDepth> previousStates = {};
    std::array<std::array<U8, kStates>, kTracebackDepth> inputs = {};
    U64 position = 0;
};

}  // namespace

struct Atsc1TrellisDecoderImplNativeCpu : public Atsc1TrellisDecoderImpl,
                                          public NativeCpuRuntimeContext,
                                          public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    void restartGroups();
    void decodeGroup(U64& emitted, I64& firstFieldPacket);

    SymbolMap symbolMap;
    std::array<TrellisViterbi, kEncoders> decoders;
    std::vector<U8> decoderDelays;
    std::array<U64, kEncoders> delayHeads = {};
    std::vector<F32> groupSymbols;
    std::vector<U8> groupBytes;
    std::array<I64, kGroupSegments> groupPositions = {};
    std::array<I64, kGroupSegments> pendingPositions = {};
    U64 groupFill = 0;
    bool primed = false;
    I64 fieldPosition = -1;
};

Result Atsc1TrellisDecoderImplNativeCpu::validate() {
    JST_CHECK(Atsc1TrellisDecoderImpl::validate());

    if (!inputs().contains("segments")) {
        return Result::SUCCESS;
    }

    const Tensor& segmentsTensor = inputs().at("segments").tensor;
    if (segmentsTensor.validShape() && segmentsTensor.size() > 0 && segmentsTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_ATSC1_TRELLIS_DECODER_NATIVE_CPU] Unsupported 'segments' data type: {}.",
                  segmentsTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result Atsc1TrellisDecoderImplNativeCpu::create() {
    JST_CHECK(Atsc1TrellisDecoderImpl::create());

    symbolMap = BuildSymbolMap(kGroupSegments * kCodewordBytes);
    decoderDelays.assign(kEncoders * kDecoderDelay, 0);
    groupSymbols.assign(kGroupSegments * kSegmentSymbols, 0.0f);
    groupBytes.assign(kGroupSegments * kCodewordBytes, 0);
    fieldPosition = -1;
    restartGroups();

    std::fill(codewords.data<U8>(), codewords.data<U8>() + codewords.size(), U8{0});

    return Result::SUCCESS;
}

void Atsc1TrellisDecoderImplNativeCpu::restartGroups() {
    std::fill(decoderDelays.begin(), decoderDelays.end(), U8{0});
    delayHeads.fill(0);
    for (auto& decoder : decoders) {
        decoder.reset();
    }
    groupFill = 0;
    primed = false;
}

void Atsc1TrellisDecoderImplNativeCpu::decodeGroup(U64& emitted, I64& firstFieldPacket) {
    std::fill(groupBytes.begin(), groupBytes.end(), U8{0});
    for (U64 encoder = 0; encoder < kEncoders; ++encoder) {
        U8* delay = decoderDelays.data() + encoder * kDecoderDelay;
        U64& head = delayHeads[encoder];
        for (U64 slot = 0; slot < kDataSymbols; ++slot) {
            const U8 decoded = decoders[encoder].decode(groupSymbols[symbolMap.symbols[encoder][slot]]);
            const U8 delayed = delay[head];
            delay[head] = decoded;
            head = (head + 1) % kDecoderDelay;

            const U16 target = symbolMap.dibits[encoder][slot];
            const U64 shift = target & kShiftMask;
            U8& byte = groupBytes[target >> kShiftBits];
            byte = static_cast<U8>((byte & ~(kDibitMask << shift)) | ((delayed & kDibitMask) << shift));
        }
    }

    if (!primed) {
        primed = true;
        pendingPositions = groupPositions;
        return;
    }

    U8* rows = codewords.data<U8>();
    for (U64 segment = 0; segment < kGroupSegments; ++segment) {
        std::copy(groupBytes.begin() + static_cast<std::ptrdiff_t>(segment * kCodewordBytes),
                  groupBytes.begin() + static_cast<std::ptrdiff_t>((segment + 1) * kCodewordBytes),
                  rows + emitted * kCodewordBytes);
        if (pendingPositions[segment] == 0 && firstFieldPacket < 0) {
            firstFieldPacket = static_cast<I64>(emitted);
        }
        ++emitted;
    }
    pendingPositions = groupPositions;
}

Result Atsc1TrellisDecoderImplNativeCpu::computeSubmit() {
    U64 segmentCount = 0;
    I64 firstFieldSegment = -1;
    JST_CHECK(readSegmentAttributes(segmentCount, firstFieldSegment));

    const F32* rows = segments.data<F32>();
    U64 emitted = 0;
    I64 firstFieldPacket = -1;
    for (U64 row = 0; row < segmentCount; ++row) {
        if (static_cast<I64>(row) == firstFieldSegment) {
            if (groupFill > 0 || fieldPosition != 0) {
                restartGroups();
            }
            fieldPosition = 0;
        }
        if (fieldPosition < 0) {
            continue;
        }

        std::copy(rows + row * kSegmentSymbols, rows + (row + 1) * kSegmentSymbols,
                  groupSymbols.begin() + static_cast<std::ptrdiff_t>(groupFill * kSegmentSymbols));
        groupPositions[groupFill] = fieldPosition;
        fieldPosition = (fieldPosition + 1) % kFieldSegments;

        if (++groupFill == kGroupSegments) {
            decodeGroup(emitted, firstFieldPacket);
            groupFill = 0;
        }
    }

    packetState->packetCount.store(emitted, std::memory_order_relaxed);
    packetState->firstFieldPacket.store(firstFieldPacket, std::memory_order_relaxed);

    return (emitted > 0) ? Result::SUCCESS : Result::SKIP;
}

JST_REGISTER_MODULE(Atsc1TrellisDecoderImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
