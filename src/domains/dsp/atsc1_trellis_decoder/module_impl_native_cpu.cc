#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kEncoders = 12;
constexpr U64 kLanes = 4;
constexpr U64 kBatches = kEncoders / kLanes;
constexpr U64 kStates = 8;
constexpr U64 kHalfStates = kStates / 2;
constexpr U64 kLookaheadSymbols = 32;
constexpr U64 kSyncSymbols = 4;
constexpr U64 kDataSymbols = 828;
constexpr U32 kStateMask = kStates - 1;
constexpr U64 kSurvivorPatterns = 1ull << (kStates + kHalfStates);
constexpr U32 kTracebackValueShift = 3;
constexpr U64 kEncoderShift = 4;
constexpr U64 kDibitsPerByte = 4;
constexpr U64 kBytesPerEncoder = kDataSymbols / kDibitsPerByte;
constexpr I64 kFieldSegments = 312;
constexpr F32 kSymbolLimit = 16.0f;
constexpr F32 kMetricScale = 64.0f;
constexpr I32 kMetricOffset1 = 32;
constexpr I32 kMetricOffset3 = 288;
constexpr I32 kMetricOffset5 = 800;
constexpr I32 kMetricOffset7 = 1568;

struct SymbolMap {
    std::array<std::array<U16, kDataSymbols>, kEncoders> symbols = {};
    std::array<std::array<U16, kBytesPerEncoder>, kEncoders> byteTargets = {};
};

SymbolMap BuildSymbolMap(const U64 groupBytes) {
    SymbolMap map;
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
            map.byteTargets[encoder][chunk / kEncoders] = static_cast<U16>(chunk + index);
            encoder = (encoder + 1) % kEncoders;
        }

        for (U64 dibit = 0; dibit < kDibitsPerByte; ++dibit) {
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
                encoder = (encoder + 1) % kEncoders;
            }
        }
    }

    return map;
}

using TracebackTable = std::array<std::array<U8, kStates>, kSurvivorPatterns>;

TracebackTable BuildTracebackTable() {
    TracebackTable table = {};
    for (U32 bits = 0; bits < kSurvivorPatterns; ++bits) {
        for (U32 state = 0; state < kStates; ++state) {
            const U32 winB = (bits >> (kHalfStates + state)) & 1u;
            const U32 pair = ((state & 2u) >> 1) | (((state & 1u) ^ winB) << 1);
            const U32 high = (bits >> pair) & 1u;
            const U32 value = ((high ^ (state >> 2)) << 1) | winB;
            table[bits][state] = static_cast<U8>(pair | (high << 2) | (value << kTracebackValueShift));
        }
    }

    return table;
}

inline I32 QuantizeSymbol(const F32 sample) {
    const F32 clamped = std::isfinite(sample) ? std::clamp(sample, -kSymbolLimit, kSymbolLimit) : 0.0f;

    return static_cast<I32>(clamped * kMetricScale);
}

struct ViterbiBatchState {
    alignas(16) I32 metrics[kStates][kLanes] = {};

    void reset() {
        std::memset(metrics, 0, sizeof(metrics));
    }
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
    void runForwardBatch(U64 batch, const F32* groupData, U16* survivorsOut, U8* lookaheadStates);
    void decodeGroup(U64& emitted, I64& firstFieldPacket);

    SymbolMap symbolMap;
    TracebackTable traceback = {};
    std::array<ViterbiBatchState, kBatches> decoders;
    std::array<std::array<std::array<U16, kDataSymbols>, kEncoders>, 2> survivorBanks = {};
    U64 currentBank = 0;
    std::vector<F32> groupSymbols;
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
    traceback = BuildTracebackTable();
    groupSymbols.assign(kGroupSegments * kSegmentSymbols, 0.0f);
    fieldPosition = -1;
    restartGroups();

    std::fill(codewords.data<U8>(), codewords.data<U8>() + codewords.size(), U8{0});

    return Result::SUCCESS;
}

void Atsc1TrellisDecoderImplNativeCpu::restartGroups() {
    for (auto& decoder : decoders) {
        decoder.reset();
    }
    currentBank = 0;
    groupFill = 0;
    primed = false;
}

void Atsc1TrellisDecoderImplNativeCpu::runForwardBatch(const U64 batch,
                                                       const F32* groupData,
                                                       U16* survivorsOut,
                                                       U8* lookaheadStates) {
    const U64 baseEncoder = batch * kLanes;
    const U16* symbols0 = symbolMap.symbols[baseEncoder + 0].data();
    const U16* symbols1 = symbolMap.symbols[baseEncoder + 1].data();
    const U16* symbols2 = symbolMap.symbols[baseEncoder + 2].data();
    const U16* symbols3 = symbolMap.symbols[baseEncoder + 3].data();

    U16* survivors0 = survivorsOut + 0 * kDataSymbols;
    U16* survivors1 = survivorsOut + 1 * kDataSymbols;
    U16* survivors2 = survivorsOut + 2 * kDataSymbols;
    U16* survivors3 = survivorsOut + 3 * kDataSymbols;

    alignas(16) I32 metrics[kStates][kLanes];
    std::memcpy(metrics, decoders[batch].metrics, sizeof(metrics));

    for (U64 slot = 0; slot < kDataSymbols; ++slot) {
        alignas(16) I32 symbol[kLanes];
        symbol[0] = QuantizeSymbol(groupData[symbols0[slot]]);
        symbol[1] = QuantizeSymbol(groupData[symbols1[slot]]);
        symbol[2] = QuantizeSymbol(groupData[symbols2[slot]]);
        symbol[3] = QuantizeSymbol(groupData[symbols3[slot]]);

        alignas(16) I32 distances[kStates][kLanes];
        alignas(16) I32 baseMetric[kHalfStates][kLanes];
        alignas(16) U32 mask[kLanes];
        for (U64 lane = 0; lane < kLanes; ++lane) {
            const I32 symbol1 = symbol[lane];
            const I32 symbol3 = 3 * symbol1;
            const I32 symbol5 = 5 * symbol1;
            const I32 symbol7 = 7 * symbol1;
            distances[0][lane] = kMetricOffset7 + symbol7;
            distances[1][lane] = kMetricOffset5 + symbol5;
            distances[2][lane] = kMetricOffset3 + symbol3;
            distances[3][lane] = kMetricOffset1 + symbol1;
            distances[4][lane] = kMetricOffset1 - symbol1;
            distances[5][lane] = kMetricOffset3 - symbol3;
            distances[6][lane] = kMetricOffset5 - symbol5;
            distances[7][lane] = kMetricOffset7 - symbol7;

            U32 bits = 0;
            {
                const I32 low = metrics[0][lane];
                const I32 high = metrics[4][lane];
                const bool highWins = high < low;
                baseMetric[0][lane] = highWins ? high : low;
                bits |= highWins ? 1u : 0u;
            }
            {
                const I32 low = metrics[1][lane];
                const I32 high = metrics[5][lane];
                const bool highWins = high < low;
                baseMetric[1][lane] = highWins ? high : low;
                bits |= highWins ? 2u : 0u;
            }
            {
                const I32 low = metrics[2][lane];
                const I32 high = metrics[6][lane];
                const bool highWins = high < low;
                baseMetric[2][lane] = highWins ? high : low;
                bits |= highWins ? 4u : 0u;
            }
            {
                const I32 low = metrics[3][lane];
                const I32 high = metrics[7][lane];
                const bool highWins = high < low;
                baseMetric[3][lane] = highWins ? high : low;
                bits |= highWins ? 8u : 0u;
            }

            {
                const I32 first = baseMetric[0][lane] + distances[0][lane];
                const I32 second = baseMetric[2][lane] + distances[2][lane];
                const bool selectSecond = second < first;
                metrics[0][lane] = selectSecond ? second : first;
                bits |= selectSecond ? (1u << 4) : 0u;
            }
            {
                const I32 first = baseMetric[2][lane] + distances[0][lane];
                const I32 second = baseMetric[0][lane] + distances[2][lane];
                const bool selectSecond = second < first;
                metrics[1][lane] = selectSecond ? second : first;
                bits |= selectSecond ? (1u << 5) : 0u;
            }
            {
                const I32 first = baseMetric[1][lane] + distances[1][lane];
                const I32 second = baseMetric[3][lane] + distances[3][lane];
                const bool selectSecond = second < first;
                metrics[2][lane] = selectSecond ? second : first;
                bits |= selectSecond ? (1u << 6) : 0u;
            }
            {
                const I32 first = baseMetric[3][lane] + distances[1][lane];
                const I32 second = baseMetric[1][lane] + distances[3][lane];
                const bool selectSecond = second < first;
                metrics[3][lane] = selectSecond ? second : first;
                bits |= selectSecond ? (1u << 7) : 0u;
            }
            {
                const I32 first = baseMetric[0][lane] + distances[4][lane];
                const I32 second = baseMetric[2][lane] + distances[6][lane];
                const bool selectSecond = second < first;
                metrics[4][lane] = selectSecond ? second : first;
                bits |= selectSecond ? (1u << 8) : 0u;
            }
            {
                const I32 first = baseMetric[2][lane] + distances[4][lane];
                const I32 second = baseMetric[0][lane] + distances[6][lane];
                const bool selectSecond = second < first;
                metrics[5][lane] = selectSecond ? second : first;
                bits |= selectSecond ? (1u << 9) : 0u;
            }
            {
                const I32 first = baseMetric[1][lane] + distances[5][lane];
                const I32 second = baseMetric[3][lane] + distances[7][lane];
                const bool selectSecond = second < first;
                metrics[6][lane] = selectSecond ? second : first;
                bits |= selectSecond ? (1u << 10) : 0u;
            }
            {
                const I32 first = baseMetric[3][lane] + distances[5][lane];
                const I32 second = baseMetric[1][lane] + distances[7][lane];
                const bool selectSecond = second < first;
                metrics[7][lane] = selectSecond ? second : first;
                bits |= selectSecond ? (1u << 11) : 0u;
            }

            mask[lane] = bits;
        }

        survivors0[slot] = static_cast<U16>(mask[0]);
        survivors1[slot] = static_cast<U16>(mask[1]);
        survivors2[slot] = static_cast<U16>(mask[2]);
        survivors3[slot] = static_cast<U16>(mask[3]);

        if (slot == kLookaheadSymbols - 1) {
            for (U64 lane = 0; lane < kLanes; ++lane) {
                U8 bestState = 0;
                I32 bestMetric = metrics[0][lane];
                for (U64 state = 1; state < kStates; ++state) {
                    if (metrics[state][lane] < bestMetric) {
                        bestMetric = metrics[state][lane];
                        bestState = static_cast<U8>(state);
                    }
                }
                lookaheadStates[lane] = bestState;
            }
        }
    }

    for (U64 lane = 0; lane < kLanes; ++lane) {
        I32 minimum = metrics[0][lane];
        for (U64 state = 1; state < kStates; ++state) {
            if (metrics[state][lane] < minimum) {
                minimum = metrics[state][lane];
            }
        }
        for (U64 state = 0; state < kStates; ++state) {
            metrics[state][lane] -= minimum;
        }
    }

    std::memcpy(decoders[batch].metrics, metrics, sizeof(metrics));
}

void Atsc1TrellisDecoderImplNativeCpu::decodeGroup(U64& emitted, I64& firstFieldPacket) {
    const F32* groupData = groupSymbols.data();
    auto& currentSurvivors = survivorBanks[currentBank];
    auto& previousSurvivors = survivorBanks[currentBank ^ 1];
    std::array<U8, kEncoders> lookaheadStates = {};
    for (U64 batch = 0; batch < kBatches; ++batch) {
        runForwardBatch(batch,
                        groupData,
                        currentSurvivors[batch * kLanes].data(),
                        lookaheadStates.data() + batch * kLanes);
    }

    if (!primed) {
        currentBank ^= 1;
        primed = true;
        pendingPositions = groupPositions;
        return;
    }

    U8* outputBase = codewords.data<U8>() + emitted * kCodewordBytes;
    for (U64 batch = 0; batch < kBatches; ++batch) {
        const U64 baseEncoder = batch * kLanes;
        U32 states[kLanes];
        for (U64 lane = 0; lane < kLanes; ++lane) {
            states[lane] = lookaheadStates[baseEncoder + lane];
        }
        for (U64 step = kLookaheadSymbols; step-- > 0;) {
            for (U64 lane = 0; lane < kLanes; ++lane) {
                const U16 bits = currentSurvivors[baseEncoder + lane][step];
                states[lane] = traceback[bits][states[lane]] & kStateMask;
            }
        }

        for (U64 byteIndex = kBytesPerEncoder; byteIndex-- > 0;) {
            U32 bytes[kLanes] = {};
            for (U64 dibit = kDibitsPerByte; dibit-- > 0;) {
                const U64 slot = byteIndex * kDibitsPerByte + dibit;
                for (U64 lane = 0; lane < kLanes; ++lane) {
                    const U16 bits = previousSurvivors[baseEncoder + lane][slot];
                    const U32 entry = traceback[bits][states[lane]];
                    bytes[lane] |= (entry >> kTracebackValueShift) << ((kDibitsPerByte - 1 - dibit) * 2);
                    states[lane] = entry & kStateMask;
                }
            }
            for (U64 lane = 0; lane < kLanes; ++lane) {
                outputBase[symbolMap.byteTargets[baseEncoder + lane][byteIndex]] = static_cast<U8>(bytes[lane]);
            }
        }
    }

    currentBank ^= 1;

    for (U64 segment = 0; segment < kGroupSegments; ++segment) {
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

        std::memcpy(groupSymbols.data() + groupFill * kSegmentSymbols,
                    rows + row * kSegmentSymbols,
                    kSegmentSymbols * sizeof(F32));
        groupPositions[groupFill] = fieldPosition;
        fieldPosition = (fieldPosition + 1) % kFieldSegments;

        if (++groupFill == kGroupSegments) {
            decodeGroup(emitted, firstFieldPacket);
            groupFill = 0;
        }
    }

    packetState->packetCount.store(emitted, std::memory_order_relaxed);
    packetState->firstFieldPacket.store(firstFieldPacket, std::memory_order_relaxed);

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(Atsc1TrellisDecoderImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
