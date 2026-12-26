#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/memory/attributes.hh>

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr std::array<U64, 4> kFftSizes = {8192, 16384, 32768, 0};
constexpr std::array<U64, 16> kGuardIntervals = {0, 192, 384, 512, 768, 1024, 1536, 2048, 2432, 3072, 3648, 4096,
                                                 4864, 0, 0, 0};
constexpr std::array<const char*, 16> kPilotPatterns = {"3_2", "3_4", "4_2", "4_4", "6_2", "6_4", "8_2", "8_4",
                                                        "12_2", "12_4", "16_2", "16_4", "24_2", "24_4", "32_2",
                                                        "32_4"};
constexpr std::array<const char*, 6> kModulations = {"QPSK", "16-QAM", "64-QAM", "256-QAM", "1024-QAM", "4096-QAM"};
constexpr std::array<const char*, 12> kCodeRates = {"2/15", "3/15", "4/15", "5/15", "6/15", "7/15",
                                                    "8/15", "9/15", "10/15", "11/15", "12/15", "13/15"};
constexpr std::array<const char*, 6> kFecTypes = {"BCH 16K", "BCH 64K", "CRC 16K", "CRC 64K", "16K", "64K"};
constexpr std::array<const char*, 3> kInterleavers = {"None", "CTI", "HTI"};
constexpr U64 kMaximumCodedFecType = 5;
constexpr U64 kStableFrames = 3;
constexpr U64 kFrameLengthBits = 23;
constexpr U64 kRfFrequencyBits = 19;
constexpr U64 kTimeSecondsBits = 32;
constexpr U64 kTimeFractionBits = 10;
constexpr U64 kSubslicesBits = 14;
constexpr U64 kSubsliceIntervalBits = 24;
constexpr U64 kBondedRfBits = 3;
constexpr U64 kMimoPlpBits = 3;
constexpr U64 kInjectionLevelBits = 5;
constexpr U64 kHtiFecBlocksBits = 12;
constexpr U32 kCrcPolynomial = 0x00210801;
constexpr U32 kCrcInitial = 0xFFFFFFFF;

class BitReader {
 public:
    BitReader(const U8* data, const U64 bits) : data(data), bits(bits) {}

    U64 read(const U64 width) {
        U64 value = 0;
        for (U64 index = 0; index < width; ++index) {
            if (offset >= bits) {
                ok = false;
                return 0;
            }
            value = (value << 1) | ((data[offset / 8] >> (7 - offset % 8)) & 1u);
            ++offset;
        }

        return value;
    }

    void skip(const U64 width) {
        offset += width;
        ok = ok && offset <= bits;
    }

    bool good() const {
        return ok;
    }

 private:
    const U8* data;
    U64 bits;
    U64 offset = 0;
    bool ok = true;
};

template<typename Table>
std::string Label(const Table& table, const U64 index) {
    return (index < table.size()) ? std::string(table[index]) : jst::fmt::format("Reserved {}", index);
}

struct PlpEntry {
    U64 subframe = 0;
    U64 id = 0;
    bool lls = false;
    U64 layer = 0;
    U64 type = 0;
    U64 start = 0;
    U64 size = 0;
    U64 fecType = 0;
    U64 modulation = 0;
    U64 codeRate = 0;
    U64 timeInterleaving = 0;
    bool extendedInterleaving = false;
    U64 fecBlockStart = 0;
    U64 interleaverDepth = 0;
    U64 interleaverStartRow = 0;
    U64 injectionLevel = 0;
};

}  // namespace

struct Atsc3SignalingImplNativeCpu : public Atsc3SignalingImpl,
                                     public NativeCpuRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result validate() final;

    Result computeSubmit() override;

 private:
    bool passesCrc() const;
    Result parseBasic(bool passed);
    Result parseDetail(bool passed);
    void clearPlp();
    Result notifyLayout();

    std::optional<Parser::Map> pendingLayout;
    Parser::Map layoutCandidate;
    U64 layoutFrames = 0;
    Parser::Map layoutNotified;
};

Result Atsc3SignalingImplNativeCpu::validate() {
    JST_CHECK(Atsc3SignalingImpl::validate());

    const std::array<std::pair<const char*, DataType>, 3> expected = {{
        {"cells", DataType::CF32},
        {"signaling", DataType::U8},
        {"valid", DataType::U8},
    }};
    for (const auto& [key, dtype] : expected) {
        if (!inputs().contains(key)) {
            continue;
        }
        const Tensor& tensor = inputs().at(key).tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != dtype) {
            JST_ERROR("[MODULE_ATSC3_SIGNALING_NATIVE_CPU] Unsupported '{}' data type: {}.", key, tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc3SignalingImplNativeCpu::parseBasic(const bool passed) {
    CF32* outputCells = detailCells.data<CF32>();
    std::fill_n(outputCells, detailCells.size(), CF32{0.0f, 0.0f});
    state->signalingBits.store(0, std::memory_order_relaxed);
    state->signalingCells.store(0, std::memory_order_relaxed);
    signalingValid.publish(passed);
    if (!passed) {
        return Result::SUCCESS;
    }

    BitReader reader(signaling.data<U8>(), kBasicBytes * 8);
    Atsc3SignalingLayout fields;
    reader.skip(3 + 1 + 1);
    const U64 timeInfo = reader.read(2);
    reader.skip(1);
    fields.peakReduction = reader.read(2);
    reader.skip(1 + kFrameLengthBits);
    fields.subframes = reader.read(8) + 1;
    fields.preambleSymbols = reader.read(3) + 1;
    fields.preambleReducedCarriers = reader.read(3);
    reader.skip(2);
    fields.detailBytes = reader.read(13);
    fields.detailMode = reader.read(3) + 1;
    reader.skip(2);
    const U64 detailTotalCells = reader.read(19);
    const bool firstMimo = reader.read(1) != 0;
    fields.mimo = firstMimo;
    reader.skip(2);
    fields.fftSize = kFftSizes[reader.read(2)];
    fields.reducedCarriers = reader.read(3);
    fields.guardInterval = kGuardIntervals[reader.read(4)];
    fields.payloadSymbols = reader.read(11) + 1;
    const U64 pattern = reader.read(5);
    fields.pilotPattern = (pattern < kPilotPatterns.size()) ? (firstMimo ? "MP" : "SP") + std::string(kPilotPatterns[pattern])
                                                            : Label(kPilotPatterns, pattern);
    fields.pilotBoost = reader.read(3);
    fields.boundaryFirst = reader.read(1) != 0;
    fields.boundaryLast = reader.read(1) != 0;
    layout.publish(fields);
    pendingLayout = Parser::Map{
        {"subframeFftSize", fields.fftSize},
        {"subframeGuardInterval", fields.guardInterval},
        {"pilotPattern", fields.pilotPattern},
        {"pilotBoost", fields.pilotBoost},
        {"reducedCarriers", fields.reducedCarriers},
        {"preambleReducedCarriers", fields.preambleReducedCarriers},
        {"boundaryFirst", fields.boundaryFirst},
        {"boundaryLast", fields.boundaryLast},
        {"detailMode", fields.detailMode},
        {"preambleSymbols", fields.preambleSymbols},
        {"payloadSymbols", fields.payloadSymbols},
    };

    state->timeInfo.store(timeInfo, std::memory_order_relaxed);
    state->subframeCount.store(fields.subframes, std::memory_order_relaxed);
    state->firstSubframeMimo.store(firstMimo, std::memory_order_relaxed);
    state->firstSubframeBoundary.store(fields.boundaryFirst || fields.boundaryLast, std::memory_order_relaxed);

    if (fields.preambleSymbols != 1 || detailTotalCells > detailCells.size()) {
        return Result::SUCCESS;
    }

    const CF32* inputCells = cells.data<CF32>() + basicCells;
    std::copy_n(inputCells, detailTotalCells, outputCells);
    state->signalingBits.store(fields.detailBytes * 8, std::memory_order_relaxed);
    state->signalingCells.store(basicCells + detailTotalCells, std::memory_order_relaxed);

    return Result::SUCCESS;
}

void Atsc3SignalingImplNativeCpu::clearPlp() {
    state->plpStart.store(0, std::memory_order_relaxed);
    state->plpSize.store(0, std::memory_order_relaxed);
    state->plpFecType.store(0, std::memory_order_relaxed);
    state->plpModulation.store(0, std::memory_order_relaxed);
    state->plpCodeRate.store(0, std::memory_order_relaxed);
    state->plpTimeInterleaving.store(0, std::memory_order_relaxed);
    state->plpFecBlockStart.store(0, std::memory_order_relaxed);
    state->plpId.store(0, std::memory_order_relaxed);
    state->corePlpId.store(0, std::memory_order_relaxed);
    state->plpInterleaverDepth.store(0, std::memory_order_relaxed);
    state->plpInterleaverStartRow.store(0, std::memory_order_relaxed);
    state->plpLayer.store(0, std::memory_order_relaxed);
    state->plpLdmInjectionLevel.store(0, std::memory_order_relaxed);
    state->corePlpStart.store(0, std::memory_order_relaxed);
    state->corePlpSize.store(0, std::memory_order_relaxed);
    state->corePlpFecType.store(0, std::memory_order_relaxed);
    state->corePlpModulation.store(0, std::memory_order_relaxed);
    state->corePlpCodeRate.store(0, std::memory_order_relaxed);
    state->corePlpFecBlockStart.store(0, std::memory_order_relaxed);
    plpModulation.publish(std::string());
    plpCodeRate.publish(std::string());
    plpFecType.publish(std::string());
    plpInterleaving.publish(std::string());
    plpLayer.publish(0);
    plpLdmInjectionLevel.publish(0);
    corePlpModulation.publish(std::string());
    corePlpCodeRate.publish(std::string());
    corePlpFecType.publish(std::string());
    fillsCorePlp.publish(false);
}

Result Atsc3SignalingImplNativeCpu::parseDetail(const bool passed) {
    std::copy_n(signaling.data<U8>(), signaling.size(), detail.data<U8>());
    clearPlp();

    std::optional<U64> signalingBits;
    std::optional<U64> timeInfo;
    std::optional<U64> subframeCount;
    std::optional<bool> firstSubframeMimo;
    std::optional<bool> firstSubframeBoundary;
    JST_CHECK(ReadAttribute(signaling, "signalingBits", signalingBits));
    JST_CHECK(ReadAttribute(signaling, "timeInfo", timeInfo));
    JST_CHECK(ReadAttribute(signaling, "subframeCount", subframeCount));
    JST_CHECK(ReadAttribute(signaling, "firstSubframeMimo", firstSubframeMimo));
    JST_CHECK(ReadAttribute(signaling, "firstSubframeBoundary", firstSubframeBoundary));

    const U64 messageBits = signalingBits.value_or(0);
    if (!passed || messageBits <= kCrcBits || messageBits - kCrcBits > signaling.size() * 8 || !subframeCount ||
        *subframeCount == 0) {
        signalingValid.publish(false);
        return Result::SUCCESS;
    }

    BitReader reader(signaling.data<U8>(), messageBits - kCrcBits);
    reader.skip(4);
    const U64 rfCount = reader.read(3);
    reader.skip(rfCount * kRfFrequencyBits);
    const U64 timeFlag = timeInfo.value_or(0);
    if (timeFlag != 0) {
        reader.skip(kTimeSecondsBits + kTimeFractionBits);
        if (timeFlag != 1) {
            reader.skip(kTimeFractionBits);
        }
        if (timeFlag != 1 && timeFlag != 2) {
            reader.skip(kTimeFractionBits);
        }
    }

    std::vector<PlpEntry> plps;
    bool interleaved = false;
    U64 nullCells = 0;
    for (U64 subframe = 0; subframe < *subframeCount && reader.good(); ++subframe) {
        bool mimo = firstSubframeMimo.value_or(false);
        bool boundary = firstSubframeBoundary.value_or(false);
        if (subframe > 0) {
            mimo = reader.read(1) != 0;
            reader.skip(2 + 2 + 3 + 4 + 11 + 5 + 3);
            const bool boundaryFirst = reader.read(1) != 0;
            const bool boundaryLast = reader.read(1) != 0;
            boundary = boundaryFirst || boundaryLast;
        }
        if (*subframeCount > 1) {
            reader.skip(1);
        }
        const bool subframeInterleaved = reader.read(1) != 0;
        const U64 subframeNullCells = boundary ? reader.read(13) : 0;
        if (subframe == 0) {
            interleaved = subframeInterleaved;
            nullCells = subframeNullCells;
        }

        const U64 plpCount = reader.read(6) + 1;
        for (U64 index = 0; index < plpCount && reader.good(); ++index) {
            PlpEntry entry;
            entry.subframe = subframe;
            entry.id = reader.read(6);
            entry.lls = reader.read(1) != 0;
            entry.layer = reader.read(2);
            entry.start = reader.read(24);
            entry.size = reader.read(24);
            reader.skip(2);
            entry.fecType = reader.read(4);
            if (entry.fecType <= kMaximumCodedFecType) {
                entry.modulation = reader.read(4);
                entry.codeRate = reader.read(4);
            }
            entry.timeInterleaving = reader.read(2);
            if (entry.timeInterleaving == 0) {
                entry.fecBlockStart = reader.read(15);
            } else if (entry.timeInterleaving == 1) {
                entry.fecBlockStart = reader.read(22);
            }
            if (rfCount > 0) {
                const U64 bonded = reader.read(3);
                if (bonded > 0) {
                    reader.skip(2 + (bonded + 1) * kBondedRfBits);
                }
            }
            if (mimo) {
                reader.skip(kMimoPlpBits);
            }
            if (entry.layer == 0) {
                entry.type = reader.read(1);
                if (entry.type == 1) {
                    reader.skip(kSubslicesBits + kSubsliceIntervalBits);
                }
                if ((entry.timeInterleaving == 1 || entry.timeInterleaving == 2) &&
                    entry.fecType <= kMaximumCodedFecType && entry.modulation == 0) {
                    entry.extendedInterleaving = reader.read(1) != 0;
                }
                if (entry.timeInterleaving == 1) {
                    entry.interleaverDepth = reader.read(3);
                    entry.interleaverStartRow = reader.read(11);
                } else if (entry.timeInterleaving == 2) {
                    const bool interSubframe = reader.read(1) != 0;
                    const U64 tiBlocks = reader.read(4);
                    reader.skip(kHtiFecBlocksBits);
                    reader.skip((interSubframe ? tiBlocks + 1 : 1) * kHtiFecBlocksBits);
                    reader.skip(1);
                }
            } else {
                entry.injectionLevel = reader.read(kInjectionLevelBits);
            }
            plps.push_back(entry);
        }
    }

    if (!reader.good()) {
        signalingValid.publish(false);
        return Result::SUCCESS;
    }

    signalingValid.publish(true);
    frequencyInterleaver.publish(interleaved);
    boundaryNullCells.publish(nullCells);

    const std::vector<std::string> columns = {"PLP", "Modulation", "Code Rate", "FEC", "Service List"};
    std::vector<std::vector<std::string>> rows;
    for (const auto& entry : plps) {
        rows.push_back({jst::fmt::format("{}", entry.id),
                        Label(kModulations, entry.modulation),
                        Label(kCodeRates, entry.codeRate),
                        Label(kFecTypes, entry.fecType),
                        entry.lls ? "Yes" : "No"});
    }
    Parser::Map table;
    (void)Parser::Serialize(table, "columns", columns);
    (void)Parser::Serialize(table, "rows", rows);
    plpTable.publish(std::move(table));

    U64 target = fixedPlp.value_or(0);
    if (!fixedPlp) {
        for (const U64 layer : {U64{0}, U64{1}}) {
            const auto lls = std::find_if(plps.begin(), plps.end(), [layer](const PlpEntry& entry) {
                return entry.lls && entry.layer == layer;
            });
            if (lls != plps.end()) {
                target = lls->id;
                break;
            }
        }
    }
    selectedPlp.publish(target);

    const auto selected = std::find_if(plps.begin(), plps.end(), [target](const PlpEntry& entry) {
        return entry.id == target && entry.layer <= 1;
    });
    if (selected == plps.end()) {
        return Result::SUCCESS;
    }

    const PlpEntry* core = nullptr;
    if (selected->layer == 1) {
        const auto match = std::find_if(plps.begin(), plps.end(), [&selected](const PlpEntry& entry) {
            return entry.subframe == selected->subframe && entry.layer == 0 && entry.type == 0 &&
                   entry.timeInterleaving == selected->timeInterleaving &&
                   entry.start <= selected->start &&
                   selected->start + selected->size <= entry.start + entry.size;
        });
        if (match != plps.end()) {
            core = &(*match);
        }
    }

    const bool extendedInterleaving = (core != nullptr) ? core->extendedInterleaving : selected->extendedInterleaving;
    const U64 interleaverDepth = (core != nullptr) ? core->interleaverDepth : selected->interleaverDepth;
    const U64 interleaverStartRow = (core != nullptr) ? core->interleaverStartRow : selected->interleaverStartRow;

    state->plpStart.store(selected->start, std::memory_order_relaxed);
    state->plpSize.store(selected->size, std::memory_order_relaxed);
    state->plpFecType.store(selected->fecType, std::memory_order_relaxed);
    state->plpModulation.store(selected->modulation, std::memory_order_relaxed);
    state->plpCodeRate.store(selected->codeRate, std::memory_order_relaxed);
    state->plpTimeInterleaving.store(selected->timeInterleaving, std::memory_order_relaxed);
    state->plpFecBlockStart.store(selected->fecBlockStart, std::memory_order_relaxed);
    state->plpId.store(selected->id, std::memory_order_relaxed);
    state->plpInterleaverDepth.store(interleaverDepth, std::memory_order_relaxed);
    state->plpInterleaverStartRow.store(interleaverStartRow, std::memory_order_relaxed);
    state->plpLayer.store(selected->layer, std::memory_order_relaxed);
    state->plpLdmInjectionLevel.store(selected->injectionLevel, std::memory_order_relaxed);

    std::string coreModulation;
    std::string coreCodeRate;
    std::string coreFecType;
    if (core != nullptr) {
        state->corePlpId.store(core->id, std::memory_order_relaxed);
        state->corePlpStart.store(core->start, std::memory_order_relaxed);
        state->corePlpSize.store(core->size, std::memory_order_relaxed);
        state->corePlpFecType.store(core->fecType, std::memory_order_relaxed);
        state->corePlpModulation.store(core->modulation, std::memory_order_relaxed);
        state->corePlpCodeRate.store(core->codeRate, std::memory_order_relaxed);
        state->corePlpFecBlockStart.store(core->fecBlockStart, std::memory_order_relaxed);
        coreModulation = Label(kModulations, core->modulation);
        coreCodeRate = Label(kCodeRates, core->codeRate);
        coreFecType = Label(kFecTypes, core->fecType);
    }

    plpModulation.publish(Label(kModulations, selected->modulation));
    plpCodeRate.publish(Label(kCodeRates, selected->codeRate));
    plpFecType.publish(Label(kFecTypes, selected->fecType));
    std::string interleaving = Label(kInterleavers, selected->timeInterleaving);
    if (extendedInterleaving) {
        interleaving = jst::fmt::format("Extended {}", interleaving);
    }
    plpInterleaving.publish(interleaving);
    plpLayer.publish(selected->layer);
    plpLdmInjectionLevel.publish(selected->injectionLevel);
    corePlpModulation.publish(coreModulation);
    corePlpCodeRate.publish(coreCodeRate);
    corePlpFecType.publish(coreFecType);
    fillsCorePlp.publish(core != nullptr && core->start == selected->start && core->size == selected->size);
    pendingLayout = Parser::Map{
        {"frequencyInterleaver", interleaved},
        {"boundaryNullCells", nullCells},
        {"plpModulation", Label(kModulations, selected->modulation)},
        {"plpCodeRate", Label(kCodeRates, selected->codeRate)},
        {"plpFecType", Label(kFecTypes, selected->fecType)},
        {"plpInterleaving", interleaving},
        {"plpLayer", selected->layer},
        {"corePlpModulation", coreModulation},
        {"corePlpCodeRate", coreCodeRate},
        {"corePlpFecType", coreFecType},
        {"fillsCorePlp", fillsCorePlp.get()},
    };

    return Result::SUCCESS;
}

Result Atsc3SignalingImplNativeCpu::notifyLayout() {
    if (!pendingLayout) {
        layoutCandidate.clear();
        layoutFrames = 0;
        return Result::SUCCESS;
    }

    layoutFrames = (*pendingLayout == layoutCandidate) ? layoutFrames + 1 : 1;
    layoutCandidate = *pendingLayout;
    if (layoutFrames < kStableFrames || layoutCandidate == layoutNotified) {
        return Result::SUCCESS;
    }

    for (const auto& [key, value] : layoutCandidate) {
        JST_CHECK(notifyBlock(key, value));
    }
    layoutNotified = layoutCandidate;

    return Result::SUCCESS;
}

bool Atsc3SignalingImplNativeCpu::passesCrc() const {
    std::optional<U64> signalingBits;
    if (ReadAttribute(signaling, "signalingBits", signalingBits) != Result::SUCCESS) {
        return false;
    }

    U64 bytes = signaling.size();
    if (signalingBits.has_value()) {
        if (*signalingBits % 8 != 0 || *signalingBits <= kCrcBits || *signalingBits / 8 > signaling.size()) {
            return false;
        }
        bytes = *signalingBits / 8;
    }

    const U8* data = signaling.data<U8>();
    U32 crc = kCrcInitial;
    for (U64 index = 0; index < bytes; ++index) {
        for (U64 bit = 0; bit < 8; ++bit) {
            const U32 incoming = (data[index] >> (7 - bit)) & 1u;
            const U32 feedback = (crc >> 31) ^ incoming;
            crc <<= 1;
            if (feedback != 0) {
                crc ^= kCrcPolynomial;
            }
        }
    }

    return crc == 0;
}

Result Atsc3SignalingImplNativeCpu::computeSubmit() {
    const bool passed = valid.data<U8>()[0] != 0 && passesCrc();

    pendingLayout.reset();
    JST_CHECK(basic ? parseBasic(passed) : parseDetail(passed));
    return notifyLayout();
}

JST_REGISTER_MODULE(Atsc3SignalingImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
