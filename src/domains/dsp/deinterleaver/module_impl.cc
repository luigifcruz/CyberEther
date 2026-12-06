#include "module_impl.hh"

#include <algorithm>
#include <any>
#include <array>
#include <bit>
#include <optional>
#include <vector>

#include <jetstream/memory/attributes.hh>
#include <jetstream/memory/axis.hh>

namespace Jetstream::Modules {

namespace {

constexpr U64 kDabModeOneCarriers = 1536;
constexpr U32 kDabModeOneFftSize = 2048;
constexpr U32 kDabModeOneLowestCarrier = 256;
constexpr U32 kDabModeOneHighestCarrier = 1792;
constexpr U32 kDabModeOneCenter = 1024;
constexpr U32 kDabModeOneMultiplier = 13;
constexpr U32 kDabModeOneIncrement = 511;
constexpr U32 kAtsc3FrequencyFftSize = 32768;
constexpr U32 kAtsc3FrequencyDegree = 14;
constexpr U32 kAtsc3FrequencyMask = (1u << kAtsc3FrequencyDegree) - 1;
constexpr U32 kAtsc3FrequencyToggleMask = (kAtsc3FrequencyMask << 1) | 1u;
constexpr std::array<U32, kAtsc3FrequencyDegree> kAtsc3FrequencyBitOrder = {7, 13, 3, 4, 9, 2, 12, 11, 1, 8, 10, 0, 5, 6};

constexpr std::array<U64, 4> kTimeInterleaverRows = {512, 724, 887, 1024};
constexpr U64 kMaximumTimeInterleaverRows = 1024;
constexpr U64 kNoTimeInterleaving = 0;
constexpr U64 kConvolutionalTimeInterleaving = 1;
constexpr U64 kNoBlockStart = 0x7FFF;

constexpr U64 kAtsc3BitCodewordBits = 64800;
constexpr U64 kAtsc3BitInfoBits = 43200;
constexpr U64 kAtsc3BitGroupBits = 360;
constexpr U64 kAtsc3BitParitySteps = 60;
constexpr U64 kAtsc3BitSymbolBits = 8;
constexpr U64 kAtsc3BitBlockedBits = 63360;
constexpr std::array<U32, kAtsc3BitCodewordBits / kAtsc3BitGroupBits> kAtsc3Bit64k10Of15Groups = {
    45, 31, 67, 35, 159, 157, 177, 2, 44, 23, 73, 148, 163, 118, 176, 4, 14, 97, 142, 37,
    143, 149, 179, 3, 12, 32, 140, 42, 167, 166, 41, 126, 13, 30, 144, 57, 113, 147, 173, 6,
    52, 24, 39, 64, 80, 112, 104, 174, 11, 151, 71, 109, 162, 79, 171, 127, 46, 92, 38, 132,
    81, 120, 100, 1, 53, 88, 76, 60, 103, 139, 99, 125, 48, 93, 135, 161, 77, 110, 107, 121,
    18, 95, 69, 63, 83, 111, 170, 7, 16, 98, 141, 61, 86, 116, 172, 130, 49, 25, 40, 65,
    87, 108, 101, 5, 21, 89, 75, 43, 82, 146, 105, 128, 17, 29, 106, 34, 160, 155, 175, 124,
    15, 28, 134, 62, 119, 145, 72, 10, 58, 91, 74, 36, 68, 150, 8, 9, 54, 26, 137, 56,
    165, 115, 114, 0, 47, 27, 22, 20, 168, 154, 102, 123, 50, 94, 66, 33, 85, 59, 164, 131,
    51, 90, 70, 138, 84, 117, 178, 122, 19, 96, 156, 55, 78, 158, 169, 129, 133, 152, 136, 153,
};

U64 RowLengthOf(const Tensor& tensor) {
    return tensor.shape(tensor.rank() - 1);
}

void BuildAtsc3FrequencyPermutation(U32* permutation, const U64 rowLength) {
    U32 state = 0;
    U64 cell = 0;
    for (U32 index = 0; index < kAtsc3FrequencyFftSize && cell < rowLength; ++index) {
        if (index == 2) {
            state = 1;
        } else if (index > 2) {
            const U32 feedback = (state ^ (state >> 1) ^ (state >> 2) ^ (state >> 12)) & 1u;
            state = ((state >> 1) | (feedback << (kAtsc3FrequencyDegree - 1))) & kAtsc3FrequencyMask;
        }

        U32 address = 0;
        for (U32 bit = 0; bit < kAtsc3FrequencyDegree; ++bit) {
            address |= ((state >> bit) & 1u) << kAtsc3FrequencyBitOrder[bit];
        }
        address += (index & 1u) * (kAtsc3FrequencyFftSize / 2);
        address ^= kAtsc3FrequencyToggleMask;
        if (address < rowLength) {
            permutation[cell++] = address;
        }
    }
}

void BuildAtsc3BitPermutation(U32* permutation) {
    std::vector<U32> blocked(kAtsc3BitCodewordBits);
    for (U64 index = 0; index < kAtsc3BitCodewordBits; ++index) {
        blocked[index] = static_cast<U32>(index);
    }
    const U64 blockBits = kAtsc3BitSymbolBits * kAtsc3BitGroupBits;
    for (U64 block = 0; block < kAtsc3BitBlockedBits / blockBits; ++block) {
        for (U64 column = 0; column < kAtsc3BitGroupBits; ++column) {
            for (U64 row = 0; row < kAtsc3BitSymbolBits; ++row) {
                blocked[block * blockBits + row * kAtsc3BitGroupBits + column] =
                    static_cast<U32>(block * blockBits + column * kAtsc3BitSymbolBits + row);
            }
        }
    }

    std::vector<U32> grouped(kAtsc3BitCodewordBits);
    for (U64 group = 0; group < kAtsc3Bit64k10Of15Groups.size(); ++group) {
        for (U64 bit = 0; bit < kAtsc3BitGroupBits; ++bit) {
            grouped[kAtsc3Bit64k10Of15Groups[group] * kAtsc3BitGroupBits + bit] = blocked[group * kAtsc3BitGroupBits + bit];
        }
    }

    std::copy(grouped.begin(), grouped.begin() + kAtsc3BitInfoBits, permutation);
    for (U64 step = 0; step < kAtsc3BitParitySteps; ++step) {
        for (U64 bit = 0; bit < kAtsc3BitGroupBits; ++bit) {
            permutation[kAtsc3BitInfoBits + bit * kAtsc3BitParitySteps + step] =
                grouped[kAtsc3BitInfoBits + step * kAtsc3BitGroupBits + bit];
        }
    }
}

void BuildPermutation(const std::string& mode, U32* permutation, const U64 rowLength) {
    if (mode == "passthrough") {
        for (U64 index = 0; index < rowLength; ++index) {
            permutation[index] = static_cast<U32>(index);
        }
        return;
    }

    if (mode == "atsc3_frequency_32k") {
        BuildAtsc3FrequencyPermutation(permutation, rowLength);
        return;
    }

    if (mode == "atsc3_bit_64k_10_15_256qam") {
        BuildAtsc3BitPermutation(permutation);
        return;
    }

    U32 position = 0;
    U64 carrier = 0;
    for (U32 index = 0; index < kDabModeOneFftSize; ++index) {
        if (index > 0) {
            position = (kDabModeOneMultiplier * position + kDabModeOneIncrement) % kDabModeOneFftSize;
        }
        if (position < kDabModeOneLowestCarrier || position > kDabModeOneHighestCarrier ||
            position == kDabModeOneCenter) {
            continue;
        }
        const I32 offset = static_cast<I32>(position) - static_cast<I32>(kDabModeOneCenter);
        const I32 half = static_cast<I32>(kDabModeOneCarriers / 2);
        permutation[carrier++] = static_cast<U32>(offset < 0 ? offset + half : offset + half - 1);
    }
}

}  // namespace

Result DeinterleaverImpl::validate() {
    const auto& config = *candidate();

    if (config.mode != "dab_mode1_freq" && config.mode != "atsc3_frequency_32k" && config.mode != "atsc1_byte" &&
        config.mode != "atsc3_time" && config.mode != "atsc3_bit_64k_10_15_256qam" && config.mode != "dab_time" &&
        config.mode != "passthrough") {
        JST_ERROR("[MODULE_DEINTERLEAVER] Unsupported mode '{}'.", config.mode);
        return Result::ERROR;
    }

    if (config.mode == "atsc3_time" && config.blockLength == 0) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Block length cannot be zero.");
        return Result::ERROR;
    }

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (config.mode == "atsc3_time" && inputTensor.rank() != 1) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'atsc3_time' needs rank 1 cells ({}).", inputTensor.rank());
        return Result::ERROR;
    }

    if (inputTensor.rank() < 1 || inputTensor.rank() > 2) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Input 'buffer' must have rank 1 or 2 ({}).", inputTensor.rank());
        return Result::ERROR;
    }

    if (config.mode == "atsc1_byte" && inputTensor.rank() != 2) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'atsc1_byte' needs rank 2 rows ({}).", inputTensor.rank());
        return Result::ERROR;
    }

    if (config.mode == "atsc1_byte" && RowLengthOf(inputTensor) != kAtsc1CodewordBytes) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'atsc1_byte' needs rows of {} bytes ({}).",
                  kAtsc1CodewordBytes, RowLengthOf(inputTensor));
        return Result::ERROR;
    }

    if (config.mode == "atsc3_frequency_32k" && RowLengthOf(inputTensor) > kAtsc3FrequencyFftSize) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'atsc3_frequency_32k' needs rows of at most {} cells ({}).",
                  kAtsc3FrequencyFftSize, RowLengthOf(inputTensor));
        return Result::ERROR;
    }

    if (config.mode == "atsc3_bit_64k_10_15_256qam" && RowLengthOf(inputTensor) != kAtsc3BitCodewordBits) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'atsc3_bit_64k_10_15_256qam' needs rows of {} soft bits ({}).",
                  kAtsc3BitCodewordBits, RowLengthOf(inputTensor));
        return Result::ERROR;
    }

    if (config.mode == "dab_time" && (inputTensor.rank() != 2 || RowLengthOf(inputTensor) != kDabCifBits)) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'dab_time' needs rows of {} soft bits ({}).",
                  kDabCifBits, inputTensor.shape());
        return Result::ERROR;
    }

    if (config.mode == "dab_mode1_freq" && RowLengthOf(inputTensor) != kDabModeOneCarriers) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'dab_mode1_freq' needs rows of {} carriers ({}).",
                  kDabModeOneCarriers, RowLengthOf(inputTensor));
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DeinterleaverImpl::define() {
    if (mode != "atsc1_byte" && mode != "atsc3_time" && mode != "dab_time") {
        JST_CHECK(defineTaint(Module::Taint::STATELESS));
    }

    JST_CHECK(defineInterfaceInput("buffer"));
    JST_CHECK(defineInterfaceOutput("buffer"));

    return Result::SUCCESS;
}

Result DeinterleaverImpl::create() {
    input = inputs().at("buffer").tensor;
    rowLength = RowLengthOf(input);
    rowCount = input.size() / rowLength;
    convolutional = mode == "atsc1_byte";
    timeInterleaved = mode == "atsc3_time";
    cifInterleaved = mode == "dab_time";

    if (timeInterleaved) {
        rowLength = blockLength;
        rowCount = input.size() / blockLength + 2;
        output = Tensor();
        JST_CHECK(output.create(device(), input.dtype(), {rowCount, rowLength}));
        JST_CHECK(output.propagateAttributes(input));
        JST_CHECK(output.removeAttribute("cellCount"));
        JST_CHECK(SetSignalAxes(output, {.sample = Index{1}, .batch = Index{0}}));
        outputs()["buffer"].produced(name(), "buffer", output);

        packetState = std::make_shared<DeinterleaverPacketState>();
        JST_CHECK(output.setDerivedAttribute("packetCount", [state = packetState]() -> std::any {
            return state->packetCount.load(std::memory_order_relaxed);
        }));

        const U64 span = kMaximumTimeInterleaverRows * (kMaximumTimeInterleaverRows - 1) + 2 * input.size();
        ringBlocks = std::bit_ceil(span / rowLength + 2);
        resetTime();
        return Result::SUCCESS;
    }

    output = Tensor();
    JST_CHECK(output.create(device(), input.dtype(), input.shape()));
    JST_CHECK(output.propagateAttributes(input));
    outputs()["buffer"].produced(name(), "buffer", output);

    if (cifInterleaved) {
        packetState = std::make_shared<DeinterleaverPacketState>();
        JST_CHECK(output.setDerivedAttribute("packetCount", [state = packetState]() -> std::any {
            return state->packetCount.load(std::memory_order_relaxed);
        }));
        return Result::SUCCESS;
    }

    if (convolutional) {
        packetState = std::make_shared<DeinterleaverPacketState>();
        JST_CHECK(output.setDerivedAttribute("packetCount", [state = packetState]() -> std::any {
            return state->packetCount.load(std::memory_order_relaxed);
        }));
        JST_CHECK(output.setDerivedAttribute("firstFieldPacket", [state = packetState]() -> std::any {
            return state->firstFieldPacket.load(std::memory_order_relaxed);
        }));
        return Result::SUCCESS;
    }

    JST_CHECK(permutationCpu.create(DeviceType::CPU, DataType::U32, {rowLength}));
    BuildPermutation(mode, permutationCpu.data<U32>(), rowLength);

    return Result::SUCCESS;
}

Result DeinterleaverImpl::readPacketAttributes(U64& packetCount, I64& firstFieldPacket) const {
    std::optional<U64> count;
    JST_CHECK(ReadAttribute(input, "packetCount", count));
    packetCount = std::min(count.value_or(rowCount), rowCount);

    std::any first;
    JST_CHECK(ReadAttribute(input, "firstFieldPacket", first));
    firstFieldPacket = -1;
    if (first.has_value()) {
        if (first.type() != typeid(I64)) {
            return AttributeTypeError("firstFieldPacket", "I64", first);
        }
        firstFieldPacket = std::any_cast<I64>(first);
    }

    return Result::SUCCESS;
}

void DeinterleaverImpl::resetTime() {
    baseBlock = 0;
    anchor = 0;
    anchored = false;
    origin = 0;
    previousCells = 0;
    previousRows = 0;
    previousStartRow = -1;
}

Result DeinterleaverImpl::planTime(DeinterleaverTimePlan& plan) {
    std::optional<U64> cellCount;
    std::optional<U64> mode;
    std::optional<U64> depth;
    std::optional<U64> startRowAttribute;
    std::optional<U64> blockStart;
    JST_CHECK(ReadAttribute(input, "cellCount", cellCount));
    JST_CHECK(ReadAttribute(input, "plpTimeInterleaving", mode));
    JST_CHECK(ReadAttribute(input, "plpInterleaverDepth", depth));
    JST_CHECK(ReadAttribute(input, "plpInterleaverStartRow", startRowAttribute));
    JST_CHECK(ReadAttribute(input, "plpFecBlockStart", blockStart));

    plan = {};
    packetState->packetCount.store(0, std::memory_order_relaxed);

    const U64 cells = std::min(cellCount.value_or(0), input.size());
    const U64 interleaving = mode.value_or(kNoTimeInterleaving);
    const bool supported = interleaving == kNoTimeInterleaving ||
                           (interleaving == kConvolutionalTimeInterleaving && depth.has_value() &&
                            *depth < kTimeInterleaverRows.size());
    if (!supported) {
        resetTime();
        return Result::SUCCESS;
    }
    if (cells == 0) {
        return Result::SUCCESS;
    }

    const U64 rows = (interleaving == kNoTimeInterleaving) ? 1 : kTimeInterleaverRows[*depth];
    const U64 startRow = (rows == 1) ? 0 : startRowAttribute.value_or(0) % rows;
    const bool continues = previousRows == rows &&
                           (previousStartRow < 0 ||
                            startRow == (static_cast<U64>(previousStartRow) + previousCells) % rows);
    if (!continues) {
        resetTime();
    }

    const U64 signaledStart = blockStart.value_or(kNoBlockStart);
    std::optional<I64> localAnchor;
    if (rows == 1 && signaledStart != kNoBlockStart && signaledStart < rowLength) {
        localAnchor = static_cast<I64>(signaledStart);
    } else if (rows > 1 && blockStart.has_value()) {
        const U64 anchorRow = (startRow + signaledStart) % rows;
        const I64 deinterleaved = static_cast<I64>(signaledStart) - static_cast<I64>(rows * anchorRow);
        if (deinterleaved >= 0) {
            localAnchor = deinterleaved % static_cast<I64>(rowLength);
        }
    }

    if (localAnchor) {
        const I64 absolute = static_cast<I64>(origin) + *localAnchor;
        if (anchored && (absolute - anchor) % static_cast<I64>(rowLength) != 0) {
            resetTime();
        }
        if (!anchored) {
            anchor = static_cast<I64>(origin) + *localAnchor;
            anchored = true;
        }
    }
    if (!anchored) {
        resetTime();
        return Result::SUCCESS;
    }

    plan.cells = cells;
    plan.rows = rows;
    plan.startRow = startRow;
    plan.origin = origin;
    plan.base = static_cast<U64>(anchor) + baseBlock * rowLength;
    plan.baseBlock = baseBlock;

    const U64 consumed = origin + cells;
    const U64 phase = (startRow + rows - origin % rows) % rows;
    while (plan.ready < rowCount) {
        const U64 first = plan.base + plan.ready * rowLength;
        const U64 last = first + rowLength - 1;
        const U64 residue = (phase + last) % rows;
        const U64 back = (residue + 1) % rows;
        const U64 latest = (last >= first + back) ? last - back + rows * (rows - 1) : last + rows * residue;
        if (latest >= consumed) {
            break;
        }
        ++plan.ready;
    }
    baseBlock += plan.ready;

    origin += cells;
    previousCells = cells;
    previousRows = rows;
    previousStartRow = (rows > 1) ? static_cast<I64>(startRow) : -1;
    packetState->packetCount.store(plan.ready, std::memory_order_relaxed);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
