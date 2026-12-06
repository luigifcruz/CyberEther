#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <optional>
#include <type_traits>
#include <vector>

#include <jetstream/memory/attributes.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kBranches = 52;
constexpr U64 kBranchUnit = 4;
constexpr I64 kFieldPackets = 312;
constexpr U64 kCifDepth = 16;
constexpr std::array<U64, kCifDepth> kCifDelays = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};

constexpr U64 BranchLength(const U64 branch) {
    return (kBranches - 1 - branch) * kBranchUnit;
}

}  // namespace

struct DeinterleaverImplNativeCpu : public DeinterleaverImpl,
                                    public NativeCpuRuntimeContext,
                                    public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    template<typename T>
    Result permute();
    Result deinterleaveBytes();
    void resetBytes();
    U8 delayByte(U8 value);
    template<typename T>
    Result deinterleaveTime();
    Result deinterleaveCifs();

    std::vector<U8> branchStorage;
    std::array<U64, kBranches> branchOffsets = {};
    std::array<U64, kBranches> branchHeads = {};
    U64 branch = 0;
    std::vector<U8> alignment;
    U64 alignmentHead = 0;
    std::array<I64, kBranches> positionDelay = {};
    U64 positionHead = 0;
    U64 rowsSeen = 0;
    I64 fieldPosition = -1;

    std::vector<CF32> ringCells;
    std::vector<F32> ringValues;

    std::vector<F32> cifRing;
    U64 cifHead = 0;
    U64 cifsSeen = 0;
};

Result DeinterleaverImplNativeCpu::validate() {
    JST_CHECK(DeinterleaverImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (candidate()->mode == "dab_time" && inputTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_DEINTERLEAVER_NATIVE_CPU] Mode 'dab_time' needs F32 soft bits ({}).", inputTensor.dtype());
        return Result::ERROR;
    }

    if (candidate()->mode == "atsc1_byte") {
        if (inputTensor.dtype() != DataType::U8) {
            JST_ERROR("[MODULE_DEINTERLEAVER_NATIVE_CPU] Mode 'atsc1_byte' needs U8 input ({}).",
                      inputTensor.dtype());
            return Result::ERROR;
        }
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::CF32 && inputTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_DEINTERLEAVER_NATIVE_CPU] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DeinterleaverImplNativeCpu::create() {
    JST_CHECK(DeinterleaverImpl::create());

    if (timeInterleaved) {
        if (input.dtype() == DataType::CF32) {
            ringCells.assign(ringBlocks * rowLength, CF32{});
        } else {
            ringValues.assign(ringBlocks * rowLength, 0.0f);
        }
        return Result::SUCCESS;
    }

    if (cifInterleaved) {
        cifRing.assign(kCifDepth * rowLength, 0.0f);
        cifHead = 0;
        cifsSeen = 0;
        return Result::SUCCESS;
    }

    if (!convolutional) {
        return Result::SUCCESS;
    }

    resetBytes();

    return Result::SUCCESS;
}

void DeinterleaverImplNativeCpu::resetBytes() {
    U64 storageBytes = 0;
    for (U64 index = 0; index < kBranches; ++index) {
        branchOffsets[index] = storageBytes;
        storageBytes += BranchLength(index);
    }
    branchStorage.assign(storageBytes, 0);
    branchHeads.fill(0);
    branch = 0;
    alignment.assign(kBranches * kAtsc1CodewordBytes - BranchLength(0) * kBranches, 0);
    alignmentHead = 0;
    positionDelay.fill(-1);
    positionHead = 0;
    rowsSeen = 0;
    fieldPosition = -1;
}

template<typename T>
Result DeinterleaverImplNativeCpu::permute() {
    const T* source = input.data<T>();
    T* destination = output.data<T>();
    const U32* permutation = permutationCpu.data<U32>();

    for (U64 row = 0; row < rowCount; ++row) {
        const T* sourceRow = source + row * rowLength;
        T* destinationRow = destination + row * rowLength;
        for (U64 column = 0; column < rowLength; ++column) {
            destinationRow[column] = sourceRow[permutation[column]];
        }
    }

    return Result::SUCCESS;
}

U8 DeinterleaverImplNativeCpu::delayByte(const U8 value) {
    U8 delayed = value;
    const U64 length = BranchLength(branch);
    if (length > 0) {
        U8& slot = branchStorage[branchOffsets[branch] + branchHeads[branch]];
        delayed = slot;
        slot = value;
        branchHeads[branch] = (branchHeads[branch] + 1) % length;
    }
    branch = (branch + 1) % kBranches;

    const U8 aligned = alignment[alignmentHead];
    alignment[alignmentHead] = delayed;
    alignmentHead = (alignmentHead + 1) % alignment.size();

    return aligned;
}

Result DeinterleaverImplNativeCpu::deinterleaveBytes() {
    U64 packetCount = 0;
    I64 firstFieldPacket = -1;
    JST_CHECK(readPacketAttributes(packetCount, firstFieldPacket));

    const U8* rows = input.data<U8>();
    U8* outputRows = output.data<U8>();
    U64 emitted = 0;
    I64 firstOutputFieldPacket = -1;

    for (U64 row = 0; row < packetCount; ++row) {
        if (static_cast<I64>(row) == firstFieldPacket) {
            if (fieldPosition < 0) {
                resetBytes();
            }
            fieldPosition = 0;
            branch = 0;
        }

        const U8* source = rows + row * kAtsc1CodewordBytes;
        U8* destination = outputRows + emitted * kAtsc1CodewordBytes;
        const bool ready = rowsSeen >= kBranches;
        for (U64 byte = 0; byte < kAtsc1CodewordBytes; ++byte) {
            const U8 value = delayByte(source[byte]);
            if (ready) {
                destination[byte] = value;
            }
        }

        const I64 outputPosition = positionDelay[positionHead];
        positionDelay[positionHead] = fieldPosition;
        positionHead = (positionHead + 1) % kBranches;
        if (fieldPosition >= 0) {
            fieldPosition = (fieldPosition + 1) % kFieldPackets;
        }

        if (ready) {
            if (outputPosition == 0 && firstOutputFieldPacket < 0) {
                firstOutputFieldPacket = static_cast<I64>(emitted);
            }
            ++emitted;
        }
        ++rowsSeen;
    }

    packetState->packetCount.store(emitted, std::memory_order_relaxed);
    packetState->firstFieldPacket.store(firstOutputFieldPacket, std::memory_order_relaxed);

    return (emitted > 0) ? Result::SUCCESS : Result::SKIP;
}

Result DeinterleaverImplNativeCpu::deinterleaveCifs() {
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(input, "packetCount", packetCount));
    const U64 rows = std::min(packetCount.value_or(rowCount), rowCount);

    F32* outputRows = output.data<F32>();
    U64 produced = 0;
    for (U64 row = 0; row < rows; ++row) {
        F32* slot = cifRing.data() + cifHead * rowLength;
        for (U64 index = 0; index < rowLength; ++index) {
            slot[index] = input.at<F32>(row, index);
        }
        ++cifsSeen;

        if (cifsSeen >= kCifDepth) {
            F32* target = outputRows + produced * rowLength;
            for (U64 index = 0; index < rowLength; ++index) {
                const U64 age = kCifDepth - 1 - kCifDelays[index % kCifDepth];
                target[index] = cifRing[((cifHead + kCifDepth - age) % kCifDepth) * rowLength + index];
            }
            ++produced;
        }
        cifHead = (cifHead + 1) % kCifDepth;
    }
    std::fill(outputRows + produced * rowLength, outputRows + rowCount * rowLength, 0.0f);
    packetState->packetCount.store(produced, std::memory_order_relaxed);

    return (produced > 0) ? Result::SUCCESS : Result::SKIP;
}

template<typename T>
Result DeinterleaverImplNativeCpu::deinterleaveTime() {
    DeinterleaverTimePlan plan;
    JST_CHECK(planTime(plan));

    T* ring = nullptr;
    if constexpr (std::is_same_v<T, CF32>) {
        ring = ringCells.data();
    } else {
        ring = ringValues.data();
    }

    const T* source = input.data<T>();
    for (U64 index = 0; index < plan.cells; ++index) {
        const U64 row = (plan.startRow + index) % plan.rows;
        const U64 absolute = plan.origin + index;
        const U64 delay = plan.rows * row + plan.base;
        if (absolute < delay) {
            continue;
        }
        const U64 target = absolute - delay;
        const U64 block = target / rowLength;
        if (block >= ringBlocks) {
            continue;
        }
        const U64 slot = (plan.baseBlock + block) & (ringBlocks - 1);
        ring[slot * rowLength + target % rowLength] = source[index];
    }

    T* destination = output.data<T>();
    for (U64 block = 0; block < plan.ready; ++block) {
        const U64 slot = (plan.baseBlock + block) & (ringBlocks - 1);
        std::copy_n(ring + slot * rowLength, rowLength, destination + block * rowLength);
    }

    return (plan.ready > 0) ? Result::SUCCESS : Result::SKIP;
}

Result DeinterleaverImplNativeCpu::computeSubmit() {
    if (timeInterleaved) {
        return (input.dtype() == DataType::CF32) ? deinterleaveTime<CF32>() : deinterleaveTime<F32>();
    }

    if (cifInterleaved) {
        return deinterleaveCifs();
    }

    if (convolutional) {
        return deinterleaveBytes();
    }

    if (input.dtype() == DataType::CF32) {
        return permute<CF32>();
    }

    return permute<F32>();
}

JST_REGISTER_MODULE(DeinterleaverImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
