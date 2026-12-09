#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/memory/attributes.hh>

#include <algorithm>
#include <any>
#include <optional>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U32 kRandomizerSeed = 0x018F;
constexpr U32 kRandomizerFeedback = 0xD31C;

}  // namespace

struct Atsc1DerandomizerImplNativeCpu : public Atsc1DerandomizerImpl,
                                        public NativeCpuRuntimeContext,
                                        public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    std::vector<U8> randomizer;
    I64 fieldPacket = -1;
};

Result Atsc1DerandomizerImplNativeCpu::validate() {
    JST_CHECK(Atsc1DerandomizerImpl::validate());

    for (const char* key : {"payload", "valid"}) {
        if (!inputs().contains(key)) {
            continue;
        }
        const Tensor& tensor = inputs().at(key).tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != DataType::U8) {
            JST_ERROR("[MODULE_ATSC1_DERANDOMIZER_NATIVE_CPU] Unsupported '{}' data type: {}.", key, tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc1DerandomizerImplNativeCpu::create() {
    JST_CHECK(Atsc1DerandomizerImpl::create());

    randomizer.assign(static_cast<U64>(kFieldPackets) * kPacketBytes, 0);
    U32 state = kRandomizerSeed;
    for (U8& value : randomizer) {
        value = static_cast<U8>(((state & 0x0004) << 5) |
                                ((state & 0x0008) << 3) |
                                ((state & 0x0010) << 1) |
                                ((state & 0x0020) >> 1) |
                                ((state & 0x0200) >> 6) |
                                ((state & 0x1000) >> 10) |
                                ((state & 0x2000) >> 12) |
                                ((state & 0x8000) >> 15));
        state = (state & 1u) ? ((state >> 1) ^ kRandomizerFeedback) : (state >> 1);
    }
    fieldPacket = -1;

    return Result::SUCCESS;
}

Result Atsc1DerandomizerImplNativeCpu::computeSubmit() {
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(inputPayload, "packetCount", packetCount));
    const U64 activeCount = std::min(packetCount.value_or(batchCount), batchCount);

    std::any first;
    JST_CHECK(ReadAttribute(inputPayload, "firstFieldPacket", first));
    I64 firstFieldPacket = -1;
    if (first.has_value()) {
        if (first.type() != typeid(I64)) {
            return AttributeTypeError("firstFieldPacket", "I64", first);
        }
        firstFieldPacket = std::any_cast<I64>(first);
    }

    const U8* allInputs = inputPayload.data<U8>();
    const U8* allInputValid = inputValid.data<U8>();
    U8* allPayloads = payload.data<U8>();
    U8* allValid = valid.data<U8>();

    for (U64 row = 0; row < batchCount; ++row) {
        const U8* source = allInputs + row * kPacketBytes;
        U8* destination = allPayloads + row * kPacketBytes;

        if (row >= activeCount) {
            std::copy(source, source + kPacketBytes, destination);
            allValid[row] = 0;
            continue;
        }

        if (static_cast<I64>(row) == firstFieldPacket) {
            fieldPacket = 0;
        }

        if (fieldPacket < 0) {
            std::copy(source, source + kPacketBytes, destination);
            allValid[row] = 0;
            continue;
        }

        const U8* sequence = randomizer.data() + static_cast<U64>(fieldPacket) * kPacketBytes;
        for (U64 index = 0; index < kPacketBytes; ++index) {
            destination[index] = source[index] ^ sequence[index];
        }
        allValid[row] = allInputValid[row];
        fieldPacket = (fieldPacket + 1) % kFieldPackets;
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(Atsc1DerandomizerImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
