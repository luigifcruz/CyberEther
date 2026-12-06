#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct MpegtsDeframerImplNativeCpu : public MpegtsDeframerImpl,
                                     public NativeCpuRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result validate() final;

    Result computeSubmit() override;
};

Result MpegtsDeframerImplNativeCpu::validate() {
    JST_CHECK(MpegtsDeframerImpl::validate());

    for (const auto* port : {"payload", "valid"}) {
        if (!inputs().contains(port)) {
            continue;
        }

        const Tensor& tensor = inputs().at(port).tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != DataType::U8) {
            JST_ERROR("[MODULE_MPEGTS_DEFRAMER_NATIVE_CPU] Unsupported '{}' data type: {}.", port, tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result MpegtsDeframerImplNativeCpu::computeSubmit() {
    U64 activeCount = 0;
    JST_CHECK(readActiveCount(activeCount));

    const U8* rows = payload.data<U8>();
    const U8* flags = valid.data<U8>();
    std::array<U8, kPacketBytes> packet = {};
    packet[0] = kSyncByte;

    for (U64 row = 0; row < activeCount; ++row) {
        if (flags[row] == 0) {
            continue;
        }

        const U8* source = rows + row * rowBytes;
        if (!insertsSync && source[0] != kSyncByte) {
            continue;
        }
        std::copy(source, source + rowBytes, packet.begin() + (insertsSync ? 1 : 0));
        inspectPacket(packet.data());
        JST_CHECK(pendingPackets.push(packet.data(), kPacketBytes));
        ++validCount;
    }
    totalCount += activeCount;

    const U64 readyPackets = std::min(pendingPackets.size() / kPacketBytes, packetsPerTick);
    if (readyPackets > 0) {
        JST_CHECK(pendingPackets.pop(stream.data<U8>(), readyPackets * kPacketBytes));
    }
    writeNullPackets(readyPackets);
    publishCounters();

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(MpegtsDeframerImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
