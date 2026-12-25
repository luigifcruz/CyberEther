// TODO: Explore batching UDP transmissions to reduce overhead and improve throughput.

#include <algorithm>
#include <optional>

#include <jetstream/memory/attributes.hh>

#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct UdpTransmitterImplNativeCpu : public UdpTransmitterImpl,
                                     public NativeCpuRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result computeSubmit() override;
};

Result UdpTransmitterImplNativeCpu::computeSubmit() {
    const auto& input = inputs().at("buffer").tensor;
    const auto* data = static_cast<const U8*>(input.data());
    std::optional<U64> byteCount;
    JST_CHECK(ReadAttribute(input, "byteCount", byteCount));
    const U64 elementBytes = input.elementSize();
    const U64 totalBytes = std::min(byteCount.value_or(input.sizeBytes()), input.sizeBytes()) /
                           elementBytes * elementBytes;

    U64 sentBytes = 0;
    U64 dropped = 0;
    for (U64 offset = 0; offset < totalBytes; offset += payloadBytes) {
        const U64 size = std::min(payloadBytes, totalBytes - offset);
        const Result result = socket.send(data + offset, size);
        if (result == Result::SUCCESS) {
            sentBytes += size;
        } else if (result == Result::TIMEOUT) {
            dropped += (totalBytes - offset + payloadBytes - 1) / payloadBytes;
            break;
        } else {
            dropped += 1;
        }
    }

    if (dropped > 0) {
        if (!warnedDrop) {
            JST_WARN("[MODULE_UDP_TRANSMITTER] Failed to send packets to '{}' port {}.",
                     address, port);
            warnedDrop = true;
        }
        droppedPackets.publish(droppedPackets.get() + dropped);
    }

    updateThroughput(sentBytes);

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(UdpTransmitterImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
