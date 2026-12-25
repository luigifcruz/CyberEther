#include <algorithm>
#include <atomic>
#include <memory>
#include <optional>
#include <vector>

#include <jetstream/detail/module_impl.hh>
#include <jetstream/domains/dsp/dvbs2_transport/module.hh>
#include <jetstream/memory/attributes.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/snapshot.hh>

#include "transport.hh"

namespace Jetstream::Modules {

namespace {

using detail::dvbs2::Transport;

struct StreamCount {
    std::atomic<U64> bytes{0};
};

}  // namespace

struct Dvbs2TransportImplNativeCpu : public Module::Impl,
                                    public DynamicConfig<Dvbs2Transport>,
                                    public NativeCpuRuntimeContext,
                                    public Scheduler::Context {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result computeSubmit() override;

 private:
    Tensor payload;
    Tensor valid;
    Tensor sequence;
    Tensor stream;
    U64 rows = 0;
    U64 rowBytes = 0;
    U64 badFrames = 0;
    U64 observedFrames = 0;
    U64 failedFrames = 0;
    U64 badPackets = 0;
    std::optional<U64> previous;
    std::vector<Transport::Packet> packets;
    Transport transport;
    std::shared_ptr<StreamCount> count;
    Tools::Snapshot<U64> badFramesReadout{0};
    Tools::Snapshot<F64> fer{-1.0};
    Tools::Snapshot<U64> badPacketsReadout{0};
};

Result Dvbs2TransportImplNativeCpu::validate() {
    if (!inputs().contains("payload") || !inputs().at("payload").tensor.validShape()) {
        return Result::SUCCESS;
    }
    const auto& data = inputs().at("payload").tensor;
    if (data.rank() != 2 || data.dtype() != DataType::U8 || !data.contiguous()) {
        JST_ERROR("[MODULE_DVBS2_TRANSPORT] Expected contiguous BBFRAME byte rows.");
        return Result::ERROR;
    }
    const auto validateRows = [&](const char* port, DataType type) {
        if (!inputs().contains(port) || !inputs().at(port).tensor.validShape()) {
            return true;
        }
        const auto& tensor = inputs().at(port).tensor;
        return tensor.shape() == Shape{data.shape().front()} && tensor.dtype() == type && tensor.contiguous();
    };
    if (!validateRows("valid", DataType::U8) || !validateRows("sequence", DataType::U64)) {
        JST_ERROR("[MODULE_DVBS2_TRANSPORT] Expected one validity and sequence value per BBFRAME.");
        return Result::ERROR;
    }
    return Result::SUCCESS;
}

Result Dvbs2TransportImplNativeCpu::define() {
    JST_CHECK(defineInterfaceInput("payload"));
    JST_CHECK(defineInterfaceInput("valid"));
    JST_CHECK(defineInterfaceInput("sequence"));
    JST_CHECK(defineInterfaceOutput("stream"));
    JST_CHECK(defineReadout("badFrames", [this]() -> std::any { return badFramesReadout.get(); }));
    JST_CHECK(defineReadout("fer", [this]() -> std::any { return fer.get(); }));
    JST_CHECK(defineReadout("badPackets", [this]() -> std::any { return badPacketsReadout.get(); }));
    return Result::SUCCESS;
}

Result Dvbs2TransportImplNativeCpu::create() {
    payload = inputs().at("payload").tensor;
    valid = inputs().at("valid").tensor;
    sequence = inputs().at("sequence").tensor;
    rows = payload.shape().front();
    rowBytes = payload.shape().back();
    const U64 packetsPerRow = (rowBytes + Transport::kPacketBytes - 1) / Transport::kPacketBytes;
    packets.resize(packetsPerRow);
    count = std::make_shared<StreamCount>();
    JST_CHECK(stream.create(device(), DataType::U8, {rows * packetsPerRow * Transport::kPacketBytes}));
    JST_CHECK(stream.setDerivedAttribute("byteCount", [state = count]() -> std::any {
        return state->bytes.load(std::memory_order_relaxed);
    }));
    outputs()["stream"].produced(name(), "stream", stream);
    return Result::SUCCESS;
}

Result Dvbs2TransportImplNativeCpu::computeSubmit() {
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(payload, "packetCount", packetCount));
    const U64 active = std::min(rows, packetCount.value_or(rows));
    U64 bytes = 0;
    for (U64 row = 0; row < active; ++row) {
        const U64 frame = sequence.data<U64>()[row];
        if (previous && frame != *previous + 1) {
            transport.reset();
        }
        previous = frame;
        // A BCH-verified payload need not have clean inner LDPC parity.
        const bool fecValid = valid.data<U8>()[row] != 0;
        const auto batch = transport.push({payload.data<U8>() + row * rowBytes, rowBytes}, fecValid, packets);
        badFrames += !batch.headerValid || batch.discontinuity;
        ++observedFrames;
        failedFrames += !batch.headerValid;
        badPackets += batch.crcFailures;
        for (const auto& packet : std::span(packets).first(batch.packetCount)) {
            std::copy(packet.begin(), packet.end(), stream.data<U8>() + bytes);
            bytes += packet.size();
        }
    }
    badFramesReadout.publish(badFrames);
    if (active != 0) {
        fer.publish(static_cast<F64>(failedFrames) / observedFrames);
    }
    badPacketsReadout.publish(badPackets);
    count->bytes.store(bytes, std::memory_order_relaxed);
    return bytes == 0 ? Result::SKIP : Result::SUCCESS;
}

JST_REGISTER_MODULE(Dvbs2TransportImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
