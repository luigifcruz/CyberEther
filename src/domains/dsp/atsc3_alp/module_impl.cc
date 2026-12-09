#include "module_impl.hh"

#include <any>

namespace Jetstream::Modules {

Result Atsc3AlpImpl::validate() {
    if (!inputs().contains("payload")) {
        return Result::SUCCESS;
    }

    const Tensor& payloadTensor = inputs().at("payload").tensor;
    if (!payloadTensor.validShape() || payloadTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (payloadTensor.rank() != 2) {
        JST_ERROR("[MODULE_ATSC3_ALP] Input 'payload' must have rank 2 ({}).", payloadTensor.rank());
        return Result::ERROR;
    }

    if (inputs().contains("valid")) {
        const Tensor& validTensor = inputs().at("valid").tensor;
        if (validTensor.validShape() && validTensor.size() != payloadTensor.shape(0)) {
            JST_ERROR("[MODULE_ATSC3_ALP] Input 'valid' ({}) must hold one flag per payload row ({}).",
                      validTensor.size(), payloadTensor.shape(0));
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc3AlpImpl::define() {
    JST_CHECK(defineInterfaceInput("payload"));
    JST_CHECK(defineInterfaceInput("valid"));
    JST_CHECK(defineInterfaceOutput("packets"));

    JST_CHECK(defineReadout("alpPackets", [this]() -> std::any { return alpPackets.get(); }));
    JST_CHECK(defineReadout("datagrams", [this]() -> std::any { return datagrams.get(); }));
    JST_CHECK(defineReadout("skippedPackets", [this]() -> std::any { return skippedPackets.get(); }));
    JST_CHECK(defineReadout("serviceTable", [this]() -> std::any { return serviceTable.get(); }));

    return Result::SUCCESS;
}

Result Atsc3AlpImpl::create() {
    payload = inputs().at("payload").tensor;
    valid = inputs().at("valid").tensor;
    rowCount = payload.shape(0);
    rowBytes = payload.shape(1);
    state = std::make_shared<Atsc3AlpState>();

    const U64 capacity = 2 * rowCount * rowBytes + kMaximumDatagramBytes + 2 * kLengthBytes;
    JST_CHECK(packets.create(device(), DataType::U8, {capacity}));
    JST_CHECK(packets.setDerivedAttribute("datagramCount", [state = state]() -> std::any {
        return state->datagramCount.load(std::memory_order_relaxed);
    }));
    JST_CHECK(packets.setDerivedAttribute("serviceList", [state = state]() -> std::any {
        return state->serviceList.get();
    }));
    outputs()["packets"].produced(name(), "packets", packets);

    alpPackets.publish(0);
    datagrams.publish(0);
    skippedPackets.publish(0);
    serviceTable.publish(Parser::Map{});

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
