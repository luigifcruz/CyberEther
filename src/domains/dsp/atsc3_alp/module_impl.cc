#include "module_impl.hh"

#include <any>

#include <jetstream/tools/numeric.hh>

namespace Jetstream::Modules {

Result Atsc3AlpImpl::validate() {
    validatedHasCore = false;
    validatedCapacity = kLengthBytes;

    const bool hasCorePayload = inputs().contains("corePayload");
    const bool hasCoreValid = inputs().contains("coreValid");
    if (hasCorePayload != hasCoreValid) {
        JST_ERROR("[MODULE_ATSC3_ALP] Inputs 'corePayload' and 'coreValid' come together.");
        return Result::ERROR;
    }
    validatedHasCore = hasCorePayload;

    if (inputs().contains("payload")) {
        const Tensor& payloadTensor = inputs().at("payload").tensor;
        if (payloadTensor.validShape() && payloadTensor.size() > 0) {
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
        }
    }

    if (hasCorePayload) {
        const Tensor& corePayloadTensor = inputs().at("corePayload").tensor;
        if (corePayloadTensor.validShape() && corePayloadTensor.size() > 0) {
            if (corePayloadTensor.rank() != 2) {
                JST_ERROR("[MODULE_ATSC3_ALP] Input 'corePayload' must have rank 2 ({}).", corePayloadTensor.rank());
                return Result::ERROR;
            }

            const Tensor& coreValidTensor = inputs().at("coreValid").tensor;
            if (coreValidTensor.validShape() && coreValidTensor.size() != corePayloadTensor.shape(0)) {
                JST_ERROR("[MODULE_ATSC3_ALP] Input 'coreValid' ({}) must hold one flag per core payload row ({}).",
                          coreValidTensor.size(), corePayloadTensor.shape(0));
                return Result::ERROR;
            }
        }
    }

    for (const char* key : {"payload", "corePayload"}) {
        if (!inputs().contains(key)) {
            continue;
        }

        U64 layerBytes = 0;
        if (!detail::CheckedMultiply(inputs().at(key).tensor.size(), 2, layerBytes) ||
            !detail::CheckedAdd(layerBytes, kMaximumDatagramBytes + kLengthBytes, layerBytes) ||
            !detail::CheckedAdd(validatedCapacity, layerBytes, validatedCapacity)) {
            JST_ERROR("[MODULE_ATSC3_ALP] Input '{}' size ({}) overflows the packet buffer size.",
                      key, inputs().at(key).tensor.size());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc3AlpImpl::define() {
    JST_CHECK(defineInterfaceInput("payload"));
    JST_CHECK(defineInterfaceInput("valid"));
    if (inputs().contains("corePayload")) {
        JST_CHECK(defineInterfaceInput("corePayload"));
        JST_CHECK(defineInterfaceInput("coreValid"));
    }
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
    hasCore = validatedHasCore;
    rowCount = payload.shape(0);
    rowBytes = payload.shape(1);
    coreRowCount = 0;
    coreRowBytes = 0;
    if (hasCore) {
        corePayload = inputs().at("corePayload").tensor;
        coreValid = inputs().at("coreValid").tensor;
        coreRowCount = corePayload.shape(0);
        coreRowBytes = corePayload.shape(1);
    }
    state = std::make_shared<Atsc3AlpState>();

    JST_CHECK(packets.create(device(), DataType::U8, {validatedCapacity}));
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
