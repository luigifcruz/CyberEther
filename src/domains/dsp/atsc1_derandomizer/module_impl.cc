#include "module_impl.hh"

namespace Jetstream::Modules {

Result Atsc1DerandomizerImpl::validate() {
    if (!inputs().contains("payload") || !inputs().contains("valid")) {
        return Result::SUCCESS;
    }

    const Tensor& payloadTensor = inputs().at("payload").tensor;
    const Tensor& validTensor = inputs().at("valid").tensor;
    if (!payloadTensor.validShape() || payloadTensor.size() == 0 || !validTensor.validShape() ||
        validTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (payloadTensor.rank() != 2) {
        JST_ERROR("[MODULE_ATSC1_DERANDOMIZER] Input 'payload' must have rank 2 ({}).", payloadTensor.rank());
        return Result::ERROR;
    }

    if (payloadTensor.shape(1) != kPacketBytes) {
        JST_ERROR("[MODULE_ATSC1_DERANDOMIZER] Input 'payload' rows must have {} bytes ({}).",
                  kPacketBytes, payloadTensor.shape(1));
        return Result::ERROR;
    }

    if (validTensor.rank() != 1) {
        JST_ERROR("[MODULE_ATSC1_DERANDOMIZER] Input 'valid' must have rank 1 ({}).", validTensor.rank());
        return Result::ERROR;
    }

    if (validTensor.size() != payloadTensor.shape(0)) {
        JST_ERROR("[MODULE_ATSC1_DERANDOMIZER] Input 'valid' size ({}) must match the payload rows ({}).",
                  validTensor.size(), payloadTensor.shape(0));
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result Atsc1DerandomizerImpl::define() {
    JST_CHECK(defineInterfaceInput("payload"));
    JST_CHECK(defineInterfaceInput("valid"));
    JST_CHECK(defineInterfaceOutput("payload"));
    JST_CHECK(defineInterfaceOutput("valid"));

    return Result::SUCCESS;
}

Result Atsc1DerandomizerImpl::create() {
    inputPayload = inputs().at("payload").tensor;
    inputValid = inputs().at("valid").tensor;
    batchCount = inputPayload.shape(0);

    JST_CHECK(payload.create(device(), DataType::U8, inputPayload.shape()));
    JST_CHECK(payload.propagateAttributes(inputPayload));
    outputs()["payload"].produced(name(), "payload", payload);

    JST_CHECK(valid.create(device(), DataType::U8, {batchCount}));
    outputs()["valid"].produced(name(), "valid", valid);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
