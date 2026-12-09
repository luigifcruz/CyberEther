#include "module_impl.hh"

#include <any>

namespace Jetstream::Modules {

Result DabSuperframeImpl::validate() {
    if (!inputs().contains("frames")) {
        return Result::SUCCESS;
    }

    const Tensor& framesTensor = inputs().at("frames").tensor;
    if (!framesTensor.validShape() || framesTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (framesTensor.rank() != 2) {
        JST_ERROR("[MODULE_DAB_SUPERFRAME] Input 'frames' must have rank 2 ({}).", framesTensor.rank());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DabSuperframeImpl::define() {
    JST_CHECK(defineInterfaceInput("frames"));
    JST_CHECK(defineInterfaceOutput("stream"));

    JST_CHECK(defineReadout("audio", [this]() -> std::any { return audio.get(); }));
    JST_CHECK(defineReadout("accessUnits", [this]() -> std::any { return accessUnits.get(); }));
    JST_CHECK(defineReadout("failedUnits", [this]() -> std::any { return failedUnits.get(); }));

    return Result::SUCCESS;
}

Result DabSuperframeImpl::create() {
    frames = inputs().at("frames").tensor;
    rowCount = frames.shape(0);
    rowBytes = frames.shape(1);
    state = std::make_shared<DabSuperframeState>();

    JST_CHECK(stream.create(device(), DataType::U8, {2 * (rowCount + kFramesPerSuperframe) * rowBytes}));
    JST_CHECK(stream.setDerivedAttribute("byteCount", [state = state]() -> std::any {
        return state->byteCount.load(std::memory_order_relaxed);
    }));
    outputs()["stream"].produced(name(), "stream", stream);

    audio.publish(std::string("N/A"));
    accessUnits.publish(0);
    failedUnits.publish(0);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
