#include "module_impl.hh"

#include <any>
#include <optional>

#include <jetstream/memory/attributes.hh>

namespace Jetstream::Modules {

Result DabFrameSyncImpl::validate() {
    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& signalTensor = inputs().at("signal").tensor;
    if (!signalTensor.validShape() || signalTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (signalTensor.rank() != 1) {
        JST_ERROR("[MODULE_DAB_FRAME_SYNC] Input 'signal' must have rank 1 ({}).", signalTensor.rank());
        return Result::ERROR;
    }

    std::optional<F32> sampleRate;
    JST_CHECK(ReadAttribute(signalTensor, "sampleRate", sampleRate));
    if (sampleRate && *sampleRate != static_cast<F32>(kSampleRate)) {
        JST_ERROR("[MODULE_DAB_FRAME_SYNC] Input sample rate must be 2.048 MHz ({}).", *sampleRate);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DabFrameSyncImpl::define() {
    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("frame"));

    JST_CHECK(defineReadout("locked", [this]() -> std::any { return locked.get(); }));
    JST_CHECK(defineReadout("carrierOffset", [this]() -> std::any { return carrierOffset.get(); }));

    return Result::SUCCESS;
}

Result DabFrameSyncImpl::create() {
    signal = inputs().at("signal").tensor;

    JST_CHECK(frame.create(device(), DataType::CF32, {kFrameSamples}));
    JST_CHECK(frame.propagateAttributes(signal));
    frameState = std::make_shared<DabFrameState>();
    JST_CHECK(frame.setDerivedAttribute("phaseIncrement", [state = frameState]() -> std::any {
        return state->phaseIncrement.load(std::memory_order_relaxed);
    }));
    outputs()["frame"].produced(name(), "frame", frame);

    locked.publish(false);
    carrierOffset.publish(0.0f);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
