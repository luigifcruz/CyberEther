#include "module_impl.hh"

#include <cmath>
#include <vector>

#include <jetstream/memory/axis.hh>

namespace Jetstream::Modules {

Result PhaseCorrectionImpl::validate() {
    validatedBatchAxis.reset();
    validatedChannelAxis.reset();
    validatedChannelPhaseIncrements.clear();

    const auto& config = *candidate();
    if (config.phaseIncrements.empty()) {
        JST_ERROR("[MODULE_PHASE_CORRECTION] Phase increments cannot be empty.");
        return Result::ERROR;
    }
    for (const F64 increment : config.phaseIncrements) {
        if (!std::isfinite(increment)) {
            JST_ERROR("[MODULE_PHASE_CORRECTION] Phase increments must be finite.");
            return Result::ERROR;
        }
    }
    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    SignalAxes axes;
    if (ResolveSignalAxes(inputTensor, axes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_PHASE_CORRECTION] Input signal axis metadata is invalid.");
        return Result::ERROR;
    }

    const U64 channels = axes.channel ? inputTensor.shape(*axes.channel) : 1;
    if (config.phaseIncrements.size() != 1 && config.phaseIncrements.size() != channels) {
        JST_ERROR("[MODULE_PHASE_CORRECTION] Phase increments must have one entry or one "
                  "per channel ({}).",
                  channels);
        return Result::ERROR;
    }

    validatedBatchAxis = axes.batch;
    validatedChannelAxis = axes.channel;
    validatedChannelPhaseIncrements = config.phaseIncrements.size() == 1
        ? std::vector<F64>(channels, config.phaseIncrements.front())
        : config.phaseIncrements;

    return Result::SUCCESS;
}

Result PhaseCorrectionImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::DISCONTIGUOUS));
    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("signal"));
    return Result::SUCCESS;
}

Result PhaseCorrectionImpl::create() {
    input = inputs().at("signal").tensor;
    batchAxis = validatedBatchAxis;
    channelAxis = validatedChannelAxis;
    channelPhaseIncrements = validatedChannelPhaseIncrements;

    JST_CHECK(output.create(input.device(), input.dtype(), input.shape()));
    JST_CHECK(output.propagateAttributes(input));
    outputs()["signal"].produced(name(), "signal", output);

    return Result::SUCCESS;
}

Result PhaseCorrectionImpl::reconfigure() {
    const auto& config = *candidate();
    if (validatedChannelPhaseIncrements.size() != channelPhaseIncrements.size()) {
        return Result::RECREATE;
    }

    phaseIncrements = config.phaseIncrements;
    channelPhaseIncrements = validatedChannelPhaseIncrements;

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
