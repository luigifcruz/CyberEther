#include <cmath>

#include "module_impl.hh"

namespace Jetstream::Modules {

Result SquelchImpl::validate() {
    const auto& config = *candidate();

    if (!std::isfinite(config.threshold) || config.threshold < 0.0f) {
        JST_ERROR("[MODULE_SQUELCH] Invalid threshold '{}', must be non-negative.", config.threshold);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result SquelchImpl::define() {
    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("signal"));

    JST_CHECK(defineReadout("passing", [this]() -> std::any { return passingState.get(); }));
    JST_CHECK(defineReadout("amplitude", [this]() -> std::any { return amplitudeState.get(); }));

    return Result::SUCCESS;
}

Result SquelchImpl::create() {
    const Tensor& inputTensor = inputs().at("signal").tensor;

    input = inputTensor;
    output = input.clone();
    outputs()["signal"].produced(name(), "signal", output);

    passingState.publish(false);
    amplitudeState.publish(0.0f);

    return Result::SUCCESS;
}

Result SquelchImpl::destroy() {
    passingState.publish(false);
    amplitudeState.publish(0.0f);
    return Result::SUCCESS;
}

Result SquelchImpl::reconfigure() {
    const auto& config = *candidate();

    const F32 eps = 1e-6f;

    if (std::abs(config.threshold - threshold) > eps) {
        threshold = config.threshold;
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
