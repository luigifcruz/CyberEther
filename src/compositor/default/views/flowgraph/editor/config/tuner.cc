#include "tuner.hh"

#include <cmath>

namespace Jetstream {

Result FlowgraphConfigTunerField::update(Config config) {
    if (this->config.id != config.id) {
        pendingValue.reset();
        pendingStep.reset();
    }
    this->config = std::move(config);
    if (pendingValue && pendingValue->complete) {
        pendingValue.reset();
    }
    if (pendingStep && pendingStep->complete) {
        pendingStep.reset();
    }

    F64 value = 0.0;
    JST_CHECK(Parser::Deserialize(this->config.values, this->config.name, value));
    const std::string stepConfig = Parser::Get<std::string>(this->config.format, "step_config");
    F64 step = 0.0;
    const bool hasStep = !stepConfig.empty() && stepConfig != this->config.name && this->config.values.contains(stepConfig) &&
                         Parser::Deserialize(this->config.values, stepConfig, step) == Result::SUCCESS &&
                         std::isfinite(step) && step > 0.0;

    help.update(this->config.id, this->config.help);
    frame.update({
        .id = this->config.id,
        .label = this->config.label,
        .tooltip = help.overlay(),
        .content = &control,
    });
    control.update({
        .id = this->config.id + "Tuner",
        .value = pendingValue ? pendingValue->value : value,
        .step = pendingStep ? std::optional<F64>(pendingStep->value)
                            : (hasStep ? std::optional<F64>(step) : std::nullopt),
        .onChange = [this](const F64 next) {
            if (!this->config.onApply) {
                return;
            }
            Parser::Map patch;
            patch[this->config.name] = patchValue(this->config.name, next);
            pendingValue = std::make_shared<PendingValue>(next);
            this->config.onApply(std::move(patch), false,
                [submission = pendingValue](Result) {
                    submission->complete = true;
                });
        },
        .onStepChange = [this, stepConfig](const F64 next) {
            if (stepConfig.empty() || !this->config.onApply) {
                return;
            }
            Parser::Map patch;
            patch[stepConfig] = patchValue(stepConfig, next);
            pendingStep = std::make_shared<PendingValue>(next);
            this->config.onApply(std::move(patch), false,
                [submission = pendingStep](Result) {
                    submission->complete = true;
                });
        },
    });
    return Result::SUCCESS;
}

Sakura::Component& FlowgraphConfigTunerField::component() {
    return frame;
}

bool FlowgraphConfigTunerField::wide(const std::string& name) const {
    return config.values.contains(name) && config.values.at(name).type() == typeid(F64);
}

std::any FlowgraphConfigTunerField::patchValue(const std::string& name, const F64 next) const {
    if (wide(name)) {
        return next;
    }
    return static_cast<F32>(next);
}

}  // namespace Jetstream
