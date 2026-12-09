#include "squelch.hh"

#include <cmath>

namespace Jetstream {

Result FlowgraphConfigSquelchField::update(Config config) {
    if (this->config.id != config.id) {
        pendingThreshold.reset();
    }
    this->config = std::move(config);

    F32 threshold = 0.0f;
    JST_CHECK(Parser::Deserialize(this->config.values, this->config.name, threshold));

    if (pendingThreshold && pendingThreshold->complete) {
        pendingThreshold.reset();
    }

    frame.update({
        .id = this->config.id,
        .label = this->config.label,
        .content = &control,
    });

    control.update({
        .id = this->config.id + "Squelch",
        .threshold = pendingThreshold ? pendingThreshold->value : threshold,
        .level = Parser::Get<F32>(this->config.liveState, "level", 0.0f),
        .open = Parser::Get<bool>(this->config.liveState, "open", false),
        .onThresholdChange = [this](const F32 next) {
            if (!std::isfinite(next) || next < 0.0f || !this->config.onApply) {
                return;
            }
            Parser::Map patch;
            patch[this->config.name] = next;
            pendingThreshold = std::make_shared<PendingThreshold>(next);
            this->config.onApply(std::move(patch), true,
                [submission = pendingThreshold](Result) {
                    submission->complete = true;
                });
        },
    });

    return Result::SUCCESS;
}

Sakura::Component& FlowgraphConfigSquelchField::component() {
    return frame;
}

}  // namespace Jetstream
