#include "audio.hh"

#include <algorithm>
#include <cmath>

namespace Jetstream {

Result FlowgraphConfigAudioField::update(Config config) {
    if (this->config.id != config.id) {
        pendingVolume.reset();
    }
    this->config = std::move(config);

    const F32 minVolume = Parser::Get<F32>(this->config.format, "min", 0.0f);
    const F32 maxVolume = Parser::Get<F32>(this->config.format, "max", 1.0f);
    F32 volume = 1.0f;
    JST_CHECK(Parser::Deserialize(this->config.values, this->config.name, volume));

    if (pendingVolume && pendingVolume->complete) {
        pendingVolume.reset();
    }

    frame.update({
        .id = this->config.id,
        .label = this->config.label,
        .content = &control,
    });

    control.update({
        .id = this->config.id + "Audio",
        .volume = pendingVolume ? pendingVolume->value : volume,
        .minVolume = minVolume,
        .maxVolume = maxVolume,
        .meter = {
            .id = this->config.id + "Meter",
            .channels = Parser::Get<U64>(this->config.liveState, "channels", 0),
            .levelLeft = Parser::Get<F32>(this->config.liveState, "levelLeft", 0.0f),
            .levelRight = Parser::Get<F32>(this->config.liveState, "levelRight", 0.0f),
            .peakLeft = Parser::Get<F32>(this->config.liveState, "peakLeft", 0.0f),
            .peakRight = Parser::Get<F32>(this->config.liveState, "peakRight", 0.0f),
        },
        .onVolumeChange = [this, minVolume, maxVolume](const F32 next) {
            if (!std::isfinite(next) || !this->config.onApply) {
                return;
            }
            const F32 clamped = std::clamp(next, minVolume, maxVolume);
            Parser::Map patch;
            patch[this->config.name] = clamped;
            pendingVolume = std::make_shared<PendingVolume>(clamped);
            this->config.onApply(std::move(patch), true,
                [submission = pendingVolume](Result) {
                    submission->complete = true;
                });
        },
    });

    return Result::SUCCESS;
}

Sakura::Component& FlowgraphConfigAudioField::component() {
    return frame;
}

}  // namespace Jetstream
