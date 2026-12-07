#include "recording.hh"

namespace Jetstream {

Result FlowgraphConfigRecordingField::update(Config config) {
    if (this->config.id != config.id) {
        pendingRecording.reset();
    }
    this->config = std::move(config);

    bool requested = false;
    JST_CHECK(Parser::Deserialize(this->config.values, "recording", requested));
    std::string filepath;
    if (this->config.values.contains("filepath")) {
        JST_CHECK(Parser::Deserialize(this->config.values, "filepath", filepath));
    }

    if (pendingRecording && pendingRecording->complete) {
        pendingRecording.reset();
    }

    frame.update({
        .id = this->config.id,
        .label = this->config.label,
        .content = &control,
    });

    control.update({
        .id = this->config.id + "Recorder",
        .recording = pendingRecording ? pendingRecording->value : requested,
        .active = Parser::Get<bool>(this->config.liveState, "active", false),
        .ready = !filepath.empty(),
        .bytesWritten = Parser::Get<U64>(this->config.liveState, "bytesWritten", 0),
        .dataBytes = Parser::Get<U64>(this->config.liveState, "dataBytes", 0),
        .throughputMBs = Parser::Get<F32>(this->config.liveState, "throughput", 0.0f),
        .sampleRate = Parser::Get<F32>(this->config.liveState, "sampleRate", 0.0f),
        .sampleSize = Parser::Get<U64>(this->config.liveState, "sampleSize", 0),
        .onRecordingChange = [this](const bool next) {
            if (!this->config.onApply) {
                return;
            }
            Parser::Map patch;
            patch["recording"] = next;
            pendingRecording = std::make_shared<PendingToggle>(next);
            this->config.onApply(std::move(patch), false,
                [submission = pendingRecording](Result) {
                    submission->complete = true;
                });
        },
    });

    return Result::SUCCESS;
}

Sakura::Component& FlowgraphConfigRecordingField::component() {
    return frame;
}

}  // namespace Jetstream
