#include "playback.hh"

#include <algorithm>
#include <cmath>

namespace Jetstream {

Result FlowgraphConfigPlaybackField::update(Config config) {
    if (this->config.id != config.id) {
        pendingPlaying.reset();
        pendingLoop.reset();
        pendingPosition.reset();
        pendingBounds.reset();
    }
    this->config = std::move(config);

    playing = true;
    loop = true;
    startPosition = 0.0f;
    endPosition = 1.0f;

    JST_CHECK(Parser::Deserialize(this->config.values, "playing", playing));
    JST_CHECK(Parser::Deserialize(this->config.values, "loop", loop));
    if (this->config.values.contains("startPosition")) {
        JST_CHECK(Parser::Deserialize(this->config.values, "startPosition", startPosition));
    }
    if (this->config.values.contains("endPosition")) {
        JST_CHECK(Parser::Deserialize(this->config.values, "endPosition", endPosition));
    }
    if (!std::isfinite(startPosition) || !std::isfinite(endPosition) ||
        startPosition < 0.0f || endPosition > 1.0f || startPosition >= endPosition) {
        startPosition = 0.0f;
        endPosition = 1.0f;
    }

    const bool loaded = Parser::Get<bool>(this->config.playbackState, "loaded", false);
    const bool streaming = Parser::Get<bool>(this->config.playbackState, "streaming", false);
    lastSeekApplied = Parser::Get<U64>(this->config.playbackState, "seekApplied", 0);
    seekable = loaded && !streaming;
    const F32 livePosition = Parser::Get<F32>(this->config.playbackState, "progress", startPosition);
    const U64 fileSize = Parser::Get<U64>(this->config.playbackState, "fileSize", 0);
    const U64 currentBytes = Parser::Get<U64>(this->config.playbackState, "currentPosition", 0);
    const F32 sampleRate = Parser::Get<F32>(this->config.playbackState, "sampleRate", 0.0f);
    const U64 sampleSize = Parser::Get<U64>(this->config.playbackState, "sampleSize", 0);
    const F32 throughputMBs = Parser::Get<F32>(this->config.playbackState, "throughput", 0.0f);

    if (pendingPlaying && pendingPlaying->complete) {
        pendingPlaying.reset();
    }
    if (pendingLoop && pendingLoop->complete) {
        pendingLoop.reset();
    }
    if (pendingPosition && pendingPosition->complete) {
        if (pendingPosition->failed || lastSeekApplied != pendingSeekBaseline) {
            pendingPosition.reset();
        }
    }
    if (pendingBounds && pendingBounds->complete) {
        pendingBounds.reset();
    }

    const bool displayPlaying = pendingPlaying ? pendingPlaying->value : playing;
    const bool displayLoop = pendingLoop ? pendingLoop->value : loop;
    const F32 displayStart = pendingBounds ? pendingBounds->value.first : startPosition;
    const F32 displayEnd = pendingBounds ? pendingBounds->value.second : endPosition;
    const F32 displayPosition = pendingPosition ? pendingPosition->value : livePosition;

    frame.update({
        .id = this->config.id,
        .label = this->config.label,
        .content = &control,
    });

    control.update({
        .id = this->config.id + "Playback",
        .playing = displayPlaying,
        .loop = displayLoop,
        .loaded = loaded,
        .streaming = streaming,
        .position = displayPosition,
        .startPosition = displayStart,
        .endPosition = displayEnd,
        .fileSize = fileSize,
        .currentBytes = currentBytes,
        .sampleRate = sampleRate,
        .sampleSize = sampleSize,
        .throughputMBs = throughputMBs,
        .onPlayingChange = [this](const bool nextPlaying) {
            if (!this->config.onApply) {
                return;
            }
            Parser::Map patch;
            patch["playing"] = nextPlaying;
            pendingPlaying = std::make_shared<PendingValue<bool>>(nextPlaying);
            this->config.onApply(std::move(patch), true,
                [submission = pendingPlaying](Result) {
                    submission->complete = true;
                });
        },
        .onLoopChange = [this](const bool nextLoop) {
            if (!this->config.onApply) {
                return;
            }
            Parser::Map patch;
            patch["loop"] = nextLoop;
            pendingLoop = std::make_shared<PendingValue<bool>>(nextLoop);
            this->config.onApply(std::move(patch), true,
                [submission = pendingLoop](Result) {
                    submission->complete = true;
                });
        },
        .onSeek = [this](const F32 nextPosition) {
            if (!seekable || !std::isfinite(nextPosition) || !this->config.onInvoke) {
                return;
            }
            const F32 target = std::clamp(nextPosition, 0.0f, 1.0f);
            Parser::Map args;
            args["position"] = target;
            pendingSeekBaseline = lastSeekApplied;
            pendingPosition = std::make_shared<PendingValue<F32>>(target);
            this->config.onInvoke("seek", std::move(args),
                [submission = pendingPosition](const Result result) {
                    submission->failed = result != Result::SUCCESS;
                    submission->complete = true;
                });
        },
        .onBoundsChange = [this](const F32 nextStart, const F32 nextEnd) {
            if (!std::isfinite(nextStart) || !std::isfinite(nextEnd) || !this->config.onApply) {
                return;
            }
            const F32 clampedStart = std::clamp(nextStart, 0.0f, 1.0f);
            const F32 clampedEnd = std::clamp(nextEnd, 0.0f, 1.0f);
            if (clampedStart >= clampedEnd) {
                return;
            }
            Parser::Map patch;
            patch["startPosition"] = clampedStart;
            patch["endPosition"] = clampedEnd;
            pendingBounds = std::make_shared<PendingValue<std::pair<F32, F32>>>(
                std::pair<F32, F32>{clampedStart, clampedEnd});
            this->config.onApply(std::move(patch), true,
                [submission = pendingBounds](Result) {
                    submission->complete = true;
                });
        },
    });

    return Result::SUCCESS;
}

Sakura::Component& FlowgraphConfigPlaybackField::component() {
    return frame;
}

}  // namespace Jetstream
