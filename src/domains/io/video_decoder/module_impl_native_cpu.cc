#include <jetstream/memory/attributes.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

using Clock = std::chrono::steady_clock;

constexpr U64 kChannelCount = 2;
constexpr F32 kPixelScale = 1.0f / 255.0f;
constexpr F64 kMaximumDrift = 5.0;
constexpr F64 kMinimumAudioSeconds = 0.01;
constexpr F64 kMillisecondsPerSecond = 1000.0;
constexpr auto kIdle = std::chrono::milliseconds(10);

}  // namespace

struct VideoDecoderImplNativeCpu : public VideoDecoderImpl,
                                   public NativeCpuRuntimeContext,
                                   public Scheduler::Context {
 public:
    Result validate() final;

    bool bufferAcceptsInput() override;
    Result hasPendingCompute() override;
    Result computeSubmit() override;

 private:
    U64 minimumAudioSamples() const;
    F64 mediaTime(Clock::time_point now) const;
    std::optional<Clock::time_point> nextDeadline(Clock::time_point now) const;
    void updateClock(Clock::time_point now);
    void stage(F64 until);
    void publish();
    void publishReadouts();
    Extent2D<U64> displaySize() const;
    bool sizePending(const Extent2D<U64>& size) const;
    Result notifySize();
};

Result VideoDecoderImplNativeCpu::validate() {
    JST_CHECK(VideoDecoderImpl::validate());

    if (!inputs().contains("stream")) {
        return Result::SUCCESS;
    }

    const Tensor& streamTensor = inputs().at("stream").tensor;
    if (streamTensor.validShape() && streamTensor.size() > 0 && streamTensor.dtype() != DataType::U8) {
        JST_ERROR("[MODULE_VIDEO_DECODER_NATIVE_CPU] Unsupported 'stream' data type: {}.", streamTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

U64 VideoDecoderImplNativeCpu::minimumAudioSamples() const {
    return static_cast<U64>(static_cast<F64>(audioSampleRate) * kMinimumAudioSeconds);
}

F64 VideoDecoderImplNativeCpu::mediaTime(const Clock::time_point now) const {
    return mediaAnchor + std::chrono::duration<F64>(now - wallAnchor).count();
}

std::optional<Clock::time_point> VideoDecoderImplNativeCpu::nextDeadline(const Clock::time_point now) const {
    if (!playing || !session) {
        return std::nullopt;
    }

    const auto nextPicture = session->nextPictureTime();
    const auto nextAudio = session->nextAudioTime(minimumAudioSamples());
    std::optional<F64> nextMedia = nextPicture;
    if (nextAudio) {
        nextMedia = nextMedia ? std::min(*nextMedia, *nextAudio) : nextAudio;
    }
    if (!nextMedia) {
        return std::nullopt;
    }

    const auto offset = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<F64>(*nextMedia - mediaAnchor));
    return std::clamp(wallAnchor + offset, now, now + kIdle);
}

void VideoDecoderImplNativeCpu::updateClock(const Clock::time_point now) {
    const auto first = session->firstTime();
    if (!playing) {
        const bool buffered = session->bufferedDuration() * kMillisecondsPerSecond >= static_cast<F64>(bufferMs);
        if (first && (buffered || session->stalled())) {
            playing = true;
            mediaAnchor = *first;
            wallAnchor = now;
        }
        return;
    }

    if (!first) {
        playing = pendingPicture.has_value() || pendingSamples > 0;
        return;
    }

    if (std::abs(*first - mediaTime(now)) > kMaximumDrift) {
        mediaAnchor = *first;
        wallAnchor = now;
    }
}

void VideoDecoderImplNativeCpu::stage(const F64 until) {
    FfmpegPicture picture;
    U64 skipped = 0;
    if (session->takePicture(until, picture, skipped)) {
        skippedFrames += skipped + (pendingPicture.has_value() ? 1 : 0);
        pendingPicture = std::move(picture);
    }

    U64 dropped = 0;
    pendingSamples += session->takeAudio(until,
                                         audio.data<F32>() + pendingSamples * kChannelCount,
                                         audio.shape(0) - pendingSamples,
                                         dropped);
}

void VideoDecoderImplNativeCpu::publish() {
    if (pendingPicture) {
        F32* pixels = frame.data<F32>();
        std::transform(pendingPicture->pixels.begin(), pendingPicture->pixels.end(), pixels,
                       [](const U8 value) { return static_cast<F32>(value) * kPixelScale; });
        pendingPicture.reset();
        ++shownFrames;
        state->frameSequence.store(shownFrames, std::memory_order_relaxed);
    }

    state->sampleCount.store(pendingSamples, std::memory_order_relaxed);
    pendingSamples = 0;
}

void VideoDecoderImplNativeCpu::publishReadouts() {
    const std::string error = session->error();
    if (!error.empty()) {
        status.publish(error);
    } else if (playing) {
        status.publish(std::string("Playing"));
    } else {
        status.publish(std::string(session->firstTime() ? "Buffering" : "Waiting for stream"));
    }
    videoStream.publish(session->videoDescription());
    audioStream.publish(session->audioDescription());
    frames.publish(shownFrames);
    droppedFrames.publish(skippedFrames);
}

Extent2D<U64> VideoDecoderImplNativeCpu::displaySize() const {
    const auto [sourceWidth, sourceHeight] = session->displaySize();
    if (sourceWidth == 0 || sourceHeight == 0) {
        return {0, 0};
    }

    const F64 pixels = static_cast<F64>(sourceWidth) * static_cast<F64>(sourceHeight);
    const F64 scale = std::min({1.0,
                                static_cast<F64>(kMaximumSize) / static_cast<F64>(std::max(sourceWidth, sourceHeight)),
                                std::sqrt(static_cast<F64>(kMaximumPixels) / pixels)});
    return {
        std::max<U64>(1, static_cast<U64>(std::floor(static_cast<F64>(sourceWidth) * scale))),
        std::max<U64>(1, static_cast<U64>(std::floor(static_cast<F64>(sourceHeight) * scale))),
    };
}

bool VideoDecoderImplNativeCpu::sizePending(const Extent2D<U64>& size) const {
    const Extent2D<U64> unset = {0, 0};
    const bool current = size == Extent2D<U64>{width, height};
    return size != unset && size != notifiedSize && (!current || notifiedSize != unset);
}

Result VideoDecoderImplNativeCpu::notifySize() {
    const Extent2D<U64> size = displaySize();
    if (!sizePending(size)) {
        return Result::SUCCESS;
    }

    JST_CHECK(notifyBlock("size", size));
    notifiedSize = size;

    return Result::SUCCESS;
}

bool VideoDecoderImplNativeCpu::bufferAcceptsInput() {
    if (!session) {
        return false;
    }

    return session->freeBytes() >= stream.size();
}

Result VideoDecoderImplNativeCpu::hasPendingCompute() {
    if (!session) {
        return Result::TIMEOUT;
    }
    if (sizePending(displaySize())) {
        return Result::SUCCESS;
    }

    const auto now = Clock::now();
    const auto first = session->firstTime();

    if (!playing) {
        const bool buffered = session->bufferedDuration() * kMillisecondsPerSecond >= static_cast<F64>(bufferMs);
        if (first && (buffered || session->stalled())) {
            return Result::SUCCESS;
        }
        return Result::TIMEOUT;
    }

    const U64 minimumSamples = minimumAudioSamples();
    if (pendingPicture.has_value() || pendingSamples >= minimumSamples) {
        return Result::SUCCESS;
    }

    const F64 current = mediaTime(now);
    if (first && std::abs(*first - current) > kMaximumDrift) {
        return Result::SUCCESS;
    }

    const auto nextPicture = session->nextPictureTime();
    const auto nextAudio = session->nextAudioTime(minimumSamples);
    if ((nextPicture && *nextPicture <= current) || (nextAudio && *nextAudio <= current)) {
        return Result::SUCCESS;
    }

    if (const auto deadline = nextDeadline(now)) {
        Scheduler::Context::NotifyPendingComputeAt(*deadline);
    }

    return Result::TIMEOUT;
}

Result VideoDecoderImplNativeCpu::computeSubmit() {
    JST_CHECK(notifySize());

    if (bufferHasInput()) {
        std::optional<U64> byteCount;
        JST_CHECK(ReadAttribute(stream, "byteCount", byteCount));
        const U64 incoming = std::min(byteCount.value_or(stream.size()), stream.size());
        if (incoming > session->freeBytes()) {
            publishReadouts();
            return Result::YIELD;
        }
        if (incoming > 0) {
            JST_CHECK(session->push(stream.data<U8>(), incoming));
        }
    }

    const auto now = Clock::now();
    updateClock(now);
    if (playing) {
        stage(mediaTime(now));
    }

    const U64 minimumSamples = minimumAudioSamples();
    const bool due = pendingPicture.has_value() || pendingSamples >= minimumSamples;
    if (!due) {
        if (const auto deadline = nextDeadline(now)) {
            Scheduler::Context::NotifyPendingComputeAt(*deadline);
        }
        publishReadouts();
        return Result::SKIP;
    }

    publish();
    publishReadouts();
    if (const auto deadline = nextDeadline(now)) {
        Scheduler::Context::NotifyPendingComputeAt(*deadline);
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(VideoDecoderImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
