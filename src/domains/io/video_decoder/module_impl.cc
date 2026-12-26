#include "module_impl.hh"

#include <algorithm>
#include <any>

#include <jetstream/memory/axis.hh>

namespace Jetstream::Modules {

namespace {

constexpr U64 kPixelBytes = 3;
constexpr U64 kChannelCount = 2;
constexpr U64 kPictureMemory = 256 * 1024 * 1024;
constexpr U64 kMinimumPictures = 4;
constexpr U64 kMaximumPictures = 120;
constexpr U64 kAudioMarginMs = 2000;
constexpr U64 kMillisecondsPerSecond = 1000;

}  // namespace

Result VideoDecoderImpl::validate() {
    const auto& config = *candidate();

    if (config.width == 0 || config.height == 0 || config.width > kMaximumSize || config.height > kMaximumSize) {
        JST_ERROR("[MODULE_VIDEO_DECODER] Frame size {}x{} must be between 1 and {} pixels per side.",
                  config.width, config.height, kMaximumSize);
        return Result::ERROR;
    }

    if (std::find(kInputFormats.begin(), kInputFormats.end(), config.inputFormat) == kInputFormats.end()) {
        JST_ERROR("[MODULE_VIDEO_DECODER] Input format '{}' is not one of {}.",
                  config.inputFormat, jst::fmt::join(kInputFormats, ", "));
        return Result::ERROR;
    }

    if (config.audioSampleRate < kMinimumSampleRate || config.audioSampleRate > kMaximumSampleRate) {
        JST_ERROR("[MODULE_VIDEO_DECODER] Audio sample rate ({}) must be between {} and {} Hz.",
                  config.audioSampleRate, kMinimumSampleRate, kMaximumSampleRate);
        return Result::ERROR;
    }

    if (config.bufferMs > kMaximumBufferMs) {
        JST_ERROR("[MODULE_VIDEO_DECODER] Buffer ({} ms) cannot exceed {} ms.", config.bufferMs, kMaximumBufferMs);
        return Result::ERROR;
    }

    if (config.byteCapacity == 0 || config.byteCapacity > kMaximumByteCapacity) {
        JST_ERROR("[MODULE_VIDEO_DECODER] Byte capacity ({}) must be between 1 and {} bytes.",
                  config.byteCapacity, kMaximumByteCapacity);
        return Result::ERROR;
    }

    if (inputs().contains("stream")) {
        const Tensor& streamTensor = inputs().at("stream").tensor;
        if (streamTensor.validShape() && streamTensor.size() > 0 && streamTensor.rank() != 1) {
            JST_ERROR("[MODULE_VIDEO_DECODER] Input 'stream' must have rank 1 ({}).", streamTensor.rank());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result VideoDecoderImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::BUFFERED));

    JST_CHECK(defineInterfaceInput("stream"));
    JST_CHECK(defineInterfaceOutput("frame"));
    JST_CHECK(defineInterfaceOutput("audio"));

    JST_CHECK(defineReadout("status", [this]() -> std::any { return status.get(); }));
    JST_CHECK(defineReadout("video", [this]() -> std::any { return videoStream.get(); }));
    JST_CHECK(defineReadout("audio", [this]() -> std::any { return audioStream.get(); }));
    JST_CHECK(defineReadout("frames", [this]() -> std::any { return frames.get(); }));
    JST_CHECK(defineReadout("droppedFrames", [this]() -> std::any { return droppedFrames.get(); }));

    return Result::SUCCESS;
}

Result VideoDecoderImpl::create() {
    stream = inputs().at("stream").tensor;
    state = std::make_shared<VideoDecoderState>();

    library = FfmpegRuntime::Acquire();
    if (!library) {
        JST_ERROR("[MODULE_VIDEO_DECODER] {}", FfmpegRuntime::Availability().message);
        return Result::ERROR;
    }

    JST_CHECK(frame.create(device(), DataType::F32, {height, width, kPixelBytes}));
    JST_CHECK(frame.setAttribute("frameProducer", name()));
    JST_CHECK(frame.setDerivedAttribute("frameSequence", [state = state]() -> std::any {
        return state->frameSequence.load(std::memory_order_relaxed);
    }));
    outputs()["frame"].produced(name(), "frame", frame);

    const U64 audioCapacity = audioSampleRate;
    JST_CHECK(audio.create(device(), DataType::F32, {audioCapacity, kChannelCount}));
    JST_CHECK(SetSignalAxes(audio, {.sample = Index{0}, .channel = Index{1}}));
    JST_CHECK(audio.setAttribute("sampleRate", static_cast<F32>(audioSampleRate)));
    JST_CHECK(audio.setDerivedAttribute("sampleCount", [state = state]() -> std::any {
        return state->sampleCount.load(std::memory_order_relaxed);
    }));
    outputs()["audio"].produced(name(), "audio", audio);

    FfmpegSession::Config sessionConfig;
    sessionConfig.library = library;
    sessionConfig.inputFormat = inputFormat == "auto" ? "" : inputFormat;
    sessionConfig.width = width;
    sessionConfig.height = height;
    sessionConfig.audioSampleRate = audioSampleRate;
    sessionConfig.byteCapacity = std::max(byteCapacity, (kReservedChunks + 2) * stream.size());
    sessionConfig.inputChunkBytes = stream.size();
    sessionConfig.bufferMs = bufferMs;
    sessionConfig.pictureCapacity = std::clamp(kPictureMemory / (width * height * kPixelBytes),
                                               kMinimumPictures,
                                               kMaximumPictures);
    sessionConfig.audioCapacity = audioSampleRate * (bufferMs + kAudioMarginMs) / kMillisecondsPerSecond;

    session = std::make_unique<FfmpegSession>();
    JST_CHECK(session->start(sessionConfig));

    playing = false;
    pendingPicture.reset();
    pendingSamples = 0;
    shownFrames = 0;
    skippedFrames = 0;
    notifiedSize = {0, 0};
    status.publish(std::string("Waiting for stream"));
    videoStream.publish(std::string("None"));
    audioStream.publish(std::string("None"));
    frames.publish(0);
    droppedFrames.publish(0);

    return Result::SUCCESS;
}

Result VideoDecoderImpl::destroy() {
    if (session) {
        session->stop();
        session.reset();
    }
    library.reset();

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
