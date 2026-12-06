#include "session.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>

#include <jetstream/logger.hh>
#include <jetstream/scheduler_context.hh>

namespace Jetstream::Modules {

namespace {

constexpr int kIoBufferSize = 65536;
constexpr auto kReadTimeout = std::chrono::milliseconds(20);
constexpr U64 kChannelCount = 2;
constexpr U64 kPixelBytes = 3;
constexpr U64 kScalePlanes = 4;
constexpr F64 kNoTime = std::numeric_limits<F64>::quiet_NaN();
constexpr U64 kResamplePadding = 256;
constexpr F64 kAudioResync = 0.5;
constexpr F64 kAudioGapTolerance = 0.02;
constexpr F64 kDefaultFrameRate = 30.0;
constexpr F64 kMillisecondsPerSecond = 1000.0;
constexpr int kAutomaticThreads = 0;
constexpr int kColorspaceBt709 = 1;
constexpr int kColorspaceUnspecified = 2;
constexpr int kColorspaceBt601 = 5;
constexpr int kHighDefinitionHeight = 720;
constexpr int kUnitScale = 1 << 16;

F64 ToSeconds(const int64_t value, const FfmpegAbi::Rational base) {
    return static_cast<F64>(value) * base.num / base.den;
}

}  // namespace

struct FfmpegSession::Decoder {
    FfmpegAbi::CodecContext* context = nullptr;
    int streamIndex = -1;
    int codecId = 0;
    FfmpegAbi::Rational timeBase{0, 1};
    F64 frameDuration = 1.0 / kDefaultFrameRate;
    F64 nextTime = 0.0;
};

struct FfmpegSession::Converter {
    FfmpegAbi::ScaleContext* scale = nullptr;
    std::array<int, 7> scaleKey{};
    FfmpegAbi::ResampleContext* resample = nullptr;
    std::array<int64_t, 5> resampleKey{};
    std::vector<F32> samples;
};

FfmpegSession::FfmpegSession() = default;

FfmpegSession::~FfmpegSession() {
    stop();
}

Result FfmpegSession::start(const Config& sessionConfig) {
    config = sessionConfig;
    stopping = false;
    JST_CHECK(bytes.resize(config.byteCapacity));
    queuedBytes.store(0, std::memory_order_relaxed);
    {
        std::lock_guard lock(mutex);
        publishSnapshot();
    }
    worker.start([this]() { run(); });

    return Result::SUCCESS;
}

void FfmpegSession::stop() {
    {
        std::lock_guard lock(mutex);
        stopping = true;
    }
    condition.notify_all();
    if (worker.joinable()) {
        worker.join();
    }
}

U64 FfmpegSession::freeBytes() const {
    return config.byteCapacity - std::min(queuedBytes.load(std::memory_order_acquire), config.byteCapacity);
}

Result FfmpegSession::push(const U8* data, const U64 size) {
    JST_CHECK(bytes.push(data, size));
    queuedBytes.fetch_add(size, std::memory_order_release);

    return Result::SUCCESS;
}

bool FfmpegSession::stalled() const {
    return waiting.load(std::memory_order_relaxed);
}

std::optional<F64> FfmpegSession::earliestTime() const {
    std::optional<F64> first;
    if (!pictures.empty()) {
        first = pictures.front().time;
    }
    if (!audio.empty()) {
        first = std::min(first.value_or(audioTime), audioTime);
    }
    return first;
}

void FfmpegSession::publishSnapshot() {
    const auto first = earliestTime();
    firstSnapshot.store(first.value_or(kNoTime), std::memory_order_release);
    pictureSnapshot.store(pictures.empty() ? kNoTime : pictures.front().time, std::memory_order_release);
    audioTimeSnapshot.store(audioTime, std::memory_order_release);
    audioSamplesSnapshot.store(audio.size() / kChannelCount, std::memory_order_release);
    lastSnapshot.store(lastTime, std::memory_order_release);
}

std::optional<F64> FfmpegSession::firstTime() const {
    const F64 first = firstSnapshot.load(std::memory_order_acquire);
    return std::isnan(first) ? std::nullopt : std::optional<F64>(first);
}

std::optional<F64> FfmpegSession::nextPictureTime() const {
    const F64 next = pictureSnapshot.load(std::memory_order_acquire);
    return std::isnan(next) ? std::nullopt : std::optional<F64>(next);
}

std::optional<F64> FfmpegSession::nextAudioTime(const U64 minimumSamples) const {
    const U64 available = audioSamplesSnapshot.load(std::memory_order_acquire);
    if (available == 0 || config.audioSampleRate == 0) {
        return std::nullopt;
    }
    const U64 target = std::min(available, minimumSamples);
    return audioTimeSnapshot.load(std::memory_order_acquire) +
           static_cast<F64>(target) / static_cast<F64>(config.audioSampleRate);
}

F64 FfmpegSession::bufferedDuration() const {
    const auto first = firstTime();
    return first ? std::max(0.0, lastSnapshot.load(std::memory_order_acquire) - *first) : 0.0;
}

bool FfmpegSession::takePicture(const F64 until, FfmpegPicture& picture, U64& skipped) {
    std::lock_guard lock(mutex);
    const auto due = std::find_if(pictures.begin(), pictures.end(),
                                  [until](const FfmpegPicture& entry) { return entry.time > until; });
    if (due == pictures.begin()) {
        return false;
    }
    skipped = static_cast<U64>(std::distance(pictures.begin(), due)) - 1;
    picture = std::move(*std::prev(due));
    pictures.erase(pictures.begin(), due);
    publishSnapshot();
    condition.notify_all();
    return true;
}

U64 FfmpegSession::takeAudio(const F64 until, F32* samples, const U64 capacity, U64& dropped) {
    std::lock_guard lock(mutex);
    dropped = 0;
    const F64 rate = static_cast<F64>(config.audioSampleRate);
    const F64 pending = std::floor((until - audioTime) * rate);
    if (audio.empty() || pending <= 0.0) {
        return 0;
    }

    U64 count = std::min(static_cast<U64>(pending), audio.size() / kChannelCount);
    if (count > capacity) {
        dropped = count - capacity;
        audio.erase(audio.begin(), audio.begin() + static_cast<std::ptrdiff_t>(dropped * kChannelCount));
        count = capacity;
    }
    std::copy_n(audio.begin(), count * kChannelCount, samples);
    audio.erase(audio.begin(), audio.begin() + static_cast<std::ptrdiff_t>(count * kChannelCount));
    audioTime += static_cast<F64>(count + dropped) / rate;
    publishSnapshot();
    condition.notify_all();
    return count;
}

U64 FfmpegSession::pictureCount() const {
    std::lock_guard lock(mutex);
    return decodedPictures;
}

std::string FfmpegSession::videoDescription() const {
    std::lock_guard lock(mutex);
    return video;
}

std::string FfmpegSession::audioDescription() const {
    std::lock_guard lock(mutex);
    return sound;
}

std::string FfmpegSession::error() const {
    std::lock_guard lock(mutex);
    return lastError;
}

void FfmpegSession::describe(std::string& target, std::string text) {
    std::lock_guard lock(mutex);
    target = std::move(text);
}

int FfmpegSession::Read(void* opaque, uint8_t* buffer, const int size) {
    auto* session = static_cast<FfmpegSession*>(opaque);
    while (!session->stopping) {
        const U64 freeBefore = session->freeBytes();
        const U64 count = std::min<U64>(session->bytes.size(), static_cast<U64>(size));
        if (count > 0 && session->bytes.pop(buffer, count) == Result::SUCCESS) {
            session->queuedBytes.fetch_sub(count, std::memory_order_release);
            if (session->config.inputChunkBytes > 0 &&
                freeBefore < session->config.inputChunkBytes &&
                session->freeBytes() >= session->config.inputChunkBytes) {
                Scheduler::Context::NotifyPendingCompute();
            }
            return static_cast<int>(count);
        }
        (void)session->bytes.waitForSize(1, kReadTimeout);
    }
    return FfmpegAbi::ErrorEof;
}

void FfmpegSession::run() {
    while (!stopping) {
        decode();
    }
}

bool FfmpegSession::openDecoder(FfmpegAbi::FormatContext* format,
                                const int mediaType,
                                const int related,
                                Decoder& decoder) {
    const auto& api = config.library->api();
    const FfmpegAbi::Codec* codec = nullptr;
    const int index = api.findBestStream(format, mediaType, -1, related, &codec, 0);
    if (index < 0 || codec == nullptr) {
        return false;
    }

    const FfmpegAbi::Stream* stream = format->streams[index];
    decoder.context = api.codecAlloc(codec);
    if (decoder.context == nullptr ||
        api.codecParameters(decoder.context, stream->parameters) < 0 ||
        (mediaType == FfmpegAbi::MediaTypeVideo &&
         api.optionSetInt(decoder.context, "threads", kAutomaticThreads, 0) < 0) ||
        api.codecOpen(decoder.context, codec, nullptr) < 0) {
        api.codecFree(&decoder.context);
        return false;
    }

    decoder.streamIndex = index;
    decoder.codecId = stream->parameters->codecId;
    decoder.timeBase = stream->timeBase;
    if (stream->averageFrameRate.num > 0 && stream->averageFrameRate.den > 0) {
        decoder.frameDuration = static_cast<F64>(stream->averageFrameRate.den) / stream->averageFrameRate.num;
    }
    return true;
}

void FfmpegSession::decode() {
    const auto& api = config.library->api();

    auto* buffer = static_cast<uint8_t*>(api.malloc(kIoBufferSize));
    FfmpegAbi::IoContext* io = api.ioAlloc(buffer, kIoBufferSize, 0, this, Read, nullptr, nullptr);
    FfmpegAbi::FormatContext* format = api.formatAlloc();
    if (io == nullptr || format == nullptr) {
        describe(lastError, "FFmpeg could not allocate a demuxer.");
        if (format != nullptr) {
            api.formatClose(&format);
        }
        if (io != nullptr) {
            api.free(io->buffer);
            api.ioFree(&io);
        } else {
            api.free(buffer);
        }
        stopping = true;
        return;
    }
    format->io = io;

    const FfmpegAbi::InputFormat* input = config.inputFormat.empty() ? nullptr
                                                                     : api.findInputFormat(config.inputFormat.c_str());
    int result = api.formatOpen(&format, nullptr, input, nullptr);
    if (result >= 0) {
        result = api.formatFindStreamInfo(format, nullptr);
    }

    Decoder videoDecoder;
    Decoder audioDecoder;
    if (result >= 0) {
        const bool hasVideo = openDecoder(format, FfmpegAbi::MediaTypeVideo, -1, videoDecoder);
        const bool hasAudio = openDecoder(format, FfmpegAbi::MediaTypeAudio, videoDecoder.streamIndex, audioDecoder);
        if (!hasVideo && !hasAudio) {
            describe(lastError, "The stream has no supported video or audio.");
        } else {
            describe(lastError, "");
            describe(video, hasVideo ? api.codecName(videoDecoder.codecId) : "None");
            describe(sound, hasAudio ? api.codecName(audioDecoder.codecId) : "None");
        }
    } else if (!stopping) {
        describe(lastError, jst::fmt::format("FFmpeg could not open the stream: {}.", config.library->errorString(result)));
    }

    Converter converter;
    FfmpegAbi::Packet* packet = api.packetAlloc();
    FfmpegAbi::Frame* frame = api.frameAlloc();
    while (!stopping && result >= 0 && (videoDecoder.context || audioDecoder.context)) {
        result = api.readFrame(format, packet);
        if (result < 0) {
            break;
        }
        Decoder* decoder = packet->streamIndex == videoDecoder.streamIndex   ? &videoDecoder
                           : packet->streamIndex == audioDecoder.streamIndex ? &audioDecoder
                                                                             : nullptr;
        if (decoder != nullptr && decoder->context != nullptr && api.sendPacket(decoder->context, packet) >= 0) {
            receive(*decoder, frame, converter);
        }
        api.packetUnref(packet);
    }

    api.frameFree(&frame);
    api.packetFree(&packet);
    api.scaleFree(converter.scale);
    api.resampleFree(&converter.resample);
    api.codecFree(&videoDecoder.context);
    api.codecFree(&audioDecoder.context);
    if (format != nullptr) {
        api.formatClose(&format);
    }
    api.free(io->buffer);
    api.ioFree(&io);
}

void FfmpegSession::receive(Decoder& decoder, FfmpegAbi::Frame* frame, Converter& converter) {
    const auto& api = config.library->api();
    while (!stopping && api.receiveFrame(decoder.context, frame) == 0) {
        if (frame->width > 0 && frame->height > 0) {
            convertPicture(decoder, *frame, converter);
        } else if (frame->sampleCount > 0) {
            convertAudio(decoder, *frame, converter);
        }
        api.frameUnref(frame);
    }
}

bool FfmpegSession::waitForRoom(const std::function<bool()>& hasRoom) {
    std::unique_lock lock(mutex);
    const bool nowWaiting = !hasRoom();
    waiting = nowWaiting;
    if (nowWaiting) {
        Scheduler::Context::NotifyPendingCompute();
    }
    condition.wait(lock, [&]() { return stopping || hasRoom(); });
    waiting = false;
    return !stopping;
}

void FfmpegSession::convertPicture(Decoder& decoder, const FfmpegAbi::Frame& frame, Converter& converter) {
    const auto& api = config.library->api();
    const F64 time = frame.pts == FfmpegAbi::NoTimestamp ? decoder.nextTime : ToSeconds(frame.pts, decoder.timeBase);
    decoder.nextTime = time + decoder.frameDuration;

    FfmpegAbi::Rational sampleAspect{0, 1};
    (void)api.optionGetRational(decoder.context, "aspect", 0, &sampleAspect);
    const F64 pixelAspect = sampleAspect.num > 0 && sampleAspect.den > 0
                                ? static_cast<F64>(sampleAspect.num) / sampleAspect.den
                                : 1.0;
    const F64 aspect = static_cast<F64>(frame.width) * pixelAspect / frame.height;
    const F64 width = static_cast<F64>(config.width);
    const F64 height = static_cast<F64>(config.height);
    const int fitWidth = std::max(1, static_cast<int>(std::lround(std::min(width, height * aspect))));
    const int fitHeight = std::max(1, static_cast<int>(std::lround(std::min(height, width / aspect))));

    int64_t colorspace = kColorspaceUnspecified;
    int64_t range = 0;
    (void)api.optionGetInt(decoder.context, "colorspace", 0, &colorspace);
    (void)api.optionGetInt(decoder.context, "color_range", 0, &range);
    if (colorspace == kColorspaceUnspecified) {
        colorspace = frame.height >= kHighDefinitionHeight ? kColorspaceBt709 : kColorspaceBt601;
    }

    const std::array<int, 7> key = {frame.width, frame.height, frame.format, static_cast<int>(colorspace),
                                    static_cast<int>(range), fitWidth, fitHeight};
    if (converter.scale == nullptr || key != converter.scaleKey) {
        converter.scale = api.scaleGetCachedContext(converter.scale,
                                                    frame.width,
                                                    frame.height,
                                                    frame.format,
                                                    fitWidth,
                                                    fitHeight,
                                                    FfmpegAbi::PixelFormatRgb24,
                                                    FfmpegAbi::ScaleBilinear,
                                                    nullptr,
                                                    nullptr,
                                                    nullptr);
        if (converter.scale == nullptr) {
            return;
        }
        (void)api.scaleSetColorspace(converter.scale,
                                     api.scaleCoefficients(static_cast<int>(colorspace)),
                                     range == FfmpegAbi::ColorRangeJpeg ? 1 : 0,
                                     api.scaleCoefficients(kColorspaceBt601),
                                     1,
                                     0,
                                     kUnitScale,
                                     kUnitScale);
        converter.scaleKey = key;
        describe(video, jst::fmt::format("{} {}x{} {:.2f} fps",
                                         api.codecName(decoder.codecId),
                                         frame.width,
                                         frame.height,
                                         1.0 / decoder.frameDuration));
    }

    FfmpegPicture picture;
    picture.time = time;
    picture.pixels.assign(config.width * config.height * kPixelBytes, 0);
    const U64 left = (config.width - static_cast<U64>(fitWidth)) / 2;
    const U64 top = (config.height - static_cast<U64>(fitHeight)) / 2;
    const std::array<uint8_t*, kScalePlanes> planes = {picture.pixels.data() + (top * config.width + left) * kPixelBytes};
    const std::array<int, kScalePlanes> strides = {static_cast<int>(config.width * kPixelBytes)};
    api.scale(converter.scale, frame.data.data(), frame.linesize.data(), 0, frame.height, planes.data(), strides.data());

    if (!waitForRoom([this]() { return pictures.size() < config.pictureCapacity; })) {
        return;
    }
    bool notify = false;
    {
        std::lock_guard lock(mutex);
        const bool wasEmpty = pictures.empty();
        lastTime = time;
        pictures.push_back(std::move(picture));
        publishSnapshot();
        ++decodedPictures;
        const auto first = earliestTime();
        const bool reachedBuffer = first && (lastTime - *first) * kMillisecondsPerSecond >= static_cast<F64>(config.bufferMs);
        notify = wasEmpty || reachedBuffer;
    }
    if (notify) {
        Scheduler::Context::NotifyPendingCompute();
    }
}

void FfmpegSession::convertAudio(Decoder& decoder, const FfmpegAbi::Frame& frame, Converter& converter) {
    const auto& api = config.library->api();

    int64_t rate = 0;
    FfmpegAbi::ChannelLayout layout{};
    if (api.optionGetInt(decoder.context, "ar", 0, &rate) < 0 || rate <= 0 ||
        api.optionGetChannelLayout(decoder.context, "ch_layout", 0, &layout) < 0) {
        return;
    }

    const std::array<int64_t, 5> key = {frame.format, rate, layout.order, layout.channels,
                                        static_cast<int64_t>(layout.mask)};
    if (converter.resample == nullptr || key != converter.resampleKey) {
        api.resampleFree(&converter.resample);
        FfmpegAbi::ChannelLayout stereo{};
        api.channelLayoutDefault(&stereo, kChannelCount);
        const int allocated = api.resampleAllocate(&converter.resample,
                                                   &stereo,
                                                   FfmpegAbi::SampleFormatFloat,
                                                   static_cast<int>(config.audioSampleRate),
                                                   &layout,
                                                   frame.format,
                                                   static_cast<int>(rate),
                                                   0,
                                                   nullptr);
        api.channelLayoutUninit(&stereo);
        if (allocated < 0 || api.resampleInit(converter.resample) < 0) {
            api.resampleFree(&converter.resample);
            api.channelLayoutUninit(&layout);
            return;
        }
        converter.resampleKey = key;
        describe(sound, jst::fmt::format("{} {} Hz {} ch", api.codecName(decoder.codecId), rate, layout.channels));
    }
    api.channelLayoutUninit(&layout);

    const U64 capacity = static_cast<U64>(frame.sampleCount) * config.audioSampleRate / static_cast<U64>(rate) +
                         kResamplePadding;
    converter.samples.resize(capacity * kChannelCount);
    std::array<uint8_t*, 1> planes = {reinterpret_cast<uint8_t*>(converter.samples.data())};
    const int converted = api.resampleConvert(converter.resample,
                                              planes.data(),
                                              static_cast<int>(capacity),
                                              const_cast<const uint8_t**>(frame.extendedData),
                                              frame.sampleCount);
    if (converted <= 0) {
        return;
    }

    const F64 time = frame.pts == FfmpegAbi::NoTimestamp ? decoder.nextTime : ToSeconds(frame.pts, decoder.timeBase);
    const U64 count = static_cast<U64>(converted) * kChannelCount;
    decoder.nextTime = time + static_cast<F64>(converted) / config.audioSampleRate;

    const U64 limit = config.audioCapacity * kChannelCount;
    if (!waitForRoom([&]() { return audio.empty() || audio.size() + count <= limit; })) {
        return;
    }
    bool notify = false;
    {
        std::lock_guard lock(mutex);
        const bool wasEmpty = audio.empty();
        const F64 end = audioTime + static_cast<F64>(audio.size() / kChannelCount) / config.audioSampleRate;
        if (audio.empty() || std::abs(time - end) > kAudioResync) {
            audio.clear();
            audioTime = time;
        } else if (time - end > kAudioGapTolerance) {
            const U64 silence = static_cast<U64>(std::llround((time - end) * config.audioSampleRate));
            audio.insert(audio.end(), silence * kChannelCount, 0.0f);
        }
        audio.insert(audio.end(), converter.samples.begin(), converter.samples.begin() + static_cast<std::ptrdiff_t>(count));
        lastTime = audioTime + static_cast<F64>(audio.size() / kChannelCount) / config.audioSampleRate;
        publishSnapshot();
        const auto first = earliestTime();
        const bool reachedBuffer = first && (lastTime - *first) * kMillisecondsPerSecond >= static_cast<F64>(config.bufferMs);
        notify = wasEmpty || reachedBuffer;
    }
    if (notify) {
        Scheduler::Context::NotifyPendingCompute();
    }
}

}  // namespace Jetstream::Modules
