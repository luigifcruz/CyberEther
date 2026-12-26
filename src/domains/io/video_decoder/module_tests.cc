#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "environment.hh"
#include "jetstream/detail/module_impl.hh"
#include "jetstream/domains/io/video_decoder/module.hh"
#include "jetstream/module_context.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/runtime_context_native_cpu.hh"
#include "jetstream/scheduler.hh"
#include "jetstream/scheduler_context.hh"
#include "test_stream.hh"
#include "tools/library.hh"

using namespace Jetstream;
using namespace Jetstream::Modules;

namespace {

constexpr U64 kIoBufferSize = 4096;
constexpr I32 kWidth = 32;
constexpr I32 kHeight = 16;
constexpr I32 kTimeBase = 90000;
constexpr I32 kSampleRate = 48000;
constexpr I32 kChannelCount = 2;
constexpr I32 kMp2FrameSamples = 1152;
constexpr U8 kBright = 200;
constexpr U8 kDark = 60;
constexpr F32 kMinimumPeak = 0.05f;
constexpr F32 kBrightLevel = 0.8f;
constexpr F32 kDarkLevel = 0.25f;
constexpr U64 kChunkBytes = 752;
constexpr U64 kFrameWidth = 64;
constexpr U64 kFrameHeight = 32;
constexpr U64 kMaximumTicks = 4000;
constexpr U64 kLargeFrameWidth = 1920;
constexpr U64 kLargeFrameHeight = 1080;
constexpr U64 kStreamRepeats = 48;
constexpr U64 kRecordingBytes = 13 * 1000 * 1000;
constexpr U64 kDefaultByteCapacity = 8 * 1024 * 1024;
constexpr U64 kLargeByteCapacity = 32 * 1024 * 1024;
constexpr U64 kProbeBytes = 5 * 1000 * 1000;
constexpr auto kTickPause = std::chrono::milliseconds(2);


struct Reader {
    U64 offset = 0;

    static int Read(void* opaque, uint8_t* buffer, const int size) {
        auto* reader = static_cast<Reader*>(opaque);
        const U64 count = std::min<U64>(size, kVideoDecoderStream.size() - reader->offset);
        if (count == 0) {
            return FfmpegAbi::ErrorEof;
        }
        std::memcpy(buffer, kVideoDecoderStream.data() + reader->offset, count);
        reader->offset += count;
        return static_cast<int>(count);
    }
};

struct Decoder {
    const FfmpegApi& api;
    FfmpegAbi::CodecContext* context = nullptr;
    I32 streamIndex = -1;

    Decoder(const FfmpegApi& api, FfmpegAbi::FormatContext* format, const int mediaType) : api(api) {
        const FfmpegAbi::Codec* codec = nullptr;
        streamIndex = api.findBestStream(format, mediaType, -1, -1, &codec, 0);
        REQUIRE(streamIndex >= 0);
        REQUIRE(codec != nullptr);
        const FfmpegAbi::Stream* stream = format->streams[streamIndex];
        REQUIRE(stream->index == streamIndex);
        REQUIRE(stream->parameters->codecType == mediaType);
        REQUIRE(stream->timeBase.num == 1);
        REQUIRE(stream->timeBase.den == kTimeBase);
        context = api.codecAlloc(codec);
        REQUIRE(context != nullptr);
        REQUIRE(api.codecParameters(context, stream->parameters) >= 0);
        REQUIRE(api.codecOpen(context, codec, nullptr) == 0);
    }

    ~Decoder() {
        api.codecFree(&context);
    }
};

std::vector<FfmpegAbi::Frame*> DecodeFirstFrames(const FfmpegApi& api,
                                                 FfmpegAbi::FormatContext* format,
                                                 Decoder& video,
                                                 Decoder& audio) {
    std::vector<FfmpegAbi::Frame*> frames = {api.frameAlloc(), api.frameAlloc()};
    std::array<bool, 2> decoded = {false, false};
    FfmpegAbi::Packet* packet = api.packetAlloc();
    while (!(decoded[0] && decoded[1]) && api.readFrame(format, packet) >= 0) {
        for (U64 index = 0; index < 2; ++index) {
            Decoder& decoder = index == 0 ? video : audio;
            if (decoded[index] || packet->streamIndex != decoder.streamIndex) {
                continue;
            }
            REQUIRE(api.sendPacket(decoder.context, packet) == 0);
            const int result = api.receiveFrame(decoder.context, frames[index]);
            REQUIRE((result == 0 || result == FfmpegAbi::ErrorAgain));
            decoded[index] = result == 0;
        }
        api.packetUnref(packet);
    }
    api.packetFree(&packet);
    REQUIRE(decoded[0]);
    REQUIRE(decoded[1]);
    return frames;
}

void RequireRedPicture(const FfmpegApi& api, const FfmpegAbi::Frame& frame) {
    REQUIRE(frame.width == kWidth);
    REQUIRE(frame.height == kHeight);
    REQUIRE(frame.pts != FfmpegAbi::NoTimestamp);

    std::vector<U8> rgb(kWidth * kHeight * 3);
    FfmpegAbi::ScaleContext* scale = api.scaleGetCachedContext(nullptr,
                                                               frame.width,
                                                               frame.height,
                                                               frame.format,
                                                               kWidth,
                                                               kHeight,
                                                               FfmpegAbi::PixelFormatRgb24,
                                                               FfmpegAbi::ScaleBilinear,
                                                               nullptr,
                                                               nullptr,
                                                               nullptr);
    REQUIRE(scale != nullptr);
    const std::array<uint8_t*, 1> planes = {rgb.data()};
    const std::array<int, 1> strides = {kWidth * 3};
    REQUIRE(api.scale(scale, frame.data.data(), frame.linesize.data(), 0, frame.height, planes.data(), strides.data()) == kHeight);
    api.scaleFree(scale);

    const U64 center = (kHeight / 2 * kWidth + kWidth / 2) * 3;
    REQUIRE(rgb[center] > kBright);
    REQUIRE(rgb[center + 1] < kDark);
    REQUIRE(rgb[center + 2] < kDark);
}

void RequireStereoTone(const FfmpegApi& api, FfmpegAbi::CodecContext* context, const FfmpegAbi::Frame& frame) {
    REQUIRE(frame.sampleCount == kMp2FrameSamples);
    REQUIRE(frame.pts != FfmpegAbi::NoTimestamp);

    int64_t sampleRate = 0;
    REQUIRE(api.optionGetInt(context, "ar", 0, &sampleRate) == 0);
    REQUIRE(sampleRate == kSampleRate);

    FfmpegAbi::ChannelLayout input{};
    REQUIRE(api.optionGetChannelLayout(context, "ch_layout", 0, &input) == 0);
    REQUIRE(input.channels == kChannelCount);
    FfmpegAbi::ChannelLayout output{};
    api.channelLayoutDefault(&output, kChannelCount);

    FfmpegAbi::ResampleContext* resample = nullptr;
    REQUIRE(api.resampleAllocate(&resample,
                                 &output,
                                 FfmpegAbi::SampleFormatFloat,
                                 kSampleRate,
                                 &input,
                                 frame.format,
                                 kSampleRate,
                                 0,
                                 nullptr) == 0);
    REQUIRE(api.resampleInit(resample) == 0);

    std::vector<F32> samples(frame.sampleCount * kChannelCount);
    std::array<uint8_t*, 1> planes = {reinterpret_cast<uint8_t*>(samples.data())};
    const int converted = api.resampleConvert(resample,
                                              planes.data(),
                                              frame.sampleCount,
                                              const_cast<const uint8_t**>(frame.extendedData),
                                              frame.sampleCount);
    api.resampleFree(&resample);
    api.channelLayoutUninit(&input);
    api.channelLayoutUninit(&output);

    REQUIRE(converted > 0);
    F32 peak = 0.0f;
    for (U64 index = 0; index < static_cast<U64>(converted) * kChannelCount; ++index) {
        peak = std::max(peak, std::abs(samples[index]));
    }
    REQUIRE(peak > kMinimumPeak);
    REQUIRE(peak <= 1.0f);
}


struct DecoderRun {
    Tensor stream;
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;
    std::unordered_set<std::string> skippedModules;
    std::unordered_set<std::string> stalledModules;
    std::unordered_set<std::string> failedModules;

    DecoderRun(const Registry::ModuleRegistration& impl,
               const Modules::VideoDecoder& config,
               const U64 chunkBytes = kChunkBytes) {
        REQUIRE(stream.create(impl.device, DataType::U8, {chunkBytes}) == Result::SUCCESS);
        REQUIRE(stream.setAttribute("byteCount", U64{0}) == Result::SUCCESS);

        TensorMap inputs;
        inputs["stream"].requested("test", "stream");
        inputs["stream"].tensor = stream;
        REQUIRE(Registry::BuildModule("video_decoder", impl.device, impl.runtime, impl.provider, module) ==
                Result::SUCCESS);
        REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);
        runtime = std::make_unique<Runtime>("test", impl.device, impl.runtime);
        REQUIRE(runtime->create({{"test", module}}) == Result::SUCCESS);
    }

    ~DecoderRun() {
        REQUIRE(runtime->destroy() == Result::SUCCESS);
        REQUIRE(module->destroy() == Result::SUCCESS);
    }

    void tick() {
        skippedModules.clear();
        stalledModules.clear();
        failedModules.clear();
        REQUIRE(runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
        REQUIRE(failedModules.empty());
    }

    U64 feed(const U64 limit) {
        const U64 chunkBytes = stream.size();
        for (U64 offset = 0; offset < chunkBytes; offset += kVideoDecoderStream.size()) {
            std::copy(kVideoDecoderStream.begin(), kVideoDecoderStream.end(), stream.data<U8>() + offset);
        }

        U64 acceptedBytes = 0;
        while (acceptedBytes < limit) {
            const U64 count = std::min(chunkBytes, limit - acceptedBytes);
            REQUIRE(stream.setAttribute("byteCount", count) == Result::SUCCESS);
            tick();
            if (stalledModules.contains("test")) {
                break;
            }
            acceptedBytes += count;
        }
        REQUIRE(stream.setAttribute("byteCount", U64{0}) == Result::SUCCESS);
        return acceptedBytes;
    }

    template<typename T>
    T readout(const std::string& key) {
        T value{};
        REQUIRE(module->readout(key, value) == Result::SUCCESS);
        return value;
    }
};

void RequireCreateError(const Registry::ModuleRegistration& impl,
                        const Modules::VideoDecoder& config,
                        const DataType dtype = DataType::U8) {
    Tensor stream;
    REQUIRE(stream.create(impl.device, dtype, {kChunkBytes}) == Result::SUCCESS);
    TensorMap inputs;
    inputs["stream"].requested("test", "stream");
    inputs["stream"].tensor = stream;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("video_decoder", impl.device, impl.runtime, impl.provider, module) ==
            Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
}

}  // namespace

TEST_CASE("VideoDecoder - Loader lists every FFmpeg release under the directory override",
          "[modules][video_decoder][ffmpeg]") {
    const TestSupport::ScopedEnvironment environment("CYBERETHER_FFMPEG_DIRECTORY");
    REQUIRE(environment.set("ffmpeg-libraries"));

    const auto directory = std::filesystem::absolute("ffmpeg-libraries").string();
    const auto candidates = FfmpegRuntime::Candidates();
    REQUIRE(candidates.size() == 4);
    for (const auto& candidate : candidates) {
        REQUIRE(candidate.size() == 6);
        for (const auto& path : candidate) {
            REQUIRE(path.starts_with(directory));
        }
        REQUIRE(candidate.front().find("avutil") != std::string::npos);
        REQUIRE(candidate[4].find("avformat") != std::string::npos);
        REQUIRE(candidate.back().find("avfilter") != std::string::npos);
    }
}

TEST_CASE("VideoDecoder - Loader decodes video and audio from an MPEG-TS stream",
          "[modules][video_decoder][ffmpeg][system]") {
    const TestSupport::ScopedEnvironment environment("CYBERETHER_FFMPEG_DIRECTORY");
    REQUIRE(environment.set(std::nullopt));
    struct Reset {
        Reset() { FfmpegRuntime::Reset(); }
        ~Reset() { FfmpegRuntime::Reset(); }
    } reset;
    const auto library = FfmpegRuntime::Acquire();
    if (!library) {
        SKIP(FfmpegRuntime::Availability().message);
    }
    REQUIRE(FfmpegRuntime::Availability().available);
    REQUIRE_FALSE(library->version().empty());
    REQUIRE(library->errorString(FfmpegAbi::ErrorEof) == "End of file");
    const FfmpegApi& api = library->api();

    Reader reader;
    auto* buffer = static_cast<uint8_t*>(api.malloc(kIoBufferSize));
    FfmpegAbi::IoContext* io = api.ioAlloc(buffer, static_cast<int>(kIoBufferSize), 0, &reader, Reader::Read, nullptr, nullptr);
    REQUIRE(io != nullptr);
    FfmpegAbi::FormatContext* format = api.formatAlloc();
    format->io = io;
    REQUIRE(api.formatOpen(&format, nullptr, api.findInputFormat("mpegts"), nullptr) == 0);
    REQUIRE(api.formatFindStreamInfo(format, nullptr) >= 0);
    REQUIRE(format->io == io);
    REQUIRE(format->streamCount == 2);

    {
        Decoder video(api, format, FfmpegAbi::MediaTypeVideo);
        Decoder audio(api, format, FfmpegAbi::MediaTypeAudio);
        auto frames = DecodeFirstFrames(api, format, video, audio);
        RequireRedPicture(api, *frames[0]);
        RequireStereoTone(api, audio.context, *frames[1]);
        for (auto* frame : frames) {
            api.frameFree(&frame);
        }
    }

    api.formatClose(&format);
    api.free(io->buffer);
    api.ioFree(&io);
}

TEST_CASE("VideoDecoder - Rejects invalid settings and inputs", "[modules][video_decoder][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("video_decoder")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::VideoDecoder config;

            SECTION("frame size must be within limits") {
                config.width = 0;
                RequireCreateError(impl, config);
                config.width = 8193;
                RequireCreateError(impl, config);
            }

            SECTION("input format must be known") {
                config.inputFormat = "avi";
                RequireCreateError(impl, config);
            }

            SECTION("audio rate must be within limits") {
                config.audioSampleRate = 1000;
                RequireCreateError(impl, config);
            }

            SECTION("buffer must be within limits") {
                config.bufferMs = 20000;
                RequireCreateError(impl, config);
            }

            SECTION("byte capacity must be within limits") {
                config.byteCapacity = 0;
                RequireCreateError(impl, config);
                config.byteCapacity = 256 * 1024 * 1024 + 1;
                RequireCreateError(impl, config);
            }

            SECTION("stream must be U8") {
                RequireCreateError(impl, config, DataType::F32);
            }
        }
    }
}

TEST_CASE("VideoDecoder - Plays a looped MPEG-TS stream", "[modules][video_decoder][system]") {
    const TestSupport::ScopedEnvironment environment("CYBERETHER_FFMPEG_DIRECTORY");
    REQUIRE(environment.set(std::nullopt));
    FfmpegRuntime::Reset();
    if (!FfmpegRuntime::Acquire()) {
        SKIP(FfmpegRuntime::Availability().message);
    }

    for (const auto& impl : Registry::ListAvailableModules("video_decoder")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::VideoDecoder config;
            config.width = kFrameWidth;
            config.height = kFrameHeight;
            config.inputFormat = "mpegts";
            config.bufferMs = 0;
            DecoderRun run(impl, config);

            const Tensor& frame = run.module->outputs().at("frame").tensor;
            const Tensor& audio = run.module->outputs().at("audio").tensor;
            REQUIRE(frame.shape() == Shape{kFrameHeight, kFrameWidth, 3});
            REQUIRE(audio.shape() == Shape{static_cast<U64>(kSampleRate), static_cast<U64>(kChannelCount)});
            REQUIRE(std::any_cast<F32>(audio.attribute("sampleRate")) == static_cast<F32>(kSampleRate));

            U64 offset = 0;
            bool accepted = true;
            bool sawPicture = false;
            bool sawAudio = false;
            for (U64 tick = 0; tick < kMaximumTicks && !(sawPicture && sawAudio); ++tick) {
                if (accepted) {
                    const U64 count = std::min(kChunkBytes, kVideoDecoderStream.size() - offset);
                    std::copy_n(kVideoDecoderStream.begin() + offset, count, run.stream.data<U8>());
                    REQUIRE(run.stream.setAttribute("byteCount", count) == Result::SUCCESS);
                    offset = (offset + count) % kVideoDecoderStream.size();
                }
                run.tick();
                accepted = !run.stalledModules.contains("test");

                if (accepted && !run.skippedModules.contains("test")) {
                    const U64 center = (kFrameHeight / 2 * kFrameWidth + kFrameWidth / 2) * 3;
                    const F32* pixels = frame.data<F32>();
                    sawPicture = sawPicture || (pixels[center] > kBrightLevel &&
                                                pixels[center + 1] < kDarkLevel &&
                                                pixels[center + 2] < kDarkLevel);
                    const U64 sampleCount = std::any_cast<U64>(audio.attribute("sampleCount"));
                    const F32* samples = audio.data<F32>();
                    F32 peak = 0.0f;
                    for (U64 index = 0; index < sampleCount * kChannelCount; ++index) {
                        peak = std::max(peak, std::abs(samples[index]));
                    }
                    sawAudio = sawAudio || peak > kMinimumPeak;
                }
                std::this_thread::sleep_for(kTickPause);
            }

            REQUIRE(sawPicture);
            REQUIRE(sawAudio);
            REQUIRE(run.readout<std::string>("status") == "Playing");
            REQUIRE(run.readout<std::string>("video").starts_with("MPEG2VIDEO 32x16 25.00 FPS"));
            REQUIRE(run.readout<std::string>("audio") == "MP2 48000 Hz 2 Ch");
            REQUIRE(run.readout<U64>("frames") > 0);
            REQUIRE(std::any_cast<U64>(frame.attribute("frameSequence")) == run.readout<U64>("frames"));
            REQUIRE(std::any_cast<std::string>(frame.attribute("frameProducer")) == "test");
        }
    }
}

TEST_CASE("VideoDecoder - Queues input up to the byte capacity", "[modules][video_decoder][capacity][system]") {
    const TestSupport::ScopedEnvironment environment("CYBERETHER_FFMPEG_DIRECTORY");
    REQUIRE(environment.set(std::nullopt));
    FfmpegRuntime::Reset();
    if (!FfmpegRuntime::Acquire()) {
        SKIP(FfmpegRuntime::Availability().message);
    }
    REQUIRE(Modules::VideoDecoder{}.byteCapacity == kDefaultByteCapacity);

    for (const auto& impl : Registry::ListAvailableModules("video_decoder")) {
        for (const U64 byteCapacity : {kDefaultByteCapacity, kLargeByteCapacity}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Byte capacity: " << byteCapacity) {
                Modules::VideoDecoder config;
                config.width = kLargeFrameWidth;
                config.height = kLargeFrameHeight;
                config.inputFormat = "mpegts";
                config.byteCapacity = byteCapacity;
                DecoderRun run(impl, config, kStreamRepeats * kVideoDecoderStream.size());

                const U64 limit = byteCapacity + 2 * kProbeBytes;
                const U64 acceptedBytes = run.feed(limit);
                INFO("Accepted " << acceptedBytes);
                REQUIRE(acceptedBytes + run.stream.size() > byteCapacity);
                REQUIRE(acceptedBytes < limit);
            }
        }
    }
}

TEST_CASE("VideoDecoder - Replacement plays the rest of a small recording", "[modules][video_decoder][capacity][system]") {
    const TestSupport::ScopedEnvironment environment("CYBERETHER_FFMPEG_DIRECTORY");
    REQUIRE(environment.set(std::nullopt));
    FfmpegRuntime::Reset();
    if (!FfmpegRuntime::Acquire()) {
        SKIP(FfmpegRuntime::Availability().message);
    }

    for (const auto& impl : Registry::ListAvailableModules("video_decoder")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const U64 chunkBytes = kStreamRepeats * kVideoDecoderStream.size();
            Modules::VideoDecoder config;
            config.width = kLargeFrameWidth;
            config.height = kLargeFrameHeight;
            config.inputFormat = "mpegts";

            U64 consumedBytes = 0;
            {
                DecoderRun run(impl, config, chunkBytes);
                consumedBytes = run.feed(kRecordingBytes);
            }
            INFO("Consumed " << consumedBytes);
            REQUIRE(consumedBytes < kRecordingBytes);

            config.width = kWidth;
            config.height = kHeight;
            DecoderRun run(impl, config, chunkBytes);
            const U64 remainingBytes = kRecordingBytes - consumedBytes;
            REQUIRE(run.feed(remainingBytes) == remainingBytes);
            for (U64 tick = 0; tick < kMaximumTicks && run.readout<U64>("frames") == 0; ++tick) {
                run.tick();
                std::this_thread::sleep_for(kTickPause);
            }
            REQUIRE(run.readout<U64>("frames") > 0);
        }
    }
}

TEST_CASE("VideoDecoder - Emits multiple pictures from one burst under SynchronousScheduler",
          "[modules][video_decoder][scheduler]") {
    const TestSupport::ScopedEnvironment environment("CYBERETHER_FFMPEG_DIRECTORY");
    REQUIRE(environment.set(std::nullopt));
    FfmpegRuntime::Reset();
    if (!FfmpegRuntime::Acquire()) {
        SKIP(FfmpegRuntime::Availability().message);
    }

    struct BurstSourceConfig : Module::Config {
        JST_MODULE_TYPE(video_decoder_test_burst_source)
        Result serialize(Parser::Map&) const override { return Result::SUCCESS; }
        Result deserialize(const Parser::Map&) override { return Result::SUCCESS; }
        std::size_t hash() const override { return 0; }
    };

    struct BurstSourceImpl : Module::Impl,
                             DynamicConfig<BurstSourceConfig>,
                             NativeCpuRuntimeContext,
                             Scheduler::Context {
        U64 remaining = 1;
        U64 runs = 0;
        Tensor stream;

        Result define() override {
            JST_CHECK(defineInterfaceOutput("stream"));
            return Result::SUCCESS;
        }

        Result create() override {
            constexpr U64 kRepeats = 64;
            const U64 totalBytes = kVideoDecoderStream.size() * kRepeats;
            JST_CHECK(stream.create(DeviceType::CPU, DataType::U8, {totalBytes}));
            for (U64 index = 0; index < kRepeats; ++index) {
                std::copy(kVideoDecoderStream.begin(),
                          kVideoDecoderStream.end(),
                          stream.data<U8>() + index * kVideoDecoderStream.size());
            }
            JST_CHECK(stream.setAttribute("byteCount", totalBytes));
            outputs()["stream"].produced(name(), "stream", stream);
            return Result::SUCCESS;
        }

        Result hasPendingCompute() override {
            return remaining > 0 ? Result::SUCCESS : Result::TIMEOUT;
        }

        Result computeSubmit() override {
            --remaining;
            ++runs;
            return Result::SUCCESS;
        }
    };

    for (const auto& impl : Registry::ListAvailableModules("video_decoder")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            auto sourceImpl = std::make_shared<BurstSourceImpl>();
            auto sourceContext = std::make_shared<Module::Context>(sourceImpl, sourceImpl, nullptr, nullptr);
            auto sourceModule = std::make_shared<Module>(DeviceType::CPU,
                                                         RuntimeType::NATIVE,
                                                         "generic",
                                                         sourceImpl,
                                                         sourceContext,
                                                         std::make_shared<BurstSourceConfig>(),
                                                         std::make_shared<BurstSourceConfig>());
            REQUIRE(sourceModule->create("burst_source", BurstSourceConfig{}, {}) == Result::SUCCESS);

            Modules::VideoDecoder config;
            config.width = kFrameWidth;
            config.height = kFrameHeight;
            config.inputFormat = "mpegts";
            config.bufferMs = 0;

            std::shared_ptr<Module> decoderModule;
            REQUIRE(Registry::BuildModule("video_decoder", impl.device, impl.runtime, impl.provider, decoderModule) == Result::SUCCESS);
            TensorMap decoderInputs;
            decoderInputs["stream"] = sourceModule->outputs().at("stream");
            REQUIRE(decoderModule->create("decoder", config, decoderInputs) == Result::SUCCESS);

            Scheduler scheduler(SchedulerType::SYNCHRONOUS);
            REQUIRE(scheduler.create(nullptr) == Result::SUCCESS);
            REQUIRE(scheduler.add(sourceModule) == Result::SUCCESS);
            REQUIRE(scheduler.add(decoderModule) == Result::SUCCESS);
            REQUIRE(scheduler.start() == Result::SUCCESS);

            U64 shownFrames = 0;
            std::unordered_set<std::string> failed;
            for (U64 tick = 0; tick < kMaximumTicks && shownFrames < 3; ++tick) {
                REQUIRE(scheduler.compute(failed) == Result::SUCCESS);
                REQUIRE(failed.empty());
                std::any value;
                if (decoderModule->readout("frames", value) == Result::SUCCESS) {
                    shownFrames = std::any_cast<U64>(value);
                }
                std::this_thread::sleep_for(kTickPause);
            }

            REQUIRE(sourceImpl->runs == 1);
            REQUIRE(shownFrames >= 3);

            REQUIRE(scheduler.stop() == Result::SUCCESS);
            REQUIRE(scheduler.remove(decoderModule) == Result::SUCCESS);
            REQUIRE(scheduler.remove(sourceModule) == Result::SUCCESS);
            REQUIRE(scheduler.destroy() == Result::SUCCESS);
            REQUIRE(decoderModule->destroy() == Result::SUCCESS);
            REQUIRE(sourceModule->destroy() == Result::SUCCESS);
        }
    }
}
