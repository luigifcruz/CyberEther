#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "environment.hh"
#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"
#include "jetstream/domains/io/video_decoder/block.hh"
#include "jetstream/parser.hh"
#include "jetstream/platform.hh"
#include "jetstream/registry.hh"
#include "test_stream.hh"
#include "tools/library.hh"

using namespace Jetstream;

namespace {

constexpr U64 kChunkBytes = 752;
constexpr U64 kRecordingBytes = 13 * 1000 * 1000;
constexpr U64 kRecordingChunkBytes = 65536;
constexpr U64 kPacketBytes = 188;
constexpr std::array<U8, 4> kNullPacketHeader = {0x47, 0x1F, 0xFF, 0x10};
constexpr U64 kPaddingPackets = 2 * kRecordingChunkBytes / kPacketBytes + 1;
constexpr U64 kFrameWidth = 32;
constexpr U64 kFrameHeight = 16;
constexpr U64 kMaximumTicks = 4000;
constexpr auto kTickPause = std::chrono::milliseconds(2);

std::string MetricString(Flowgraph& flowgraph, const std::string& name) {
    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph.view().metrics("decoder", metrics) == Result::SUCCESS);
    const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                     [&name](const auto& entry) { return entry.name == name; });
    REQUIRE(metric != metrics.end());
    REQUIRE(metric->format == Parser::Map{{"type", "label"}});
    return std::any_cast<std::string>(metric->value);
}

U64 ReaderPosition(Flowgraph& flowgraph) {
    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph.view().metrics("reader", metrics) == Result::SUCCESS);
    const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                     [](const auto& entry) { return entry.name == "playbackState"; });
    REQUIRE(metric != metrics.end());
    return Parser::Get<U64>(std::any_cast<const Parser::Map&>(metric->value), "currentPosition");
}

bool FfmpegMissing() {
    const TestSupport::ScopedEnvironment environment("CYBERETHER_FFMPEG_DIRECTORY");
    REQUIRE(environment.set(std::nullopt));
    Modules::FfmpegRuntime::Reset();
    return !Modules::FfmpegRuntime::Acquire();
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "Video decoder block waits for a stream on every target",
                 "[modules][io][video_decoder][block]") {
    if (FfmpegMissing()) {
        SUCCEED(Modules::FfmpegRuntime::Availability().message);
        return;
    }

    Blocks::OnesTensor onesConfig;
    onesConfig.shape = {kChunkBytes};
    onesConfig.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("ones", onesConfig, {}) == Result::SUCCESS);
    TensorMap castInputs;
    castInputs["buffer"].requested("ones", "buffer");
    Blocks::Cast castConfig;
    castConfig.outputType = "U8";
    REQUIRE(flowgraph->blockCreate("bytes", castConfig, castInputs) == Result::SUCCESS);

    for (const auto& target : Registry::ListAvailableBlockTargets("video_decoder")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            TensorMap inputs;
            inputs["stream"].requested("bytes", "buffer");
            REQUIRE(flowgraph->blockCreate("decoder", Blocks::VideoDecoder{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("decoder").state == Block::State::Created);

            REQUIRE(flowgraph->compute() == Result::SUCCESS);

            REQUIRE(viewBlock("decoder").outputs.at("frame").tensor.shape() == Shape{360, 640, 3});
            REQUIRE(viewBlock("decoder").outputs.at("audio").tensor.shape() == Shape{48000, 2});
            REQUIRE(MetricString(*flowgraph, "status") != "Playing");
            REQUIRE(MetricString(*flowgraph, "video") == "None");
            REQUIRE(MetricString(*flowgraph, "audio") == "None");
            REQUIRE(MetricString(*flowgraph, "frames") == "0");
            REQUIRE(MetricString(*flowgraph, "droppedFrames") == "0");
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Video decoder block plays an MPEG-TS file on every target",
                 "[modules][io][video_decoder][block]") {
    if (FfmpegMissing()) {
        SUCCEED(Modules::FfmpegRuntime::Availability().message);
        return;
    }

    const auto path = std::filesystem::temp_directory_path() /
                      Platform::PathFromUtf8("jst_test_video_decoder_block.ts");
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(kVideoDecoderStream.data()),
                   static_cast<std::streamsize>(kVideoDecoderStream.size()));
    }

    for (const auto& target : Registry::ListAvailableBlockTargets("video_decoder")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = Platform::PathToUtf8(path);
            readerConfig.dataType = "U8";
            readerConfig.batchSize = kChunkBytes;
            readerConfig.loop = true;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            Blocks::VideoDecoder decoderConfig;
            decoderConfig.inputFormat = "mpegts";
            decoderConfig.bufferMs = 0;
            TensorMap inputs;
            inputs["stream"].requested("reader", "signal");
            REQUIRE(flowgraph->blockCreate("decoder", decoderConfig, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);

            const auto native = [this]() {
                return viewBlock("decoder").outputs.at("frame").tensor.shape() == Shape{kFrameHeight, kFrameWidth, 3};
            };
            for (U64 tick = 0; tick < kMaximumTicks && !(native() && MetricString(*flowgraph, "frames") != "0");
                 ++tick) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
                std::this_thread::sleep_for(kTickPause);
            }

            const auto shape = viewBlock("decoder").outputs.at("frame").tensor.shape();
            INFO("Frame " << shape[0] << "x" << shape[1] << ", rebuilds " << flowgraph->notifyRecreates());
            REQUIRE(native());
            REQUIRE(flowgraph->notifyRecreates() == 1);
            REQUIRE(MetricString(*flowgraph, "frames") != "0");
            REQUIRE(MetricString(*flowgraph, "status") == "Playing");
            REQUIRE(MetricString(*flowgraph, "video").starts_with("MPEG2VIDEO 32x16 25.00 FPS"));
            REQUIRE(MetricString(*flowgraph, "audio") == "MP2 48000 Hz 2 Ch");

            REQUIRE(flowgraph->blockDestroy("decoder", false) == Result::SUCCESS);
            REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);
        }
    }

    std::filesystem::remove(path);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Video decoder block plays a small recording once across a size change on every target",
                 "[modules][io][video_decoder][block][recording]") {
    if (FfmpegMissing()) {
        SUCCEED(Modules::FfmpegRuntime::Availability().message);
        return;
    }

    const auto path = std::filesystem::temp_directory_path() /
                      Platform::PathFromUtf8("jst_test_video_decoder_recording.ts");
    {
        std::ofstream file(path, std::ios::binary);
        for (U64 written = 0; written < kRecordingBytes; written += kVideoDecoderStream.size()) {
            file.write(reinterpret_cast<const char*>(kVideoDecoderStream.data()),
                       static_cast<std::streamsize>(kVideoDecoderStream.size()));
        }
        std::array<U8, kPacketBytes> padding;
        padding.fill(0xFF);
        std::copy(kNullPacketHeader.begin(), kNullPacketHeader.end(), padding.begin());
        for (U64 packet = 0; packet < kPaddingPackets; ++packet) {
            file.write(reinterpret_cast<const char*>(padding.data()), static_cast<std::streamsize>(padding.size()));
        }
    }

    for (const auto& target : Registry::ListAvailableBlockTargets("video_decoder")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = Platform::PathToUtf8(path);
            readerConfig.dataType = "U8";
            readerConfig.batchSize = kRecordingChunkBytes;
            readerConfig.loop = false;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            Blocks::VideoDecoder decoderConfig;
            decoderConfig.inputFormat = "mpegts";
            TensorMap inputs;
            inputs["stream"].requested("reader", "signal");
            REQUIRE(flowgraph->blockCreate("decoder", decoderConfig, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);

            const auto native = [this]() {
                return viewBlock("decoder").outputs.at("frame").tensor.shape() == Shape{kFrameHeight, kFrameWidth, 3};
            };
            for (U64 tick = 0; tick < kMaximumTicks && !native(); ++tick) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
                std::this_thread::sleep_for(kTickPause);
            }
            REQUIRE(native());
            REQUIRE(ReaderPosition(*flowgraph) < std::filesystem::file_size(path));

            for (U64 tick = 0; tick < kMaximumTicks && MetricString(*flowgraph, "frames") == "0"; ++tick) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
                std::this_thread::sleep_for(kTickPause);
            }
            REQUIRE(flowgraph->notifyRecreates() == 1);
            REQUIRE(MetricString(*flowgraph, "frames") != "0");
            REQUIRE(MetricString(*flowgraph, "status") == "Playing");

            REQUIRE(flowgraph->blockDestroy("decoder", false) == Result::SUCCESS);
            REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);
        }
    }

    std::filesystem::remove(path);
}
