#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/core/signal_attributes/block.hh"
#include "jetstream/domains/dsp/atsc3_channel/block.hh"
#include "jetstream/domains/dsp/atsc3_receiver/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"
#include "jetstream/registry.hh"

using namespace Jetstream;

namespace {

constexpr U64 kPacketBytes = 16384;
constexpr U64 kBatch = 131072;
constexpr U64 kRecordingBuffers = 1200;

std::any MetricValue(Flowgraph& flowgraph, const std::string& name) {
    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph.view().metrics("channel", metrics) == Result::SUCCESS);
    const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                     [&name](const auto& entry) { return entry.name == name; });
    REQUIRE(metric != metrics.end());
    return metric->value;
}

std::string MetricLabel(Flowgraph& flowgraph, const std::string& name) {
    return std::any_cast<std::string>(MetricValue(flowgraph, name));
}

Registry::BlockTarget ReceiverTarget() {
    const auto targets = Registry::ListAvailableBlockTargets("atsc3_receiver");
    REQUIRE(!targets.empty());
    const auto device = std::find_if(targets.begin(), targets.end(),
                                     [](const auto& target) { return target.device != DeviceType::CPU; });
    return device != targets.end() ? *device : targets.front();
}

bool DecoderUnavailable(const Flowgraph::View::BlockData& block) {
    return block.state != Block::State::Created && block.diagnostic.find("FFmpeg") != std::string::npos;
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 channel block waits for a service list on every target",
                 "[modules][dsp][atsc3_channel][block]") {
    Blocks::OnesTensor onesConfig;
    onesConfig.shape = {kPacketBytes};
    onesConfig.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("ones", onesConfig, {}) == Result::SUCCESS);
    TensorMap castInputs;
    castInputs["buffer"].requested("ones", "buffer");
    Blocks::Cast castConfig;
    castConfig.outputType = "U8";
    REQUIRE(flowgraph->blockCreate("packets", castConfig, castInputs) == Result::SUCCESS);

    for (const auto& target : Registry::ListAvailableBlockTargets("atsc3_channel")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            TensorMap inputs;
            inputs["packets"].requested("packets", "buffer");
            REQUIRE(flowgraph->blockCreate("channel", Blocks::Atsc3Channel{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            if (DecoderUnavailable(viewBlock("channel"))) {
                SUCCEED(viewBlock("channel").diagnostic);
                return;
            }
            REQUIRE(viewBlock("channel").state == Block::State::Created);

            REQUIRE(flowgraph->compute() == Result::SUCCESS);

            REQUIRE(viewBlock("channel").outputs.at("frame").tensor.shape() == Shape{720, 1280, 3});

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("channel", metrics) == Result::SUCCESS);
            const std::vector<std::pair<std::string, Parser::Map>> formats{
                {"service", {{"type", "label"}}},
                {"status", {{"type", "label"}}},
                {"video", {{"type", "label"}}},
            };
            for (const auto& [name, format] : formats) {
                INFO(name);
                const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                                 [name = name](const auto& entry) { return entry.name == name; });
                REQUIRE(metric != metrics.end());
                REQUIRE(metric->format == format);
            }
            REQUIRE(MetricLabel(*flowgraph, "service") == "None");
            REQUIRE(MetricLabel(*flowgraph, "status") == "Waiting for stream");
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 channel block plays the video of a recording on every target",
                 "[modules][dsp][atsc3_channel][block][recording]") {
    const char* recording = std::getenv("JETSTREAM_TEST_ATSC3_RECORDING");
    if (recording == nullptr) {
        SKIP("Set JETSTREAM_TEST_ATSC3_RECORDING to a 6.912 MS/s CF32 capture of KRON-TV.");
    }

    for (const auto& target : Registry::ListAvailableBlockTargets("atsc3_channel")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = recording;
            readerConfig.fileFormat = "raw";
            readerConfig.dataType = "CF32";
            readerConfig.batchSize = kBatch;
            readerConfig.loop = true;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            TensorMap tagInputs;
            tagInputs["buffer"].requested("reader", "signal");
            Blocks::SignalAttributes tagConfig;
            tagConfig.sampleRate = 6.912e6f;
            REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

            TensorMap receiverInputs;
            receiverInputs["signal"].requested("tag", "buffer");
            const auto receiverTarget = ReceiverTarget();
            REQUIRE(flowgraph->blockCreate("receiver", Blocks::Atsc3Receiver{}, receiverInputs,
                                           receiverTarget.device, receiverTarget.runtime,
                                           receiverTarget.provider) == Result::SUCCESS);

            TensorMap inputs;
            inputs["packets"].requested("receiver", "packets");
            REQUIRE(flowgraph->blockCreate("channel", Blocks::Atsc3Channel{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            if (DecoderUnavailable(viewBlock("channel"))) {
                SUCCEED(viewBlock("channel").diagnostic);
                return;
            }
            REQUIRE(viewBlock("channel").state == Block::State::Created);

            for (U64 buffer = 0; buffer < kRecordingBuffers && MetricLabel(*flowgraph, "status") != "Playing"; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }

            INFO("Status " << MetricLabel(*flowgraph, "status"));
            REQUIRE(MetricLabel(*flowgraph, "service") == "4.1 KRON-TV");
            REQUIRE(MetricLabel(*flowgraph, "video").starts_with("hevc 1920x1080"));
            REQUIRE(MetricLabel(*flowgraph, "status") == "Playing");

            Parser::Map resized;
            resized["width"] = std::string("640");
            resized["height"] = std::string("360");
            REQUIRE(flowgraph->blockReconfigure("channel", resized) == Result::SUCCESS);
            REQUIRE(viewBlock("channel").state == Block::State::Created);
            REQUIRE(viewBlock("channel").outputs.at("frame").tensor.shape() == Shape{360, 640, 3});

            for (U64 buffer = 0; buffer < kRecordingBuffers && MetricLabel(*flowgraph, "status") != "Playing"; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }
            REQUIRE(MetricLabel(*flowgraph, "status") == "Playing");
        }
    }
}
