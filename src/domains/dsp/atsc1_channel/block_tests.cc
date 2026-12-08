#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/duplicate/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/core/signal_attributes/block.hh"
#include "jetstream/domains/dsp/atsc1_channel/block.hh"
#include "jetstream/domains/dsp/atsc1_receiver/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"
#include "jetstream/registry.hh"

using namespace Jetstream;

namespace {

constexpr U64 kStreamBytes = 384 * 188;
constexpr U64 kBatch = 262144;
constexpr U64 kRecordingBuffers = 1500;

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
    const auto targets = Registry::ListAvailableBlockTargets("atsc1_receiver");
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
                 "ATSC 1.0 channel block waits for a program list on every target",
                 "[modules][dsp][atsc1_channel][block]") {
    Blocks::OnesTensor onesConfig;
    onesConfig.shape = {kStreamBytes};
    onesConfig.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("ones", onesConfig, {}) == Result::SUCCESS);
    TensorMap castInputs;
    castInputs["buffer"].requested("ones", "buffer");
    Blocks::Cast castConfig;
    castConfig.outputType = "U8";
    REQUIRE(flowgraph->blockCreate("bytes", castConfig, castInputs) == Result::SUCCESS);

    for (const auto& target : Registry::ListAvailableBlockTargets("atsc1_channel")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            TensorMap inputs;
            inputs["stream"].requested("bytes", "buffer");
            REQUIRE(flowgraph->blockCreate("channel", Blocks::Atsc1Channel{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            if (DecoderUnavailable(viewBlock("channel"))) {
                SUCCEED(viewBlock("channel").diagnostic);
                return;
            }
            REQUIRE(viewBlock("channel").state == Block::State::Created);

            REQUIRE(flowgraph->compute() == Result::SUCCESS);

            REQUIRE(viewBlock("channel").outputs.at("frame").tensor.shape() == Shape{720, 1280, 3});
            REQUIRE(viewBlock("channel").outputs.at("audio").tensor.shape() == Shape{48000, 2});

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("channel", metrics) == Result::SUCCESS);
            for (const auto* name : {"service", "status", "video", "audio"}) {
                INFO(name);
                REQUIRE(std::any_of(metrics.begin(), metrics.end(), [name](const auto& entry) {
                    return entry.name == name && entry.format == Parser::Map{{"type", "label"}};
                }));
            }
            REQUIRE(MetricLabel(*flowgraph, "service") == "None");
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 1.0 channel block plays a program of a recording on every target",
                 "[modules][dsp][atsc1_channel][block][recording]") {
    const char* recording = std::getenv("JETSTREAM_TEST_ATSC1_RECORDING");
    if (recording == nullptr) {
        SKIP("Set JETSTREAM_TEST_ATSC1_RECORDING to a 10 MS/s CS8 ATSC 1.0 capture whose program picked by Auto is 1,920 by 1,080.");
    }

    for (const auto& target : Registry::ListAvailableBlockTargets("atsc1_channel")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = recording;
            readerConfig.fileFormat = "raw";
            readerConfig.dataType = "CI8";
            readerConfig.batchSize = kBatch;
            readerConfig.loop = true;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            TensorMap castInputs;
            castInputs["buffer"].requested("reader", "signal");
            Blocks::Cast castConfig;
            castConfig.outputType = "CF32";
            REQUIRE(flowgraph->blockCreate("cast", castConfig, castInputs) == Result::SUCCESS);

            TensorMap tagInputs;
            tagInputs["buffer"].requested("cast", "buffer");
            Blocks::SignalAttributes tagConfig;
            tagConfig.sampleRate = 10.0e6f;
            REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

            const auto receiverTarget = ReceiverTarget();
            TensorMap duplicateInputs;
            duplicateInputs["buffer"].requested("tag", "buffer");
            Blocks::Duplicate duplicateConfig;
            duplicateConfig.residency = "shared";
            duplicateConfig.outputDevice = GetDeviceName(receiverTarget.device);
            REQUIRE(flowgraph->blockCreate("duplicate", duplicateConfig, duplicateInputs) == Result::SUCCESS);

            TensorMap receiverInputs;
            receiverInputs["signal"].requested("duplicate", "buffer");
            REQUIRE(flowgraph->blockCreate("receiver", Blocks::Atsc1Receiver{}, receiverInputs,
                                           receiverTarget.device, receiverTarget.runtime,
                                           receiverTarget.provider) == Result::SUCCESS);

            TensorMap inputs;
            inputs["stream"].requested("receiver", "stream");
            REQUIRE(flowgraph->blockCreate("channel", Blocks::Atsc1Channel{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            if (DecoderUnavailable(viewBlock("channel"))) {
                SUCCEED(viewBlock("channel").diagnostic);
                return;
            }
            REQUIRE(viewBlock("channel").state == Block::State::Created);

            const auto native = [this]() {
                return viewBlock("channel").outputs.at("frame").tensor.shape() == Shape{1080, 1920, 3};
            };
            for (U64 buffer = 0;
                 buffer < kRecordingBuffers && !(native() && MetricLabel(*flowgraph, "status") == "Playing");
                 ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }

            INFO("Status " << MetricLabel(*flowgraph, "status"));
            INFO("Service " << MetricLabel(*flowgraph, "service"));
            INFO("Video " << MetricLabel(*flowgraph, "video"));
            REQUIRE(native());
            REQUIRE(flowgraph->notifyRecreates() == 1);
            REQUIRE(MetricLabel(*flowgraph, "service") != "None");
            REQUIRE(MetricLabel(*flowgraph, "video").starts_with("mpeg2video"));
            REQUIRE(MetricLabel(*flowgraph, "status") == "Playing");
        }
    }
}
