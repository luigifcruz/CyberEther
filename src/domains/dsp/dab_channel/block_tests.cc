#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/dab_channel/block.hh"
#include "jetstream/domains/dsp/dab_receiver/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"

using namespace Jetstream;

namespace {

constexpr U64 kBatch = 131072;
constexpr U64 kMaximumBuffers = 3000;
constexpr U64 kSampleRate = 48000;
constexpr U64 kChannels = 2;
constexpr F32 kMinimumPeak = 0.01f;

std::any MetricValue(const std::vector<Flowgraph::View::MetricEntry>& metrics, const std::string& name) {
    const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                     [&name](const auto& entry) { return entry.name == name; });
    REQUIRE(metric != metrics.end());
    return metric->value;
}

bool DecoderUnavailable(const Flowgraph::View::BlockData& block) {
    return block.state != Block::State::Created && block.diagnostic.find("FFmpeg") != std::string::npos;
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "DAB channel block waits for a service list",
                 "[modules][dsp][dab_channel][block]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {72, 3072};
    sourceConfig.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("multiplex", sourceConfig, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["multiplex"].requested("multiplex", "buffer");
    REQUIRE(flowgraph->blockCreate("channel", Blocks::DabChannel{}, inputs) == Result::SUCCESS);
    if (DecoderUnavailable(viewBlock("channel"))) {
        SUCCEED(viewBlock("channel").diagnostic);
        return;
    }
    REQUIRE(viewBlock("channel").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor audio = viewBlock("channel").outputs.at("audio").tensor;
    REQUIRE(audio.shape() == Shape{kSampleRate, kChannels});
    REQUIRE(std::any_cast<U64>(audio.attribute("sampleCount")) == 0);
    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph->view().metrics("channel", metrics) == Result::SUCCESS);
    for (const auto* name : {"service", "status", "audio"}) {
        INFO(name);
        REQUIRE(std::any_of(metrics.begin(), metrics.end(), [name](const auto& entry) {
            return entry.name == name && entry.format == Parser::Map{{"type", "label"}};
        }));
    }
    REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "service")) == "None");
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "DAB channel block plays a service from a recording",
                 "[modules][dsp][dab_channel][block][recording]") {
    const char* recording = std::getenv("JETSTREAM_TEST_DAB_RECORDING");
    if (recording == nullptr) {
        SKIP("Set JETSTREAM_TEST_DAB_RECORDING to a 2.048 MS/s DAB capture.");
    }

    Blocks::FileReader readerConfig;
    readerConfig.filepath = recording;
    readerConfig.dataType = "CI16";
    readerConfig.batchSize = kBatch;
    REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

    TensorMap castInputs;
    castInputs["buffer"].requested("reader", "signal");
    Blocks::Cast castConfig;
    castConfig.outputType = "CF32";
    REQUIRE(flowgraph->blockCreate("cast", castConfig, castInputs) == Result::SUCCESS);

    TensorMap receiverInputs;
    receiverInputs["signal"].requested("cast", "buffer");
    REQUIRE(flowgraph->blockCreate("receiver", Blocks::DabReceiver{}, receiverInputs) == Result::SUCCESS);

    Blocks::DabChannel dabChannelConfig;
    dabChannelConfig.service = "BBC Radio 2";
    TensorMap channelInputs;
    channelInputs["multiplex"].requested("receiver", "multiplex");
    REQUIRE(flowgraph->blockCreate("channel", dabChannelConfig, channelInputs) == Result::SUCCESS);
    if (DecoderUnavailable(viewBlock("channel"))) {
        SUCCEED(viewBlock("channel").diagnostic);
        return;
    }
    REQUIRE(viewBlock("channel").state == Block::State::Created);

    F32 peak = 0.0f;
    const Tensor audio = viewBlock("channel").outputs.at("audio").tensor;
    for (U64 buffer = 0; buffer < kMaximumBuffers && peak <= kMinimumPeak; ++buffer) {
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
        const U64 count = std::any_cast<U64>(audio.attribute("sampleCount"));
        for (U64 index = 0; index < count * kChannels; ++index) {
            peak = std::max(peak, std::abs(audio.data<F32>()[index]));
        }
    }

    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph->view().metrics("channel", metrics) == Result::SUCCESS);
    INFO("Status " << std::any_cast<std::string>(MetricValue(metrics, "status")));
    REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "service")) == "C222 BBC Radio 2");
    REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "audio")) == "MPEG Audio Layer II");
    REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "status")) == "Playing");
    REQUIRE(peak > kMinimumPeak);
}
