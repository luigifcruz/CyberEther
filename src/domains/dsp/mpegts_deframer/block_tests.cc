#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <string>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/mpegts_deframer/block.hh"

using namespace Jetstream;

namespace {

void CreateByteSource(Flowgraph& flowgraph, const std::string& name, const Shape& shape) {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = shape;
    sourceConfig.dataType = "F32";
    REQUIRE(flowgraph.blockCreate(name + "Source", sourceConfig, {}) == Result::SUCCESS);

    TensorMap castInputs;
    castInputs["buffer"].requested(name + "Source", "buffer");

    Blocks::Cast castConfig;
    castConfig.outputType = "U8";
    REQUIRE(flowgraph.blockCreate(name, castConfig, castInputs) == Result::SUCCESS);
}

TensorMap DeframerInputs() {
    TensorMap inputs;
    inputs["payload"].requested("payload", "buffer");
    inputs["valid"].requested("valid", "buffer");
    return inputs;
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "MPEG-TS deframer block streams valid rows and reports them",
                 "[modules][dsp][mpegts_deframer][block]") {
    CreateByteSource(*flowgraph, "payload", {4, 187});
    CreateByteSource(*flowgraph, "valid", {4});

    Blocks::MpegtsDeframer mpegtsDeframerConfig;
    mpegtsDeframerConfig.packetsPerTick = 8;
    REQUIRE(flowgraph->blockCreate("deframer", mpegtsDeframerConfig, DeframerInputs()) == Result::SUCCESS);
    REQUIRE(viewBlock("deframer").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor payload = viewBlock("payload").outputs.at("buffer").tensor;
    const Tensor stream = viewBlock("deframer").outputs.at("stream").tensor;
    REQUIRE(stream.shape() == Shape{8 * 188});
    REQUIRE(stream.at<U8>(3 * 188) == 0x47);
    REQUIRE(stream.at<U8>(3 * 188 + 101) == payload.at<U8>(3, 100));
    REQUIRE(stream.at<U8>(4 * 188 + 1) == 0x1F);

    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph->view().metrics("deframer", metrics) == Result::SUCCESS);
    const std::vector<std::pair<std::string, Parser::Map>> formats{
        {"validPackets", {{"type", "label"}}},
        {"droppedPackets", {{"type", "label"}}},
        {"programTable", {{"type", "table"}}},
    };
    for (const auto& [name, format] : formats) {
        INFO(name);
        const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                         [name = name](const auto& entry) { return entry.name == name; });
        REQUIRE(metric != metrics.end());
        REQUIRE(metric->format == format);
    }

    const auto validPackets = std::find_if(metrics.begin(), metrics.end(),
                                           [](const auto& entry) { return entry.name == "validPackets"; });
    REQUIRE(std::any_cast<std::string>(validPackets->value) == "100.0%");
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "MPEG-TS deframer block recovers after zero packets per tick",
                 "[modules][dsp][mpegts_deframer][block][reconfigure]") {
    CreateByteSource(*flowgraph, "payload", {4, 187});
    CreateByteSource(*flowgraph, "valid", {4});

    Blocks::MpegtsDeframer mpegtsDeframerConfig;
    REQUIRE(flowgraph->blockCreate("deframer", mpegtsDeframerConfig, DeframerInputs()) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["packetsPerTick"] = std::string("0");
    REQUIRE(flowgraph->blockReconfigure("deframer", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("deframer").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["packetsPerTick"] = std::string("16");
    REQUIRE(flowgraph->blockReconfigure("deframer", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("deframer").state == Block::State::Created);
    REQUIRE(viewBlock("deframer").outputs.at("stream").tensor.shape() == Shape{16 * 188});
}
