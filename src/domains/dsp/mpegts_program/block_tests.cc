#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <string>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/mpegts_program/block.hh"
#include "jetstream/registry.hh"

using namespace Jetstream;

namespace {

constexpr U64 kStreamBytes = 4 * 188;

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "MPEG-TS program block waits for a program list on every target",
                 "[modules][dsp][mpegts_program][block]") {
    Blocks::OnesTensor onesConfig;
    onesConfig.shape = {kStreamBytes};
    onesConfig.dataType = "F32";
    REQUIRE(flowgraph->blockCreate("ones", onesConfig, {}) == Result::SUCCESS);
    TensorMap castInputs;
    castInputs["buffer"].requested("ones", "buffer");
    Blocks::Cast castConfig;
    castConfig.outputType = "U8";
    REQUIRE(flowgraph->blockCreate("bytes", castConfig, castInputs) == Result::SUCCESS);

    for (const auto& target : Registry::ListAvailableBlockTargets("mpegts_program")) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            TensorMap inputs;
            inputs["stream"].requested("bytes", "buffer");
            REQUIRE(flowgraph->blockCreate("program", Blocks::MpegtsProgram{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("program").state == Block::State::Created);

            REQUIRE(flowgraph->compute() == Result::SUCCESS);

            const Tensor stream = viewBlock("program").outputs.at("stream").tensor;
            REQUIRE(stream.shape() == Shape{kStreamBytes});
            REQUIRE(std::any_cast<U64>(stream.attribute("byteCount")) == kStreamBytes);

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("program", metrics) == Result::SUCCESS);
            const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                             [](const auto& entry) { return entry.name == "service"; });
            REQUIRE(metric != metrics.end());
            REQUIRE(metric->format == Parser::Map{{"type", "label"}});
            REQUIRE(std::any_cast<std::string>(metric->value) == "None");
        }
    }
}
