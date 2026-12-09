#include <catch2/catch_test_macros.hpp>

#include <string>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/cast/block.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/pilot_equalizer/block.hh"

using namespace Jetstream;

namespace {

void CreateEqualizerSources(Flowgraph& flowgraph) {
    Blocks::OnesTensor spectraConfig;
    spectraConfig.shape = {2, 64};
    spectraConfig.dataType = "CF32";
    REQUIRE(flowgraph.blockCreate("spectra", spectraConfig, {}) == Result::SUCCESS);

    Blocks::OnesTensor channelConfig;
    channelConfig.shape = {32};
    channelConfig.dataType = "CF32";
    REQUIRE(flowgraph.blockCreate("channel", channelConfig, {}) == Result::SUCCESS);

    Blocks::OnesTensor mapSourceConfig;
    mapSourceConfig.shape = {16};
    mapSourceConfig.dataType = "F32";
    REQUIRE(flowgraph.blockCreate("mapSource", mapSourceConfig, {}) == Result::SUCCESS);

    TensorMap castInputs;
    castInputs["buffer"].requested("mapSource", "buffer");

    Blocks::Cast castConfig;
    castConfig.outputType = "U32";
    REQUIRE(flowgraph.blockCreate("cellMap", castConfig, castInputs) == Result::SUCCESS);
}

TensorMap EqualizerInputs() {
    TensorMap inputs;
    inputs["spectra"].requested("spectra", "buffer");
    inputs["channel"].requested("channel", "buffer");
    inputs["cellMap"].requested("cellMap", "buffer");
    return inputs;
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "Pilot equalizer block gives zeros for cells outside the grid",
                 "[modules][dsp][pilot_equalizer][block]") {
    CreateEqualizerSources(*flowgraph);

    Blocks::PilotEqualizer pilotEqualizerConfig;
    REQUIRE(flowgraph->blockCreate("equalizer", pilotEqualizerConfig, EqualizerInputs()) == Result::SUCCESS);
    REQUIRE(viewBlock("equalizer").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor cells = viewBlock("equalizer").outputs.at("cells").tensor;
    const Tensor reliability = viewBlock("equalizer").outputs.at("reliability").tensor;
    REQUIRE(cells.shape() == Shape{16});
    REQUIRE(cells.at<CF32>(0) == CF32{0.0f, 0.0f});
    REQUIRE(reliability.at<F32>(0) == 0.0f);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Pilot equalizer block recovers after a carrier window past the spectra",
                 "[modules][dsp][pilot_equalizer][block][reconfigure]") {
    CreateEqualizerSources(*flowgraph);

    Blocks::PilotEqualizer pilotEqualizerConfig;
    REQUIRE(flowgraph->blockCreate("equalizer", pilotEqualizerConfig, EqualizerInputs()) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["activeStart"] = std::string("40");
    REQUIRE(flowgraph->blockReconfigure("equalizer", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("equalizer").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["activeStart"] = std::string("16");
    REQUIRE(flowgraph->blockReconfigure("equalizer", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("equalizer").state == Block::State::Created);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Pilot equalizer block waits for symbol correction when phase tracking is on",
                 "[modules][dsp][pilot_equalizer][block][phase_tracking]") {
    CreateEqualizerSources(*flowgraph);

    Blocks::PilotEqualizer pilotEqualizerConfig;
    REQUIRE(flowgraph->blockCreate("equalizer", pilotEqualizerConfig, EqualizerInputs()) == Result::SUCCESS);

    Parser::Map tracking;
    tracking["phaseTracking"] = true;
    REQUIRE(flowgraph->blockReconfigure("equalizer", tracking) == Result::SUCCESS);
    REQUIRE(viewBlock("equalizer").state == Block::State::Incomplete);
}
