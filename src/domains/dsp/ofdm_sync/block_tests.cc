#include <catch2/catch_test_macros.hpp>

#include <string>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/ofdm_sync/block.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture,
                 "OFDM sync block cuts symbols out of a frame",
                 "[modules][dsp][ofdm_sync][block]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {320};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("src", "buffer");

    Blocks::OfdmSync ofdmSyncConfig;
    ofdmSyncConfig.fftSize = 64;
    ofdmSyncConfig.guardInterval = 16;
    ofdmSyncConfig.symbolCount = 4;
    ofdmSyncConfig.fftShift = false;
    REQUIRE(flowgraph->blockCreate("sync", ofdmSyncConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("sync").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor symbols = viewBlock("sync").outputs.at("symbols").tensor;
    REQUIRE(symbols.shape() == Shape{4, 64});
    REQUIRE(symbols.at<CF32>(3, 63) == CF32{1.0f, 0.0f});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "OFDM sync block recovers after too many symbols",
                 "[modules][dsp][ofdm_sync][block][reconfigure]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {320};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("src", "buffer");

    Blocks::OfdmSync ofdmSyncConfig;
    ofdmSyncConfig.fftSize = 64;
    ofdmSyncConfig.guardInterval = 16;
    ofdmSyncConfig.symbolCount = 4;
    REQUIRE(flowgraph->blockCreate("sync", ofdmSyncConfig, inputs) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["symbolCount"] = std::string("5");
    REQUIRE(flowgraph->blockReconfigure("sync", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("sync").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["symbolCount"] = std::string("2");
    REQUIRE(flowgraph->blockReconfigure("sync", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("sync").state == Block::State::Created);
    REQUIRE(viewBlock("sync").outputs.at("symbols").tensor.shape() == Shape{2, 64});

    Parser::Map guard;
    guard["guardInterval"] = std::string("32");
    REQUIRE(flowgraph->blockReconfigure("sync", guard) == Result::SUCCESS);
    REQUIRE(viewBlock("sync").state == Block::State::Created);
}
