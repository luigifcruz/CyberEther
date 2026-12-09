#include <catch2/catch_test_macros.hpp>

#include <string>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/dsp/soft_demapper/block.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture,
                 "Soft demapper block turns QPSK symbols into soft bits",
                 "[modules][dsp][soft_demapper][block]") {
    Blocks::OnesTensor source;
    source.shape = {32};
    source.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["cells"].requested("src", "buffer");

    Blocks::SoftDemapper softDemapperConfig;
    softDemapperConfig.constellation = "qpsk";
    softDemapperConfig.noiseVariance = 1.0f;
    REQUIRE(flowgraph->blockCreate("demapper", softDemapperConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("demapper").state == Block::State::Created);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const Tensor llrs = viewBlock("demapper").outputs.at("llrs").tensor;
    REQUIRE(llrs.shape() == Shape{64});
    REQUIRE(llrs.at<F32>(0) < 0.0f);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Soft demapper block recovers after an invalid constellation",
                 "[modules][dsp][soft_demapper][block][reconfigure]") {
    Blocks::OnesTensor source;
    source.shape = {32};
    source.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["cells"].requested("src", "buffer");

    Blocks::SoftDemapper softDemapperConfig;
    REQUIRE(flowgraph->blockCreate("demapper", softDemapperConfig, inputs) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["constellation"] = std::string("1024qam");
    REQUIRE(flowgraph->blockReconfigure("demapper", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("demapper").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["constellation"] = std::string("16qam");
    REQUIRE(flowgraph->blockReconfigure("demapper", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("demapper").state == Block::State::Created);
    REQUIRE(viewBlock("demapper").outputs.at("llrs").tensor.shape() == Shape{128});
}
