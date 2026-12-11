#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <string>

#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/core/throttle/block.hh"
#include "jetstream/domains/dsp/window/block.hh"
#include "flowgraph_fixture.hh"

using namespace Jetstream;

namespace {

bool HasConfig(const Flowgraph::View::BlockData& block, const std::string& name) {
    return std::any_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                       [&name](const auto& entry) { return entry.name == name; });
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture, "Throttle block creates with non-default interval",
                 "[modules][throttle][block]") {
    Blocks::Window source;
    REQUIRE(flowgraph->blockCreate("thr_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("thr_src", "window");

    Blocks::Throttle config;
    config.intervalMs = 5;
    REQUIRE(flowgraph->blockCreate("thr_block", config, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("thr_block").state == Block::State::Created);
    REQUIRE(viewBlock("thr_block").outputs.count("buffer") == 1);
}

TEST_CASE_METHOD(FlowgraphFixture, "Throttle block rejects zero interval",
                 "[modules][throttle][block][validation]") {
    Blocks::Window source;
    REQUIRE(flowgraph->blockCreate("thr_bad_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("thr_bad_src", "window");

    Blocks::Throttle config;
    config.intervalMs = 0;
    REQUIRE(flowgraph->blockCreate("thr_bad", config, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("thr_bad").state == Block::State::Errored);
}

TEST_CASE_METHOD(FlowgraphFixture, "Throttle block keeps whole and fractional millisecond intervals",
                 "[modules][throttle][block]") {
    Blocks::Window source;
    REQUIRE(flowgraph->blockCreate("thr_ms_src", source, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("thr_ms_src", "window");

    REQUIRE(flowgraph->blockCreate("thr_saved", "throttle", {{"intervalMs", U64{30}}}, inputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("thr_saved").state == Block::State::Created);
    REQUIRE(Parser::Get<F32>(viewBlock("thr_saved").config, "intervalMs") == 30.0f);

    REQUIRE(flowgraph->blockReconfigure("thr_saved", {{"intervalMs", 0.25f}}) == Result::SUCCESS);
    REQUIRE(viewBlock("thr_saved").state == Block::State::Created);
    REQUIRE(Parser::Get<F32>(viewBlock("thr_saved").config, "intervalMs") == 0.25f);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Throttle block takes its sample rate from the input",
                 "[modules][throttle][block]") {
    Blocks::OnesTensor untaggedSource;
    untaggedSource.shape = {1024};
    untaggedSource.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("untagged_src", untaggedSource, {}) == Result::SUCCESS);

    Parser::Map blockConfig;
    blockConfig["pacing"] = std::string("sampleRate");

    TensorMap untaggedInputs;
    untaggedInputs["buffer"].requested("untagged_src", "buffer");
    REQUIRE(flowgraph->blockCreate("untagged", "throttle", blockConfig, untaggedInputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("untagged").state == Block::State::Created);
    REQUIRE(HasConfig(viewBlock("untagged"), "sampleRate"));

    Parser::Map taggedSource;
    taggedSource["signalDataType"] = std::string("CF32");
    taggedSource["bufferSize"] = std::string("1024");
    taggedSource["sampleRate"] = std::string("2000000");
    REQUIRE(flowgraph->blockCreate("tagged_src", "signal_generator", taggedSource, {}) ==
            Result::SUCCESS);

    TensorMap taggedInputs;
    taggedInputs["buffer"].requested("tagged_src", "signal");
    REQUIRE(flowgraph->blockCreate("tagged", "throttle", blockConfig, taggedInputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("tagged").state == Block::State::Created);
    REQUIRE_FALSE(HasConfig(viewBlock("tagged"), "sampleRate"));
}
