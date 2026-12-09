#include <catch2/catch_test_macros.hpp>

#include <string>

#include "flowgraph_fixture.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture,
                 "Map block creates without ports",
                 "[modules][visualization][map][block]") {
    REQUIRE(flowgraph->blockCreate("map", "map", {}, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("map").state == Block::State::Created);
    REQUIRE(viewBlock("map").inputs.empty());
    REQUIRE(viewBlock("map").outputs.empty());
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Map block delegates slot validation to its module",
                 "[modules][visualization][map][block][validation]") {
    Parser::Map config;
    config["slot"] = std::string("E");

    REQUIRE(flowgraph->blockCreate("map_bad", "map", config, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("map_bad").state == Block::State::Errored);
}
