#include <catch2/catch_test_macros.hpp>

#include "fonts.hh"
#include "component_harness.hh"
#include "scene.hh"

#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/tree.hh>

#include <string>
#include <vector>

using namespace Jetstream;
using namespace SakuraTest;

namespace {

Sakura::Tree::Config Fused() {
    return {
        .columns = {"Module", "Avg"},
        .nodes = {
            {.label = "multiply", .values = {"8 us"}},
            {.label = "fft", .values = {"5 us"}, .children = {
                {.label = "amplitude", .values = {"shared"}, .secondary = true},
                {.label = "range", .values = {"shared"}, .secondary = true},
            }},
        },
    };
}

}  // namespace

TEST_CASE("Tree indents children under their parent and right-aligns values", "[core][sakura][tree]") {
    Sakura::Tree tree;
    tree.update(Fused());
    Host host(tree);
    Scene scene;
    const auto ctx = scene.context();
    host.place(ctx, {0.0f, 0.0f, 300.0f, 200.0f});

    const auto labels = Find<Sakura::Label>(tree);
    REQUIRE(labels.size() == 3);
    const auto& header = labels[0]->config().instances;
    const auto& names = labels[1]->config().instances;
    const auto& values = labels[2]->config().instances;
    REQUIRE(header.size() == 2);
    REQUIRE(names.size() == 4);
    REQUIRE(values.size() == 4);

    CHECK(header[0].str == "Module");
    CHECK(header[1].alignment.x == 2);
    CHECK(names[0].str == "multiply");
    CHECK(names[2].str == "amplitude");
    CHECK(names[1].rect.x == names[0].rect.x);
    CHECK(names[2].rect.x > names[1].rect.x);
    CHECK(names[3].rect.x == names[2].rect.x);
    CHECK(names[1].rect.y > header[0].rect.y);
    CHECK(values[0].alignment.x == 2);
    CHECK(values[0].rect.right() == values[3].rect.right());

    CHECK(names[1].color == ctx.color("text_primary"));
    CHECK(names[2].color == ctx.color("text_secondary"));
    CHECK(values[2].color == ctx.color("text_secondary"));
}

TEST_CASE("Tree height covers the header and every row", "[core][sakura][tree]") {
    Sakura::Tree tree;
    Host host(tree);
    tree.update(Fused());
    const auto full = host.measureOf(MakeContext(), {300.0f, kInfinite});
    auto flat = Fused();
    flat.nodes[1].children.clear();
    tree.update(flat);
    const auto shorter = host.measureOf(MakeContext(), {300.0f, kInfinite});
    CHECK(full.y > shorter.y);
    CHECK(full.y / 5.0f == shorter.y / 3.0f);
}

TEST_CASE("Tree draws a colored tag before the label", "[core][sakura][tree]") {
    Sakura::Tree tree;
    auto config = Fused();
    config.nodes[0].children = {{.tag = "+ also runs", .tagColorKey = "info_blue", .label = "fft", .secondary = true}};
    tree.update(config);
    Host host(tree);
    Scene scene;
    const auto ctx = scene.context();
    host.place(ctx, {0.0f, 0.0f, 300.0f, 200.0f});

    const auto label = Find<Sakura::Label>(tree)[1];
    const auto& names = label->config().instances;
    REQUIRE(names.size() == 6);
    CHECK(names[1].str == "+ also runs");
    CHECK(names[1].color == ctx.color("info_blue"));
    CHECK(names[1].color != ctx.color("text_secondary"));
    CHECK(names[2].str == "fft");
    CHECK(names[2].color == ctx.color("text_secondary"));
    CHECK(names[1].rect.width > 0.0f);
    CHECK(names[2].rect.x >= names[1].rect.right());
    CHECK(names[2].rect.y == names[1].rect.y);

    config.nodes[0].children[0].tag = "+ also runs part of";
    tree.update(config);
    host.place(ctx, {0.0f, 0.0f, 120.0f, 200.0f});
    const auto& narrow = label->config().instances;
    REQUIRE(narrow.size() == 6);
    CHECK(narrow[1].str.ends_with("..."));
    CHECK(narrow[2].str == "fft");
    CHECK(narrow[2].rect.x >= narrow[1].rect.right());

    config.nodes = {{.tag = "+", .label = "X"}};
    tree.update(config);
    host.place(ctx, {0.0f, 0.0f, 300.0f, 200.0f});
    REQUIRE(label->config().instances.size() == 2);
    const F32 glyph = label->config().instances[1].rect.x / 2.0f;
    host.place(ctx, {0.0f, 0.0f, 3.0f * glyph, 200.0f});
    REQUIRE(label->config().instances.size() == 2);
    CHECK(label->config().instances[0].str == "+");
    CHECK(label->config().instances[1].str == "X");
}

TEST_CASE("Tree rows and indents scale with the pixel ratio", "[core][sakura][tree]") {
    Sakura::Tree tree;
    tree.update(Fused());
    Host host(tree);
    Scene scene;
    auto ctx = scene.context();
    const F32 height = host.measureOf(ctx, {300.0f, kInfinite}).y;
    host.place(ctx, {0.0f, 0.0f, 300.0f, 200.0f});
    const auto plain = Find<Sakura::Label>(tree)[1]->config().instances;

    ctx.pixelRatio = 2.0f;
    CHECK(host.measureOf(ctx, {600.0f, kInfinite}).y == 2.0f * height);
    host.place(ctx, {0.0f, 0.0f, 600.0f, 400.0f});
    const auto& scaled = Find<Sakura::Label>(tree)[1]->config().instances;
    REQUIRE(scaled.size() == plain.size());
    for (U64 i = 0; i < plain.size(); ++i) {
        CHECK(scaled[i].rect.x == 2.0f * plain[i].rect.x);
        CHECK(scaled[i].rect.y == 2.0f * plain[i].rect.y);
        CHECK(scaled[i].fontSize == 2.0f * plain[i].fontSize);
    }
}

TEST_CASE("Tree keeps its value labels when columns come and go", "[core][sakura][tree][retention]") {
    Scene scene;
    Sakura::Tree tree;
    Place place(tree, {10.0f, 10.0f, 400.0f, 200.0f});
    Frames frames(place, kScreen, scene.context());
    auto config = Fused();
    const auto update = [&] {
        tree.update(config);
    };
    REQUIRE(frames.settle(update));
    const U64 rebuilds = frames.rebuilds;
    const U64 restructures = frames.restructures;
    const auto* values = Find<Sakura::Label>(tree)[2];

    config.columns = {"Module"};
    REQUIRE(frames.settle(update));
    CHECK(Find<Sakura::Label>(tree).size() == 2);

    config.columns = {"Module", "Avg"};
    REQUIRE(frames.settle(update));
    REQUIRE(Find<Sakura::Label>(tree).size() == 3);
    CHECK(Find<Sakura::Label>(tree)[2] == values);
    CHECK(Retains(frames, update));
    CHECK(frames.rebuilds == rebuilds);
    CHECK(frames.restructures == restructures);
}
