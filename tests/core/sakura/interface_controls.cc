#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "compositor/default/presenters/flowgraph/config.hh"
#include "compositor/default/views/flowgraph/editor/config/base.hh"
#include "typist.hh"

#include <algorithm>
#include <any>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace Jetstream;

namespace {

Sakura::Component& VectorGrid(FlowgraphConfigVectorField& field, Sakura::NodeFieldGrid& grid) {
    std::vector<Sakura::NodeFieldGrid::Item> items;
    for (auto* cell : field.cells()) {
        items.push_back({.child = cell});
    }
    grid.update({.items = std::move(items)});
    return grid;
}

}  // namespace

TEST_CASE("Shared config presenter preserves descriptors values and Python diagnostics", "[core][sakura][interface]") {
    Flowgraph::View::BlockData block;
    block.config = {{"count", U64{9007199254740993ULL}}, {"code", "pass"}};
    block.interfaceConfigs = {
        {.name = "count", .format = {{"type", "uint"}}},
        {.name = "code", .format = {{"type", "python"}}},
        {.name = "console", .format = {{"type", "python-console"}}},
    };
    Runtime::Context::Diagnostic diagnostic;
    diagnostic.status = "ready";
    diagnostic.healthy = true;
    diagnostic.console = {"output"};
    block.metrics.push_back({.name = "python", .format = {{"type", "python-diagnostic"}, {"visibility", "internal"}},
                             .value = diagnostic});
    const auto node = BuildFlowgraphConfigFields("node", block);
    const auto detached = BuildFlowgraphConfigFields("window", block);
    REQUIRE(node.size() == 3);
    REQUIRE(detached.size() == 3);
    U64 count = 0;
    REQUIRE(Parser::Deserialize(node[0].values, node[0].name, count) == Result::SUCCESS);
    REQUIRE(count == U64{9007199254740993ULL});
    REQUIRE(node[0].values == detached[0].values);
    REQUIRE(node[0].format == detached[0].format);
    std::string code;
    REQUIRE(Parser::Deserialize(node[1].values, node[1].name, code) == Result::SUCCESS);
    REQUIRE(code == "pass");
    REQUIRE(node[1].status == "ready");
    REQUIRE(detached[1].consoleOutput == diagnostic.console);
    REQUIRE(detached[1].consoleVisible);
    REQUIRE(node[2].status == "ready");
    REQUIRE(node[2].statusTone == Sakura::StatusTone::Success);
    REQUIRE(node[2].consoleOutput == diagnostic.console);
}

TEST_CASE("Controls report decoding failures rather than silently displaying defaults", "[core][sakura][interface]") {
    FlowgraphConfigFieldInstance field;
    std::vector<std::string> errors;
    FlowgraphConfigFieldConfig config{
        .id = "numeric",
        .name = "amount",
        .format = {{"type", "float"}},
        .values = {{"amount", "invalid"}},
        .onError = [&](Result result, std::string message) {
            REQUIRE(result == Result::ERROR);
            errors.push_back(std::move(message));
        },
    };
    field.update(config);
    REQUIRE(errors.size() == 1);
    REQUIRE(errors.front().find("amount") != std::string::npos);
    for (int i = 0; i < 5; ++i) {
        field.update(config);
    }
    REQUIRE(errors.size() == 1);
    config.values["amount"] = std::string("still invalid");
    field.update(config);
    REQUIRE(errors.size() == 1);
    REQUIRE(field.isSimple());
    config.values["amount"] = 12.0f;
    field.update(config);
    REQUIRE(field.isSimple());
    REQUIRE(errors.size() == 1);
    config.values["amount"] = std::string("invalid again");
    field.update(config);
    REQUIRE(errors.size() == 2);
    field.update(config);
    REQUIRE(errors.size() == 2);
    config.id = "another-field";
    field.update(config);
    REQUIRE(errors.size() == 3);
}

TEST_CASE("Vector controls recover their cached values after a decoding error", "[core][sakura][interface]") {
    FlowgraphConfigVectorField field;
    FlowgraphConfigFieldConfig config{
        .id = "vector",
        .name = "items",
        .format = {{"type", "vector"}, {"value_type", "float"}},
        .values = {{"items", std::vector<F32>{1.0f, 2.0f}}},
    };
    REQUIRE(field.update(config) == Result::SUCCESS);
    auto invalid = config;
    invalid.values["items"] = std::string("invalid");
    REQUIRE(field.update(invalid) == Result::ERROR);
    REQUIRE(field.update(config) == Result::SUCCESS);
    config.format["value_type"] = std::string("uint");
    config.values.clear();
    REQUIRE(field.update(config) == Result::SUCCESS);
}

TEST_CASE("String vectors show one dropdown per entry and patch the whole list",
          "[core][sakura][interface]") {
    FlowgraphConfigVectorField field;
    Sakura::NodeFieldGrid grid;
    std::vector<Parser::Map> edits;
    std::vector<std::function<void(Result)>> completions;
    FlowgraphConfigFieldConfig config{
        .id = "antennas",
        .name = "antennas",
        .label = "Antennas",
        .format = {
            {"type", "vector"},
            {"value_type", "string"},
            {"item_label", "Antenna"},
            {"options", Parser::Sequence{
                Parser::Map{{"label", "Default"}, {"value", ""}},
                Parser::Map{{"label", "LNAH"}, {"value", "LNAH"}},
                Parser::Map{{"label", "LNAW"}, {"value", "LNAW"}},
            }},
        },
        .values = {{"antennas", std::vector<std::string>{"LNAH", "LNAH"}}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)> complete) {
            edits.push_back(std::move(patch));
            completions.push_back(std::move(complete));
        },
    };
    REQUIRE(Block::Interface::ValidateFormat(config.format) == Result::SUCCESS);
    REQUIRE(Parser::Hash(std::any(config.format)) != 0);

    REQUIRE(field.update(config) == Result::SUCCESS);
    auto combos = SakuraTest::Find<Sakura::NodeCombo>(VectorGrid(field, grid));
    REQUIRE(combos.size() == 2);
    CHECK(combos[0]->config().selectedIndex == std::optional<U64>{1});
    CHECK(combos[1]->config().selectedIndex == std::optional<U64>{1});

    combos[1]->config().onSelect(2);
    REQUIRE(edits.size() == 1);
    REQUIRE(std::any_cast<std::vector<std::string>>(edits.front().at("antennas")) ==
            std::vector<std::string>{"LNAH", "LNAW"});

    REQUIRE(field.update(config) == Result::SUCCESS);
    combos = SakuraTest::Find<Sakura::NodeCombo>(VectorGrid(field, grid));
    REQUIRE(combos.size() == 2);
    CHECK(combos[1]->config().selectedIndex == std::optional<U64>{2});
    combos[0]->config().onSelect(0);
    REQUIRE(edits.size() == 2);
    REQUIRE(std::any_cast<std::vector<std::string>>(edits.back().at("antennas")) ==
            std::vector<std::string>{"", "LNAW"});
    for (const auto& complete : completions) {
        complete(Result::SUCCESS);
    }

    config.values["antennas"] = std::vector<std::string>{"LNAH"};
    REQUIRE(field.update(config) == Result::SUCCESS);
    CHECK(SakuraTest::Find<Sakura::NodeCombo>(VectorGrid(field, grid)).size() == 1);
}

TEST_CASE("Scaled float vector entries stay unchanged when committed without an edit",
          "[core][sakura][interface]") {
    SakuraTest::Typist typist;
    FlowgraphConfigVectorField field;
    Sakura::NodeFieldGrid grid;
    std::vector<Parser::Map> edits;
    REQUIRE(field.update({
        .id = "taps",
        .name = "center",
        .format = {{"type", "vector"}, {"value_type", "float"}, {"unit", "MHz"}, {"scale", 1.0e6f},
                   {"precision", 3}},
        .values = {{"center", std::vector<F32>{1001000.0f}}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { edits.push_back(std::move(patch)); },
    }) == Result::SUCCESS);
    SakuraTest::Host host(VectorGrid(field, grid));
    typist.root = &host;
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 320.0f, 100.0f}); };
    typist.frame();
    const auto inputs = SakuraTest::Find<Sakura::NodeFloatInput>(VectorGrid(field, grid));
    REQUIRE(inputs.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*inputs.front());

    REQUIRE(host.click(bounds.x + 30.0f, bounds.y + 10.0f));
    typist.frame();
    typist.press(KeyCode::Enter);
    CHECK(edits.empty());

    REQUIRE(host.click(bounds.x + 30.0f, bounds.y + 10.0f));
    typist.frame();
    typist.type("1.002");
    typist.press(KeyCode::Enter);
    REQUIRE(edits.size() == 1);
    CHECK(std::any_cast<std::vector<F32>>(edits.front().at("center")) == std::vector<F32>{1002000.0f});
}

TEST_CASE("F32 vector entries skip edits that narrow to the stored value",
          "[core][sakura][interface]") {
    SakuraTest::Typist typist;
    FlowgraphConfigVectorField field;
    Sakura::NodeFieldGrid grid;
    std::vector<Parser::Map> edits;
    REQUIRE(field.update({
        .id = "taps",
        .name = "values",
        .format = {{"type", "vector"}, {"value_type", "float"}, {"precision", 3}},
        .values = {{"values", std::vector<F32>{0.1f}}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { edits.push_back(std::move(patch)); },
    }) == Result::SUCCESS);
    SakuraTest::Host host(VectorGrid(field, grid));
    typist.root = &host;
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 320.0f, 100.0f}); };
    typist.frame();
    const auto inputs = SakuraTest::Find<Sakura::NodeFloatInput>(VectorGrid(field, grid));
    REQUIRE(inputs.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*inputs.front());

    REQUIRE(host.click(bounds.x + 30.0f, bounds.y + 10.0f));
    typist.frame();
    typist.type("0.10");
    typist.press(KeyCode::Enter);
    CHECK(edits.empty());
}

TEST_CASE("Retained unsigned range edits reject unsafe conversions and recover on the next edit",
          "[core][sakura][interface][range-input]") {
    const auto [text, valid, expected] = GENERATE(
        std::tuple{"-1", false, U64{0}},
        std::tuple{"-0.1", false, U64{0}},
        std::tuple{"nan", false, U64{0}},
        std::tuple{"inf", false, U64{0}},
        std::tuple{"-inf", false, U64{0}},
        std::tuple{"1e999", false, U64{0}},
        std::tuple{"1e30", false, U64{0}},
        std::tuple{"18446744073709551615", false, U64{0}},
        std::tuple{"18446744073709551616", false, U64{0}},
        std::tuple{"0", true, U64{0}},
        std::tuple{"3.5", true, U64{4}},
        std::tuple{"300", true, U64{300}},
        std::tuple{"18446742974197923840", true, U64{18446742974197923840ULL}});
    const U64 initial = GENERATE(U64{8}, std::numeric_limits<U64>::max());
    CAPTURE(text, initial);

    SakuraTest::Typist typist;
    FlowgraphConfigRangeField field;
    std::vector<U64> applied;
    std::vector<std::string> errors;
    REQUIRE(field.update({
        .id = "averaging",
        .name = "averaging",
        .label = "Averaging",
        .format = {{"type", "range"}, {"min", 1.0f}, {"max", 256.0f}, {"value_type", "uint"}},
        .values = {{"averaging", initial}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { applied.push_back(std::any_cast<U64>(patch.at("averaging"))); },
        .onError = [&](Result result, std::string message) {
            CHECK(result == Result::ERROR);
            errors.push_back(std::move(message));
        },
    }) == Result::SUCCESS);
    SakuraTest::Host host(field.component());
    typist.root = &host;
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 320.0f, 100.0f}); };
    typist.frame();
    const auto inputs = SakuraTest::Find<Sakura::NodeRangeInput>(field.component());
    REQUIRE(inputs.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*inputs.front());
    const auto edit = [&](const char* value) {
        REQUIRE(host.send(SakuraTest::Mouse(MouseEventType::Click, bounds.x + 30.0f,
                                          bounds.y + bounds.height * 0.5f, MouseButton::Left, 2)));
        typist.frame();
        REQUIRE(SakuraTest::FocusOwner(host) != nullptr);
        typist.type(value);
        typist.press(KeyCode::Enter);
    };
    edit(text);
    if (valid) {
        REQUIRE(applied == std::vector<U64>{expected});
        CHECK(errors.empty());
    } else {
        if ((std::string(text) == "nan" || std::string(text) == "inf") && initial == 8) {
            CHECK(applied == std::vector<U64>{initial});
        } else {
            CHECK(applied.empty());
        }
        const std::string typed = text;
        const bool silent = typed == "-inf" || typed == "1e999" ||
                            ((typed == "nan" || typed == "inf") && initial == 8);
        REQUIRE(errors.size() == (silent ? 0u : 1u));
        for (const auto& error : errors) {
            CHECK(error.find("Averaging") != std::string::npos);
        }
        applied.clear();
        errors.clear();
        edit("16");
        REQUIRE(applied == std::vector<U64>{16});
        CHECK(errors.empty());
    }
}

TEST_CASE("Retained float range edits keep finite values outside the slider bounds",
          "[core][sakura][interface][range-input]") {
    const char* text = GENERATE("-0.25", "2.5", "nan", "inf", "-inf", "1e999");
    CAPTURE(text);
    SakuraTest::Typist typist;
    FlowgraphConfigRangeField field;
    std::vector<F32> applied;
    REQUIRE(field.update({
        .id = "range",
        .name = "range",
        .format = {{"type", "range"}, {"min", 0.0f}, {"max", 1.0f}},
        .values = {{"range", 0.5f}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { applied.push_back(std::any_cast<F32>(patch.at("range"))); },
    }) == Result::SUCCESS);
    SakuraTest::Host host(field.component());
    typist.root = &host;
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 320.0f, 100.0f}); };
    typist.frame();
    const auto inputs = SakuraTest::Find<Sakura::NodeRangeInput>(field.component());
    REQUIRE(inputs.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*inputs.front());
    REQUIRE(host.send(SakuraTest::Mouse(MouseEventType::Click, bounds.x + 30.0f,
                                      bounds.y + bounds.height * 0.5f, MouseButton::Left, 2)));
    typist.frame();
    REQUIRE(SakuraTest::FocusOwner(host) != nullptr);
    typist.type(text);
    typist.press(KeyCode::Enter);
    if (std::string(text) == "-0.25" || std::string(text) == "2.5") {
        REQUIRE(applied == std::vector<F32>{std::stof(text)});
    } else if (std::string(text) == "nan" || std::string(text) == "inf") {
        CHECK(applied == std::vector<F32>{0.5f});
    } else {
        CHECK(applied.empty());
    }
}

TEST_CASE("Range fields keep the newest submitted value until its configuration edit completes",
          "[core][sakura][interface][range-input]") {
    const auto outcome = GENERATE(Result::SUCCESS, Result::ERROR, Result::WARNING);
    CAPTURE(outcome);
    SakuraTest::Typist typist;
    FlowgraphConfigRangeField field;
    std::vector<F32> applied;
    std::vector<std::function<void(Result)>> completions;
    FlowgraphConfigFieldConfig config{
        .id = "gain",
        .name = "gain",
        .label = "Gain",
        .format = {{"type", "range"}, {"min", 0.0f}, {"max", 100.0f}},
        .values = {{"gain", 100.0f}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)> complete) {
            applied.push_back(std::any_cast<F32>(patch.at("gain")));
            completions.push_back(std::move(complete));
        },
    };
    SakuraTest::Host host(field.component());
    typist.root = &host;
    typist.place = [&] {
        REQUIRE(field.update(config) == Result::SUCCESS);
        host.place(typist.ctx, {0.0f, 0.0f, 320.0f, 100.0f});
    };
    typist.frame();
    const auto inputs = SakuraTest::Find<Sakura::NodeRangeInput>(field.component());
    REQUIRE(inputs.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*inputs.front());
    const auto shown = [&]() -> std::string {
        for (auto* label : SakuraTest::Find<Sakura::Label>(*inputs.front())) {
            for (const auto& instance : label->config().instances) {
                if (instance.visible && !instance.str.empty()) {
                    return instance.str;
                }
            }
        }
        return {};
    };
    const auto click = [&](F32 fraction) {
        const F32 x = bounds.x + bounds.width * fraction;
        const F32 y = bounds.y + bounds.height * 0.5f;
        REQUIRE(host.send(SakuraTest::Mouse(MouseEventType::Click, x, y)));
        typist.frame();
        REQUIRE(host.send(SakuraTest::Mouse(MouseEventType::Release, x, y)));
        typist.frame();
    };

    REQUIRE(shown() == "100");
    click(0.5f);
    REQUIRE(applied.size() == 1);
    REQUIRE(applied[0] == Catch::Approx(50.0f));
    for (int frame = 0; frame < 10; ++frame) {
        typist.frame();
        REQUIRE(shown() == "50");
    }

    click(0.3f);
    REQUIRE(applied.size() == 2);
    REQUIRE(applied[1] == Catch::Approx(30.0f));
    config.values["gain"] = 48.0f;
    completions[0](Result::SUCCESS);
    for (int frame = 0; frame < 10; ++frame) {
        typist.frame();
        REQUIRE(shown() == "30");
    }

    const F32 resolved = outcome == Result::SUCCESS ? 28.0f : 48.0f;
    config.values["gain"] = resolved;
    completions[1](outcome);
    for (int frame = 0; frame < 10; ++frame) {
        typist.frame();
        REQUIRE(shown() == (outcome == Result::SUCCESS ? "28" : "48"));
    }
    REQUIRE(applied.size() == 2);
}

TEST_CASE("Dropdowns return strings and distinguish duplicate display labels",
          "[core][sakura][interface]") {
    FlowgraphConfigDropdownField field;
    const std::string expected = "driver=lime,serial=abc,remote=tcp://localhost:55132";
    Parser::Sequence options{
        Parser::Map{{"label", "Radio, (USB) α"}, {"value", ""}},
        Parser::Map{{"label", "Radio, (USB) α"}, {"value", expected}},
    };
    std::vector<Parser::Map> edits;
    FlowgraphConfigFieldConfig config{
        .id = "device",
        .name = "deviceString",
        .format = {{"type", "dropdown"}, {"options", options}},
        .values = {{"deviceString", ""}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { edits.push_back(std::move(patch)); },
    };
    REQUIRE(Block::Interface::ValidateFormat(config.format) == Result::SUCCESS);
    REQUIRE(field.update(config) == Result::SUCCESS);
    const auto combos = SakuraTest::Find<Sakura::NodeCombo>(field.component());
    REQUIRE(combos.size() == 1);
    REQUIRE(combos.front()->config().selectedIndex == std::optional<U64>{0});
    combos.front()->config().onSelect(1);
    REQUIRE(edits.size() == 1);
    REQUIRE(std::any_cast<std::string>(edits.front().at("deviceString")) == expected);

    config.values["deviceString"] = expected;
    REQUIRE(field.update(config) == Result::SUCCESS);
    CHECK(combos.front()->config().selectedIndex == std::optional<U64>{1});

    options.pop_back();
    config.format["options"] = options;
    REQUIRE(field.update(config) == Result::SUCCESS);
    CHECK_FALSE(combos.front()->config().selectedIndex.has_value());
    CHECK(edits.size() == 1);
}

TEST_CASE("String dropdown options work with boolean config values",
          "[core][sakura][interface]") {
    FlowgraphConfigDropdownField field;
    std::vector<Parser::Map> edits;
    REQUIRE(field.update({
        .id = "direction",
        .name = "forward",
        .format = {{"type", "dropdown"}, {"options", Parser::Sequence{
            Parser::Map{{"label", "Forward"}, {"value", "true"}},
            Parser::Map{{"label", "Inverse"}, {"value", "false"}},
        }}},
        .values = {{"forward", true}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { edits.push_back(std::move(patch)); },
    }) == Result::SUCCESS);
    const auto combos = SakuraTest::Find<Sakura::NodeCombo>(field.component());
    REQUIRE(combos.size() == 1);
    CHECK(combos.front()->config().selectedIndex == std::optional<U64>{0});
    combos.front()->config().onSelect(1);
    REQUIRE(edits.size() == 1);
    REQUIRE(std::any_cast<std::string>(edits.front().at("forward")) == "false");
    bool forward = true;
    REQUIRE(Parser::Deserialize(edits.front(), "forward", forward) == Result::SUCCESS);
    REQUIRE_FALSE(forward);
}

TEST_CASE("Numeric fields apply explicit scale independently of their unit label",
          "[core][sakura][interface]") {
    SakuraTest::Typist typist;
    FlowgraphConfigFloatField field;
    std::vector<Parser::Map> edits;
    REQUIRE(field.update({
        .id = "scaled",
        .name = "value",
        .format = {{"type", "float"}, {"unit", "MHz"}, {"scale", 10.0f}, {"precision", 3}},
        .values = {{"value", 20.0f}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { edits.push_back(std::move(patch)); },
    }) == Result::SUCCESS);
    SakuraTest::Host host(field.component());
    typist.root = &host;
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 320.0f, 100.0f}); };
    typist.frame();
    const auto inputs = SakuraTest::Find<Sakura::NodeFloatInput>(field.component());
    REQUIRE(inputs.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*inputs.front());
    REQUIRE(host.click(bounds.x + 30.0f, bounds.y + 10.0f));
    typist.frame();
    REQUIRE(SakuraTest::FocusOwner(host) != nullptr);
    typist.type("3.25");
    typist.press(KeyCode::Enter);
    REQUIRE(edits.size() == 1);
    CHECK(std::any_cast<F32>(edits.front().at("value")) == 32.5f);
}

TEST_CASE("F32 numeric fields skip edits that narrow to the stored value",
          "[core][sakura][interface]") {
    SakuraTest::Typist typist;
    FlowgraphConfigFloatField field;
    std::vector<Parser::Map> edits;
    REQUIRE(field.update({
        .id = "duration",
        .name = "value",
        .format = {{"type", "float"}, {"precision", 3}},
        .values = {{"value", 0.1f}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { edits.push_back(std::move(patch)); },
    }) == Result::SUCCESS);
    SakuraTest::Host host(field.component());
    typist.root = &host;
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 320.0f, 100.0f}); };
    typist.frame();
    const auto inputs = SakuraTest::Find<Sakura::NodeFloatInput>(field.component());
    REQUIRE(inputs.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*inputs.front());

    REQUIRE(host.click(bounds.x + 30.0f, bounds.y + 10.0f));
    typist.frame();
    typist.type("0.10");
    typist.press(KeyCode::Enter);
    CHECK(edits.empty());

    REQUIRE(host.click(bounds.x + 30.0f, bounds.y + 10.0f));
    typist.frame();
    typist.type("0.25");
    typist.press(KeyCode::Enter);
    REQUIRE(edits.size() == 1);
    CHECK(std::any_cast<F32>(edits.front().at("value")) == 0.25f);
}

TEST_CASE("Numeric fields keep F64 values exact through scaled edits and steps",
          "[core][sakura][interface]") {
    constexpr F64 Frequency = 2750.0e6;
    REQUIRE(static_cast<F64>(static_cast<F32>(Frequency)) != Frequency);
    SakuraTest::Typist typist;
    FlowgraphConfigFloatField field;
    std::vector<Parser::Map> edits;
    FlowgraphConfigFloatField::Config config{
        .id = "frequency",
        .name = "frequency",
        .format = {{"type", "float"}, {"unit", "MHz"}, {"scale", 1.0e6f}, {"precision", 3},
                   {"step_config", std::string("frequencyStep")}},
        .values = {{"frequency", F64{100.0e6}}, {"frequencyStep", F64{1.0}}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { edits.push_back(std::move(patch)); },
    };
    REQUIRE(field.update(config) == Result::SUCCESS);
    SakuraTest::Host host(field.component());
    typist.root = &host;
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 320.0f, 100.0f}); };
    typist.frame();
    const auto inputs = SakuraTest::Find<Sakura::NodeFloatInput>(field.component());
    REQUIRE(inputs.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*inputs.front());

    REQUIRE(host.click(bounds.x + 30.0f, bounds.y + 10.0f));
    typist.frame();
    typist.type("2750");
    typist.press(KeyCode::Enter);
    REQUIRE(edits.size() == 1);
    REQUIRE(edits.front().at("frequency").type() == typeid(F64));
    CHECK(std::any_cast<F64>(edits.front().at("frequency")) == Frequency);

    for (const auto& [text, expected] : {std::pair{"1024.016", 1024016000.0},
                                         std::pair{"1.024016e3", 1024016000.0},
                                         std::pair{"2750001e-3", 2750001000.0}}) {
        DYNAMIC_SECTION("text " << text) {
            REQUIRE(host.click(bounds.x + 30.0f, bounds.y + 10.0f));
            typist.frame();
            typist.type(text);
            typist.press(KeyCode::Enter);
            CHECK(std::any_cast<F64>(edits.back().at("frequency")) == expected);
        }
    }

    edits.clear();
    config.values["frequency"] = Frequency - 2.0e3;
    config.values["frequencyStep"] = 1.0e3;
    for (int click = 0; click < 2; ++click) {
        REQUIRE(field.update(config) == Result::SUCCESS);
        typist.frame();
        REQUIRE(host.click(bounds.x + bounds.width - 5.0f, bounds.y + 30.0f));
        REQUIRE(edits.size() == static_cast<U64>(click + 1));
        REQUIRE(edits.back().at("frequency").type() == typeid(F64));
        config.values["frequency"] = edits.back().at("frequency");
    }
    CHECK(std::any_cast<F64>(edits.back().at("frequency")) == Frequency);
}

TEST_CASE("Playback config presenter attaches telemetry and field emits patches", "[core][sakura][interface]") {
    Flowgraph::View::BlockData block;
    block.config = {
        {"playing", true},
        {"loop", true},
        {"startPosition", 0.0f},
        {"endPosition", 1.0f},
    };
    block.interfaceConfigs = {
        {.name = "playback", .label = "Playback", .format = {{"type", "playback"}}},
    };
    Parser::Map telemetry{
        {"loaded", true},
        {"streaming", false},
        {"progress", 0.5f},
        {"fileSize", U64{4096}},
        {"currentPosition", U64{2048}},
        {"sampleRate", 1000.0f},
        {"sampleSize", U64{8}},
    };
    block.metrics.push_back({
        .name = "playbackState",
        .format = {{"type", "playback-state"}, {"visibility", "internal"}},
        .value = telemetry,
    });

    const auto fields = BuildFlowgraphConfigFields("node", block);
    REQUIRE(fields.size() == 1);
    CHECK(Parser::Get<bool>(fields.front().liveState, "loaded", false));
    CHECK(Parser::Get<F32>(fields.front().liveState, "progress", 0.0f) == Catch::Approx(0.5f));

    FlowgraphConfigFieldInstance instance;
    std::vector<Parser::Map> edits;
    std::vector<std::pair<std::string, Parser::Map>> actions;
    auto config = fields.front();
    config.onApply = [&](Parser::Map patch, bool, Sakura::Callback<void(Result)> onComplete) {
        edits.push_back(std::move(patch));
        if (onComplete) {
            onComplete(Result::SUCCESS);
        }
    };
    config.onInvoke = [&](std::string action, Parser::Map args, Sakura::Callback<void(Result)> onComplete) {
        actions.emplace_back(std::move(action), std::move(args));
        if (onComplete) {
            onComplete(Result::SUCCESS);
        }
    };
    instance.update(config);
    CHECK_FALSE(instance.isSimple());

    SakuraTest::Host host(instance.component());
    auto ctx = SakuraTest::MakeContext();
    const auto measured = host.measureOf(ctx, {280.0f, 400.0f});
    host.place(ctx, {0.0f, 0.0f, 280.0f, measured.y});

    const auto controls = SakuraTest::Find<Sakura::NodePlayback>(instance.component());
    REQUIRE(controls.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*controls.front());

    REQUIRE(host.click(bounds.x + 18.0f, bounds.y + 16.0f));
    REQUIRE(edits.size() == 1);
    CHECK_FALSE(std::any_cast<bool>(edits.back().at("playing")));

    REQUIRE(host.click(bounds.x + 44.0f, bounds.y + 16.0f));
    REQUIRE(actions.size() == 1);
    CHECK(actions.back().first == "seek");
    CHECK(std::any_cast<F32>(actions.back().second.at("position")) == 0.0f);
}

TEST_CASE("Samurai config field carries block diagnostics, switches languages cleanly, and preserves fill height",
          "[core][sakura][interface][samurai]") {
    Flowgraph::View::BlockData block;
    block.config = {{"code", std::string("(kernel main (workgroup 64 1 1))")}};
    block.interfaceConfigs = {
        {.name = "code", .format = {{"type", "samurai"}}},
    };
    Runtime::Context::Diagnostic pythonDiagnostic;
    pythonDiagnostic.status = "ready";
    pythonDiagnostic.healthy = true;
    pythonDiagnostic.console = {"python output"};
    block.metrics.push_back({.name = "python", .format = {{"type", "python-diagnostic"}, {"visibility", "internal"}},
                             .value = pythonDiagnostic});
    block.diagnostic = "Compile failed.";
    const auto fields = BuildFlowgraphConfigFields("node", block);
    REQUIRE(fields.size() == 1);
    CHECK(fields[0].status == "Not running.");
    CHECK(fields[0].statusTone == Sakura::StatusTone::Error);
    CHECK(fields[0].consoleOutput == std::vector<std::string>{"Compile failed."});
    CHECK(fields[0].consoleVisible);

    SakuraTest::MonoFontWindow window;
    auto ctx = SakuraTest::MakeContext();
    ctx.render = &window;
    ctx.palette = SakuraTest::DistinctPalette();

    FlowgraphConfigFieldInstance field;
    const auto updateField = [&](const std::string& type, const std::string& code) {
        field.update({
            .id = "shared-code-field",
            .name = "code",
            .format = {{"type", type}},
            .values = {{"code", code}},
        });
        CHECK(field.heightSpec().policy == FlowgraphNodeHeightPolicy::FillRemaining);
        SakuraTest::Host host(field.component());
        host.place(ctx, {0.0f, 0.0f, 400.0f, 160.0f});
    };

    const auto hasColoredToken = [&](const std::string& token, const std::string& colorKey) {
        for (const auto* label : SakuraTest::Find<Sakura::Label>(field.component())) {
            for (const auto& instance : label->config().instances) {
                if (instance.visible && instance.str == token && instance.color == ctx.color(colorKey)) {
                    return true;
                }
            }
        }
        return false;
    };

    updateField("python", "def f(): pass");
    const auto pythonEditors = SakuraTest::Find<Sakura::CodeEditor>(field.component());
    REQUIRE(pythonEditors.size() == 1);
    const auto pythonAlive = Sakura::Access::alive(*pythonEditors.front());
    CHECK(hasColoredToken("def", "editor_keyword"));

    updateField("samurai", "(kernel main (workgroup 64 1 1))");
    CHECK(pythonAlive.expired());
    const auto samuraiEditors = SakuraTest::Find<Sakura::CodeEditor>(field.component());
    REQUIRE(samuraiEditors.size() == 1);
    const auto samuraiAlive = Sakura::Access::alive(*samuraiEditors.front());
    CHECK(hasColoredToken("kernel", "editor_keyword"));
    CHECK(hasColoredToken("main", "editor_function"));
    const auto bars = SakuraTest::Find<Sakura::StatusBar>(*samuraiEditors.front());
    REQUIRE(bars.size() == 1);
    const auto bar = SakuraTest::Peek::Frame(*bars.front());
    CHECK_FALSE(bar.empty());
    CHECK(bar.bottom() == SakuraTest::Peek::Frame(*samuraiEditors.front()).bottom());
    CHECK(SakuraTest::Texts(*bars.front(), "Templates").empty());

    updateField("python", "def g(): pass");
    CHECK(samuraiAlive.expired());
    const auto pythonEditorsAgain = SakuraTest::Find<Sakura::CodeEditor>(field.component());
    REQUIRE(pythonEditorsAgain.size() == 1);
    CHECK(hasColoredToken("def", "editor_keyword"));
    const auto pythonBars = SakuraTest::Find<Sakura::StatusBar>(*pythonEditorsAgain.front());
    REQUIRE(pythonBars.size() == 1);
    CHECK(SakuraTest::Peek::Frame(*pythonBars.front()) == bar);

    SakuraTest::Typist typist;
    typist.ctx.render = &window;
    typist.ctx.palette = SakuraTest::DistinctPalette();
    std::optional<std::string> lastDraft;
    std::vector<Parser::Map> applied;
    FlowgraphConfigFieldInstance editable;
    editable.update({
        .id = "samurai-edit-field",
        .name = "code",
        .format = {{"type", "samurai"}},
        .values = {{"code", std::string("(kernel main (workgroup 64 1 1))")}},
        .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { applied.push_back(std::move(patch)); },
        .onDraft = [&](std::optional<std::string> text, const std::string&) { lastDraft = std::move(text); },
    });
    SakuraTest::Host editHost(editable.component());
    typist.root = &editHost;
    typist.place = [&] { editHost.place(typist.ctx, {0.0f, 0.0f, 400.0f, 160.0f}); };
    typist.frame();
    const auto textEditors = SakuraTest::Find<Sakura::TextEditor>(editable.component());
    REQUIRE(textEditors.size() == 1);
    const auto editorFrame = SakuraTest::Peek::Frame(*textEditors.front());
    REQUIRE(editHost.click(editorFrame.x + 12.0f, editorFrame.y + 12.0f));
    typist.frame();
    typist.press(KeyCode::A, KeyModifiers{.control = true});
    typist.type("(kernel updated (workgroup 32 1 1))");
    REQUIRE(lastDraft == "(kernel updated (workgroup 32 1 1))");
    CHECK(applied.empty());
    typist.press(KeyCode::Enter, KeyModifiers{.control = true});
    REQUIRE(applied.size() == 1);
    CHECK(Parser::Get<std::string>(applied.back(), "code") == "(kernel updated (workgroup 32 1 1))");
}

TEST_CASE("Code templates appear on starter or blank code and stay hidden after edits and submission",
          "[core][sakura][interface][python][samurai]") {
    SakuraTest::Typist typist;
    typist.ctx.palette = SakuraTest::DistinctPalette();
    const std::string language = GENERATE("python", "samurai");
    CAPTURE(language);
    const std::string source = language == "python" ? "def compute(ctx):\n    missing()" : "(kernel old\n  (missing))";
    const std::string replacement = language == "python" ? "def compute(ctx):\n    ctx.outputs[0][...] = ctx.inputs[0] * 2"
                                                        : "(kernel gain (workgroup 32))";
    std::optional<std::string> draft;
    std::vector<Parser::Map> applied;
    FlowgraphConfigFieldConfig config{
        .id = language + "-code",
        .name = "code",
        .format = {{"type", language},
                   {"starter", source},
                   {"templates", Parser::Sequence{Parser::Map{{"label", "Gain"}, {"code", replacement}}}}},
        .status = "Line 2:3: Unknown form.",
        .statusTone = Sakura::StatusTone::Error,
        .errorLine = 1,
        .values = {{"code", source}},
        .onApply = [&](Parser::Map patch, bool, Sakura::Callback<void(Result)>) {
            applied.push_back(std::move(patch));
        },
        .onDraft = [&](std::optional<std::string> text, std::string base) {
            CHECK(base == source);
            draft = std::move(text);
        },
    };
    FlowgraphConfigFieldInstance field;
    field.update(config);
    SakuraTest::LayerSlot slot;
    slot.hold(field.component(), {0.0f, 0.0f, 450.0f, 200.0f});
    SakuraTest::LayerHost host({&slot});
    typist.root = &host;
    typist.place = [&] { host.place(typist.ctx, SakuraTest::kScreen); };
    const auto highlighted = [&] {
        for (const auto* box : SakuraTest::Find<Sakura::Box>(field.component())) {
            for (const auto& item : box->config().instances) {
                if (item.visible && item.backgroundColor == typist.ctx.color("banner_error_bg")) {
                    return true;
                }
            }
        }
        return false;
    };
    typist.frame();
    CHECK(highlighted());
    CHECK(SakuraTest::Find<Sakura::NodeCombo>(field.component()).empty());
    const auto bars = SakuraTest::Find<Sakura::StatusBar>(field.component());
    REQUIRE(bars.size() == 1);
    const auto showDraft = [&](const std::string& text) {
        config.draft = text;
        field.update(config);
        typist.frame();
    };
    CHECK(SakuraTest::Texts(*bars.front(), "Templates").size() == 1);
    showDraft(source + "x");
    CHECK(SakuraTest::Texts(*bars.front(), "Templates").empty());
    CHECK_FALSE(highlighted());
    showDraft("");
    const auto buttons = SakuraTest::Texts(*bars.front(), "Templates");
    REQUIRE(buttons.size() == 1);
    const auto button = buttons.front().rect;
    REQUIRE(host.click(button.x + button.width * 0.5f, button.y + button.height * 0.5f));
    typist.frame();
    const auto entries = SakuraTest::Texts(host.popups, "Gain");
    REQUIRE(entries.size() == 1);
    const auto entry = entries.front().rect;
    CHECK(entry.bottom() < button.y);
    REQUIRE(host.click(entry.x + entry.width * 0.5f, entry.y + entry.height * 0.5f));
    REQUIRE(draft == replacement);
    showDraft(*draft);
    CHECK(SakuraTest::Texts(host.popups, "Gain").empty());
    CHECK(SakuraTest::Texts(*bars.front(), "Templates").empty());
    CHECK(applied.empty());
    CHECK_FALSE(highlighted());
    const auto editors = SakuraTest::Find<Sakura::TextEditor>(field.component());
    REQUIRE(editors.size() == 1);
    const auto bounds = SakuraTest::Peek::Frame(*editors.front());
    REQUIRE(host.click(bounds.x + 12.0f, bounds.y + 12.0f));
    typist.press(KeyCode::Enter, KeyModifiers{.control = true});
    REQUIRE(applied.size() == 1);
    CHECK(Parser::Get<std::string>(applied.front(), "code") == replacement);

    config.values = applied.front();
    config.draft.reset();
    config.consoleOutput = {config.status};
    config.consoleVisible = true;
    field.update(config);
    typist.frame();
    CHECK(SakuraTest::Texts(*bars.front(), "Templates").empty());
    CHECK(SakuraTest::Texts(*bars.front(), "Console").size() == 1);
    showDraft("  \n");
    CHECK(SakuraTest::Texts(*bars.front(), "Templates").size() == 1);
}

TEST_CASE("Tensor edits preserve the device when the picker is hidden",
          "[core][sakura][interface][tensor]") {
    SakuraTest::Typist typist;

    Parser::Map values;
    Parser::Map specMap;
    specMap["shape"] = std::string("[16]");
    specMap["axes"] = std::string("[S]");
    specMap["dtype"] = std::string("F32");
    specMap["device"] = std::string("cuda");
    values["outputTensorSpecs"] = Parser::Sequence{specMap};

    std::vector<Parser::Map> edits;
    const auto makeConfig = [&](std::optional<bool> showDevice) {
        Parser::Map format = {{"type", "tensor-config"},
                              {"index", U64{0}},
                              {"source", std::string("outputTensorSpecs")}};
        if (showDevice.has_value()) {
            format["showDevice"] = *showDevice;
        }
        return FlowgraphConfigFieldConfig{
            .id = "output-tensor",
            .name = "outputTensor0",
            .format = std::move(format),
            .values = values,
            .onApply = [&](Parser::Map patch, bool, std::function<void(Result)>) { edits.push_back(std::move(patch)); },
        };
    };

    FlowgraphConfigFieldInstance defaultField;
    defaultField.update(makeConfig(std::nullopt));
    SakuraTest::Host defaultHost(defaultField.component());
    defaultHost.place(typist.ctx, {0.0f, 0.0f, 400.0f, 80.0f});

    const auto defaultCombos = SakuraTest::Find<Sakura::NodeCombo>(defaultField.component());
    REQUIRE(defaultCombos.size() == 2);
    const auto& defaultDtypeOptions = defaultCombos[0]->config().options;
    const auto& defaultDeviceOptions = defaultCombos[1]->config().options;
    CHECK(std::find(defaultDtypeOptions.begin(), defaultDtypeOptions.end(), "F32") != defaultDtypeOptions.end());
    CHECK(std::find(defaultDeviceOptions.begin(), defaultDeviceOptions.end(), "CPU") != defaultDeviceOptions.end());
    CHECK(std::find(defaultDeviceOptions.begin(), defaultDeviceOptions.end(), "CUDA") != defaultDeviceOptions.end());

    FlowgraphConfigFieldInstance explicitField;
    explicitField.update(makeConfig(true));
    SakuraTest::Host explicitHost(explicitField.component());
    explicitHost.place(typist.ctx, {0.0f, 0.0f, 400.0f, 80.0f});

    const auto explicitCombos = SakuraTest::Find<Sakura::NodeCombo>(explicitField.component());
    REQUIRE(explicitCombos.size() == 2);
    const auto& explicitDeviceOptions = explicitCombos[1]->config().options;
    CHECK(std::find(explicitDeviceOptions.begin(), explicitDeviceOptions.end(), "CPU") != explicitDeviceOptions.end());
    CHECK(std::find(explicitDeviceOptions.begin(), explicitDeviceOptions.end(), "CUDA") != explicitDeviceOptions.end());

    FlowgraphConfigFieldInstance hiddenField;
    hiddenField.update(makeConfig(false));
    SakuraTest::Host host(hiddenField.component());
    typist.root = &host;
    typist.place = [&] { host.place(typist.ctx, {0.0f, 0.0f, 400.0f, 80.0f}); };
    typist.frame();

    const auto combos = SakuraTest::Find<Sakura::NodeCombo>(hiddenField.component());
    REQUIRE(combos.size() == 1);
    const auto& options = combos.front()->config().options;
    CHECK(std::find(options.begin(), options.end(), "F32") != options.end());
    CHECK(std::find(options.begin(), options.end(), "CF32") != options.end());
    CHECK(std::find(options.begin(), options.end(), "CUDA") == options.end());

    const auto inputs = SakuraTest::Find<Sakura::NodeTextInput>(hiddenField.component());
    REQUIRE(inputs.size() >= 1);
    const auto shapeFrame = SakuraTest::Peek::Frame(*inputs.front());
    REQUIRE(host.click(shapeFrame.x + 10.0f, shapeFrame.y + 10.0f));
    typist.frame();
    typist.press(KeyCode::A, KeyModifiers{.control = true});
    typist.type("[32]");
    typist.press(KeyCode::Enter);

    REQUIRE(edits.size() == 1);
    Parser::Sequence updatedSpecs;
    REQUIRE(Parser::Deserialize(edits.back(), "outputTensorSpecs", updatedSpecs) == Result::SUCCESS);
    REQUIRE(updatedSpecs.size() == 1);
    const auto& updatedMap = std::any_cast<const Parser::Map&>(updatedSpecs[0]);
    CHECK(Parser::Get<std::string>(updatedMap, "shape") == "[32]");
    CHECK(Parser::Get<std::string>(updatedMap, "device") == "cuda");
}
