#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compositor/default/actions/layout.hh"
#include "compositor/default/actions/metrics.hh"
#include "compositor/default/actions/workbench.hh"
#include "compositor/default/presenters/flowgraph/editor/node.hh"
#include "compositor/default/presenters/flowgraph/timing.hh"
#include "jetstream/render/tools/icons_lucide.hh"

#include <algorithm>
#include <any>
#include <array>
#include <chrono>
#include <memory>
#include <ratio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace Jetstream;

namespace {

using Clock = MetricActions::Clock;
using Metric = Flowgraph::View::MetricEntry;

Metric Label(std::string name, std::string value) {
    return {.name = std::move(name), .label = "Value", .format = {{"type", "label"}}, .value = std::move(value)};
}

void Add(DefaultCompositorState& state, const std::string& graph, const std::string& block, Metric metric) {
    auto& blocks = state.flowgraph.blocks[graph];
    for (auto& entry : blocks) {
        if (entry.name == block) {
            entry.data.metrics.push_back(std::move(metric));
            return;
        }
    }
    Flowgraph::View::BlockData data;
    data.metrics.push_back(std::move(metric));
    blocks.push_back({.name = block, .data = std::move(data)});
}

Metric& Current(DefaultCompositorState& state) {
    return state.flowgraph.blocks.at("graph").front().data.metrics.front();
}

void Publish(DefaultCompositorState& state, const std::string& value) {
    state.flowgraph.blocks.clear();
    Add(state, "graph", "soapy", Label("throughput", value));
}

std::string Shown(const DefaultCompositorState& state) {
    return std::any_cast<std::string>(state.flowgraph.blocks.at("graph").front().data.metrics.front().value);
}

void CheckBadge(const FlowgraphTiming::Link& link, const std::string& icon, const std::string& rate,
                const std::string& meaning) {
    CAPTURE(meaning, link.note);
    CHECK(link.icon == icon);
    CHECK(link.label == rate);
    CHECK(link.note.find(meaning) != std::string::npos);
    CHECK(link.note.find_first_of("\n:0123456789") == std::string::npos);
    CHECK(link.note.ends_with('.'));
    CHECK(std::ranges::count(link.note, '.') == 1);
}

std::string Path(const Sakura::NodeTree::Row& row) {
    std::string path;
    for (const auto& detail : row.details) {
        path += (path.empty() ? "" : ":") + detail.value;
    }
    return path;
}

struct CopyProbe {
    std::shared_ptr<bool> fail;
    std::string text;

    CopyProbe(std::shared_ptr<bool> fail, std::string text) : fail(std::move(fail)), text(std::move(text)) {}

    CopyProbe(const CopyProbe& other) : fail(other.fail), text(other.text) {
        if (*fail) {
            throw std::runtime_error("Metric copy failed");
        }
    }
};

}  // namespace

TEST_CASE("Execution counts shared work once and keeps the cycle denominator when searching inside a fusion",
          "[core][compositor][timing]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    std::vector<Mail> messages;
    callbacks.enqueueMail = [&](Mail&& message) { messages.push_back(std::move(message)); };
    LayoutActions layout(state.flowgraph);
    const PresenterContext context{state, callbacks};
    FlowgraphTimingPresenter presenter(context);
    auto& timing = state.flowgraph.timing;
    timing.flowgraph = "graph";
    timing.snapshot = {
        .session = 42,
        .elapsedMs = 1500.0,
        .workCycles = 10,
        .settled = 1,
        .entries = {
            {.id = 1, .runtime = "T1:0", .device = "CPU", .backend = "Native",
             .stages = {{"source", "reader"}}, .calls = 10, .skipped = 2, .totalMs = 2.0, .peakMs = 0.25f},
            {.id = 2, .runtime = "T0:0", .device = "CUDA", .backend = "Native",
             .stages = {{"spectrum", "fft", "pass", 1}, {"spectrum", "fft", "write", 2},
                        {"receiver", "gain", "multiply", 2}},
              .estimated = true, .calls = 3, .totalMs = 6.0, .lastMs = 1.0f, .peakMs = 3.0f, .lastAtMs = 1499.0},
        },
        .nodes = {
            {.block = "source", .module = "reader", .runtime = "T1:0", .device = "CPU", .domain = 1, .firstGroup = 1, .lastGroup = 1},
            {.block = "spectrum", .module = "fft", .runtime = "T0:0", .device = "CUDA", .firstGroup = 2, .lastGroup = 2},
            {.block = "receiver", .module = "gain", .runtime = "T0:0", .device = "CUDA", .firstGroup = 2, .lastGroup = 2},
        },
        .links = {{.from = 0, .to = 1, .handoff = true, .offered = 8, .consumed = 7}, {.from = 1, .to = 2}},
    };
    timing.snapshot.summarize();
    CHECK_FALSE(presenter.build("graph", false));
    state.debug.timingEnabled = true;
    CHECK_FALSE(presenter.build("other", false));
    auto config = presenter.build("graph", false);
    REQUIRE(config);
    CHECK(config->cycle == "600.0 us");
    CHECK_FALSE(config->saturated);
    CHECK(config->unit == "per cycle");
    CHECK(config->totals.empty());
    REQUIRE(config->nodes.size() == 2);
    REQUIRE(config->segments.size() == 2);
    CHECK(config->segments[0].title == "CUDA");
    CHECK(config->segments[0].subtitle.empty());
    CHECK(config->segments[0].value.empty());
    CHECK(config->segments[1].title == "CPU");
    CHECK(config->segments[1].subtitle == "Thread 2");
    CHECK(config->segments[1].value == "<1% busy");
    CHECK(config->nodes[0].title == "reader");
    CHECK(config->nodes[0].value == "200.0 us");
    CHECK(config->nodes[0].meter == Catch::Approx(1.0f / 3.0f));
    CHECK(config->nodes[0].readings.empty());
    CHECK(config->nodes[1].title == "fft +1");
    CHECK(config->nodes[1].value == "600.0 us");
    CHECK(config->nodes[1].meter == 1.0f);
    CHECK(config->nodes[1].readings.empty());
    REQUIRE(config->links.size() == 1);
    CHECK(config->links[0].icon.empty());
    CHECK(config->links[0].label.empty());
    CHECK(config->links[0].note.empty());
    const auto toggle = [&](const std::string& id) {
        config->onToggle(id);
        REQUIRE(layout.handle(messages.back().get<MailToggleFlowgraphTimingDetails>()) == Result::SUCCESS);
    };
    REQUIRE(config->links[0].readings);
    CHECK(config->links[0].readings() == std::vector<FlowgraphTiming::Reading>{
        {"Offered/s", "5"}, {"Accepted/s", "5"}});
    timing.search = "MULTIPLY";
    config = presenter.build("graph", false);
    REQUIRE(config);
    CHECK(config->matches == std::vector<std::string>{"group:2"});
    const auto plan = config->nodes[1].tree.rows;
    REQUIRE(plan);
    REQUIRE(plan->size() == 7);
    CHECK(plan->at(0).target == "spectrum");
    CHECK(plan->at(1).label == "Pass");
    CHECK(plan->at(2).label == "Fused launch");
    CHECK(plan->at(3).target.empty());
    CHECK(plan->at(4).label == "Write");
    CHECK(Path(plan->at(5)) == "receiver:gain");
    CHECK(plan->at(5).collapsed);
    CHECK(config->nodes[1].tree.matches == std::vector<U64>{6});
    timing.search.clear();
    toggle(config->nodes[0].id);
    toggle(config->nodes[1].id);
    toggle("session");
    config = presenter.build("graph", false);
    REQUIRE(config);
    CHECK(config->totals == std::vector<FlowgraphTiming::Reading>{
        {"Main thread", "<1% busy"}, {"Window", "1.50 s"}, {"Elapsed", "1.50 s"}, {"Work", "8.00 ms"},
        {"Cycles", "10"}, {"Calls", "13"},
        {"Skipped", "2"}, {"Settled", "1"}, {"Launches", "6"}, {"Saved", "3"}});

    FlowgraphTiming tile;
    tile.update(*config);
    config->onSearchChange("MULTIPLY");
    REQUIRE(layout.handle(messages.back().get<MailSetFlowgraphTimingSearch>()) == Result::SUCCESS);
    config = presenter.build("graph", true);
    REQUIRE(config);
    tile.update(*config);
    CHECK(config->empty == "Resume the flowgraph to collect timings.");
    CHECK(config->matches == std::vector<std::string>{"group:2"});
    REQUIRE(config->nodes.size() == 2);
    CHECK(config->nodes[0].value == "200.0 us");
    CHECK(config->nodes[0].readings == std::vector<FlowgraphTiming::Reading>{
        {"Share of work", "25.0%"}, {"Calls/s", "7"}, {"Peak", "250.0 us"}, {"Skips/s", "1"}});
    const auto& row = config->nodes[1];
    CHECK(row.note == "Estimated from wall time.");
    CHECK(row.readings == std::vector<FlowgraphTiming::Reading>{
        {"Share of work", "75.0%"}, {"Per call", "2.00 ms"}, {"Calls/s", "2"}, {"Peak", "3.00 ms"}, {"Launches/call", "2"}});
    REQUIRE(row.tree.rows == plan);
    CHECK(Path(plan->at(0)) == "spectrum:fft");
    CHECK(Path(plan->at(1)) == "spectrum:fft:pass");
    CHECK(Path(plan->at(3)) == "spectrum:fft");
    CHECK(Path(plan->at(4)) == "spectrum:fft:write");
    CHECK(Path(plan->at(6)) == "receiver:gain:multiply");
    row.tree.onLocate(plan->at(5).target);
    CHECK(messages.back().get<MailSelectBlocks>().blockIds == std::vector<std::string>{"receiver"});
    CHECK(messages.back().get<MailSelectBlocks>().locate);
    timing.search = "missing";
    config = presenter.build("graph", false);
    REQUIRE(config);
    tile.update(*config);
    CHECK(config->matches.empty());
    CHECK(config->nodes.size() == 2);
    timing.search.clear();
    timing.snapshot.unlisted = {.totalMs = 4.0, .calls = 2, .launches = 3};
    timing.snapshot.summarize();
    config = presenter.build("graph", false);
    REQUIRE(config);
    CHECK_FALSE(config->unlisted.empty());
    CHECK(config->nodes[1].readings.at(0) == FlowgraphTiming::Reading{"Share of work", "50.0%"});
    CHECK(config->cycle == "1.00 ms");
    CHECK(config->totals.back().value == "4.00 ms");
    tile.closeCallback()();
    CHECK_FALSE(messages.back().get<MailSetDebugTimingEnabled>().value);
}

TEST_CASE("Copying the execution timing gives every measurement as text without opening a stage",
          "[core][compositor][timing]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    std::vector<Mail> messages;
    callbacks.enqueueMail = [&](Mail&& message) { messages.push_back(std::move(message)); };
    const PresenterContext context{state, callbacks};
    FlowgraphTimingPresenter presenter(context);
    state.debug.timingEnabled = true;
    auto& timing = state.flowgraph.timing;
    timing.flowgraph = "graph";
    timing.search = "missing";
    timing.snapshot = {
        .session = 1, .elapsedMs = 2000.0, .workCycles = 100,
        .entries = {{.id = 1, .runtime = "T0:0", .device = "CUDA",
                     .stages = {{"spectrum", "fft", "pass", 1}, {"spectrum", "fft", "pass", 2}, {"spectrum", "fft", "write", 3}},
                     .calls = 100, .totalMs = 600.0, .peakMs = 9.0f},
                    {.id = 2, .runtime = "T1:0", .device = "CPU", .stages = {{"sink", "writer"}},
                     .calls = 50, .totalMs = 200.0, .peakMs = 5.0f},
                    {.id = 3, .runtime = "T0:0", .device = "CUDA", .stages = {{"spectrum", "fft", "copy", 1}},
                     .calls = 10, .totalMs = 200.0, .peakMs = 20.0f},
                    {.id = 4, .runtime = "T0:0", .device = "CUDA", .stages = {{"spectrum", "fft", "old", 1}},
                     .calls = 5, .totalMs = 50.0, .peakMs = 10.0f}},
        .nodes = {{.block = "spectrum", .module = "fft", .runtime = "T0:0", .device = "CUDA", .firstGroup = 1, .lastGroup = 1},
                  {.block = "sink", .module = "writer", .runtime = "T1:0", .device = "CPU", .domain = 1, .firstGroup = 2, .lastGroup = 2},
                  {.block = "taps", .module = "static", .runtime = "T0:0", .device = "CUDA", .settled = true}},
        .links = {{.from = 0, .to = 1, .handoff = true, .offered = 100, .consumed = 50, .throttled = 50}},
    };
    timing.snapshot.summarize();
    timing.baseline.totals.totalMs = 50.0;
    timing.baseline.groups[4] = {.totalMs = 50.0, .calls = 5};
    if (GENERATE(false, true)) {
        timing.expanded.insert("session");
    }
    const auto config = presenter.build("graph", false);
    REQUIRE(config);
    config->onCopy();
    const auto& message = messages.back().get<MailCopyText>();
    CHECK(message.label == "Execution timing");
    const auto& text = message.value;
    INFO(text);
    CHECK(text.starts_with("# Execution timing of graph\n\nCycle time: 8.00 ms per cycle\nMain thread 40% busy, Window 2.00 s, "));
    const auto body = text.find("\n## ");
    REQUIRE(body != std::string::npos);
    CHECK(text.substr(body) ==
          "\n## CUDA, Main thread, 8.00 ms\n\n"
          "1. fft: 6.00 ms (Share of work 60.0%, Calls/s 50, Peak 9.00 ms, Launches/call 3)\n"
          "   - spectrum:fft\n"
          "     - Sequence x2\n"
          "       - pass\n"
          "     - write\n"
          "2. taps:static: Settled\n"
          "3. fft: 2.00 ms (Share of work 20.0%, Per call 20.00 ms, Calls/s 5, Peak 20.00 ms)\n"
          "   - spectrum:fft\n"
          "     - copy\n"
          "\n## CPU, Thread 2, 10% busy\n\n"
          "4. sink:writer: 2.00 ms (Share of work 20.0%, Per call 4.00 ms, Calls/s 25, Peak 5.00 ms)\n"
          "\n## Data flow between stages\n\n"
          "- 1 -> 4: Offered/s 50, Accepted/s 25, Throttled/s 25. The scheduler dropped inputs to meet the rate limit.\n");
    CHECK(presenter.build("graph", false)->nodes.front().readings.empty());
    timing.search = "main thread";
    CHECK(presenter.build("graph", false)->matches.front() == "group:1");
    timing.search = "thread 2";
    CHECK(presenter.build("graph", false)->matches == std::vector<std::string>{"group:2"});
}

TEST_CASE("Fused modules have independent branches and keep the same plan across measurement changes",
          "[core][compositor][timing]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    const PresenterContext context{state, callbacks};
    FlowgraphTimingPresenter presenter(context);
    state.debug.timingEnabled = true;
    auto& timing = state.flowgraph.timing;
    timing.flowgraph = "graph";
    timing.snapshot.entries = {{
        .id = 1, .runtime = "T0:0", .device = "Vulkan", .backend = "Native",
        .stages = {{"spectrum", "fft", "fft_mixed_shared_fwd", 1},
                   {"spectrum", "amplitude", "amplitude_kernel", 1},
                   {"spectrum", "range", "range_kernel", 1}},
        .calls = 1, .totalMs = 1.0,
    }};
    timing.snapshot.summarize();
    timing.snapshot.nodes = {{.block = "spectrum", .module = "fft", .runtime = "T0:0", .device = "Vulkan",
                              .firstGroup = 1, .lastGroup = 1}};
    const auto config = presenter.build("graph", false);
    REQUIRE(config);
    REQUIRE(config->nodes.size() == 1);
    const auto& row = config->nodes.front();
    CHECK(row.title == "fft +2");
    const auto& rows = *row.tree.rows;
    REQUIRE(rows.size() == 6);
    CHECK(rows[0].label == "fft");
    CHECK(rows[2].label == "amplitude");
    CHECK(rows[4].label == "range");
    for (U64 i = 0; i < rows.size(); i += 2) {
        CHECK(rows[i].prefix == "spectrum:");
        CHECK(rows[i].target == "spectrum");
        CHECK(rows[i].collapsed);
        CHECK(rows[i].depth == 0);
        CHECK(rows[i + 1].depth == 1);
        CHECK(rows[i + 1].target.empty());
    }
    timing.snapshot.entries.front().calls++;
    timing.expanded.insert("group:1");
    const auto expanded = presenter.build("graph", false);
    REQUIRE(expanded);
    CHECK(expanded->nodes.front().tree.rows == row.tree.rows);
    CHECK(Path(rows[1]) == "spectrum:fft:fft_mixed_shared_fwd");
    CHECK(Path(rows[3]) == "spectrum:amplitude:amplitude_kernel");
    CHECK(Path(rows[5]) == "spectrum:range:range_kernel");

    timing.snapshot.entries.front().stages = {{"sweep", "signal_generator", "signal_generator_kernel", 1}};
    timing.snapshot.summarize();
    const auto single = presenter.build("graph", false);
    REQUIRE(single);
    REQUIRE(single->nodes.size() == 1);
    const auto replacement = single->nodes.front().tree.rows;
    REQUIRE(replacement != row.tree.rows);
    REQUIRE(replacement->size() == 2);
    CHECK(single->nodes.front().title == "signal_generator");
    CHECK(replacement->front().label == "sweep");
    CHECK(replacement->front().prefix.empty());
    CHECK(Path(replacement->front()) == "sweep:signal_generator");
    CHECK(Path(replacement->back()) == "sweep:signal_generator:signal_generator_kernel");
    CHECK(replacement->back().label == "Signal generator");
}

TEST_CASE("Kernels fused within a module share its branch and keep their launch boundary",
          "[core][compositor][timing]") {
    FlowgraphTimingPlan plan;
    plan.update({{"a", "filter", "filter_prepare_kernel", 1},
                 {"a", "filter", "filter_left_kernel", 2}, {"a", "filter", "filter_right_kernel", 2},
                 {"a", "filter", "filter_finish_kernel", 3}});
    const auto& rows = *plan.rows;
    REQUIRE(rows.size() == 6);
    CHECK(plan.title == "filter");
    CHECK(rows[0].label == "a");
    CHECK(rows[0].target == "a");
    CHECK(Path(rows[0]) == "a:filter");
    CHECK_FALSE(rows[0].collapsed);
    CHECK(rows[1].label == "Prepare");
    CHECK(rows[2].label == "Fused launch");
    CHECK(rows[2].depth == 1);
    CHECK(rows[3].label == "Left");
    CHECK(rows[3].depth == 2);
    CHECK(Path(rows[3]) == "a:filter:filter_left_kernel");
    CHECK(rows[4].label == "Right");
    CHECK(rows[4].depth == 2);
    CHECK(Path(rows[4]) == "a:filter:filter_right_kernel");
    CHECK(rows[5].label == "Finish");
    CHECK(rows[5].depth == 1);
    CHECK(plan.tree("filter_right_kernel").matches == std::vector<U64>{4});

    plan.update({{"a", "filter", "filter_left_kernel", 1}, {"a", "filter", "filter_right_kernel", 1},
                 {"b", "filter", "gain", 1}, {"a", "filter", "finish", 1}});
    const auto& shared = *plan.rows;
    REQUIRE(shared.size() == 7);
    CHECK(plan.title == "filter +1");
    CHECK(shared[0].label == "filter");
    CHECK(shared[0].target == "a");
    CHECK_FALSE(shared[0].collapsed);
    CHECK(shared[1].label == "Left");
    CHECK(shared[2].label == "Right");
    CHECK(shared[3].target == "b");
    CHECK(shared[3].collapsed);
    CHECK(shared[4].label == "Gain");
    CHECK(shared[5].target.empty());
    CHECK(shared[5].prefix == "a:");
    CHECK(shared[6].label == "Finish");
}

TEST_CASE("Nested launch sequences expand in the exact recorded order", "[core][compositor][timing]") {
    std::vector<Runtime::Timing::Stage> stages;
    const auto launch = [&](const std::string& name) {
        stages.push_back({"receiver", "ldpc_decoder_payload", "ldpc_decoder_" + name + "_kernel", stages.size() + 1});
    };
    for (U64 batch = 0; batch < 6; ++batch) {
        launch("load");
        launch("reset");
        for (U64 iteration = 0; iteration < 50; ++iteration) {
            launch("check");
            launch("variable");
        }
        launch("syndrome");
        launch("pack");
    }
    FlowgraphTimingPlan plan;
    plan.update(stages);
    const auto& rows = *plan.rows;
    REQUIRE(rows.size() == 9);
    CHECK(plan.title == "ldpc_decoder_payload");
    CHECK(rows[0].label == "receiver");
    CHECK(rows[0].target == "receiver");
    CHECK_FALSE(rows[0].collapsed);
    CHECK(rows[1].label == "Sequence");
    CHECK(rows[1].value == "x6");
    CHECK(rows[4].label == "Sequence");
    CHECK(rows[4].value == "x50");
    CHECK(rows[1].collapsed);
    CHECK(rows[4].collapsed);
    CHECK(plan.tree("variable_kernel").matches == std::vector<U64>{6});
    CHECK(plan.tree("reset").matches == std::vector<U64>{3});
    CHECK(plan.tree("syndrome").matches == std::vector<U64>{7});
    CHECK(plan.tree("pack").matches == std::vector<U64>{8});
    CHECK(plan.tree(plan.names.front()).matches == std::vector<U64>{0});
    const std::vector<U64> depths{0, 1, 2, 2, 2, 3, 3, 2, 2};
    const std::vector<std::string> labels{"receiver", "Sequence", "Load", "Reset", "Sequence",
                                          "Check", "Variable", "Syndrome", "Pack"};
    for (U64 i = 0; i < rows.size(); ++i) {
        CHECK(rows[i].depth == depths[i]);
        CHECK(rows[i].label == labels[i]);
        CHECK(rows[i].target.empty() == (i != 0));
    }
    std::vector<std::string> kernels;
    const auto expand = [&](auto& self, U64 first, U64 depth) -> U64 {
        while (first < rows.size() && rows[first].depth == depth) {
            const auto& row = rows[first++];
            if (row.value.empty()) {
                kernels.push_back(row.details.back().value);
            } else {
                const auto count = std::stoull(row.value.substr(std::string("x").size()));
                const auto body = first;
                for (U64 i = 0; i < count; ++i) {
                    first = self(self, body, depth + 1);
                }
            }
        }
        return first;
    };
    CHECK(expand(expand, 1, 1) == rows.size());
    REQUIRE(kernels.size() == stages.size());
    CHECK(std::ranges::equal(kernels, stages, {}, {}, &Runtime::Timing::Stage::kernel));
}

TEST_CASE("Only adjacent identical whole launches fold and partial tails stay visible", "[core][compositor][timing]") {
    FlowgraphTimingPlan plan;
    const auto sequences = [&] { return std::ranges::count(*plan.rows, "Sequence", &Sakura::NodeTree::Row::label); };
    std::vector<Runtime::Timing::Stage> stages{
        {"x", "a", "first", 1}, {"y", "b", "second", 1}, {"x", "a", "third", 2},
        {"x", "a", "first", 3}, {"y", "b", "second", 3}, {"x", "a", "third", 4},
        {"x", "a", "first", 5}, {"y", "b", "second", 5},
    };
    plan.update(stages);
    REQUIRE(sequences() == 1);
    CHECK(plan.rows->front().value == "x2");
    CHECK(plan.rows->at(1).label == "Fused launch");
    CHECK(plan.rows->at(1).depth == 1);
    CHECK(plan.rows->at(3).label == "First");
    CHECK(plan.rows->at(5).label == "Second");
    CHECK(plan.rows->at(7).label == "Third");
    CHECK(plan.rows->at(8).depth == 0);
    CHECK(plan.rows->at(8).label == "Fused launch");
    CHECK(std::ranges::count(*plan.rows, "x", &Sakura::NodeTree::Row::target) == 1);
    stages.resize(6);
    for (const auto field : {&Runtime::Timing::Stage::block, &Runtime::Timing::Stage::module,
                             &Runtime::Timing::Stage::kernel}) {
        auto different = stages;
        different[4].*field += "_kernel";
        plan.update(different);
        CHECK(sequences() == 0);
    }
    std::swap(stages[3], stages[4]);
    plan.update(stages);
    CHECK(sequences() == 0);
    std::swap(stages[3], stages[4]);
    stages[4].launch = 4;
    plan.update(stages);
    CHECK(sequences() == 0);
    plan.update({{"x", "one"}, {"x", "one"}});
    CHECK(sequences() == 0);
    CHECK(plan.rows->size() == 2);
    plan.update({{"x", "a", "same", 1}, {"x", "a", "same", 2}, {"x", "a", "same", 3}});
    REQUIRE(sequences() == 1);
    CHECK(plan.rows->at(1).value == "x3");
    CHECK(plan.rows->at(2).label == "Same");
}

TEST_CASE("Execution uses recent counters and preserves both ends of a partially fused module",
          "[core][compositor][timing]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    const PresenterContext context{state, callbacks};
    FlowgraphTimingPresenter presenter(context);
    state.debug.timingEnabled = true;
    auto& timing = state.flowgraph.timing;
    timing.flowgraph = "graph";
    timing.snapshot = {
        .session = 21, .elapsedMs = 10000.0, .workCycles = 1000004,
        .entries = {
            {.id = 1, .stages = {{"a", "prepare", "a", 1}, {"b", "process", "b", 1}}, .calls = 1000002, .totalMs = 102.0,
             .peakMs = 5.0f},
            {.id = 2, .stages = {{"b", "process", "c", 1}}, .calls = 2, .totalMs = 6.0},
        },
        .nodes = {{.module = "prepare", .firstGroup = 1, .lastGroup = 1},
                  {.module = "process", .firstGroup = 1, .lastGroup = 2},
                  {.module = "sink", .activity = {.yields = 4, .timeouts = 2}}},
        .links = {{.from = 0, .to = 1}, {.from = 1, .to = 2, .consumed = 1000002, .empty = 8, .throttled = 4}},
    };
    timing.snapshot.summarize();
    timing.baseline.elapsedMs = 8000.0;
    timing.baseline.workCycles = 1000000;
    timing.baseline.totals = {.totalMs = 100.0, .calls = 1000000, .launches = 1000000, .savedLaunches = 1000000};
    timing.baseline.groups[1] = {.totalMs = 100.0, .calls = 1000000};
    timing.baseline.links = {{}, {.consumed = 1000000, .empty = 6, .throttled = 2}};
    timing.expanded.insert("session");
    timing.expanded.insert("group:1");
    const auto config = presenter.build("graph", false);
    REQUIRE(config);
    REQUIRE(config->totals.size() >= 3);
    CHECK(config->totals[0] == FlowgraphTiming::Reading{"Main thread", "<1% busy"});
    CHECK(config->totals[1] == FlowgraphTiming::Reading{"Window", "2.00 s"});
    CHECK(config->totals[2] == FlowgraphTiming::Reading{"Elapsed", "10.00 s"});
    CHECK(config->cycle == "2.00 ms");
    REQUIRE(config->nodes.size() == 3);
    CHECK(config->nodes[0].title == "prepare +1");
    CHECK(config->nodes[0].value == "500.0 us");
    CHECK(config->nodes[0].meter == Catch::Approx(1.0f / 3.0f));
    CHECK(config->nodes[0].readings == std::vector<FlowgraphTiming::Reading>{
        {"Share of work", "25.0%"}, {"Per call", "1.00 ms"}, {"Calls/s", "1"}, {"Peak", "5.00 ms"}});
    CHECK(config->nodes[1].title == "process");
    CHECK(config->segments[0].value == config->cycle);
    CHECK(config->nodes[1].value == "1.50 ms");
    CHECK(config->nodes[1].meter == 1.0f);
    CHECK(config->nodes[2].title == "sink");
    CHECK(config->nodes[2].value == "Waiting");
    CHECK(config->nodes[2].readings.empty());
    REQUIRE(config->links.size() == 2);
    CHECK(config->links[0].from == 0);
    CHECK(config->links[0].to == 1);
    CHECK(config->links[0].icon.empty());
    CHECK_FALSE(config->links[0].readings);
    CHECK(config->links[1].from == 1);
    CHECK(config->links[1].to == 2);
    CheckBadge(config->links[1], ICON_LC_TIMER, "1/s", "rate limit");
    CHECK(config->links[1].readings() == std::vector<FlowgraphTiming::Reading>{
        {"Reads/s", "1"}, {"Empty/s", "1"}, {"Throttled/s", "1"}});
    timing.expanded.insert("module:2");
    CHECK(presenter.build("graph", false)->nodes[2].readings ==
          std::vector<FlowgraphTiming::Reading>{{"Retries/s", "3"}});
    const auto countsSkips = [&] {
        return std::ranges::count(presenter.build("graph", false)->nodes[1].readings, "Skips/s", &FlowgraphTiming::Reading::label);
    };
    timing.snapshot.entries[1].skipped = 2;
    timing.expanded.insert("group:2");
    CHECK(countsSkips() == 1);
    timing.snapshot.links[1].throttled = 2;
    timing.snapshot.links[1].skipped = 2;
    CheckBadge(presenter.build("graph", false)->links[1], ICON_LC_SKIP_FORWARD, "1/s", "SKIP");
    CHECK(countsSkips() == 0);
    CHECK(config->links[1].readings().back().label == "Throttled/s");
    timing.snapshot.links[1].skipped = 0;
    timing.snapshot.links[1].discarded = 3;
    CheckBadge(presenter.build("graph", false)->links[1], ICON_LC_TRASH_2, "2/s", "in sync");
    timing.snapshot.links[1].discarded = 0;
    timing.snapshot.links.push_back({.from = 1, .to = 2, .consumed = 6, .skipped = 4});
    const auto merged = presenter.build("graph", false);
    REQUIRE(merged);
    REQUIRE(merged->links.size() == 2);
    CheckBadge(merged->links[1], ICON_LC_SKIP_FORWARD, "2/s", "SKIP");
    CHECK(merged->links[1].readings() == std::vector<FlowgraphTiming::Reading>{
        {"Inputs", "2"}, {"Reads/s", "3"}, {"Empty/s", "1"}, {"Skipped/s", "2"}});
    timing.snapshot.links.pop_back();
    const auto healthy = presenter.build("graph", false);
    REQUIRE(healthy);
    CHECK(healthy->links[1].icon.empty());
    CHECK(healthy->links[1].label.empty());
    CHECK(healthy->links[1].note.empty());
    timing.snapshot.workCycles = timing.baseline.workCycles;
    timing.snapshot.nodes[1].settled = true;
    const auto settled = presenter.build("graph", false);
    CHECK(settled->unit == "per window");
    CHECK(settled->nodes[1].value == "Settled");
    CHECK(settled->nodes[1].meter == 0.0f);
    timing.snapshot.nodes[1].settled = false;
    CHECK(presenter.build("graph", false)->nodes[1].value == "6.00 ms");
    timing.baseline.elapsedMs = timing.snapshot.elapsedMs;
    const auto fresh = presenter.build("graph", false);
    CHECK(fresh->totals[0] == FlowgraphTiming::Reading{"Main thread", "-"});
    CHECK(fresh->totals[1] == FlowgraphTiming::Reading{"Window", "-"});
    CHECK(fresh->links[1].icon.empty());
}

TEST_CASE("Execution shows retries and polls only in an open stage",
          "[core][compositor][timing]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    const PresenterContext context{state, callbacks};
    FlowgraphTimingPresenter presenter(context);
    state.debug.timingEnabled = true;
    auto& timing = state.flowgraph.timing;
    timing.flowgraph = "graph";
    timing.snapshot = {
        .session = 1, .elapsedMs = 4000.0, .workCycles = 8,
        .entries = {{.id = 1, .stages = {{"a", "prepare", "a", 1}, {"b", "process", "b", 1}}, .calls = 8, .totalMs = 2.0}},
        .nodes = {{.module = "prepare", .firstGroup = 1, .lastGroup = 1, .activity = {.yields = 5, .pendingPolls = 7}},
                  {.module = "process", .firstGroup = 1, .lastGroup = 1, .activity = {.timeouts = 3, .pendingPolls = 4}},
                  {.module = "sink"}},
    };
    timing.snapshot.summarize();
    timing.baseline.elapsedMs = 2000.0;
    timing.baseline.activity = {{.yields = 2, .pendingPolls = 3}, {.timeouts = 2}};
    const auto retry = presenter.build("graph", false);
    REQUIRE(retry);
    REQUIRE(retry->nodes.size() == 2);
    CHECK(retry->nodes.front().value == "250.0 us");
    CHECK(retry->nodes.front().readings.empty());
    CHECK(retry->nodes.back().value == "Waiting");
    timing.expanded.insert("group:1");
    const auto expanded = presenter.build("graph", false);
    REQUIRE(expanded);
    CHECK(expanded->nodes.front().readings == std::vector<FlowgraphTiming::Reading>{
        {"Share of work", "100.0%"}, {"Calls/s", "4"}, {"Peak", "0.0 us"},
        {"Retries/s", "2"}, {"Polls/s", "4"}});

    timing.baseline.activity[0].yields = 5;
    timing.baseline.activity[1].timeouts = 3;
    const auto polling = presenter.build("graph", false);
    REQUIRE(polling);
    CHECK(polling->nodes.front().readings.size() == 4);
    CHECK(polling->nodes.front().readings.back() == FlowgraphTiming::Reading{"Polls/s", "4"});
}

TEST_CASE("Settled outputs keep their names when other contributors move to a new launch",
          "[core][compositor][timing]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    const PresenterContext context{state, callbacks};
    FlowgraphTimingPresenter presenter(context);
    state.debug.timingEnabled = true;
    auto& timing = state.flowgraph.timing;
    timing.flowgraph = "graph";
    timing.snapshot = {
        .session = 22, .elapsedMs = 3000.0,
        .entries = {
            {.id = 1, .stages = {{"spectrum", "window", "window", 1}, {"mix", "add", "add", 1}}, .calls = 1, .totalMs = 2.0},
            {.id = 2, .stages = {{"mix", "add", "add", 1}}, .calls = 8, .totalMs = 3.0},
        },
        .nodes = {{.block = "spectrum", .module = "window", .settled = true, .firstGroup = 1, .lastGroup = 1},
                  {.block = "mix", .module = "add", .firstGroup = 2, .lastGroup = 2}},
    };
    timing.snapshot.summarize();
    timing.baseline.elapsedMs = 1000.0;
    timing.baseline.totals.totalMs = 2.0;
    timing.baseline.groups[1] = {.totalMs = 2.0, .calls = 1};
    const auto config = presenter.build("graph", false);
    REQUIRE(config);
    REQUIRE(config->nodes.size() == 2);
    REQUIRE(config->nodes.front().tree.rows->size() == 1);
    CHECK(Path(config->nodes.front().tree.rows->front()) == "spectrum:window");
    CHECK(config->nodes.front().title == "window");
    CHECK(config->nodes.front().value == "Settled");
    CHECK(config->nodes.front().meter == 0.0f);
    CHECK(config->nodes.back().meter == 1.0f);
    timing.expanded.insert("group:1");
    const auto expanded = presenter.build("graph", false);
    CHECK(expanded->nodes.front().note == "Reusing static output until inputs change.");
    CHECK(expanded->nodes.front().readings.front().label == "Peak");
    CHECK(expanded->nodes.front().tree.rows->size() == 4);

    timing.snapshot.nodes[0].firstGroup = 0;
    timing.snapshot.nodes[0].lastGroup = 0;
    const auto previous = presenter.build("graph", false);
    REQUIRE(previous);
    REQUIRE(previous->nodes.size() == 3);
    CHECK(previous->nodes.front().value == "Settled");
    CHECK(previous->nodes.front().readings.empty());
    CHECK(previous->nodes.back().value == "Earlier");
    CHECK(previous->nodes.back().tree.rows->size() == 4);
    timing.expanded.clear();
    CHECK(presenter.build("graph", false)->nodes.size() == 2);
    timing.search = "window";
    const auto hidden = presenter.build("graph", false);
    REQUIRE(hidden);
    CHECK(hidden->nodes.size() == 2);
    CHECK(hidden->matches == std::vector<std::string>{hidden->nodes.front().id});
    timing.expanded.insert("session");
    CHECK(presenter.build("graph", false)->matches.back() == "group:1");
}

TEST_CASE("Worker work without a main cycle keeps its units and excludes GPU waits",
          "[core][compositor][timing]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    const PresenterContext context{state, callbacks};
    FlowgraphTimingPresenter presenter(context);
    state.debug.timingEnabled = true;
    auto& timing = state.flowgraph.timing;
    timing.flowgraph = "graph";
    timing.search = "copy";
    timing.snapshot = {
        .session = 1, .elapsedMs = 2000.0,
        .entries = {{.id = 7, .runtime = "T1:0, Buffered", .device = "Vulkan",
                     .stages = {{"decoder", "output", "copy", 1}}, .calls = 8, .totalMs = 2.5, .lastAtMs = 500.0}},
        .nodes = {{.block = "decoder", .module = "output", .runtime = "T1:0, Buffered", .device = "Vulkan",
                   .domain = 1, .buffered = true, .firstGroup = 7, .lastGroup = 7}},
        .waits = {{"T1:0, Buffered", {.label = "Fence", .calls = 8, .totalMs = 9.0}}},
    };
    timing.snapshot.summarize();
    const auto config = presenter.build("graph", false);
    REQUIRE(config);
    REQUIRE(config->segments.size() == 1);
    CHECK(config->segments.front().title == "Vulkan");
    CHECK(config->segments.front().subtitle == "Thread 2");
    CHECK(config->segments.front().value == "<1% busy");
    REQUIRE(config->nodes.size() == 1);
    CHECK(config->matches == std::vector<std::string>{"group:7"});
    CHECK(config->cycle == "Idle");
    CHECK(config->unit.empty());
    CHECK(config->nodes.front().value == "2.50 ms");
    timing.baseline.elapsedMs = 1000.0;
    timing.baseline.totals.totalMs = timing.snapshot.totalMs;
    timing.baseline.groups[7] = {.totalMs = 2.5, .calls = 8};
    timing.expanded.insert("group:7");
    const auto idle = presenter.build("graph", false);
    REQUIRE(idle);
    CHECK(idle->segments.front().value == "0% busy");
    CHECK(idle->nodes.front().value == "Idle");
    CHECK(idle->nodes.front().readings.front() == FlowgraphTiming::Reading{"Last seen", "1.50 s ago"});
    timing.search = "thread 2";
    CHECK(presenter.build("graph", false)->matches == std::vector<std::string>{"group:7"});
}

TEST_CASE("Execution reports how busy each thread is and marks only the saturated ones",
          "[core][compositor][timing]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    const PresenterContext context{state, callbacks};
    FlowgraphTimingPresenter presenter(context);
    state.debug.timingEnabled = true;
    auto& timing = state.flowgraph.timing;
    timing.flowgraph = "graph";
    timing.snapshot = {
        .session = 1, .elapsedMs = 3000.0, .workCycles = 100,
        .entries = {{.id = 1, .runtime = "T0:0", .device = "CPU", .stages = {{"a", "main"}}, .calls = 100, .totalMs = 1400.0},
                    {.id = 2, .runtime = "T1:0", .device = "CPU", .stages = {{"b", "decode"}}, .calls = 100, .totalMs = 1000.0},
                    {.id = 3, .runtime = "T1:1", .device = "CUDA", .stages = {{"c", "upload"}}, .calls = 100, .totalMs = 900.0},
                    {.id = 4, .runtime = "T2:0", .device = "CPU", .stages = {{"d", "write"}}, .calls = 100, .totalMs = 100.0}},
        .nodes = {{.block = "a", .module = "main", .runtime = "T0:0", .device = "CPU", .firstGroup = 1, .lastGroup = 1},
                  {.block = "b", .module = "decode", .runtime = "T1:0", .device = "CPU", .domain = 1, .firstGroup = 2, .lastGroup = 2},
                  {.block = "c", .module = "upload", .runtime = "T1:1", .device = "CUDA", .domain = 1, .segment = 1,
                   .firstGroup = 3, .lastGroup = 3},
                  {.block = "d", .module = "write", .runtime = "T2:0", .device = "CPU", .domain = 2, .firstGroup = 4, .lastGroup = 4}},
    };
    timing.snapshot.summarize();
    timing.baseline.elapsedMs = 1000.0;
    timing.baseline.totals.totalMs = 600.0;
    timing.baseline.groups[1] = {.totalMs = 600.0};
    timing.expanded.insert("session");
    const auto config = presenter.build("graph", false);
    REQUIRE(config);
    CHECK(config->cycle == "8.00 ms");
    CHECK_FALSE(config->saturated);
    CHECK(config->totals.front() == FlowgraphTiming::Reading{"Main thread", "40% busy"});
    REQUIRE(config->segments.size() == 4);
    CHECK(config->segments[0].value.empty());
    CHECK(config->segments[1].subtitle == "Thread 2");
    CHECK(config->segments[1].value == "95% busy");
    CHECK(config->segments[1].saturated);
    CHECK(config->segments[2].subtitle == "Thread 2");
    CHECK(config->segments[2].value.empty());
    CHECK_FALSE(config->segments[2].saturated);
    CHECK(config->segments[3].subtitle == "Thread 3");
    CHECK(config->segments[3].value == "5% busy");
    CHECK_FALSE(config->segments[3].saturated);
    timing.snapshot.entries.front().totalMs = 2500.0;
    timing.snapshot.summarize();
    CHECK(presenter.build("graph", false)->saturated);
}

TEST_CASE("Block metrics use a sixty-hertz refresh interval", "[core][compositor][metrics]") {
    const auto period = std::chrono::duration<I64, std::ratio<1, 60>>{1};
    CHECK(MetricActions::RefreshInterval >= period);
    CHECK(MetricActions::RefreshInterval - Clock::duration(1) < period);

    DefaultCompositorState state;
    MetricActions actions(state.flowgraph);
    const auto start = Clock::now();
    Publish(state, "initial");
    actions.refresh(start);
    Publish(state, "early");
    actions.refresh(start + std::chrono::milliseconds(16));
    CHECK(Shown(state) == "initial");
    Publish(state, "ready");
    actions.refresh(start + std::chrono::milliseconds(17));
    CHECK(Shown(state) == "ready");
}

TEST_CASE("Block metrics refresh at most once per sixty-hertz interval",
          "[core][compositor][metrics]") {
    DefaultCompositorState state;
    MetricActions actions(state.flowgraph);
    const auto start = Clock::now();

    Publish(state, "1.0 MB/s");
    actions.refresh(start);
    CHECK(Shown(state) == "1.0 MB/s");

    Publish(state, "1.1 MB/s");
    actions.refresh(start + MetricActions::RefreshInterval / 2);
    CHECK(Shown(state) == "1.0 MB/s");

    Publish(state, "1.15 MB/s");
    actions.refresh(start + MetricActions::RefreshInterval - Clock::duration(1));
    CHECK(Shown(state) == "1.0 MB/s");

    Publish(state, "1.2 MB/s");
    actions.refresh(start + MetricActions::RefreshInterval);
    CHECK(Shown(state) == "1.2 MB/s");

    Publish(state, "1.3 MB/s");
    actions.refresh(start + MetricActions::RefreshInterval + MetricActions::RefreshInterval / 2);
    CHECK(Shown(state) == "1.2 MB/s");
}

TEST_CASE("New and returning block metrics show their current value immediately", "[core][compositor][metrics]") {
    DefaultCompositorState state;
    MetricActions actions(state.flowgraph);
    const auto start = Clock::now();

    Publish(state, "1.0 MB/s");
    actions.refresh(start);

    state.flowgraph.blocks.clear();
    actions.refresh(start + MetricActions::RefreshInterval / 4);
    CHECK(actions.entries.empty());

    Publish(state, "2.0 MB/s");
    actions.refresh(start + MetricActions::RefreshInterval / 2);
    CHECK(Shown(state) == "2.0 MB/s");
}

TEST_CASE("Show Timing refreshes a new session even when the previous sample ended between polls",
          "[core][compositor][metrics][timing]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    WorkbenchActions workbench(state, callbacks);
    LayoutActions layout(state.flowgraph);
    const auto createGraph = [&] {
        auto graph = std::make_shared<Flowgraph>();
        REQUIRE(graph->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
        REQUIRE(graph->blockCreate("source", "signal_generator", {}, {}) == Result::SUCCESS);
        state.flowgraph.items["graph"] = graph;
        return graph;
    };
    auto graph = createGraph();
    workbench.reconcileFlowgraphs();

    using namespace std::chrono_literals;
    const auto start = Clock::time_point{} + 1s;
    auto& timing = state.flowgraph.timing;
    auto sample = graph->requestTiming();
    REQUIRE(graph->compute() == Result::SUCCESS);
    CHECK(graph->view().timing().calls == 1);
    SECTION("The agent releases the last request on the same graph") {
        sample.reset();
    }
    SECTION("A new graph takes the same name") {
        sample.reset();
        REQUIRE(graph->destroy() == Result::SUCCESS);
        graph = createGraph();
    }

    state.debug.timingEnabled = true;
    workbench.reconcileFlowgraphs(start);
    CHECK(timing.snapshot.calls == 0);
    const auto session = timing.snapshot.session;
    REQUIRE(graph->compute() == Result::SUCCESS);
    workbench.reconcileFlowgraphs(start + 1ms);
    CHECK(timing.snapshot.calls == 0);
    workbench.reconcileFlowgraphs(start + 1s);
    CHECK(timing.snapshot.calls == 1);
    REQUIRE(graph->compute() == Result::SUCCESS);
    workbench.reconcileFlowgraphs(start + 2s);
    CHECK(timing.snapshot.calls == 2);
    REQUIRE(layout.handle(MailToggleFlowgraphTimingDetails{session, "group:1"}) == Result::SUCCESS);
    CHECK(timing.expanded.contains("group:1"));
    REQUIRE(graph->blockCreate("next", "signal_generator", {}, {}) == Result::SUCCESS);
    workbench.reconcileFlowgraphs(start + 3s);
    CHECK(timing.snapshot.session != session);
    CHECK(timing.snapshot.entries.empty());
    REQUIRE(layout.handle(MailToggleFlowgraphTimingDetails{session, "group:1"}) == Result::SUCCESS);
    CHECK(timing.expanded.empty());

    state.debug.timingEnabled = false;
    workbench.reconcileFlowgraphs();
    REQUIRE(graph->destroy() == Result::SUCCESS);
}

TEST_CASE("Colon-containing metric identities refresh and disappear independently", "[core][compositor][metrics]") {
    DefaultCompositorState state;
    MetricActions actions(state.flowgraph);
    const auto start = Clock::now();
    const std::array identities{
        MetricActions::Key{"graph", "a", "b:throughput"},
        MetricActions::Key{"graph", "a:b", "throughput"},
        MetricActions::Key{"graph:a", "b", "throughput"},
        MetricActions::Key{"graph", "a", "throughput"},
    };
    const auto publish = [&](const std::string& suffix, bool missing = false) {
        state.flowgraph.blocks.clear();
        for (std::size_t i = 0; i < identities.size(); ++i) {
            if (missing && i == 0) {
                continue;
            }
            const auto& [graph, block, name] = identities[i];
            Add(state, graph, block, Label(name, std::to_string(i) + suffix));
        }
    };
    const auto check = [&](const std::string& suffix, bool missing = false) {
        CHECK(actions.entries.size() == identities.size() - (missing ? 1 : 0));
        for (const auto& [graph, blocks] : state.flowgraph.blocks) {
            for (const auto& block : blocks) {
                for (const auto& metric : block.data.metrics) {
                    const MetricActions::Key key{graph, block.name, metric.name};
                    const auto it = std::find(identities.begin(), identities.end(), key);
                    REQUIRE(it != identities.end());
                    CHECK(std::any_cast<std::string>(metric.value) == std::to_string(it - identities.begin()) + suffix);
                }
            }
        }
    };

    publish(" initial");
    actions.refresh(start);
    check(" initial");
    publish(" ignored");
    actions.refresh(start + MetricActions::RefreshInterval / 2);
    check(" initial");
    publish(" next");
    actions.refresh(start + MetricActions::RefreshInterval);
    check(" next");
    publish(" ignored", true);
    actions.refresh(start + MetricActions::RefreshInterval + Clock::duration(1));
    check(" next", true);
    CHECK_FALSE(actions.entries.contains(identities[0]));

    publish(" returning");
    actions.refresh(start + MetricActions::RefreshInterval + Clock::duration(2));
    CHECK(actions.entries.size() == identities.size());
    CHECK(std::any_cast<std::string>(state.flowgraph.blocks.at("graph")[0].data.metrics[0].value) == "0 returning");
    CHECK(std::any_cast<std::string>(state.flowgraph.blocks.at("graph")[0].data.metrics[1].value) == "3 next");
    CHECK(std::any_cast<std::string>(state.flowgraph.blocks.at("graph")[1].data.metrics[0].value) == "1 next");
    CHECK(std::any_cast<std::string>(state.flowgraph.blocks.at("graph:a")[0].data.metrics[0].value) == "2 next");
    publish(" latest");
    actions.refresh(start + 2 * MetricActions::RefreshInterval + Clock::duration(2));
    check(" latest");

    state.flowgraph.blocks.at("graph").erase(state.flowgraph.blocks.at("graph").begin() + 1);
    state.flowgraph.blocks.erase("graph:a");
    actions.refresh(start + 2 * MetricActions::RefreshInterval + Clock::duration(3));
    CHECK(actions.entries.size() == 2);
    CHECK_FALSE(actions.entries.contains(identities[1]));
    CHECK_FALSE(actions.entries.contains(identities[2]));
    state.flowgraph.blocks.clear();
    actions.refresh(start + 2 * MetricActions::RefreshInterval + Clock::duration(4));
    CHECK(actions.entries.empty());
    actions.refresh(start + 2 * MetricActions::RefreshInterval + Clock::duration(5));
    CHECK(actions.entries.empty());
}

TEST_CASE("Transmitter streams group send rate with the visible transport readouts", "[core][compositor][metrics]") {
    Flowgraph::View::BlockData block;
    block.metrics = {Label("throughput", "16.0 MB/s")};
    SECTION("Servers") {
        block.type = GENERATE("tcp_transmitter", "websocket_transmitter");
        block.metrics.push_back(Label("clients", "1"));
    }
    SECTION("Clients") {
        block.type = GENERATE("tcp_transmitter", "websocket_transmitter");
        block.metrics.push_back(Label("connection", "Connecting"));
    }
    SECTION("Datagrams") {
        block.type = "udp_transmitter";
        block.metrics.push_back(Label("droppedPackets", "20"));
    }
    SECTION("Publish and push") {
        block.type = "zeromq_transmitter";
        block.metrics.push_back(Label("peers", "1"));
        if (GENERATE(false, true)) {
            block.metrics.push_back(Label("droppedBuffers", "3"));
        }
    }
    SECTION("Custom sender type") {
        block.type = "custom_sender";
        block.metrics.push_back(Label("peers", "1"));
        if (GENERATE(false, true)) {
            block.metrics.push_back(Label("droppedPackets", "4"));
        }
    }

    const auto count = block.metrics.size();
    block.metrics.push_back(Label("private", "hidden"));
    block.metrics.back().format["visibility"] = std::string("internal");
    block.metrics.push_back(Label("extra", "kept"));
    const auto metrics = BuildFlowgraphMetrics("sender", block);
    REQUIRE(metrics.size() == 2);
    CHECK(metrics[1].name == "extra");
    CHECK(metrics[0].id == "sender:metric:stream");
    CHECK(metrics[0].name.empty());
    CHECK(Parser::Get<std::string>(metrics[0].format, "type") == "stream");
    CHECK(Parser::Get<std::string>(metrics[0].format, "mode") == "sendRate");
    CHECK(Parser::Get<bool>(metrics[0].format, "compact"));
    CHECK_FALSE(Parser::Get<bool>(metrics[0].format, "paused"));
    const auto pausedMetrics = BuildFlowgraphMetrics("sender", block, true);
    REQUIRE(pausedMetrics.size() == 2);
    CHECK(Parser::Get<bool>(pausedMetrics[0].format, "paused"));
    REQUIRE(metrics[0].members.size() == count);
    for (U64 index = 0; index < count; ++index) {
        const auto& member = metrics[0].members[index];
        CHECK(member.name == block.metrics[index].name);
        CHECK(Parser::Get<std::string>(member.format, "type") == "label");
        CHECK(std::any_cast<std::string>(member.value) == std::any_cast<std::string>(block.metrics[index].value));
    }
}

TEST_CASE("Transmitter streams keep excess transport readouts standalone instead of overwriting slots",
          "[core][compositor][metrics]") {
    Flowgraph::View::BlockData block;
    block.type = "custom_sender";
    block.metrics = {
        Label("throughput", "16.0 MB/s"),
        Label("peers", "2"),
        Label("clients", "3"),
        Label("droppedPackets", "4"),
        Label("droppedBuffers", "5"),
    };
    const auto metrics = BuildFlowgraphMetrics("sender", block);
    REQUIRE(metrics.size() == 3);
    REQUIRE(metrics[0].members.size() == 3);
    CHECK(metrics[0].members[0].name == "throughput");
    CHECK(metrics[0].members[1].name == "peers");
    CHECK(metrics[0].members[2].name == "droppedPackets");
    CHECK(metrics[1].name == "clients");
    CHECK(metrics[2].name == "droppedBuffers");
}

TEST_CASE("Buffered streams set explicit mode and compact layout from published metrics",
          "[core][compositor][metrics]") {
    SECTION("Network receivers use compact buffer fill and keep peer and message counters separate") {
        Flowgraph::View::BlockData block;
        block.type = "zeromq_receiver";
        block.metrics = {
            Label("peers", "1"),
            {.name = "bufferFill", .format = {{"type", "progressbar"}}, .value = std::pair<std::string, F32>{"25.0%", 0.25f}},
            {.name = "bufferLoss", .format = {{"type", "progressbar"}}, .value = std::pair<std::string, F32>{"0.00%", 0.0f}},
            Label("throughput", "16.0 MB/s"),
            Label("lostMessages", "0"),
        };
        const auto metrics = BuildFlowgraphMetrics("node", block);
        REQUIRE(metrics.size() == 3);
        CHECK(metrics[0].name == block.metrics.front().name);
        CHECK(metrics[2].name == block.metrics.back().name);
        CHECK(metrics[1].name.empty());
        CHECK(Parser::Get<std::string>(metrics[1].format, "type") == "stream");
        CHECK(Parser::Get<std::string>(metrics[1].format, "mode") == "bufferFill");
        CHECK(Parser::Get<bool>(metrics[1].format, "compact"));
        REQUIRE(metrics[1].members.size() == 3);
        CHECK(metrics[1].members[0].name == "bufferFill");
        CHECK(metrics[1].members[1].name == "bufferLoss");
        CHECK(metrics[1].members[2].name == "throughput");
    }

    SECTION("Radio receivers keep the full-height buffer fill layout") {
        Flowgraph::View::BlockData block;
        block.type = "sdr";
        block.metrics = {
            {.name = "bufferFill", .format = {{"type", "progressbar"}}, .value = std::pair<std::string, F32>{"25%", 0.25f}},
            {.name = "bufferLoss", .format = {{"type", "progressbar"}}, .value = std::pair<std::string, F32>{"0.0%", 0.0f}},
            {.name = "throughput", .format = {{"type", "progressbar"}}, .value = std::pair<std::string, F32>{"16.0 / 16.0 MB/s", 1.0f}},
        };
        const auto metrics = BuildFlowgraphMetrics("radio", block);
        REQUIRE(metrics.size() == 1);
        CHECK(Parser::Get<std::string>(metrics[0].format, "type") == "stream");
        CHECK(Parser::Get<std::string>(metrics[0].format, "mode") == "bufferFill");
        CHECK_FALSE(Parser::Get<bool>(metrics[0].format, "compact"));
    }
}

TEST_CASE("Hidden rates, non-label rates, and ordinary labels do not create transmitter streams",
          "[core][compositor][metrics]") {
    SECTION("Ordinary labels without transport readouts") {
        Flowgraph::View::BlockData block;
        block.metrics = {Label("throughput", "16.0 MB/s"), Label("extra", "1")};
        const auto metrics = BuildFlowgraphMetrics("node", block);
        REQUIRE(metrics.size() == 2);
        CHECK(metrics[0].members.empty());
    }

    SECTION("Hidden throughput") {
        Flowgraph::View::BlockData block;
        block.metrics = {Label("throughput", "16.0 MB/s"), Label("peers", "1")};
        block.metrics[0].format["visibility"] = std::string("internal");
        const auto metrics = BuildFlowgraphMetrics("node", block);
        REQUIRE(metrics.size() == 1);
        CHECK(metrics[0].name == "peers");
    }

    SECTION("Hidden transport readout") {
        Flowgraph::View::BlockData block;
        block.metrics = {Label("throughput", "16.0 MB/s"), Label("peers", "1")};
        block.metrics[1].format["visibility"] = std::string("internal");
        const auto metrics = BuildFlowgraphMetrics("node", block);
        REQUIRE(metrics.size() == 1);
        CHECK(metrics[0].name == "throughput");
        CHECK(metrics[0].members.empty());
    }

    SECTION("Progress bar throughput") {
        Flowgraph::View::BlockData block;
        block.metrics = {
            {.name = "throughput", .format = {{"type", "progressbar"}}, .value = std::pair<std::string, F32>{"16.0 / 16.0 MB/s", 1.0f}},
            Label("peers", "1"),
        };
        const auto metrics = BuildFlowgraphMetrics("node", block);
        REQUIRE(metrics.size() == 2);
        CHECK(metrics[0].members.empty());
    }

    SECTION("Non-label transport readout") {
        Flowgraph::View::BlockData block;
        block.metrics = {
            Label("throughput", "16.0 MB/s"),
            {.name = "clients", .label = "Clients", .format = {{"type", "table"}}},
        };
        const auto metrics = BuildFlowgraphMetrics("node", block);
        REQUIRE(metrics.size() == 2);
        CHECK(metrics[0].members.empty());
        CHECK(Parser::Get<std::string>(metrics[1].format, "type") == "table");
    }
}

TEST_CASE("Metric schema changes reach the presenter with a compatible value immediately", "[core][compositor][metrics]") {
    DefaultCompositorState state;
    MetricActions actions(state.flowgraph);
    const auto start = Clock::now();

    Publish(state, "old string");
    actions.refresh(start);
    Current(state) = {
        .name = "throughput", .label = "Progress", .format = {{"type", "progressbar"}}, .help = "Current progress",
        .value = std::pair<std::string, F32>{"50%", 0.5f},
    };
    const auto changed = start + Clock::duration(1);
    actions.refresh(changed);
    FlowgraphNode::BlockData shown;
    shown.metrics = BuildFlowgraphMetrics("graph:soapy", state.flowgraph.blocks.at("graph").front().data);
    REQUIRE(shown.metrics.size() == 1);
    CHECK(Parser::Get<std::string>(shown.metrics[0].format, "type") == "progressbar");
    CHECK(shown.metrics[0].label == "Progress");
    CHECK(shown.metrics[0].help == "Current progress");
    const auto* value = std::any_cast<std::pair<std::string, F32>>(&shown.metrics[0].value);
    REQUIRE(value != nullptr);
    CHECK(value->first == "50%");
    CHECK(value->second == 0.5f);

    Current(state).value = std::pair<std::string, F32>{"75%", 0.75f};
    actions.refresh(changed + MetricActions::RefreshInterval - Clock::duration(1));
    CHECK(std::any_cast<std::pair<std::string, F32>>(Current(state).value).second == 0.5f);
    Current(state).value = std::pair<std::string, F32>{"80%", 0.8f};
    actions.refresh(changed + MetricActions::RefreshInterval);
    CHECK(std::any_cast<std::pair<std::string, F32>>(Current(state).value).second == 0.8f);

    Current(state) = Label("throughput", "returned label");
    actions.refresh(changed + MetricActions::RefreshInterval + Clock::duration(1));
    shown.metrics = BuildFlowgraphMetrics("graph:soapy", state.flowgraph.blocks.at("graph").front().data);
    REQUIRE(shown.metrics.size() == 1);
    CHECK(Parser::Get<std::string>(shown.metrics[0].format, "type") == "label");
    CHECK(std::any_cast<std::string>(shown.metrics[0].value) == "returned label");
}

TEST_CASE("Metric metadata changes refresh values without bypassing the next interval", "[core][compositor][metrics]") {
    DefaultCompositorState state;
    MetricActions actions(state.flowgraph);
    auto now = Clock::now();
    Publish(state, "initial");
    Current(state).format["unit"] = std::string("bytes/s");
    Current(state).format["options"] = Parser::Map{{"precision", U64{2}}};
    actions.refresh(now);

    const auto check = [&] {
        now += MetricActions::RefreshInterval / 4;
        Current(state).value = std::string("changed");
        actions.refresh(now);
        CHECK(Shown(state) == "changed");
        Current(state).value = std::string("ignored");
        actions.refresh(now + MetricActions::RefreshInterval - Clock::duration(1));
        CHECK(Shown(state) == "changed");
        Current(state).value = std::string("boundary");
        now += MetricActions::RefreshInterval;
        actions.refresh(now);
        CHECK(Shown(state) == "boundary");
    };

    SECTION("Label") {
        Current(state).label = "New label";
    }
    SECTION("Help") {
        Current(state).help = "New help";
    }
    SECTION("Unit") {
        Current(state).format["unit"] = std::string("KiB/s");
    }
    SECTION("Format type") {
        Current(state).format["type"] = std::string("progressbar");
    }
    SECTION("Nested format") {
        std::any_cast<Parser::Map&>(Current(state).format["options"])["precision"] = U64{3};
    }
    SECTION("Removed format") {
        Current(state).format.erase("unit");
    }
    check();
}

TEST_CASE("Metric payload type and empty value transitions refresh immediately", "[core][compositor][metrics]") {
    DefaultCompositorState state;
    MetricActions actions(state.flowgraph);
    const auto start = Clock::now();
    Publish(state, "label");
    actions.refresh(start);

    Current(state).value = U64{42};
    actions.refresh(start + Clock::duration(1));
    CHECK(std::any_cast<U64>(Current(state).value) == 42);
    Current(state).value = U64{43};
    actions.refresh(start + Clock::duration(2));
    CHECK(std::any_cast<U64>(Current(state).value) == 42);
    Current(state).value.reset();
    actions.refresh(start + Clock::duration(3));
    CHECK_FALSE(Current(state).value.has_value());
    Current(state).value = std::string("ready");
    actions.refresh(start + Clock::duration(4));
    CHECK(Shown(state) == "ready");
}

TEST_CASE("Metric cache owns snapshots and releases missing payloads", "[core][compositor][metrics]") {
    DefaultCompositorState state;
    MetricActions actions(state.flowgraph);
    const auto start = Clock::now();
    Publish(state, "first");
    actions.refresh(start);
    std::any_cast<std::string&>(Current(state).value) = "mutated";
    actions.refresh(start + Clock::duration(1));
    CHECK(Shown(state) == "first");

    auto payload = std::make_shared<int>(42);
    const std::weak_ptr<int> lifetime = payload;
    Current(state).value = payload;
    actions.refresh(start + Clock::duration(2));
    payload.reset();
    state.flowgraph.blocks.clear();
    CHECK_FALSE(lifetime.expired());
    actions.refresh(start + Clock::duration(3));
    CHECK(lifetime.expired());
}

TEST_CASE("Failed metric copies do not leave partial snapshots or advance the interval", "[core][compositor][metrics]") {
    DefaultCompositorState state;
    MetricActions actions(state.flowgraph);
    const auto start = Clock::now();
    auto fail = std::make_shared<bool>(false);
    Publish(state, "initial");
    Current(state).value = CopyProbe{fail, "first"};
    *fail = true;
    CHECK_THROWS_AS(actions.refresh(start), std::runtime_error);
    CHECK(actions.entries.empty());
    *fail = false;
    actions.refresh(start + Clock::duration(1));
    CHECK(std::any_cast<const CopyProbe&>(Current(state).value).text == "first");

    Current(state).value = CopyProbe{fail, "next"};
    *fail = true;
    CHECK_THROWS_AS(actions.refresh(start + MetricActions::RefreshInterval + Clock::duration(1)), std::runtime_error);
    *fail = false;
    actions.refresh(start + MetricActions::RefreshInterval + Clock::duration(2));
    CHECK(std::any_cast<const CopyProbe&>(Current(state).value).text == "next");
    Current(state).value = CopyProbe{fail, "ignored"};
    actions.refresh(start + MetricActions::RefreshInterval + Clock::duration(3));
    CHECK(std::any_cast<const CopyProbe&>(Current(state).value).text == "next");
}
