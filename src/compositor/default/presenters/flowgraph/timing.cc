#include "timing.hh"
#include "labels.hh"
#include "timing_report.hh"
#include "../../model/messages.hh"
#include "../../model/tiles.hh"

#include "jetstream/logger.hh"
#include "jetstream/render/tools/icons_lucide.hh"
#include "tools/text.hh"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace Jetstream {
namespace {

using Timing = Runtime::Timing;
using Display = DefaultCompositorState::FlowgraphState::Timing;
using View = FlowgraphTiming;

constexpr F64 kUnitScale = 1000.0;
constexpr F64 kPercent = 100.0;
constexpr F64 kMinimumPercent = 0.1;
constexpr F64 kCycleTolerance = 0.1;
constexpr F64 kSaturation = 0.9;
constexpr F64 kResolutionMs = 1.0e-6;
constexpr const char* kMainThread = "Main thread";
constexpr const char* kUnlisted = "Work includes calls beyond the stage detail limit.";

std::string Duration(F64 milliseconds) {
    if (milliseconds >= kUnitScale) {
        return jst::fmt::format("{:.2f} s", milliseconds / kUnitScale);
    }
    if (milliseconds >= 1.0) {
        return jst::fmt::format("{:.2f} ms", milliseconds);
    }
    if (milliseconds > 0.0 && milliseconds < 1.0 / kUnitScale) {
        return jst::fmt::format("{:.0f} ns", milliseconds * kUnitScale * kUnitScale);
    }
    return jst::fmt::format("{:.1f} us", milliseconds * kUnitScale);
}

std::string Rate(U64 count, F64 seconds) {
    if (!seconds) {
        return "-";
    }
    const auto rate = count / seconds;
    if (rate >= kUnitScale * kUnitScale) {
        return jst::fmt::format("{:.1f}M", rate / (kUnitScale * kUnitScale));
    }
    if (rate >= kUnitScale) {
        return jst::fmt::format("{:.1f}k", rate / kUnitScale);
    }
    return rate > 0 && rate < 1 ? jst::fmt::format("{:.1f}", rate) : jst::fmt::format("{:.0f}", rate);
}

void AddRate(std::vector<View::Reading>& readings, const char* label, U64 count, F64 seconds) {
    if (seconds && count) {
        readings.push_back({label, Rate(count, seconds)});
    }
}

std::string Percentage(F64 fraction) {
    const auto percent = fraction * kPercent;
    return percent > 0.0 && percent < kMinimumPercent ? "<0.1%" : jst::fmt::format("{:.1f}%", percent);
}

std::string Busy(F64 fraction) {
    const auto percent = fraction * kPercent;
    return percent > 0.0 && percent < 1.0 ? "<1% busy" : jst::fmt::format("{:.0f}% busy", percent);
}

std::string GroupKey(U64 id) {
    return "group:" + std::to_string(id);
}

std::string DeviceColor(const std::string& device) {
    if (device == "CUDA") {
        return "gallery_green";
    }
    if (device == "Vulkan") {
        return "gallery_coral";
    }
    if (device == "Metal") {
        return "gallery_purple";
    }
    return device == "CPU" ? "gallery_blue" : "gallery_teal";
}

struct Window {
    struct Activity {
        U64 contributors = 0;
        U64 settled = 0;
        U64 retries = 0;
        U64 polls = 0;
    };

    const Display& display;
    const Timing& snapshot = display.snapshot;
    const Display::Sample& baseline = display.baseline;
    const std::string filter = Text::ToLower(display.search);
    F64 seconds = (snapshot.elapsedMs - baseline.elapsedMs) / kUnitScale;
    F64 work = std::max(0.0, snapshot.totalMs - baseline.totals.totalMs);
    F64 mainWork = measureMainWork();
    U64 cycles = snapshot.workCycles - baseline.workCycles;

    F64 measureMainWork() const {
        std::unordered_set<std::string> threads;
        for (const auto& node : snapshot.nodes) {
            if (node.domain) {
                threads.insert(node.runtime);
            }
        }
        F64 milliseconds = work;
        for (const auto& entry : snapshot.entries) {
            if (threads.contains(entry.runtime)) {
                milliseconds -= recent(entry).totalMs;
            }
        }
        return milliseconds > kResolutionMs ? milliseconds : 0.0;
    }

    std::string cost(F64 milliseconds) const {
        return Duration(cycles ? milliseconds / cycles : milliseconds);
    }

    std::string cycle() const {
        return cycles || mainWork ? cost(mainWork) : "Idle";
    }

    std::string unit() const {
        return cycles ? "per cycle" : mainWork ? "per window" : "";
    }

    F64 busy(F64 milliseconds) const {
        return seconds ? std::clamp(milliseconds / (seconds * kUnitScale), 0.0, 1.0) : 0.0;
    }

    std::vector<View::Reading> totals() const {
        std::vector<View::Reading> readings{
            {kMainThread, seconds ? Busy(busy(mainWork)) : "-"}, {"Window", seconds ? Duration(seconds * kUnitScale) : "-"},
            {"Elapsed", Duration(snapshot.elapsedMs)}, {"Work", Duration(snapshot.totalMs)},
            {"Cycles", std::to_string(snapshot.workCycles)}, {"Calls", std::to_string(snapshot.calls)},
            {"Skipped", std::to_string(snapshot.skipped)}, {"Settled", std::to_string(snapshot.settled)},
            {"Launches", std::to_string(snapshot.launches)}, {"Saved", std::to_string(snapshot.savedLaunches)}};
        if (snapshot.unlisted.calls) {
            readings.push_back({"Unlisted calls", std::to_string(snapshot.unlisted.calls)});
            readings.push_back({"Unlisted work", Duration(snapshot.unlisted.totalMs)});
        }
        return readings;
    }

    void accumulate(Activity& activity, U64 index) const {
        const auto& current = snapshot.nodes[index].activity;
        const auto before = index < baseline.activity.size() ? baseline.activity[index] : Timing::Activity{};
        ++activity.contributors;
        activity.settled += snapshot.nodes[index].settled;
        activity.retries += current.yields - before.yields + current.timeouts - before.timeouts;
        activity.polls += current.pendingPolls - before.pendingPolls;
    }

    Timing::Totals recent(const Timing::Entry& entry) const {
        const auto found = baseline.groups.find(entry.id);
        const auto before = found == baseline.groups.end() ? Timing::Totals{} : found->second;
        return {.totalMs = std::max(0.0, entry.totalMs - before.totalMs), .calls = entry.calls - before.calls,
                .skipped = entry.skipped - before.skipped};
    }

    void measure(View::Node& node, const Timing::Entry& entry, F64 peak, bool earlier) const {
        const auto totals = recent(entry);
        const auto total = totals.totalMs;
        const auto calls = totals.calls;
        node.value = node.settled ? "Settled" : calls ? cost(total) : earlier ? "Earlier" : "Idle";
        node.meter = !node.settled && peak ? static_cast<F32>(total / peak) : 0.0f;
        if (!node.expanded) {
            return;
        }
        if (calls) {
            if (work) {
                node.readings.push_back({"Share of work", Percentage(std::clamp(total / work, 0.0, 1.0))});
            }
            if (std::abs(static_cast<F64>(calls) - cycles) > cycles * kCycleTolerance) {
                node.readings.push_back({"Per call", Duration(total / calls)});
            }
            AddRate(node.readings, "Calls/s", calls, seconds);
        } else if (!node.settled && entry.calls) {
            node.readings.push_back({"Last seen", Duration(snapshot.elapsedMs - entry.lastAtMs) + " ago"});
        }
        node.readings.push_back({"Peak", Duration(entry.peakMs)});
        if (entry.launches() > 1) {
            node.readings.push_back({"Launches/call", std::to_string(entry.launches())});
        }
        AddRate(node.readings, "Skips/s", totals.skipped, seconds);
        if (entry.estimated) {
            node.note = "Estimated from wall time.";
        }
    }
};

struct Graph {
    using Plans = std::unordered_map<std::string, FlowgraphTimingPlan>;

    struct Flow {
        U64 inputs = 0;
        Timing::Link recent;

        void add(const Timing::Link& link, const Timing::Link& before) {
            ++inputs;
            recent.handoff |= link.handoff;
            for (const auto field : {&Timing::Link::offered, &Timing::Link::consumed, &Timing::Link::empty,
                                     &Timing::Link::skipped, &Timing::Link::throttled, &Timing::Link::discarded}) {
                recent.*field = std::max(recent.*field, link.*field - before.*field);
            }
        }
    };

    const Window& window;
    const Sakura::Callback<void(const std::string&)>& locate;
    Plans& plans;
    View::Config& config;
    bool complete = false;
    const Timing& snapshot = window.snapshot;
    std::unordered_set<std::string> live;
    std::unordered_map<std::string, U64> segments;
    std::vector<U64> domains;
    std::unordered_map<U64, U64> groups;
    std::vector<U64> inputs;
    std::vector<U64> outputs;
    std::vector<Window::Activity> activities;
    F64 peak = 0.0;

    void build() {
        addSegments();
        addNodes();
        measureSegments();
        measureNodes();
        settleNodes();
        std::erase_if(plans, [&](const auto& pair) { return !live.contains(pair.first); });
        findMatches();
        addLinks();
    }

    bool expanded(const std::string& id) const {
        return complete || window.display.expanded.contains(id);
    }

    void prepare(View::Node& node, const std::vector<Timing::Stage>& stages) {
        live.insert(node.id);
        auto& plan = plans[node.id];
        plan.update(stages);
        node.title = plan.title;
        node.tree = plan.tree(window.filter);
        node.tree.onLocate = locate;
    }

    void addSegments() {
        std::map<std::pair<U64, U64>, const Timing::Node*> ordered;
        for (const auto& module : snapshot.nodes) {
            ordered.try_emplace({module.domain, module.segment}, &module);
        }
        for (const auto& [_, module] : ordered) {
            domains.push_back(module->domain);
            segments.emplace(module->runtime, config.segments.size());
            const bool native = module->backend.empty() || module->backend == "Native";
            config.segments.push_back({
                .title = module->device + (native ? "" : " " + module->backend),
                .subtitle = module->domain ? "Thread " + std::to_string(module->domain + 1) : "",
                .colorKey = DeviceColor(module->device),
            });
        }
    }

    void addNodes() {
        std::unordered_set<U64> measured;
        for (const auto& entry : snapshot.entries) {
            measured.insert(entry.id);
        }
        for (U64 i = 0; i < snapshot.nodes.size(); ++i) {
            const auto& module = snapshot.nodes[i];
            const auto resolve = [&](U64 id) {
                return measured.contains(id) ? addGroup(id, segments.at(module.runtime)) : addModule(i);
            };
            inputs.push_back(resolve(module.firstGroup));
            outputs.push_back(module.firstGroup == module.lastGroup ? inputs[i] : resolve(module.lastGroup));
        }

        activities.resize(config.nodes.size());
        for (U64 i = 0; i < snapshot.nodes.size(); ++i) {
            window.accumulate(activities[outputs[i]], i);
        }
    }

    U64 addGroup(U64 id, U64 segment) {
        const auto [found, added] = groups.try_emplace(id, config.nodes.size());
        if (added) {
            config.nodes.push_back({.id = GroupKey(id), .segment = segment});
        }
        return found->second;
    }

    U64 addModule(U64 index) {
        const auto& module = snapshot.nodes[index];
        const auto key = "module:" + std::to_string(index);
        const bool open = expanded(key);
        auto& node = config.nodes.emplace_back(View::Node{
            .id = key,
            .segment = segments.at(module.runtime),
            .value = module.settled ? "Settled" : snapshot.unlisted.calls ? "No trace" : "Waiting",
            .settled = module.settled,
            .expanded = open,
            .note = open ? "No individual measurement is available for this module." : "",
        });
        prepare(node, {{module.block, module.module}});
        return config.nodes.size() - 1;
    }

    void measureSegments() {
        std::vector<F64> totals(config.segments.size());
        for (const auto& entry : snapshot.entries) {
            const auto total = window.recent(entry).totalMs;
            peak = std::max(peak, total);
            if (const auto found = segments.find(entry.runtime); found != segments.end()) {
                totals[found->second] += total;
            }
        }

        std::map<U64, F64> loads;
        for (U64 i = 0; i < config.segments.size(); ++i) {
            loads[domains[i]] += totals[i];
            if (totals[i] && std::ranges::count(config.nodes, i, &View::Node::segment) > 1) {
                config.segments[i].value = window.cost(totals[i]);
            }
        }

        for (const auto& [domain, load] : loads) {
            if (domain && window.seconds) {
                auto& segment = config.segments[std::ranges::find(domains, domain) - domains.begin()];
                segment.value = Busy(window.busy(load));
                segment.saturated = window.busy(load) > kSaturation;
            }
        }
    }

    void measureNodes() {
        for (const auto& entry : snapshot.entries) {
            const auto found = groups.find(entry.id);
            const bool earlier = found == groups.end();
            const auto id = GroupKey(entry.id);
            const auto& open = window.display.expanded;
            const bool shown = complete ? window.recent(entry).calls > 0 : open.contains(id) || open.contains("session");
            if (earlier) {
                if (!segments.contains(entry.runtime) || !shown) {
                    continue;
                }
                config.nodes.push_back({.id = id, .segment = segments.at(entry.runtime)});
            }
            auto& node = earlier ? config.nodes.back() : config.nodes[found->second];
            const auto activity = earlier ? Window::Activity{} : activities[found->second];
            node.expanded = expanded(id);
            node.settled = activity.contributors && activity.contributors == activity.settled;
            window.measure(node, entry, peak, earlier);
            if (node.settled && !node.expanded && activity.contributors == 1) {
                continue;
            }
            prepare(node, entry.stages);
        }

        for (U64 i = 0; i < activities.size(); ++i) {
            auto& node = config.nodes[i];
            if (node.expanded) {
                AddRate(node.readings, "Retries/s", activities[i].retries, window.seconds);
                AddRate(node.readings, "Polls/s", activities[i].polls, window.seconds);
            }
        }
    }

    void settleNodes() {
        for (U64 i = 0; i < snapshot.nodes.size(); ++i) {
            auto& node = config.nodes[outputs[i]];
            const auto& module = snapshot.nodes[i];
            if (!node.settled) {
                continue;
            }
            if (node.expanded) {
                node.note = "Reusing static output until inputs change.";
            } else if (activities[outputs[i]].contributors == 1) {
                prepare(node, {{module.block, module.module}});
            }
        }
    }

    void findMatches() {
        if (window.filter.empty()) {
            return;
        }
        for (const auto& node : config.nodes) {
            const auto& segment = config.segments[node.segment];
            const auto name = Text::ToLower(segment.title + " " + (segment.subtitle.empty() ? kMainThread : segment.subtitle));
            if (name.find(window.filter) != std::string::npos || !node.tree.matches.empty()) {
                config.matches.push_back(node.id);
            }
        }
    }

    void addLinks() {
        std::map<std::pair<U64, U64>, Flow> flows;
        for (U64 i = 0; i < snapshot.nodes.size(); ++i) {
            flows.try_emplace({inputs[i], outputs[i]});
        }
        for (U64 i = 0; i < snapshot.links.size(); ++i) {
            const auto& link = snapshot.links[i];
            const auto before = i < window.baseline.links.size() ? window.baseline.links[i] : Timing::Link{};
            flows[{outputs[link.from], inputs[link.to]}].add(link, before);
        }

        for (const auto& [ends, flow] : flows) {
            const auto [from, to] = ends;
            if (from == to) {
                continue;
            }
            auto& edge = config.links.emplace_back(View::Link{
                .id = config.nodes[from].id + ">" + config.nodes[to].id, .from = from, .to = to});
            const auto warn = [&](const char* icon, U64 count, const char* note) {
                if (window.seconds && count && edge.icon.empty()) {
                    edge.icon = icon;
                    edge.label = Rate(count, window.seconds) + "/s";
                    edge.note = note;
                }
            };
            warn(ICON_LC_TIMER, flow.recent.throttled, "The scheduler dropped inputs to meet the rate limit.");
            warn(ICON_LC_SKIP_FORWARD, flow.recent.skipped, "The source returned SKIP without producing output.");
            warn(ICON_LC_TRASH_2, flow.recent.discarded, "The scheduler discarded data to keep inputs in sync.");
            if (edge.icon == ICON_LC_SKIP_FORWARD) {
                std::erase_if(config.nodes[from].readings, [](const auto& reading) { return reading.label == "Skips/s"; });
            }
            if (!flow.inputs) {
                continue;
            }
            edge.readings = [inputs = flow.inputs, recent = flow.recent, seconds = window.seconds] {
                std::vector<View::Reading> readings;
                if (inputs > 1) {
                    readings.push_back({"Inputs", std::to_string(inputs)});
                }
                if (recent.handoff) {
                    readings.push_back({"Offered/s", Rate(recent.offered, seconds)});
                }
                readings.push_back({recent.handoff ? "Accepted/s" : "Reads/s", Rate(recent.consumed, seconds)});
                AddRate(readings, "Empty/s", recent.empty, seconds);
                AddRate(readings, "Throttled/s", recent.throttled, seconds);
                AddRate(readings, "Skipped/s", recent.skipped, seconds);
                AddRate(readings, "Discarded/s", recent.discarded, seconds);
                return readings;
            };
        }
    }
};

}  // namespace

FlowgraphTimingPresenter::FlowgraphTimingPresenter(const PresenterContext& context) : context(context) {}

std::optional<FlowgraphTiming::Config> FlowgraphTimingPresenter::build(const std::string& flowgraphId, bool paused) const {
    const auto& timing = context.state.flowgraph.timing;
    if (!context.state.debug.timingEnabled || timing.flowgraph != flowgraphId) {
        if (!context.state.debug.timingEnabled) {
            plans.clear();
        }
        return std::nullopt;
    }
    const auto enqueue = context.callbacks.enqueueMail;
    const auto& snapshot = timing.snapshot;
    const auto session = snapshot.session;
    const Window window{timing};
    FlowgraphTiming::Config config{
        .id = kLayoutTimingPane,
        .session = session,
        .cycle = window.cycle(),
        .unit = window.unit(),
        .saturated = window.busy(window.mainWork) > kSaturation,
        .search = timing.search,
        .empty = paused ? "Resume the flowgraph to collect timings." : "Waiting for work.",
        .onSearchChange = [enqueue, flowgraphId](const std::string& value) {
            enqueue(MailSetFlowgraphTimingSearch{.flowgraph = flowgraphId, .value = value});
        },
        .onToggle = [enqueue, session](const std::string& id) {
            enqueue(MailToggleFlowgraphTimingDetails{.session = session, .id = id});
        },
        .onCopy = [this, enqueue]() {
            enqueue(MailCopyText{.label = "Execution timing", .value = report()});
        },
        .onClose = [enqueue]() {
            enqueue(MailSetDebugTimingEnabled{.value = false});
        },
    };
    if (snapshot.unlisted.calls) {
        config.unlisted = kUnlisted;
    }
    if (timing.expanded.contains("session")) {
        config.totals = window.totals();
    }
    const Sakura::Callback<void(const std::string&)> locate = [enqueue, flowgraphId](const std::string& block) {
        enqueue(MailSelectBlocks{.flowgraph = flowgraphId, .blockIds = {block}, .locate = true});
    };
    Graph{.window = window, .locate = locate, .plans = plans, .config = config}.build();
    return config;
}

std::string FlowgraphTimingPresenter::report() const {
    const auto& flowgraph = context.state.flowgraph;
    const auto& timing = flowgraph.timing;
    const auto found = flowgraph.items.find(timing.flowgraph);
    const Window window{timing};
    FlowgraphTiming::Config config{
        .cycle = window.cycle(),
        .unit = window.unit(),
        .unlisted = timing.snapshot.unlisted.calls ? kUnlisted : "",
        .totals = window.totals(),
    };
    Graph::Plans plans;
    Graph{.window = window, .locate = {}, .plans = plans, .config = config, .complete = true}.build();
    return MakeFlowgraphTimingReport(MakeFlowgraphTitle(timing.flowgraph, found == flowgraph.items.end() ? nullptr : found->second),
                                     config);
}

}  // namespace Jetstream
