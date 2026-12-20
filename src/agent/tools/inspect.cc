#include "support/base.hh"
#include "agent/provider/support/base.hh"
#include "jetstream/module.hh"
#include "jetstream/module_surface.hh"
#include "jetstream/runtime_context.hh"

#include <chrono>
#include <cmath>
#include <set>
#include <unordered_map>

namespace Jetstream::Agent::Detail {
namespace {

using BlockData = Flowgraph::View::BlockData;

constexpr U64 kConsoleLines = 50;
constexpr U64 kMaxTimingMs = 2000;

struct RouteEdge {
    std::string source;
    std::string output;
    std::string destination;
    std::string input;
};

bool SameExternalLink(const auto& a, const auto& b) {
    if (a.external.has_value() != b.external.has_value()) {
        return false;
    }
    if (!a.external.has_value()) {
        return true;
    }
    return a.external->block == b.external->block && a.external->port == b.external->port;
}

bool SameInputConnections(const BlockData& a, const BlockData& b) {
    if (a.inputs.size() != b.inputs.size()) {
        return false;
    }

    for (const auto& [port, link] : a.inputs) {
        const auto other = b.inputs.find(port);
        if (other == b.inputs.end() || !SameExternalLink(link, other->second)) {
            return false;
        }
    }

    return true;
}

Json RouteBlockJson(const Graph& flowgraph, const std::string& name, const BlockData& data) {
    Json block = {
        {"name", name},
        {"type", data.type},
        {"title", data.title},
        {"config", Serialize::CompactMap(data.config)},
        {"state", GetBlockStateName(data.state)},
    };
    block.update(Serialize::NodeLayout(flowgraph, name));

    if (!data.diagnostic.empty()) {
        block["diagnostic"] = data.diagnostic;
    }

    return block;
}

Json AlternativeJson(const RouteEdge& edge,
                     const BlockData& current,
                     const std::string& candidateName,
                     const BlockData& candidate) {
    return {
        {"replaces", edge.source},
        {"candidate", candidateName},
        {"type", candidate.type},
        {"current_config", Serialize::CompactMap(current.config)},
        {"candidate_config", Serialize::CompactMap(candidate.config)},
        {"shared_inputs", Serialize::Inputs(candidate)},
        {"switch_patch", {
            {"op", "connect"},
            {"source", candidateName},
            {"output", edge.output},
            {"block", edge.destination},
            {"input", edge.input},
        }},
    };
}

Json FlowgraphRoutingJson(const Graph& flowgraph, const std::string& sink) {
    std::vector<BlockData> entries;
    if (Serialize::Collect(flowgraph, entries) != Result::SUCCESS) {
        return {{"error", "Could not inspect the selected flowgraph."}};
    }

    std::vector<std::string> names;
    std::unordered_map<std::string, BlockData> blocks;
    for (auto& data : entries) {
        names.push_back(data.name);
        blocks.emplace(names.back(), std::move(data));
    }

    if (!blocks.contains(sink)) {
        return {
            {"error", jst::fmt::format("Sink block '{}' not found.", sink)},
            {"available_blocks", names},
        };
    }

    std::vector<RouteEdge> edges;
    std::set<std::string> active;
    std::function<void(const std::string&)> trace = [&](const std::string& blockName) {
        if (!active.insert(blockName).second) {
            return;
        }

        const auto block = blocks.find(blockName);
        if (block == blocks.end()) {
            return;
        }

        for (const auto& [input, link] : block->second.inputs) {
            if (!link.external.has_value()) {
                continue;
            }
            edges.push_back({link.external->block, link.external->port, blockName, input});
            trace(link.external->block);
        }
    };
    trace(sink);

    Json routeBlocks = Json::array();
    for (const auto& name : active) {
        routeBlocks.push_back(RouteBlockJson(flowgraph, name, blocks.at(name)));
    }

    std::unordered_map<std::string, Json> configs;
    const auto encodedConfig = [&](const std::string& name) -> const Json& {
        const auto found = configs.find(name);
        if (found != configs.end()) {
            return found->second;
        }
        return configs.emplace(name, Serialize::Map(blocks.at(name).config)).first->second;
    };

    Json connections = Json::array();
    Json alternatives = Json::array();
    for (const auto& edge : edges) {
        connections.push_back(Serialize::Connection(edge.source, edge.output, edge.destination, edge.input));

        const auto activeSource = blocks.find(edge.source);
        if (activeSource == blocks.end()) {
            continue;
        }
        const auto& current = activeSource->second;

        for (const auto& [candidateName, candidate] : blocks) {
            if (active.contains(candidateName) || candidate.type != current.type) {
                continue;
            }
            if (!SameInputConnections(current, candidate)) {
                continue;
            }
            if (encodedConfig(edge.source) == encodedConfig(candidateName)) {
                continue;
            }
            if (!Serialize::HasPort(candidate.interfaceOutputs, edge.output)) {
                continue;
            }

            alternatives.push_back(AlternativeJson(edge, current, candidateName, candidate));
        }
    }

    return {
        {"sink", sink},
        {"active_route", {
            {"blocks", std::move(routeBlocks)},
            {"connections", std::move(connections)},
        }},
        {"alternative_branches", std::move(alternatives)},
    };
}

Json InspectFlowgraph(const Graph& flowgraph, const Json& args) {
    if (!flowgraph) {
        return Response::Error("No flowgraph is selected.");
    }

    const std::string detail = args.value("detail", std::string("summary"));
    if (detail != "routing") {
        return Serialize::FlowgraphDetail(flowgraph, detail == "full");
    }

    const std::string sink = args.value("sink", std::string{});
    if (sink.empty()) {
        return Response::Error("'sink' is required for routing detail.");
    }

    return FlowgraphRoutingJson(flowgraph, sink);
}

Json DiagnosticJson(const Runtime::Context::Diagnostic& diagnostic) {
    const auto& console = diagnostic.console;
    const U64 first = console.size() > kConsoleLines ? console.size() - kConsoleLines : 0;

    Json value = {
        {"healthy", diagnostic.healthy},
        {"status", diagnostic.status},
        {"console", Json(std::vector<std::string>(console.begin() + first, console.end()))},
    };
    if (diagnostic.line) {
        value["line"] = *diagnostic.line;
    }
    if (diagnostic.column) {
        value["column"] = *diagnostic.column;
    }
    if (first > 0) {
        value["console_lines"] = console.size();
    }

    return value;
}

Json TimingJson(const Module::Timing& timing) {
    const auto rounded = [](const F64 number) {
        return std::round(number * 1000.0) / 1000.0;
    };

    Json value = {
        {"runtime", timing.backend},
        {"device", timing.device},
        {"cycles", timing.cycles},
    };
    if (timing.skippedCycles > 0) {
        value["skipped_cycles"] = timing.skippedCycles;
    }
    if (timing.fusedCycles > 0) {
        value["fused_cycles"] = timing.fusedCycles;
        value["included_cycles"] = timing.includedCycles;
        value["partner_cycles"] = timing.partnerCycles;
        if (!timing.fusionPartner.empty()) {
            value["fusion_partner"] = timing.fusionPartner;
        }
        if (!timing.fusionLauncher.empty()) {
            value["fusion_launcher"] = timing.fusionLauncher;
        }
    }
    if (timing.settled) {
        value["settled"] = true;
    }
    if (timing.cycles == 0) {
        return value;
    }

    const auto age = std::chrono::steady_clock::now() - timing.lastCycle;
    value["last_compute_ms"] = rounded(timing.lastComputeTime);
    value["last_cycle_age_ms"] = rounded(std::chrono::duration<F64, std::milli>(age).count());

    if (timing.settled) {
        return value;
    }

    value["average_compute_ms"] = rounded(timing.computeTime / static_cast<F64>(timing.cycles));
    if (timing.cyclesPerSecond > 0.0) {
        value["cycles_per_second"] = rounded(timing.cyclesPerSecond);
    }

    return value;
}

Json MetricJson(const Flowgraph::View::MetricEntry& metric) {
    Json value;
    if (const auto* diagnostic = std::any_cast<Runtime::Context::Diagnostic>(&metric.value)) {
        value = DiagnosticJson(*diagnostic);
    } else if (const auto* timing = std::any_cast<Module::Timing>(&metric.value)) {
        value = TimingJson(*timing);
    } else if (!Value::TryToJson(metric.value, value)) {
        value = Value::AnyToString(metric.value);
    }

    Json entry = {
        {"name", metric.name},
        {"label", metric.label},
        {"value", std::move(value)},
    };
    if (!metric.format.empty()) {
        entry["format"] = Serialize::Map(metric.format);
    }
    if (!metric.help.empty()) {
        entry["help"] = metric.help;
    }

    return entry;
}

Json InspectBlock(const Invocation& call) {
    const auto& flowgraph = call.flowgraph;
    const auto& args = call.args;
    if (!flowgraph) {
        return Response::Error("No flowgraph is currently selected.");
    }

    if (args.contains("include_config") && !args["include_config"].is_boolean()) {
        return Response::Error("'include_config' must be a boolean.");
    }
    const bool includeConfig = args.value("include_config", true);

    const std::string name = args.value("name", std::string{});
    std::shared_ptr<Runtime::TimingRequest> timing;
    if (args.contains("timing_ms")) {
        const auto& duration = args["timing_ms"];
        if (!duration.is_number_unsigned() || duration.get<U64>() > kMaxTimingMs) {
            return Response::Error(jst::fmt::format("'timing_ms' must be an integer between 0 and {}.", kMaxTimingMs));
        }
        const auto milliseconds = duration.get<U64>();
        if (milliseconds > 0) {
            if (name.empty() || !flowgraph->view().has(name)) {
                return Response::Error(Lookup::Missing(flowgraph, name));
            }
            timing = flowgraph->requestTiming();
            if (!timing) {
                return Response::Error("The flowgraph is unavailable for timing.");
            }
            if (!Retry::Wait(std::chrono::milliseconds(milliseconds), call.cancel)) {
                return Response::Error("tool cancelled");
            }
        }
    }
    Flowgraph::View::BlockData data;
    if (name.empty() || flowgraph->view().block(name, data) != Result::SUCCESS) {
        return Response::Error(Lookup::Missing(flowgraph, name));
    }
    timing.reset();

    const auto mode = includeConfig ? Serialize::BlockDetailMode::Full : Serialize::BlockDetailMode::Health;
    Json result = Serialize::BlockDetail(flowgraph, data, mode);

    Json metrics = Json::array();
    for (const auto& metric : data.metrics) {
        metrics.push_back(MetricJson(metric));
    }
    result["metrics"] = std::move(metrics);

    Json surfaces = Json::array();
    for (const auto& surface : data.surfaces) {
        for (const auto& manifest : surface->manifests()) {
            surfaces.push_back(manifest.id);
        }
    }
    result["surfaces"] = std::move(surfaces);

    return result;
}

}  // namespace

std::vector<Entry> Toolbox::Inspect() {
    auto flowgraph = Entry::FromJson({
            "inspect_flowgraph",
            "Inspect the selected graph. Summary and routing shorten long strings "
            "and arrays in effective configs. Summary lists "
            "each block's connections under its inputs as the upstream "
            "block and port. Summary omits device, runtime, and provider when they "
            "are cpu, native, and generic. Use routing with a sink block to trace "
            "its active upstream path and discover exact alternative branches. "
            "Each alternative carries a switch_patch operation that switches the "
            "sink to that branch when sent through apply_flowgraph_patch. Full "
            "includes complete effective configs and active interfaces but omits "
            "repeated block documentation. Blocks include saved node settings and "
            "measured outer bounds in graph coordinates when layout_status is "
            "'measured'; bounds is null while 'pending'. node omits width and height "
            "while the node uses automatic sizing. When the graph is on screen, "
            "viewport.visible gives the visible canvas rectangle in graph "
            "coordinates. selected lists the blocks the user has selected in "
            "the editor, when any.",
            R"({"type":"object","properties":{"detail":{"type":"string","enum":["summary","routing","full"],"description":"Amount of detail to return. Default summary."},"sink":{"type":"string","description":"For routing detail, the downstream block to trace, such as an audio or visualization sink."}},"additionalProperties":false})",
            {.permission = Permission::Read, .graph = true, .layout = true},
        }, InspectFlowgraph);
    flowgraph.annotate = [](Json& body, const Json&, const Layout& layout) {
        Geometry::Viewport(body, layout);
        if (!layout.selected.empty() && !body.contains("error")) {
            body["selected"] = layout.selected;
        }
    };
    auto block = Entry::FromJson({
            "inspect_block",
            "Inspect one existing block: status, complete effective JSON "
            "configuration, interfaces, connections, metrics, node metadata, and "
            "rendered surfaces. Interfaces omit help text, which get_block_docs "
            "provides. config_fields maps controls to writable config_key and, for "
            "tensor controls, config_index; UI-only fields omit these keys. "
            "node omits width and height while the node uses automatic "
            "sizing. bounds gives the measured outer rectangle in graph coordinates "
            "when layout_status is 'measured', or null while 'pending'. "
            "Use bounds for positioning without overlap. Text and code nodes "
            "report content_size, the inner width and height that show all of "
            "their content, and clipped=true when the node is smaller. With "
            "include_config false the config field is omitted and every other "
            "field stays the same, which suits health checks on blocks with long "
            "code or text. Runtime metrics appear while Show Timing is active or "
            "when timing_ms requests a temporary sample. Metrics named "
            "runtime:<module> report the runtime, device, "
            "and cycles that produced output. Once it has produced output they also report "
            "last_compute_ms, average_compute_ms, cycles_per_second, and "
            "last_cycle_age_ms, all measured over those cycles only. The rate covers "
            "about the last second of them and goes stale when output stops, which a "
            "growing last_cycle_age_ms reveals. Cycles that produced no output, such as a "
            "failed Python block or a closed squelch, appear as skipped_cycles. A module "
            "with settled true has a static output and no longer runs, so it omits the "
            "average and the rate.",
            R"({"type":"object","required":["name"],"properties":{"name":{"type":"string","description":"Exact block name from inspect_flowgraph."},"include_config":{"type":"boolean","description":"Include the effective config field, default true. False omits it entirely."},"timing_ms":{"type":"integer","minimum":0,"maximum":2000,"description":"Collect module timings on this graph for this many milliseconds before inspecting. Shares an existing session. Default 0 reads only available metrics."}},"additionalProperties":false})",
            {.permission = Permission::Read, .graph = true, .layout = true},
        }, InspectBlock);
    block.mayWait = [](const Json& args) {
        const auto duration = args.find("timing_ms");
        return duration != args.end() && duration->is_number_unsigned() && duration->get<U64>() > 0;
    };

    return {std::move(flowgraph), std::move(block)};
}

}  // namespace Jetstream::Agent::Detail
