#include "timing_report.hh"
#include "tools/text.hh"

#include <vector>

namespace Jetstream {
namespace {

using View = FlowgraphTiming;

constexpr U64 kKernelDetails = 3;
constexpr const char* kGuide =
    "How to read this:\n"
    "- Costs are averages over the measurement window, per completed compute cycle of the main thread. "
    "If no cycle completed, they cover the whole window.\n"
    "- Stages on the main thread run one after another, so their costs add up to the cycle time. "
    "Each other thread runs at the same time as the main thread, and its busy value is the share of the window its stages took.\n"
    "- A stage is one execution group. Several modules listed under one stage are timed together, so only their shared cost is known.\n"
    "- Modules appear as block:module in launch order, with their kernels below. "
    "\"Sequence x50\" means that the launches below it run 50 times in a row. "
    "\"Fused launch\" means that the kernels below it share one launch.\n"
    "- Elapsed, Work, the counts beside them, and every Peak cover the whole session. All other values cover the window.\n"
    "- Reads/s counts the frames a stage took from its input, and Empty/s counts the cycles in which that input had nothing.\n"
    "- Idle: no calls in the window. Settled: static output is reused. Waiting: no completed calls yet.\n";

std::string Readings(const std::vector<View::Reading>& readings) {
    std::vector<std::string> values;
    for (const auto& reading : readings) {
        values.push_back(reading.label + " " + reading.value);
    }
    return Text::Join(values, ", ");
}

std::string Name(const Sakura::NodeTree::Row& row) {
    if (row.details.empty()) {
        return row.value.empty() ? row.label : row.label + " " + row.value;
    }
    if (row.details.size() == kKernelDetails) {
        return row.details.back().value;
    }
    std::vector<std::string> names;
    for (const auto& detail : row.details) {
        names.push_back(detail.value);
    }
    return Text::Join(names, ":");
}

std::string Stage(U64 number, const View::Node& node) {
    const auto& rows = *node.tree.rows;
    const bool single = rows.size() == 1;
    std::string text = jst::fmt::format("{}. {}: {}", number, single ? Name(rows.front()) : node.title, node.value);
    if (!node.readings.empty()) {
        text += " (" + Readings(node.readings) + ")";
    }
    if (!node.note.empty() && !node.settled) {
        text += ". " + node.note;
    }
    text += "\n";
    if (!single) {
        for (const auto& row : rows) {
            text += std::string(2 * row.depth + 3, ' ') + "- " + Name(row) + "\n";
        }
    }
    return text;
}

std::string Wire(const View::Link& link, const std::vector<U64>& numbers) {
    auto text = jst::fmt::format("- {} -> {}: {}", numbers[link.from], numbers[link.to], Readings(link.readings()));
    if (!link.note.empty()) {
        text += ". " + link.note;
    }
    return text + "\n";
}

}  // namespace

std::string MakeFlowgraphTimingReport(const std::string& title, const FlowgraphTiming::Config& config) {
    auto text = jst::fmt::format("# Execution timing of {}\n\nCycle time: {}", title, config.cycle);
    if (!config.unit.empty()) {
        text += " " + config.unit;
    }
    text += "\n" + Readings(config.totals) + "\n";
    if (!config.unlisted.empty()) {
        text += config.unlisted + "\n";
    }
    text += "\n" + std::string(kGuide);

    U64 count = 0;
    std::vector<U64> numbers(config.nodes.size());
    for (U64 i = 0; i < config.segments.size(); ++i) {
        const auto& segment = config.segments[i];
        text += jst::fmt::format("\n## {}, {}", segment.title, segment.subtitle.empty() ? "Main thread" : segment.subtitle);
        if (!segment.value.empty()) {
            text += ", " + segment.value;
        }
        text += "\n\n";
        for (U64 j = 0; j < config.nodes.size(); ++j) {
            if (config.nodes[j].segment == i) {
                numbers[j] = ++count;
                text += Stage(count, config.nodes[j]);
            }
        }
    }

    std::string wires;
    for (const auto& link : config.links) {
        if (link.readings) {
            wires += Wire(link, numbers);
        }
    }
    if (!wires.empty()) {
        text += "\n## Data flow between stages\n\n" + wires;
    }
    return text;
}

}  // namespace Jetstream
