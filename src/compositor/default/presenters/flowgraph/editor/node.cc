#include "node.hh"

namespace Jetstream {

namespace {

constexpr F64 kMinorShare = 0.01;

std::optional<Module::Timing> ModuleTiming(const Flowgraph::View::MetricEntry& metric) {
    if (Parser::Get<std::string>(metric.format, "type") != "timing" ||
        Parser::Get<std::string>(metric.format, "visibility") != "internal") {
        return std::nullopt;
    }
    try {
        return std::any_cast<Module::Timing>(metric.value);
    } catch (const std::bad_any_cast&) {
        return std::nullopt;
    }
}

std::string TimingThread(const Module::Timing& timing) {
    return timing.runtime.substr(0, timing.runtime.find(':'));
}

std::string TimingDuration(F64 milliseconds) {
    return milliseconds < 1.0 ? jst::fmt::format("{:.0f} us", milliseconds * 1000.0)
                              : jst::fmt::format("{:.2f} ms", milliseconds);
}

std::string TimingCount(U64 count) {
    if (count < 1000) {
        return std::to_string(count);
    }
    return count < 1000000 ? jst::fmt::format("{:.1f}k", count / 1e3) : jst::fmt::format("{:.1f}M", count / 1e6);
}

std::string TimingShare(F64 share) {
    return share > 0.0 && share < kMinorShare ? "<1%" : jst::fmt::format("{:.0f}%", share * 100.0);
}

std::vector<std::string> TimingNames(const std::string& names) {
    return names.empty() ? std::vector<std::string>{} : Parser::SplitString(names, ", ");
}

}  // namespace

FlowgraphNodePresenter::FlowgraphNodePresenter(const PresenterContext& context) : context(context),
                                                                                  surfaces(context) {}

void FlowgraphNodePresenter::buildInputs(FlowgraphNode::BlockData& block, const Flowgraph::View::BlockData& blockData) const {
    for (const auto& interfaceInfo : blockData.interfaceInputs) {
        FlowgraphNode::Input input{
            .port = {
                .id = interfaceInfo.name,
                .label = interfaceInfo.label,
                .help = interfaceInfo.help,
            },
        };

        const auto inputIt = blockData.inputs.find(interfaceInfo.name);
        if (inputIt != blockData.inputs.end() && inputIt->second.external.has_value()) {
            input.source = FlowgraphNode::Link{
                .block = inputIt->second.external->block,
                .port = inputIt->second.external->port,
                .resolved = inputIt->second.resolved(),
                .tensor = inputIt->second.tensor,
            };
        }

        block.inputs.push_back(std::move(input));
    }
}

void FlowgraphNodePresenter::buildOutputs(FlowgraphNode::BlockData& block, const Flowgraph::View::BlockData& blockData) const {
    for (const auto& interfaceInfo : blockData.interfaceOutputs) {
        FlowgraphNode::Output output{
            .port = {
                .id = interfaceInfo.name,
                .label = interfaceInfo.label,
                .help = interfaceInfo.help,
            },
        };

        const auto outputIt = blockData.outputs.find(interfaceInfo.name);
        if (outputIt != blockData.outputs.end()) {
            output.tensor = outputIt->second.tensor;
        }

        block.outputs.push_back(std::move(output));
    }
}

void FlowgraphNodePresenter::buildConfigFields(FlowgraphNode::BlockData& block,
                                               const std::string& flowgraphId,
                                               const std::string& blockName,
                                               const std::string& nodeViewId,
                                               const Flowgraph::View::BlockData& blockData) const {
    block.config = blockData.config;
    block.configFields = BuildFlowgraphConfigFields(nodeViewId, blockData);
    ApplyLiveMarkdown(block.configFields, context.state.flowgraph, flowgraphId, blockName);
    ApplyConfigDrafts(block.configFields, context.callbacks.enqueueMail, context.state.flowgraph, flowgraphId, blockName);
}

void FlowgraphNodePresenter::AddTimingSummary(FlowgraphTimingSummary& summary,
                                              const std::string& blockName,
                                              const Flowgraph::View::BlockData& blockData) {
    if (blockData.state != Block::State::Created) {
        return;
    }
    for (const auto& metric : blockData.metrics) {
        if (const auto timing = ModuleTiming(metric)) {
            summary.totals[TimingThread(*timing)] += timing->computeTime;
            const auto& label = metric.label.empty() ? metric.name : metric.label;
            const auto name = jst::fmt::format("{}-{}", blockName, label);
            summary.blocks[name] = blockName;
            summary.launchers[name] = TimingNames(timing->fusionLauncher);
        }
    }
}

void FlowgraphNodePresenter::buildTiming(FlowgraphNode::BlockData& block,
                                         const Flowgraph::View::BlockData& blockData,
                                         const FlowgraphTimingSummary& summary) const {
    if (blockData.state != Block::State::Created) {
        return;
    }
    const auto display = [&](const std::string& name) {
        const auto owner = summary.blocks.find(name);
        if (owner == summary.blocks.end()) {
            return name;
        }
        const auto local = name.substr(owner->second.size() + 1);
        return owner->second == block.name ? local : jst::fmt::format("{}/{}", owner->second, local);
    };

    for (const auto& metric : blockData.metrics) {
        const auto timing = ModuleTiming(metric);
        if (!timing) {
            continue;
        }
        const auto thread = TimingThread(*timing);
        const auto& label = metric.label.empty() ? metric.name : metric.label;
        const auto name = jst::fmt::format("{}-{}", block.name, label);
        FlowgraphNode::TimingRow row{
            .module = label,
            .device = jst::fmt::format("{} {}", timing->device, thread),
            .skips = TimingCount(timing->skippedCycles),
        };
        const bool inside = timing->includedCycles * 2 > timing->cycles;
        if (!timing->cycles || inside) {
            row.average = "-";
            row.muted = true;
        } else {
            const auto total = summary.totals.find(thread);
            row.average = TimingDuration(timing->computeTime / (timing->cycles - timing->includedCycles));
            if (total != summary.totals.end() && total->second > 0.0) {
                const F64 share = timing->computeTime / total->second;
                row.share = TimingShare(share);
                row.muted = share < kMinorShare;
            }
        }
        if (timing->partnerCycles) {
            const bool often = timing->partnerCycles * 2 > timing->cycles;
            for (const auto& partner : TimingNames(timing->fusionPartner)) {
                const auto launchers = summary.launchers.find(partner);
                const bool whole = launchers == summary.launchers.end() ||
                                   std::ranges::find(launchers->second, name) != launchers->second.end();
                row.notes.push_back({
                    .action = jst::fmt::format("+ {} runs{}", often ? "also" : "sometimes", whole ? "" : " part of"),
                    .target = display(partner),
                    .launched = true,
                });
            }
        }
        if (timing->includedCycles) {
            for (const auto& launcher : TimingNames(timing->fusionLauncher)) {
                row.notes.push_back({
                    .action = inside ? "-> runs inside" : "-> sometimes runs inside",
                    .target = display(launcher),
                });
            }
        }
        block.timing.push_back(std::move(row));
    }
}

FlowgraphNode::BlockData FlowgraphNodePresenter::build(const std::string& flowgraphId,
                                                       const std::shared_ptr<Flowgraph>& flowgraph,
                                                       const std::string& blockName,
                                                       const Flowgraph::View::BlockData& blockData,
                                                       const FlowgraphTimingSummary& timing) const {
    const std::string nodeViewId = jst::fmt::format("{}:{}", flowgraphId, blockName);
    const Block::State blockState = blockData.state;
    const bool isErrored = blockState == Block::State::Errored;
    const std::string cleanedDiagnostic = Sakura::CleanUserMessage(blockData.diagnostic);
    const bool hasDiagnostic = isErrored ||
                               (blockState == Block::State::Incomplete && !cleanedDiagnostic.empty());
    const std::string diagnosticText = !hasDiagnostic              ? ""
                                     : !cleanedDiagnostic.empty()  ? cleanedDiagnostic
                                                                   : "No diagnostic available.";
    FlowgraphNode::BlockData block{
        .name = blockName,
        .module = blockData.type,
        .title = blockData.title,
        .state = blockState,
        .frozen = blockData.frozen,
        .nodeSize = blockData.nodeSize,
        .diagnostic = diagnosticText,
    };
    block.deviceOptions = catalog.buildDeviceOptions(block.module,
                                                     blockData.device,
                                                     blockData.runtime,
                                                     blockData.provider);

    NodeMeta nodeMeta;
    flowgraph->metadata().get("node", nodeMeta, blockName);
    block.layout = FlowgraphNode::Layout{
        .x = nodeMeta.x,
        .y = nodeMeta.y,
        .width = nodeMeta.width,
        .height = nodeMeta.height,
    };

    ConfigMeta configMeta;
    flowgraph->metadata().get("config", configMeta, blockName);
    block.configCollapsed = configMeta.collapsed;
    block.configDetached = configMeta.detached;
    block.configAdvanced = configMeta.advanced;

    buildInputs(block, blockData);
    buildOutputs(block, blockData);

    if (blockState != Block::State::Creating) {
        block.metrics = BuildFlowgraphMetrics(nodeViewId, blockData);
        buildConfigFields(block, flowgraphId, blockName, nodeViewId, blockData);
        if (context.state.debug.timingEnabled) {
            buildTiming(block, blockData, timing);
        }
        surfaces.buildSurfaces(block, flowgraph, flowgraphId, blockName, nodeViewId, blockData);
    }

    return block;
}

}  // namespace Jetstream
