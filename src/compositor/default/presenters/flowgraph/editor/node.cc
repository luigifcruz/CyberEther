#include "node.hh"

namespace Jetstream {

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

FlowgraphNode::BlockData FlowgraphNodePresenter::build(const std::string& flowgraphId,
                                                       const std::shared_ptr<Flowgraph>& flowgraph,
                                                       const std::string& blockName,
                                                       const Flowgraph::View::BlockData& blockData) const {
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
        block.metrics = BuildFlowgraphMetrics(nodeViewId, blockData, flowgraph->paused());
        buildConfigFields(block, flowgraphId, blockName, nodeViewId, blockData);
        surfaces.buildSurfaces(block, flowgraph, flowgraphId, blockName, nodeViewId, blockData);
    }

    return block;
}

}  // namespace Jetstream
