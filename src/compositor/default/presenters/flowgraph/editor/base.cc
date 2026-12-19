#include "base.hh"

namespace Jetstream {

FlowgraphEditorPresenter::FlowgraphEditorPresenter(const PresenterContext& context)
    : context(context), node(context) {}

FlowgraphEditor::Config FlowgraphEditorPresenter::build(const std::string& flowgraphId,
                                                        const std::shared_ptr<Flowgraph>& flowgraph) const {
    const auto enqueue = context.callbacks.enqueueMail;
    FlowgraphEditor::Config config{
        .id = flowgraphId,
        .debugTimingEnabled = context.state.debug.timingEnabled,
        .onBuildBlockOptions = [catalog = catalog]() {
            return catalog.buildBlockCatalog();
        },
        .onCreateBlock =
            [enqueue, flowgraphId](const std::string& moduleId,
                                   std::optional<Extent2D<F32>> gridPosition,
                                   DeviceType device,
                                   RuntimeType runtime,
                                   ProviderType provider) {
                enqueue(MailCreateBlock{flowgraphId, moduleId, gridPosition,
                                        device, runtime, provider});
        },
        .onCopyBlocks = [enqueue, flowgraphId](const std::vector<std::string>& blockNames) {
            enqueue(MailCopyBlock{.flowgraph = flowgraphId, .blockIds = blockNames});
        },
        .onCutBlocks = [enqueue, flowgraphId](const std::vector<std::string>& blockNames) {
            enqueue(MailCopyBlock{.flowgraph = flowgraphId, .blockIds = blockNames, .cut = true});
        },
        .onPasteBlock =
            [enqueue, flowgraphId](std::optional<Extent2D<F32>> gridPosition) {
                enqueue(MailPasteBlock{flowgraphId, gridPosition});
        },
        .onDropFiles = [enqueue, flowgraphId](const std::vector<std::string>& paths, Extent2D<F32> gridPosition) {
            enqueue(MailDropFlowgraphFiles{.paths = paths, .flowgraph = flowgraphId, .gridPosition = gridPosition});
        },
        .onDuplicateBlocks = [enqueue, flowgraphId](const std::vector<std::string>& blockNames) {
            enqueue(MailDuplicateBlock{.flowgraph = flowgraphId, .blockIds = blockNames});
        },
        .onSelectBlocks = [enqueue, flowgraphId](const std::vector<std::string>& blockNames) {
            enqueue(MailSelectBlocks{.flowgraph = flowgraphId, .blockIds = blockNames});
        },
        .onRenameBlock = [enqueue, flowgraphId](const std::string& blockName) {
            enqueue(MailOpenRenameBlock{flowgraphId, blockName});
        },
        .onReloadBlock = [enqueue, flowgraphId](const std::string& blockName) {
            enqueue(MailReloadBlock{flowgraphId, blockName});
        },
        .onToggleBlockFrozen = [enqueue, flowgraphId](const std::vector<std::string>& blockNames) {
            enqueue(MailToggleBlockFrozen{flowgraphId, blockNames});
        },
        .onDeleteBlocks = [enqueue, flowgraphId](const std::vector<std::string>& blockNames) {
            enqueue(MailDeleteBlock{flowgraphId, blockNames});
        },
        .onOpenDocumentation = [enqueue, flowgraphId](const std::string& blockName) {
            enqueue(MailOpenDocumentation{flowgraphId, blockName});
        },
        .onChangeBlockDevice = [enqueue, flowgraphId](const std::string& blockName,
                                                      DeviceType device,
                                                      RuntimeType runtime,
                                                      ProviderType provider) {
            enqueue(MailChangeBlockDevice{flowgraphId, blockName, device,
                                          runtime, provider});
        },
        .onConnectBlock = [enqueue, flowgraphId](const std::string& blockName,
                                                 const std::string& inputPort,
                                                 const std::string& sourceBlock,
                                                 const std::string& sourcePort) {
            enqueue(MailConnectBlock{flowgraphId, blockName, inputPort,
                                     sourceBlock, sourcePort});
        },
        .onDisconnectBlock = [enqueue, flowgraphId](const std::string& blockName,
                                                    const std::string& inputPort) {
            enqueue(MailDisconnectBlock{flowgraphId, blockName, inputPort});
        },
        .onReconfigureBlock = [enqueue, flowgraphId](const std::string& blockName,
                                                     Parser::Map blockConfig,
                                                     const bool silent,
                                                     Sakura::Callback<void(Result)> onComplete) {
            enqueue(MailReconfigureBlock{flowgraphId, blockName,
                                         std::move(blockConfig), silent,
                                         std::move(onComplete)});
        },
        .onInvokeBlockAction = [enqueue, flowgraphId](const std::string& blockName,
                                                      std::string action,
                                                      Parser::Map args,
                                                      Sakura::Callback<void(Result)> onComplete) {
            enqueue(MailInvokeBlockAction{flowgraphId, blockName,
                                          std::move(action), std::move(args),
                                          std::move(onComplete)});
        },
        .onConfigError =
            [enqueue](const Result result, const std::string& message) {
                enqueue(MailNotifyResult{.result = result, .message = message});
        },
        .onBrowseConfigPath = [enqueue](bool save,
                                        std::vector<std::string> extensions,
                                        Sakura::Callback<void(std::string)> onSelect) {
            enqueue(MailBrowseConfigPath{
                .path = "",
                .save = save,
                .extensions = std::move(extensions),
                .onSelect = std::move(onSelect),
            });
        },
        .onOpenUrl = [enqueue](const std::string& url) {
            enqueue(MailOpenUrl{.url = url, .notifyResult = true});
        },
        .onNodeLayout = [enqueue, flowgraphId](const std::string& blockName,
                                               F32 x,
                                               F32 y,
                                               F32 width,
                                               F32 height,
                                               std::optional<FlowgraphNode::Layout> base) {
            std::optional<NodeMeta> saved;
            if (base.has_value()) {
                saved = NodeMeta{base->x, base->y, base->width, base->height};
            }
            enqueue(MailSetNodeMeta{
                flowgraphId, blockName, NodeMeta{x, y, width, height}, saved});
        },
        .onNodeConfigCollapse = [enqueue, flowgraphId](const std::string& blockName,
                                                       bool collapsed) {
            enqueue(MailSetConfigCollapsed{
                flowgraphId, blockName, collapsed});
        },
        .onNodeConfigDetach = [enqueue, flowgraphId](const std::string& blockName,
                                                     bool detached) {
            enqueue(MailSetConfigDetached{
                flowgraphId, blockName, detached});
        },
        .onNodeConfigAdvanced = [enqueue, flowgraphId](const std::string& blockName,
                                                       bool advanced) {
            enqueue(MailSetConfigAdvanced{
                flowgraphId, blockName, advanced});
        },
        .onReportBlockProblem = [enqueue, flowgraphId](const std::string& blockName) {
            enqueue(MailReportBlockProblem{
                .flowgraph = flowgraphId,
                .block = blockName,
            });
        },
    };

    if (const auto selection = context.state.flowgraph.selections.find(flowgraphId);
        selection != context.state.flowgraph.selections.end()) {
        config.selectionRequest = selection->second.requests;
        config.selection = selection->second.blocks;
    }

    const auto& agent = context.state.agent;
    EditorMeta editor;
    if (flowgraph->metadata().tryGet("editor", editor)) {
        config.view = Sakura::NodeEditor::View{.pan = {editor.x, editor.y}, .zoom = editor.zoom};
    }
    config.onViewChange = [enqueue, flowgraphId](Sakura::NodeEditor::View view) {
        enqueue(MailSetEditorMeta{.flowgraph = flowgraphId, .meta = {view.pan.x, view.pan.y, view.zoom}});
    };
    config.onNodesArranged = [enqueue, flowgraphId]() {
        enqueue(MailRecordFlowgraphLayout{.flowgraph = flowgraphId});
    };
    config.onUndo = [enqueue, flowgraphId]() {
        enqueue(MailUndoFlowgraph{.flowgraph = flowgraphId});
    };
    config.onRedo = [enqueue, flowgraphId]() {
        enqueue(MailRedoFlowgraph{.flowgraph = flowgraphId});
    };
    if (const auto history = context.state.flowgraph.history.find(flowgraphId);
        history != context.state.flowgraph.history.end()) {
        config.canUndo = history->second.canUndo();
        config.canRedo = history->second.canRedo();
    }
    config.measure = agent.chat.conversation.streaming || agent.voice.phase != Agent::Session::Phase::Idle ||
                     !agent.mcp.url.empty();
    config.paused = flowgraph->paused();
    config.onTogglePause = [enqueue, flowgraphId, paused = config.paused]() {
        enqueue(MailSetFlowgraphPaused{.flowgraph = flowgraphId, .paused = !paused});
    };
    config.onSave = [enqueue, flowgraphId]() {
        enqueue(MailSaveFlowgraph{.flowgraph = flowgraphId});
    };
    config.onToggleEnvironment = [enqueue, flowgraphId,
                                  open = context.state.flowgraph.environment.contains(flowgraphId)]() {
        enqueue(MailSetFlowgraphEnvironmentVisible{.flowgraph = flowgraphId, .value = !open});
    };
    config.onInfo = [enqueue, flowgraphId]() {
        enqueue(MailOpenModal{.content = ModalContent::FlowgraphInfo, .flowgraph = flowgraphId});
    };

    const auto blocks = context.state.flowgraph.blocks.find(flowgraphId);
    if (blocks == context.state.flowgraph.blocks.end()) {
        return config;
    }

    FlowgraphTimingSummary timing;
    if (context.state.debug.timingEnabled) {
        for (const auto& [blockName, blockData] : blocks->second) {
            FlowgraphNodePresenter::AddTimingSummary(timing, blockName, blockData);
        }
    }
    for (const auto& [blockName, blockData] : blocks->second) {
        config.graph.push_back(node.build(flowgraphId, flowgraph, blockName, blockData, timing));
    }

    return config;
}

}  // namespace Jetstream
