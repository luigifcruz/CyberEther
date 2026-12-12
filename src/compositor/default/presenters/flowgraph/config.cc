#include "config.hh"

#include "jetstream/render/sakura/toast.hh"

#include <algorithm>
#include <optional>

namespace Jetstream {

namespace {

bool StreamReadout(const std::string& name) {
    return name == "bufferFill" || name == "bufferLoss" || name == "throughput" || name == "sweepSpeed";
}

}  // namespace

std::vector<FlowgraphMetricConfig> BuildFlowgraphMetrics(
    const std::string& viewId, const Flowgraph::View::BlockData& block) {
    const auto publishes = [&](const char* name) {
        return std::any_of(block.metrics.begin(), block.metrics.end(), [&](const auto& metric) {
            return metric.name == name && Parser::Get<std::string>(metric.format, "visibility") != "internal";
        });
    };
    const bool streaming = publishes("bufferFill") && publishes("bufferLoss");

    std::vector<FlowgraphMetricConfig> metrics;
    std::optional<U64> stream;
    for (const auto& metric : block.metrics) {
        if (Parser::Get<std::string>(metric.format, "visibility") == "internal") {
            continue;
        }

        FlowgraphMetricConfig entry{
            .id = jst::fmt::format("{}:metric:{}", viewId, metric.name),
            .name = metric.name,
            .label = metric.label,
            .help = metric.help,
            .format = metric.format,
            .value = metric.value,
        };
        if (!streaming || !StreamReadout(metric.name)) {
            metrics.push_back(std::move(entry));
            continue;
        }
        if (!stream) {
            stream = metrics.size();
            metrics.push_back({
                .id = jst::fmt::format("{}:metric:stream", viewId),
                .format = {{"type", std::string("stream")}},
            });
        }
        metrics[*stream].members.push_back(std::move(entry));
    }
    return metrics;
}

std::vector<FlowgraphConfigFieldConfig> BuildFlowgraphConfigFields(
    const std::string& viewId, const Flowgraph::View::BlockData& block) {
    std::vector<FlowgraphConfigFieldConfig> fields;
    fields.reserve(block.interfaceConfigs.size());
    for (const auto& entry : block.interfaceConfigs) {
        FlowgraphConfigFieldConfig field{
            .id = jst::fmt::format("{}:config:{}", viewId, entry.name),
            .name = entry.name,
            .label = entry.label.empty() ? entry.name : entry.label,
            .help = entry.help,
            .format = entry.format,
            .values = block.config,
        };
        const auto type = Parser::Get<std::string>(entry.format, "type");
        if (type == "python" || type == "python-console" || type == "samurai") {
            const auto diagnosticType = type == "samurai" ? "samurai-diagnostic" : "python-diagnostic";
            for (const auto& metric : block.metrics) {
                if (Parser::Get<std::string>(metric.format, "type") != diagnosticType ||
                    Parser::Get<std::string>(metric.format, "visibility") != "internal") {
                    continue;
                }
                if (const auto* diagnostic = std::any_cast<Runtime::Context::Diagnostic>(&metric.value)) {
                    field.status = Sakura::CleanUserMessage(diagnostic->status);
                    field.statusTone = diagnostic->healthy ? Sakura::StatusTone::Success
                                                          : Sakura::StatusTone::Error;
                    if (!diagnostic->healthy && diagnostic->line.value_or(0) > 0) {
                        const U64 line = *diagnostic->line;
                        field.errorLine = line - 1;
                        field.status = diagnostic->column.value_or(0) > 0
                                           ? jst::fmt::format("Line {}:{}: {}", line, *diagnostic->column, field.status)
                                           : jst::fmt::format("Line {}: {}", line, field.status);
                    }
                    field.consoleOutput = diagnostic->console;
                    field.consoleVisible = !field.consoleOutput.empty();
                }
                break;
            }
            if (field.status.empty() && !block.diagnostic.empty()) {
                field.status = "Not running.";
                field.statusTone = Sakura::StatusTone::Error;
                field.consoleOutput = {block.diagnostic};
                field.consoleVisible = true;
            }
        } else if (type == "playback" || type == "recording" || type == "audio" || type == "squelch") {
            const std::string stateType = type + "-state";
            for (const auto& metric : block.metrics) {
                if (Parser::Get<std::string>(metric.format, "type") != stateType ||
                    Parser::Get<std::string>(metric.format, "visibility") != "internal") {
                    continue;
                }
                if (const auto* state = std::any_cast<Parser::Map>(&metric.value)) {
                    field.liveState = *state;
                }
                break;
            }
        }
        fields.push_back(std::move(field));
    }
    return fields;
}

void ApplyLiveMarkdown(std::vector<FlowgraphConfigFieldConfig>& fields,
                       const DefaultCompositorState::FlowgraphState& flowgraphs,
                       const std::string& flowgraphId,
                       const std::string& blockName) {
    for (auto& field : fields) {
        if (Parser::Get<std::string>(field.format, "type") != "markdown") {
            continue;
        }
        const auto preview = flowgraphs.liveMarkdown.find(
            DefaultCompositorState::FlowgraphState::FieldKey(flowgraphId, blockName, field.name));
        if (preview != flowgraphs.liveMarkdown.end()) {
            field.preview = preview->second;
        }
    }
}

void ApplyConfigDrafts(std::vector<FlowgraphConfigFieldConfig>& fields,
                       const Sakura::Callback<void(Mail&&)>& enqueue,
                       const DefaultCompositorState::FlowgraphState& flowgraphs,
                       const std::string& flowgraphId,
                       const std::string& blockName) {
    for (auto& field : fields) {
        const auto type = Parser::Get<std::string>(field.format, "type");
        if (type != "python" && type != "samurai" && type != "multiline" && type != "markdown") {
            continue;
        }
        const auto draft = flowgraphs.configDrafts.find(
            DefaultCompositorState::FlowgraphState::FieldKey(flowgraphId, blockName, field.name));
        if (draft != flowgraphs.configDrafts.end()) {
            std::string committed;
            if (Parser::Deserialize(field.values, field.name, committed) == Result::SUCCESS &&
                committed == draft->second.base) {
                field.draft = draft->second.text;
            }
        }
        field.onDraft = [enqueue, flowgraphId, blockName, name = field.name](std::optional<std::string> text,
                                                                              std::string base) {
            enqueue(MailSetConfigDraft{
                .flowgraph = flowgraphId,
                .block = blockName,
                .field = name,
                .base = std::move(base),
                .text = std::move(text),
            });
        };
    }
}

std::vector<FlowgraphConfigFieldConfig> BuildFlowgraphDetachedConfigFields(
    const Sakura::Callback<void(Mail&&)>& enqueue,
    const DefaultCompositorState::FlowgraphState& flowgraphs,
    const std::string& flowgraphId,
    const std::string& blockName,
    const std::string& viewId,
    const Flowgraph::View::BlockData& block) {
    auto fields = BuildFlowgraphConfigFields(viewId, block);
    ApplyLiveMarkdown(fields, flowgraphs, flowgraphId, blockName);
    ApplyConfigDrafts(fields, enqueue, flowgraphs, flowgraphId, blockName);
    for (auto& field : fields) {
        field.onApply = [enqueue, flowgraphId, blockName](Parser::Map patch,
                                                          const bool silent,
                                                          Sakura::Callback<void(Result)> onComplete) {
            enqueue(MailReconfigureBlock{flowgraphId,
                                         blockName,
                                         std::move(patch),
                                         silent,
                                         std::move(onComplete)});
        };
        field.onInvoke = [enqueue, flowgraphId, blockName](std::string action,
                                                           Parser::Map args,
                                                           Sakura::Callback<void(Result)> onComplete) {
            enqueue(MailInvokeBlockAction{flowgraphId,
                                          blockName,
                                          std::move(action),
                                          std::move(args),
                                          std::move(onComplete)});
        };
        field.onError = [enqueue](const Result result, const std::string& message) {
            enqueue(MailNotifyResult{.result = result, .message = message});
        };
        field.onBrowsePath = [enqueue](const bool save,
                                       std::vector<std::string> extensions,
                                       Sakura::Callback<void(std::string)> onSelect) {
            enqueue(MailBrowseConfigPath{
                .path = "",
                .save = save,
                .extensions = std::move(extensions),
                .onSelect = std::move(onSelect),
            });
        };
        field.onOpenUrl = [enqueue](const std::string& url) {
            enqueue(MailOpenUrl{.url = url, .notifyResult = true});
        };
    }
    return fields;
}

}  // namespace Jetstream
