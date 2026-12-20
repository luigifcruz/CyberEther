#include <mutex>
#include <unordered_set>
#include <utility>

#include <jetstream/detail/flowgraph_impl.hh>
#include <jetstream/render/base/window.hh>

namespace Jetstream {

namespace {

thread_local std::unordered_set<const Block*> EvaluatingMetrics;

void FilterTransientTimings(U64 timingSession, std::vector<Flowgraph::View::MetricEntry>& metrics) {
    std::erase_if(metrics, [timingSession](const auto& metric) {
        return metric.timingSession && metric.timingSession != timingSession;
    });
}

void CopyMetricEntries(const std::shared_ptr<Block>& block,
                       U64 timingSession,
                       std::vector<Flowgraph::View::MetricEntry>& target) {
    target.clear();

    const auto& interface = block->interface();
    if (!interface || !EvaluatingMetrics.insert(block.get()).second) {
        return;
    }

    struct EvaluationGuard {
        const Block* block;
        ~EvaluationGuard() { EvaluatingMetrics.erase(block); }
    } guard{block.get()};

    const auto& source = interface->metrics();
    target.reserve(source.size());
    for (const auto& [name, entry] : source) {
        const bool timing = name.starts_with("runtime:") && Parser::Get<std::string>(entry.format, "type") == "timing";
        if (timing && !timingSession) {
            continue;
        }
        std::any value;
        if (entry.metric) {
            value = entry.metric();
        }

        target.push_back({
            .name = name,
            .label = entry.label,
            .format = entry.format,
            .help = entry.help,
            .value = std::move(value),
            .timingSession = timing ? timingSession : 0,
        });
    }
}

}  // namespace

Flowgraph::View::View(const std::shared_ptr<Flowgraph::Impl>& impl) : impl(impl) {}

bool Flowgraph::View::canCapture() const {
    const auto graph = impl.lock();
    return graph && graph->render && graph->render->supportsCapture();
}

Result Flowgraph::View::capture(const std::shared_ptr<const Render::Texture>& texture,
                              Extent2D<U64>& size, std::vector<U8>& pixels) const {
    const auto graph = impl.lock();
    if (!graph || !graph->render) {
        return Result::ERROR;
    }
    return graph->render->capture(texture, size, pixels);
}

bool Flowgraph::View::has(const std::string& block) const {
    const auto graph = impl.lock();
    if (!graph) {
        return false;
    }

    std::lock_guard<std::recursive_mutex> lock(graph->blockMutex);
    return graph->blocks.contains(block) || graph->transientBlocks.contains(block);
}

bool Flowgraph::View::empty() const {
    const auto graph = impl.lock();
    if (!graph) {
        return true;
    }

    std::lock_guard<std::recursive_mutex> lock(graph->blockMutex);
    return graph->blocks.empty() && graph->transientBlocks.empty();
}

U64 Flowgraph::View::size() const {
    const auto graph = impl.lock();
    if (!graph) {
        return 0;
    }

    std::lock_guard<std::recursive_mutex> lock(graph->blockMutex);
    return graph->blocks.size() + graph->transientBlocks.size();
}

Result Flowgraph::View::keys(std::vector<std::string>& keys) const {
    const auto graph = impl.lock();
    if (!graph) {
        JST_ERROR("[FLOWGRAPH] View is no longer attached to a flowgraph.");
        return Result::ERROR;
    }

    std::lock_guard<std::recursive_mutex> lock(graph->blockMutex);

    keys.clear();
    keys.reserve(graph->blockOrder.size());
    for (const auto& name : graph->blockOrder) {
        if (graph->blocks.contains(name) || graph->transientBlocks.contains(name)) {
            keys.push_back(name);
        }
    }

    return Result::SUCCESS;
}

Result Flowgraph::View::info(const std::string& block, BlockInfo& info) const {
    BlockData data;
    JST_CHECK(snapshot(block, data, false));

    info = data;
    return Result::SUCCESS;
}

Result Flowgraph::View::config(const std::string& block, Parser::Map& config) const {
    BlockData data;
    JST_CHECK(snapshot(block, data, false));

    config = std::move(data.config);
    return Result::SUCCESS;
}

Result Flowgraph::View::inputs(const std::string& block, TensorMap& inputs) const {
    BlockData data;
    JST_CHECK(snapshot(block, data, false));

    inputs = std::move(data.inputs);
    return Result::SUCCESS;
}

Result Flowgraph::View::outputs(const std::string& block, TensorMap& outputs) const {
    BlockData data;
    JST_CHECK(snapshot(block, data, false));

    outputs = std::move(data.outputs);
    return Result::SUCCESS;
}

Result Flowgraph::View::readTensor(const std::string& block,
                                   const std::string& port,
                                   const bool output,
                                   const std::function<Result(const TensorLink&)>& read) const {
    const auto graph = impl.lock();
    if (!graph || !read) {
        JST_ERROR("[FLOWGRAPH] View is no longer attached to a flowgraph.");
        return Result::ERROR;
    }

    std::unique_lock<std::recursive_mutex> mutationLock(graph->mutationMutex, std::try_to_lock);
    if (!mutationLock.owns_lock()) {
        return Result::TIMEOUT;
    }

    if (!graph->scheduler) {
        JST_ERROR("[FLOWGRAPH] Cannot read tensors before the flowgraph is created.");
        return Result::ERROR;
    }

    TensorLink link;
    {
        std::lock_guard<std::recursive_mutex> lock(graph->blockMutex);

        const auto entry = graph->blocks.find(block);
        if (entry == graph->blocks.end()) {
            return Result::ERROR;
        }

        const auto& links = output ? entry->second->outputs() : entry->second->inputs();
        const auto found = links.find(port);
        if (found != links.end()) {
            link = found->second;
        }
    }

    return graph->scheduler->read([&]() -> Result {
        return read(link);
    });
}

Result Flowgraph::View::interfaceInputs(const std::string& block,
                                        std::vector<InterfaceEntry>& inputs) const {
    BlockData data;
    JST_CHECK(snapshot(block, data, false));

    inputs = std::move(data.interfaceInputs);
    return Result::SUCCESS;
}

Result Flowgraph::View::interfaceOutputs(const std::string& block,
                                         std::vector<InterfaceEntry>& outputs) const {
    BlockData data;
    JST_CHECK(snapshot(block, data, false));

    outputs = std::move(data.interfaceOutputs);
    return Result::SUCCESS;
}

Result Flowgraph::View::interfaceConfigs(const std::string& block,
                                         std::vector<InterfaceEntry>& configs) const {
    BlockData data;
    JST_CHECK(snapshot(block, data, false));

    configs = std::move(data.interfaceConfigs);
    return Result::SUCCESS;
}

Result Flowgraph::View::metrics(const std::string& block, std::vector<MetricEntry>& metrics) const {
    const auto graph = impl.lock();
    if (!graph) {
        JST_ERROR("[FLOWGRAPH] View is no longer attached to a flowgraph.");
        return Result::ERROR;
    }

    std::lock_guard<std::recursive_mutex> lock(graph->blockMutex);

    if (!graph->blocks.contains(block)) {
        if (const auto found = graph->transientBlocks.find(block); found != graph->transientBlocks.end()) {
            metrics = found->second.metrics;
            FilterTransientTimings(graph->scheduler->timingSession(), metrics);
            return Result::SUCCESS;
        }

        JST_ERROR("[FLOWGRAPH] Block '{}' does not exist.", block);
        return Result::ERROR;
    }

    CopyMetricEntries(graph->blocks.at(block), graph->scheduler->timingSession(), metrics);
    return Result::SUCCESS;
}

Result Flowgraph::View::surfaces(const std::string& block,
                                 std::vector<std::shared_ptr<Module::Surface>>& surfaces) const {
    BlockData data;
    JST_CHECK(snapshot(block, data, false));

    surfaces = std::move(data.surfaces);
    return Result::SUCCESS;
}

Result Flowgraph::View::block(const std::string& block, BlockData& data) const {
    return snapshot(block, data, true);
}

Result Flowgraph::View::snapshot(const std::string& block,
                                 BlockData& data,
                                 const bool includeMetrics) const {
    const auto graph = impl.lock();
    if (!graph) {
        JST_ERROR("[FLOWGRAPH] View is no longer attached to a flowgraph.");
        return Result::ERROR;
    }

    std::lock_guard<std::recursive_mutex> lock(graph->blockMutex);

    if (!graph->blocks.contains(block)) {
        if (const auto found = graph->transientBlocks.find(block); found != graph->transientBlocks.end()) {
            data = found->second;
            FilterTransientTimings(graph->scheduler->timingSession(), data.metrics);
            return Result::SUCCESS;
        }

        JST_ERROR("[FLOWGRAPH] Block '{}' does not exist.", block);
        return Result::ERROR;
    }

    const auto& blockPtr = graph->blocks.at(block);
    data = {};
    data.name = block;
    data.type = blockPtr->config().type();
    data.title = blockPtr->config().title();
    data.summary = blockPtr->config().summary();
    data.description = blockPtr->config().description();
    data.device = blockPtr->device();
    data.runtime = blockPtr->runtime();
    data.provider = blockPtr->provider();
    data.state = blockPtr->state();
    data.frozen = blockPtr->frozen();
    data.nodeSize = blockPtr->config().nodeSize();
    data.diagnostic = blockPtr->diagnostic();
    data.inputs = blockPtr->inputs();
    data.outputs = blockPtr->outputs();
    data.surfaces = blockPtr->surfaces();
    JST_CHECK(blockPtr->config(data.config));
    data.notices = blockPtr->notices();

    const auto& interface = blockPtr->interface();
    if (interface) {
        auto copyInterfaceEntries = [](const Block::Interface::EntryList& source,
                                       std::vector<InterfaceEntry>& target) {
            target.clear();
            target.reserve(source.size());
            for (const auto& [name, entry] : source) {
                target.push_back({
                    .name = name,
                    .label = entry.label,
                    .format = entry.format,
                    .help = entry.help,
                });
            }
        };

        copyInterfaceEntries(interface->inputs(), data.interfaceInputs);
        copyInterfaceEntries(interface->outputs(), data.interfaceOutputs);
        copyInterfaceEntries(interface->configs(), data.interfaceConfigs);

        const auto& options = interface->options();
        if (!options.empty() && EvaluatingMetrics.insert(blockPtr.get()).second) {
            struct EvaluationGuard {
                const Block* block;
                ~EvaluationGuard() { EvaluatingMetrics.erase(block); }
            } guard{blockPtr.get()};

            for (const auto& [key, provider] : options) {
                for (auto& config : data.interfaceConfigs) {
                    if (config.name == key) {
                        config.format["options"] = provider();
                        break;
                    }
                }
            }
        }
    }

    if (includeMetrics) {
        CopyMetricEntries(blockPtr, graph->scheduler->timingSession(), data.metrics);
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream
