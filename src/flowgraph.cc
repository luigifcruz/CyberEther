#include "jetstream/flowgraph.hh"
#include "flowgraph_document.hh"
#include "jetstream/block_context.hh"
#include "jetstream/detail/block_impl.hh"
#include "jetstream/detail/block_interface_impl.hh"
#include "jetstream/detail/module_impl.hh"
#include "jetstream/detail/flowgraph_impl.hh"
#include "jetstream/logger.hh"
#include "jetstream/parser.hh"
#include "jetstream/platform.hh"
#include "jetstream/plugin.hh"
#include "jetstream/registry.hh"
#include "tools/text.hh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <ranges>
#include <regex>
#include <set>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

namespace Jetstream {

namespace {

struct BlockState {
    std::string name;
    std::string type;
    DeviceType device;
    RuntimeType runtime;
    ProviderType provider;
    Block::State state = Block::State::None;
    bool frozen = false;
    Parser::Map config;
    Parser::Map notices;
    TensorMap inputs;
};

using OutputLookup = std::unordered_map<U64, BlockEndpoint>;

OutputLookup BuildOutputLookup(const std::vector<std::string>& blockNames,
                               const std::unordered_map<std::string, std::shared_ptr<Block>>& blocks) {
    OutputLookup lookup;

    for (const auto& name : blockNames) {
        const auto& block = blocks.at(name);
        for (const auto& [port, link] : block->outputs()) {
            const U64 tensorId = link.tensor.id();

            if (tensorId == 0) {
                continue;
            }

            lookup[tensorId] = {name, port};
        }
    }

    return lookup;
}

void CopyRequestedInputs(const TensorMap& source,
                         const OutputLookup& outputLookup,
                         TensorMap& target) {
    for (const auto& [slot, link] : source) {
        std::string block;
        std::string port;

        if (link.external.has_value()) {
            block = link.external->block;
            port = link.external->port;
        } else {
            const U64 tensorId = link.tensor.id();
            if (tensorId != 0 && outputLookup.contains(tensorId)) {
                block = outputLookup.at(tensorId).block;
                port = outputLookup.at(tensorId).port;
            }
        }

        if (block.empty()) {
            continue;
        }

        target[slot].requested(block, port);
    }
}

Result CaptureBlockState(const std::shared_ptr<Block>& block,
                         const OutputLookup& outputLookup,
                         BlockState& state) {
    state.name = block->name();
    state.type = block->config().type();
    state.device = block->device();
    state.runtime = block->runtime();
    state.provider = block->provider();
    state.state = block->state();
    state.frozen = block->frozen();

    const auto result = block->config().serialize(state.config);
    if (result != Result::SUCCESS && result != Result::RELOAD) {
        return result;
    }
    state.notices = block->notices();

    CopyRequestedInputs(block->inputs(), outputLookup, state.inputs);
    return Result::SUCCESS;
}

Result CaptureAffectedBlockStates(const Flowgraph::Impl& impl,
                                  const std::string& name,
                                  std::vector<BlockState>& states) {
    const auto outputLookup = BuildOutputLookup(impl.blockOrder, impl.blocks);
    const auto downstream = impl.collectDownstream(name);

    states.clear();
    states.reserve(downstream.size() + 1);

    BlockState target;
    JST_CHECK(CaptureBlockState(impl.blocks.at(name), outputLookup, target));
    states.push_back(std::move(target));

    for (const auto& downstreamName : downstream) {
        BlockState state;
        JST_CHECK(CaptureBlockState(impl.blocks.at(downstreamName), outputLookup, state));
        states.push_back(std::move(state));
    }

    return Result::SUCCESS;
}

bool ReconstructionStepSucceeded(const Result result, const bool allowIncomplete = false) {
    return result == Result::SUCCESS || result == Result::RELOAD ||
           (allowIncomplete && result == Result::INCOMPLETE);
}

Result ReconstructBlocks(Flowgraph& flowgraph,
                         const std::shared_ptr<Flowgraph::Impl>& impl,
                         const std::vector<BlockState>& previousStates,
                         const std::vector<BlockState>& nextStates,
                         const bool restorePreviousJournal = false,
                         Flowgraph::Impl::ModuleNotificationStates* pendingStates = nullptr) {
    std::vector<std::string> previousOrder;
    std::unordered_map<std::string, std::vector<std::string>> previousEdges;
    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        previousOrder = impl->blockOrder;
        previousEdges = impl->edges;
    }

    std::unordered_set<std::string> destroyedPrevious;
    std::vector<std::string> createdNext;

    const auto create = [&](const BlockState& state, bool transferState = false) {
        {
            auto states = pendingStates ? pendingStates->extract(state.name)
                                        : Flowgraph::Impl::ModuleNotificationStates::node_type{};
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
            impl->blockNotices[state.name] = state.notices;
            if (transferState && states) {
                impl->moduleNotificationStates.insert(std::move(states));
            }
        }
        const auto result = flowgraph.blockCreate(state.name, state.type, state.config, state.inputs,
                                                  state.device, state.runtime, state.provider, state.frozen);
        Flowgraph::Impl::ModuleNotificationStates::node_type unclaimed;
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        impl->blockNotices.erase(state.name);
        unclaimed = impl->moduleNotificationStates.extract(state.name);
        return result;
    };

    const auto destroy = [&](const std::string& name) {
        return flowgraph.blockDestroy(name, false);
    };

    const auto blockState = [&](const std::string& name) -> std::optional<Block::State> {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        const auto block = impl->blocks.find(name);
        if (block == impl->blocks.end()) {
            return std::nullopt;
        }
        return block->second->state();
    };

    const auto rollback = [&](const Result mutationResult, bool structureComplete = true) {
        bool lifecycleComplete = true;

        for (const auto& name : std::ranges::reverse_view(createdNext)) {
            auto result = destroy(name);
            if (!ReconstructionStepSucceeded(result)) {
                result = destroy(name);
                if (!ReconstructionStepSucceeded(result)) {
                    structureComplete = false;
                    JST_ERROR("[FLOWGRAPH] Failed to remove reconstructed block '{}' during rollback.",
                              name);
                }
            }
        }

        for (const auto& state : previousStates) {
            if (!destroyedPrevious.contains(state.name)) {
                continue;
            }

            const auto result = create(state);
            const auto restoredState = blockState(state.name);
            if (!ReconstructionStepSucceeded(result, true) || !restoredState.has_value()) {
                structureComplete = false;
                JST_ERROR("[FLOWGRAPH] Failed to restore block '{}' during rollback.", state.name);
            } else if (*restoredState != state.state) {
                lifecycleComplete = false;
                JST_ERROR("[FLOWGRAPH] Restored block '{}' changed lifecycle state during rollback.",
                          state.name);
            }
        }

        if (structureComplete) {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
            impl->blockOrder = previousOrder;
            impl->edges = previousEdges;
        }
        if (!structureComplete || !lifecycleComplete) {
            JST_ERROR("[FLOWGRAPH] Failed to completely roll back block reconstruction.");
        }

        return mutationResult;
    };

    for (const auto& state : std::ranges::reverse_view(previousStates)) {
        const auto result = destroy(state.name);
        if (!ReconstructionStepSucceeded(result)) {
            const auto currentState = blockState(state.name);
            const bool failedStatePresent = currentState.has_value();
            const bool failedStateRestored = state.state != Block::State::Errored &&
                                             currentState == state.state;

            if (!failedStateRestored) {
                const auto cleanupResult = failedStatePresent
                                               ? destroy(state.name)
                                               : Result::SUCCESS;
                if (ReconstructionStepSucceeded(cleanupResult)) {
                    destroyedPrevious.insert(state.name);
                } else {
                    JST_ERROR("[FLOWGRAPH] Failed to clean up block '{}' for rollback.",
                              state.name);
                }
                return rollback(result, ReconstructionStepSucceeded(cleanupResult));
            }

            return rollback(result);
        }
        destroyedPrevious.insert(state.name);
    }

    for (const auto& state : nextStates) {
        const auto result = create(state, state.name == nextStates.front().name);
        if (!ReconstructionStepSucceeded(result, true) || !blockState(state.name).has_value()) {
            if (ReconstructionStepSucceeded(result, true)) {
                JST_ERROR("[FLOWGRAPH] Reconstructed block '{}' was not published.", state.name);
                return rollback(Result::ERROR);
            }
            return rollback(result);
        }
        createdNext.push_back(state.name);
    }

    if (restorePreviousJournal) {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        impl->blockOrder = previousOrder;
        impl->edges = previousEdges;
    }

    return Result::SUCCESS;
}

Result MigrateFlowgraphVersion100To200(Parser::Map& root) {
    if (!root.contains("version") && root.contains("protocolVersion")) {
        const auto protocolVersion = root.at("protocolVersion");
        root["version"] = protocolVersion;
    }
    root.erase("protocolVersion");

    std::string version;
    JST_CHECK(Parser::Deserialize(root, "version", version));

    if (version != "1.0.0") {
        return Result::SUCCESS;
    }

    if (root.contains("graph") && root.at("graph").type() == typeid(Parser::Map)) {
        const auto& legacyGraph = std::any_cast<const Parser::Map&>(root.at("graph"));
        Parser::Sequence graph;
        graph.reserve(legacyGraph.size());

        for (const auto& [name, encodedBlock] : legacyGraph) {
            if (encodedBlock.type() != typeid(Parser::Map)) {
                JST_ERROR("[FLOWGRAPH] Block '{}' must serialize to a map.", name);
                return Result::ERROR;
            }

            Parser::Map block = std::any_cast<const Parser::Map&>(encodedBlock);

            block["name"] = name;
            graph.push_back(std::move(block));
        }

        root["graph"] = std::move(graph);
    }

    root["version"] = std::string("2");
    return Result::SUCCESS;
}

std::string TrimSoapyField(const std::string& text) {
    const auto first = text.find_first_not_of(" \t");
    if (first == std::string::npos) {
        return {};
    }
    return text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

std::string MigrateSoapySelection(const std::string& arguments) {
    static const std::map<std::string, std::string> NativeDrivers{
#ifdef JETSTREAM_LOADER_RTLSDR_AVAILABLE
        {"rtlsdr", "rtlsdr"},
#endif
#ifdef JETSTREAM_LOADER_AIRSPY_AVAILABLE
        {"airspy", "airspy"},
#endif
#ifdef JETSTREAM_LOADER_AIRSPYHF_AVAILABLE
        {"airspyhf", "airspyhf"},
#endif
#ifdef JETSTREAM_LOADER_HACKRF_AVAILABLE
        {"hackrf", "hackrf"},
#endif
#ifdef JETSTREAM_LOADER_LIMESUITE_AVAILABLE
        {"lime", "limesdr"},
#endif
#ifdef JETSTREAM_LOADER_BLADERF_AVAILABLE
        {"bladerf", "bladerf"},
#endif
#ifdef JETSTREAM_LOADER_PLUTOSDR_AVAILABLE
        {"plutosdr", "plutosdr"},
#endif
    };
    std::map<std::string, std::string> fields;
    std::size_t begin = 0;
    while (begin < arguments.size()) {
        const auto end = std::min(arguments.find(',', begin), arguments.size());
        const auto field = arguments.substr(begin, end - begin);
        if (const auto split = field.find('='); split != std::string::npos) {
            fields[TrimSoapyField(field.substr(0, split))] = TrimSoapyField(field.substr(split + 1));
        }
        begin = end + 1;
    }
    auto serial = fields["serial"];
    if (serial.empty() || serial.find_first_of(",=") != std::string::npos) {
        return {};
    }
    if (fields["driver"].empty()) {
        return {};
    }
    const auto native = NativeDrivers.find(fields["driver"]);
    const auto driver = native == NativeDrivers.end() ? std::string("soapy") : native->second;
    if (driver == "airspy" || driver == "airspyhf") {
        char* end = nullptr;
        const auto value = std::strtoull(serial.c_str(), &end, 16);
        if (end && *end == '\0') {
            serial = jst::fmt::format("{:016X}", value);
        }
    }
    return jst::fmt::format("driver={},serial={}", driver, serial);
}

Result MigrateSoapyBlocks(Parser::Map& root) {
    if (!root.contains("graph") || root.at("graph").type() != typeid(Parser::Sequence)) {
        return Result::SUCCESS;
    }
    auto& graph = std::any_cast<Parser::Sequence&>(root.at("graph"));
    for (auto& entry : graph) {
        if (entry.type() != typeid(Parser::Map)) {
            continue;
        }
        auto& block = std::any_cast<Parser::Map&>(entry);
        if (Parser::Get<std::string>(block, "module") != "soapy") {
            continue;
        }
        block["module"] = std::string("sdr");
        if (!block.contains("config")) {
            block["config"] = Parser::Map{};
        }
        if (block.at("config").type() != typeid(Parser::Map)) {
            continue;
        }
        auto& config = std::any_cast<Parser::Map&>(block.at("config"));
        const auto deviceString = Parser::Get<std::string>(config, "deviceString");
        config["deviceString"] = MigrateSoapySelection(deviceString);
        const auto migrated = Parser::Get<std::string>(config, "deviceString");
        if (!deviceString.empty() && migrated.empty()) {
            JST_WARN("[FLOWGRAPH] SoapySDR block '{}' has no driver and serial to match. Select its radio again.",
                     Parser::Get<std::string>(block, "name"));
        }
        const bool lime = migrated.starts_with("driver=limesdr,");
        if (!migrated.starts_with("driver=soapy,") && !lime) {
            config.erase("antenna");
        }
        if (lime && Parser::Get<std::string>(config, "antenna") == "NONE") {
            config.erase("antenna");
        }
        bool automaticGain = true;
        if (config.contains("automaticGain") &&
            Parser::Deserialize(config, "automaticGain", automaticGain) != Result::SUCCESS) {
            automaticGain = true;
        }
        F32 gain = 0.0f;
        if (!config.contains("manualGain") || Parser::Deserialize(config, "manualGain", gain) != Result::SUCCESS ||
            !std::isfinite(gain)) {
            gain = 0.0f;
        }
        const bool defaultGain = automaticGain && gain == 0.0f;
        if (defaultGain && lime) {
            config["manualGain"] = std::string("44");
        } else if (defaultGain) {
            config.erase("manualGain");
        } else if (lime) {
            config["manualGain"] = jst::fmt::format("{}", std::clamp(gain + 12.0f, 0.0f, 73.0f));
        } else {
            config["manualGain"] = jst::fmt::format("{}", gain);
        }
        if (config.contains("streamString")) {
            auto streamString = config.at("streamString");
            config.erase("streamString");
            config["driverArguments"] = std::move(streamString);
        }
        if (const auto modulePath = Parser::Get<std::string>(config, "modulePath"); !modulePath.empty()) {
            JST_WARN("[FLOWGRAPH] SoapySDR block '{}' loaded the SoapySDR module '{}'. Add its folder to "
                     "SOAPY_SDR_PLUGIN_PATH to keep using it.", Parser::Get<std::string>(block, "name"), modulePath);
        }
        config.erase("modulePath");
        JST_INFO("[FLOWGRAPH] Loaded SoapySDR block '{}' as an SDR block.",
                 Parser::Get<std::string>(block, "name"));
    }
    return Result::SUCCESS;
}

Result MigrateDuplicateBlocks(Parser::Map& root) {
    if (!root.contains("graph") || root.at("graph").type() != typeid(Parser::Sequence)) {
        return Result::SUCCESS;
    }
    auto& graph = std::any_cast<Parser::Sequence&>(root.at("graph"));
    for (auto& entry : graph) {
        if (entry.type() != typeid(Parser::Map)) {
            continue;
        }
        auto& block = std::any_cast<Parser::Map&>(entry);
        if (Parser::Get<std::string>(block, "module") != "duplicate" || !block.contains("config") ||
            block.at("config").type() != typeid(Parser::Map)) {
            continue;
        }
        auto& config = std::any_cast<Parser::Map&>(block.at("config"));
        if (!config.contains("hostAccessible")) {
            continue;
        }
        bool hostAccessible = true;
        if (Parser::Deserialize(config, "hostAccessible", hostAccessible) != Result::SUCCESS) {
            hostAccessible = true;
        }
        if (!config.contains("residency")) {
            config["residency"] = std::string(hostAccessible ? "host" : "device");
        }
        config.erase("hostAccessible");
    }
    return Result::SUCCESS;
}

}  // namespace

Result FlowgraphDocument::decode(const Parser::Map& root) {
    JST_CHECK(deserialize(root));

    Parser::Map known;
    JST_CHECK(serialize(known));

    extra.clear();
    for (const auto& entry : root) {
        if (!known.contains(entry.key)) {
            extra[entry.key] = entry.value;
        }
    }

    return Result::SUCCESS;
}

Result FlowgraphDocument::encode(std::string& yaml) const {
    Parser::Map root;
    JST_CHECK(serialize(root));

    for (const auto& entry : extra) {
        if (!root.contains(entry.key)) {
            root[entry.key] = entry.value;
        }
    }

    std::string text;
    JST_CHECK(Parser::YamlEncode(root, text));

    yaml = "---\n" + text;

    return Result::SUCCESS;
}

std::optional<Parser::Map> FlowgraphDocument::CompactMeta(const Parser::Map& meta) {
    Parser::Map compact;

    for (const auto& entry : meta) {
        if (entry.value.type() != typeid(Parser::Map)) {
            continue;
        }

        const auto& value = std::any_cast<const Parser::Map&>(entry.value);
        if (!value.empty()) {
            compact[entry.key] = value;
        }
    }

    if (compact.empty()) {
        return std::nullopt;
    }

    return compact;
}

std::string FlowgraphDocument::Reference(const BlockEndpoint& endpoint) {
    return jst::fmt::format("${{graph.{}.output.{}}}", endpoint.block, endpoint.port);
}

std::optional<BlockEndpoint> FlowgraphDocument::ParseReference(const std::string& value) {
    static const std::regex pattern(R"(\$\{graph\.([^.]+)\.output\.([^.]+)\})");
    std::smatch matches;
    if (!std::regex_match(value, matches, pattern) || matches.size() != 3) {
        return std::nullopt;
    }

    return BlockEndpoint{matches[1].str(), matches[2].str()};
}

Result Flowgraph::Impl::resolveInputs(const TensorMap& requested, TensorMap& resolved) const {
    Result result = Result::SUCCESS;

    for (const auto& [slot, link] : requested) {
        if (!link.external.has_value()) {
            JST_ERROR("[FLOWGRAPH] Input '{}' has no external block reference.", slot);
            return Result::ERROR;
        }

        const auto& ext = link.external.value();

        if (!blocks.contains(ext.block)) {
            JST_ERROR("[FLOWGRAPH] Block '{}' does not exist.", ext.block);
            return Result::ERROR;
        }

        const auto& producer = blocks.at(ext.block);
        if (producer->state() != Block::State::Created || producer->frozen()) {
            resolved[slot].requested(ext.block, ext.port);
            result = Result::INCOMPLETE;
            continue;
        }

        const auto& outputs = producer->outputs();

        if (!outputs.contains(ext.port)) {
            JST_WARN("[FLOWGRAPH] Block '{}' has no output '{}' to satisfy connection '{}'.", ext.block,
                                                                                              ext.port,
                                                                                              slot);
            resolved.emplace(slot, link);
            result = Result::INCOMPLETE;
            continue;
        }

        resolved.emplace(slot, outputs.at(ext.port));
    }

    return result;
}

std::vector<std::string> Flowgraph::Impl::collectDownstream(const std::string& name) const {
    std::queue<std::string> queue;
    std::unordered_set<std::string> visited;

    if (edges.contains(name)) {
        for (const auto& dep : edges.at(name)) {
            queue.push(dep);
        }
    }

    while (!queue.empty()) {
        auto current = queue.front();
        queue.pop();

        if (visited.contains(current)) {
            continue;
        }

        visited.insert(current);

        if (edges.contains(current)) {
            for (const auto& dep : edges.at(current)) {
                if (!visited.contains(dep)) {
                    queue.push(dep);
                }
            }
        }
    }

    std::vector<std::string> result;
    result.reserve(visited.size());
    for (const auto& block : blockOrder) {
        if (visited.contains(block)) {
            result.push_back(block);
        }
    }

    return result;
}

std::optional<std::string> Flowgraph::Impl::frozenUpstream(const TensorMap& inputs) const {
    std::queue<std::string> queue;
    std::unordered_set<std::string> visited;

    for (const auto& [_, link] : inputs) {
        if (link.external.has_value()) {
            queue.push(link.external->block);
        }
    }

    while (!queue.empty()) {
        const auto current = queue.front();
        queue.pop();

        const auto block = blocks.find(current);
        if (!visited.insert(current).second || block == blocks.end()) {
            continue;
        }
        if (block->second->frozen()) {
            return current;
        }

        for (const auto& [_, link] : block->second->inputs()) {
            if (link.external.has_value()) {
                queue.push(link.external->block);
            }
        }
    }

    return std::nullopt;
}

Flowgraph::Flowgraph() {
    impl = std::make_shared<Impl>();
    impl->metadata = std::make_unique<Metadata>(impl);
    impl->environment = std::make_shared<Environment>(impl);
    impl->view = std::make_shared<View>(impl);
}

Flowgraph::~Flowgraph() {
    impl.reset();
}

Result Flowgraph::create(const Config& config,
                         const std::shared_ptr<Instance>& instance,
                         const std::shared_ptr<Render::Window>& render,
                         const std::shared_ptr<Compositor>& compositor) {
    JST_INFO("[FLOWGRAPH] Creating flowgraph.");
    JST_ASSERT(!impl->created.load(), "[FLOWGRAPH] Flowgraph already created.");

    // Set implementation variables.

    impl->instance = instance;
    impl->render = render;
    impl->compositor = compositor;

    // Build Scheduler.

    impl->scheduler = std::make_shared<Scheduler>(config.scheduler);

    // Create Scheduler.

    JST_CHECK(impl->scheduler->create(impl->instance));

    impl->created.store(true);
    return Result::SUCCESS;
}

Result Flowgraph::destroy() {
    JST_INFO("[FLOWGRAPH] Destroying flowgraph.");
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    std::vector<std::string> blockNames;
    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        if (!impl->blocks.empty()) {
            JST_WARN("[FLOWGRAPH] Flowgraph still has {} blocks for destruction.", impl->blocks.size());

            // Destroy blocks in reverse order of creation.

            blockNames.reserve(impl->blocks.size());
            for (const auto& name : std::ranges::reverse_view(impl->blockOrder)) {
                if (impl->blocks.contains(name)) {
                    blockNames.push_back(name);
                }
            }
        }
    }

    for (const auto& name : blockNames) {
        JST_CHECK(blockDestroy(name, false));
    }

    if (impl->scheduler) {
        JST_CHECK(impl->scheduler->stop());
        JST_CHECK(impl->scheduler->destroy());
    }

    {
        std::unique_lock metadataLock(impl->metadataMutex);
        impl->path.clear();
    }

    impl->created.store(false);
    return Result::SUCCESS;
}

Result Flowgraph::start() {
    if (!impl->created.load()) {
        return Result::SUCCESS;
    }

    if (impl->scheduler) {
        JST_CHECK(impl->scheduler->start());
    }

    return Result::SUCCESS;
}

Result Flowgraph::stop() {
    if (!impl->created.load()) {
        return Result::SUCCESS;
    }

    if (impl->scheduler) {
        JST_CHECK(impl->scheduler->stop());
    }

    return Result::SUCCESS;
}

Result Flowgraph::pause() {
    if (!impl->created.load() || !impl->scheduler) {
        return Result::SUCCESS;
    }

    return impl->scheduler->pause();
}

Result Flowgraph::resume() {
    if (!impl->created.load() || !impl->scheduler) {
        return Result::SUCCESS;
    }

    return impl->scheduler->resume();
}

bool Flowgraph::paused() const {
    return impl->created.load() && impl->scheduler && impl->scheduler->paused();
}

std::shared_ptr<Runtime::TimingRequest> Flowgraph::requestTiming() {
    return impl->created.load() ? impl->scheduler->requestTiming() : nullptr;
}

U64 Flowgraph::moduleConfigEdits() const {
    return impl->moduleConfigEdits.load();
}

U64 Flowgraph::notifyRecreates() const {
    return impl->notifyRecreates.load();
}

Result Flowgraph::blockCreate(const std::string name,
                              const Block::Config& config,
                              const TensorMap& inputs,
                              const DeviceType& device,
                              const RuntimeType& runtime,
                              const ProviderType& provider) {
    Parser::Map serializedConfig;
    JST_CHECK(config.serialize(serializedConfig));
    JST_CHECK(this->blockCreate(name, config.type(), serializedConfig, inputs, device, runtime, provider));

    return Result::SUCCESS;
}

Result Flowgraph::blockCreate(const std::string name,
                              const std::string type,
                              const Parser::Map& config,
                              const TensorMap& inputs,
                              const DeviceType& device,
                              const RuntimeType& runtime,
                              const ProviderType& provider,
                              bool frozen) {
    JST_INFO("[FLOWGRAPH] Creating block '{}' of type '{}'.", name, type);
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    if (name.empty() || name.find('.') != std::string::npos) {
        JST_ERROR("[FLOWGRAPH] Invalid block name '{}'.", name);
        return Result::ERROR;
    }

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    std::shared_ptr<Block> block;
    JST_CHECK(Registry::BuildBlock(type, block));
    block->impl->_configChangesPending = impl->configChangesPending;
    block->impl->_notificationsPending = impl->notificationsPending;
    block->impl->_frozen = frozen;

    TensorMap resolvedInputs;
    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        if (impl->blocks.contains(name)) {
            JST_ERROR("[FLOWGRAPH] Create: Block '{}' already exist.", name);
            return Result::ERROR;
        }
        if (impl->transientBlocks.contains(name)) {
            JST_ERROR("[FLOWGRAPH] Create: Block '{}' already pending creation.", name);
            return Result::ERROR;
        }

        if (auto notices = impl->blockNotices.extract(name)) {
            block->impl->_notices = std::move(notices.mapped());
        }

        JST_CHECK_ALLOW(impl->resolveInputs(inputs, resolvedInputs), Result::INCOMPLETE);
        if (auto states = impl->moduleNotificationStates.extract(name)) {
            block->impl->_moduleNotificationStates = std::move(states.mapped());
        }

        Flowgraph::View::BlockData pending;
        pending.name = name;
        pending.type = block->config().type();
        pending.title = block->config().title();
        pending.summary = block->config().summary();
        pending.description = block->config().description();
        pending.device = device;
        pending.runtime = runtime;
        pending.provider = provider;
        pending.state = Block::State::Creating;
        pending.frozen = frozen;
        pending.nodeSize = block->config().nodeSize();
        pending.config = config;
        pending.notices = block->impl->_notices;
        pending.inputs = resolvedInputs;

        impl->transientBlocks[name] = std::move(pending);
        impl->blockOrder.push_back(name);
    }

    const auto context = std::make_shared<Block::Context>(impl->instance,
                                                          impl->render,
                                                          impl->scheduler,
                                                          impl->environment,
                                                          impl->view);

    const auto result = block->create(name,
                                      device,
                                      runtime,
                                      provider,
                                      config,
                                      resolvedInputs,
                                      context);
    block->impl->_moduleNotificationStates.clear();

    if (result != Result::SUCCESS && result != Result::INCOMPLETE && result != Result::ERROR) {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        impl->transientBlocks.erase(name);
        impl->blockOrder.erase(std::remove(impl->blockOrder.begin(), impl->blockOrder.end(), name),
                               impl->blockOrder.end());
        return result;
    }

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        if (impl->blocks.contains(name)) {
            JST_ERROR("[FLOWGRAPH] Create: Block '{}' already exist.", name);
            return Result::ERROR;
        }

        impl->transientBlocks.erase(name);
        impl->blocks[name] = block;

        if (block->state() == Block::State::Incomplete) {
            if (const auto source = impl->frozenUpstream(inputs)) {
                block->impl->_diagnostic = jst::fmt::format("Waiting on frozen block '{}'.", *source);
            }
        }

        // Register dependency list.

        for (const auto& [_, link] : inputs) {
            if (!link.external.has_value()) {
                continue;
            }
            impl->edges[link.external->block].push_back(name);
        }
    }

    return Result::SUCCESS;
}

Result Flowgraph::blockDestroy(const std::string name, bool propagate) {
    JST_INFO("[FLOWGRAPH] Destroying block '{}'.", name);
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    // Handle downstream blocks that depend on this block.

    if (propagate) {
        std::vector<BlockState> previousStates;
        {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

            if (!impl->blocks.contains(name)) {
                JST_ERROR("[FLOWGRAPH] Cannot destroy block '{}' because it doesn't exist.", name);
                return Result::ERROR;
            }

            if (impl->collectDownstream(name).empty()) {
                propagate = false;
            } else {
                JST_CHECK(CaptureAffectedBlockStates(*impl, name, previousStates));
            }
        }

        if (propagate) {
            std::vector<BlockState> nextStates(previousStates.begin() + 1, previousStates.end());
            for (auto& state : nextStates) {
                for (auto input = state.inputs.begin(); input != state.inputs.end();) {
                    if (input->second.external.has_value() &&
                        input->second.external->block == name) {
                        input = state.inputs.erase(input);
                        state.notices.clear();
                    } else {
                        ++input;
                    }
                }
            }

            return ReconstructBlocks(*this, impl, previousStates, nextStates);
        }
    }

    std::shared_ptr<Block> block;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        if (!impl->blocks.contains(name)) {
            JST_ERROR("[FLOWGRAPH] Cannot destroy block '{}' because it doesn't exist.", name);
            return Result::ERROR;
        }

        block = impl->blocks.at(name);
        Flowgraph::View::BlockData transient;
        JST_CHECK(impl->view->block(name, transient));
        transient.state = Block::State::Destroying;
        impl->transientBlocks[name] = std::move(transient);
        impl->blocks.erase(name);
    }

    // Destroy block and remove it from state.

    const auto previousState = block->state();
    const auto previousModuleOrder = block->impl->_moduleOrder;
    std::vector<bool> previousScheduling;
    previousScheduling.reserve(previousModuleOrder.size());
    for (const auto& moduleName : previousModuleOrder) {
        previousScheduling.push_back(block->impl->_modules.at(moduleName).scheduled);
    }

    const auto result = block->destroy();
    if (result != Result::SUCCESS) {
        // Restore the visible state only when every child teardown was rolled back.
        bool rollbackComplete = !previousModuleOrder.empty() &&
                                block->impl->_moduleOrder == previousModuleOrder;
        if (rollbackComplete) {
            for (std::size_t i = 0; i < previousModuleOrder.size(); ++i) {
                const auto entry = block->impl->_modules.find(previousModuleOrder[i]);
                if (entry == block->impl->_modules.end() ||
                    entry->second.scheduled != previousScheduling[i]) {
                    rollbackComplete = false;
                    break;
                }
            }
        }
        if (rollbackComplete) {
            block->impl->_state = previousState;
        }

        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        impl->transientBlocks.erase(name);
        impl->blocks[name] = block;
        return result;
    }

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        impl->transientBlocks.erase(name);

        if (impl->edges.contains(name)) {
            impl->edges.erase(name);
        }

        // Remove dependency list.

        for (auto& [_, deps] : impl->edges) {
            deps.erase(std::remove(deps.begin(), deps.end(), name), deps.end());
        }

        impl->blockOrder.erase(std::remove(impl->blockOrder.begin(), impl->blockOrder.end(), name),
                               impl->blockOrder.end());
    }

    return Result::SUCCESS;
}

Result Flowgraph::blockRename(const std::string oldName, const std::string newName) {
    JST_INFO("[FLOWGRAPH] Renaming block '{}' to '{}'.", oldName, newName);
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    if (newName.empty() || newName.find('.') != std::string::npos) {
        JST_ERROR("[FLOWGRAPH] Invalid block name '{}'.", newName);
        return Result::ERROR;
    }
    if (oldName == newName) {
        return Result::SUCCESS;
    }

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    std::vector<BlockState> previousStates;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        if (!impl->blocks.contains(oldName)) {
            JST_ERROR("[FLOWGRAPH] Cannot rename block '{}' because it doesn't exist.", oldName);
            return Result::ERROR;
        }
        if (impl->blocks.contains(newName) || impl->transientBlocks.contains(newName)) {
            JST_ERROR("[FLOWGRAPH] Cannot rename block '{}' to '{}' because the target name already exists.",
                      oldName,
                      newName);
            return Result::ERROR;
        }

        JST_CHECK(CaptureAffectedBlockStates(*impl, oldName, previousStates));
    }

    auto nextStates = previousStates;
    nextStates.front().name = newName;
    for (auto& state : nextStates) {
        for (auto& [_, input] : state.inputs) {
            if (input.external.has_value() && input.external->block == oldName) {
                input.external->block = newName;
            }
        }
    }

    std::optional<Parser::Map> previousOldMetadata;
    std::optional<Parser::Map> previousNewMetadata;
    {
        std::unique_lock metadataLock(impl->metadataMutex);
        if (impl->blockMetadataValues.contains(oldName)) {
            previousOldMetadata = impl->blockMetadataValues.at(oldName);
        }
        if (impl->blockMetadataValues.contains(newName)) {
            previousNewMetadata = impl->blockMetadataValues.at(newName);
        }
        if (previousOldMetadata.has_value()) {
            impl->blockMetadataValues[newName] = *previousOldMetadata;
        }
    }

    const auto result = ReconstructBlocks(*this, impl, previousStates, nextStates);
    if (result != Result::SUCCESS && result != Result::RELOAD) {
        std::unique_lock metadataLock(impl->metadataMutex);
        if (previousOldMetadata.has_value()) {
            impl->blockMetadataValues[oldName] = std::move(*previousOldMetadata);
        } else {
            impl->blockMetadataValues.erase(oldName);
        }
        if (previousNewMetadata.has_value()) {
            impl->blockMetadataValues[newName] = std::move(*previousNewMetadata);
        } else {
            impl->blockMetadataValues.erase(newName);
        }
        return result;
    }

    {
        std::unique_lock metadataLock(impl->metadataMutex);
        impl->blockMetadataValues.erase(oldName);
    }

    return Result::SUCCESS;
}

Result Flowgraph::blockConnect(const std::string blockName,
                               const std::string inputPort,
                               const std::string sourceBlock,
                               const std::string sourcePort) {
    JST_INFO("[FLOWGRAPH] Connecting '{}.{}' to '{}.{}'.",
             sourceBlock, sourcePort, blockName, inputPort);
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    // Collect target state and downstream blocks.

    std::vector<BlockState> previousStates;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        if (!impl->blocks.contains(blockName)) {
            JST_ERROR("[FLOWGRAPH] Block '{}' doesn't exist.", blockName);
            return Result::ERROR;
        }

        if (!impl->blocks.contains(sourceBlock)) {
            JST_ERROR("[FLOWGRAPH] Source block '{}' doesn't exist.", sourceBlock);
            return Result::ERROR;
        }

        if (sourceBlock == blockName) {
            JST_ERROR("[FLOWGRAPH] Cannot connect block '{}' to itself.", blockName);
            return Result::ERROR;
        }

        const auto downstreamNames = impl->collectDownstream(blockName);
        if (std::ranges::find(downstreamNames, sourceBlock) != downstreamNames.end()) {
            JST_ERROR("[FLOWGRAPH] Connecting '{}.{}' to '{}.{}' would create a cycle.",
                      sourceBlock, sourcePort, blockName, inputPort);
            return Result::ERROR;
        }

        const auto& source = impl->blocks.at(sourceBlock);

        if (!source->outputs().contains(sourcePort)) {
            JST_WARN("[FLOWGRAPH] Source port '{}.{}' doesn't exist.", sourceBlock, sourcePort);
        }

        JST_CHECK(CaptureAffectedBlockStates(*impl, blockName, previousStates));
    }

    auto nextStates = previousStates;
    nextStates.front().inputs[inputPort].requested(sourceBlock, sourcePort);
    nextStates.front().notices.clear();
    return ReconstructBlocks(*this, impl, previousStates, nextStates);
}

Result Flowgraph::blockDisconnect(const std::string blockName,
                                  const std::string inputPort) {
    JST_INFO("[FLOWGRAPH] Disconnecting '{}.{}'.", blockName, inputPort);
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    // Collect target state and downstream blocks.

    std::vector<BlockState> previousStates;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        if (!impl->blocks.contains(blockName)) {
            JST_ERROR("[FLOWGRAPH] Block '{}' doesn't exist.", blockName);
            return Result::ERROR;
        }

        JST_CHECK(CaptureAffectedBlockStates(*impl, blockName, previousStates));
        if (!previousStates.front().inputs.contains(inputPort)) {
            JST_ERROR("[FLOWGRAPH] Input port '{}.{}' is not connected.", blockName, inputPort);
            return Result::ERROR;
        }
    }

    auto nextStates = previousStates;
    nextStates.front().inputs.erase(inputPort);
    nextStates.front().notices.clear();
    return ReconstructBlocks(*this, impl, previousStates, nextStates);
}

Result Flowgraph::blockFreeze(const std::string name, bool frozen) {
    JST_INFO("[FLOWGRAPH] {} block '{}'.", frozen ? "Freezing" : "Unfreezing", name);
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    std::vector<BlockState> previousStates;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        if (!impl->blocks.contains(name)) {
            JST_ERROR("[FLOWGRAPH] Cannot freeze block '{}' because it doesn't exist.", name);
            return Result::ERROR;
        }

        const auto& block = impl->blocks.at(name);
        if (block->frozen() == frozen) {
            return Result::SUCCESS;
        }

        JST_CHECK(CaptureAffectedBlockStates(*impl, name, previousStates));
    }

    auto nextStates = previousStates;
    nextStates.front().frozen = frozen;
    return ReconstructBlocks(*this, impl, previousStates, nextStates);
}

Result Flowgraph::blockReconfigure(const std::string name, const Parser::Map& config) {
    bool recreated = false;
    return blockReconfigure(name, config, recreated);
}

Result Flowgraph::blockReconfigure(const std::string name, const Parser::Map& config, bool& recreated) {
    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    recreated = false;

    Result result = Result::SUCCESS;
    bool recoverPrevious = false;
    std::vector<BlockState> previousStates;
    Parser::Map mergedConfig;
    const auto reconfigure = [&]() -> Result {
        decltype(impl->blocks)::node_type entry;
        {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
            if (!impl->blocks.contains(name)) {
                JST_ERROR("[FLOWGRAPH] Cannot update block '{}' because it doesn't exist.", name);
                return Result::ERROR;
            }
            JST_CHECK(CaptureAffectedBlockStates(*impl, name, previousStates));
            mergedConfig = previousStates.front().config;
            for (const auto& field : config) mergedConfig[field.key] = field.value;

            Flowgraph::View::BlockData transient;
            JST_CHECK(impl->view->block(name, transient));
            impl->transientBlocks[name] = std::move(transient);
            entry = impl->blocks.extract(name);
        }

        struct Publish {
            Impl& graph;
            decltype(entry)& node;
            ~Publish() {
                std::lock_guard lock(graph.blockMutex);
                graph.transientBlocks.erase(node.key());
                graph.blocks.insert(std::move(node));
            }
        } publish{*impl, entry};
        const auto block = entry.mapped();
        result = block->reconfigure(mergedConfig);
        recoverPrevious = result != Result::SUCCESS && result != Result::RELOAD &&
                          result != Result::RECREATE &&
                          block->state() == Block::State::Errored;
        return result == Result::RECREATE ? Result::SUCCESS : result;
    };

    Result synchronizedResult;
    if (impl->scheduler) {
        synchronizedResult = impl->scheduler->synchronize(reconfigure);
    } else {
        synchronizedResult = reconfigure();
    }

    if (result == Result::RECREATE) {
        JST_INFO("[FLOWGRAPH] Block '{}' requested recreation.", name);
        auto nextStates = previousStates;
        nextStates.front().config = std::move(mergedConfig);
        const auto reconstructed = ReconstructBlocks(*this, impl, previousStates, nextStates);
        recreated = ReconstructionStepSucceeded(reconstructed);
        return reconstructed;
    }

    if (recoverPrevious) {
        const auto recoveryResult = ReconstructBlocks(*this, impl, previousStates,
                                                      previousStates, true);
        if (!ReconstructionStepSucceeded(recoveryResult)) {
            JST_ERROR("[FLOWGRAPH] Failed to restore block '{}' after reconfiguration failure.", name);
        }
        return result;
    }

    return synchronizedResult;
}

Result Flowgraph::blockRecreate(const std::string name, const Parser::Map& config) {
    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    DeviceType device;
    RuntimeType runtime;
    ProviderType provider;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        if (!impl->blocks.contains(name)) {
            JST_ERROR("[FLOWGRAPH] Cannot recreate block '{}' because it doesn't exist.", name);
            return Result::ERROR;
        }

        const auto& block = impl->blocks.at(name);
        device = block->device();
        runtime = block->runtime();
        provider = block->provider();
    }

    return blockRecreate(name, config, device, runtime, provider);
}

Result Flowgraph::blockRecreate(const std::string name,
                                const Parser::Map& config,
                                const DeviceType& device,
                                const RuntimeType& runtime,
                                const ProviderType& provider) {
    JST_INFO("[FLOWGRAPH] Recreating block '{}' and downstream blocks.", name);
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    // Collect state of target block and all downstream blocks.

    std::vector<BlockState> previousStates;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        if (!impl->blocks.contains(name)) {
            JST_ERROR("[FLOWGRAPH] Cannot recreate block '{}' because it doesn't exist.", name);
            return Result::ERROR;
        }

        JST_CHECK(CaptureAffectedBlockStates(*impl, name, previousStates));
    }

    auto nextStates = previousStates;
    nextStates.front().config = config;
    nextStates.front().notices.clear();
    nextStates.front().device = device;
    nextStates.front().runtime = runtime;
    nextStates.front().provider = provider;
    return ReconstructBlocks(*this, impl, previousStates, nextStates);
}

Result Flowgraph::blockConfig(const std::string name, Parser::Map& config) const {
    std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

    if (!impl->blocks.contains(name)) {
        if (const auto found = impl->transientBlocks.find(name); found != impl->transientBlocks.end()) {
            config = found->second.config;
            return Result::SUCCESS;
        }
        JST_ERROR("[FLOWGRAPH] Cannot get block '{}' configuration because it doesn't exist.", name);
        return Result::ERROR;
    }

    JST_CHECK(impl->blocks.at(name)->config(config));

    return Result::SUCCESS;
}

Result Flowgraph::blockInvoke(const std::string name, const std::string& action, const Parser::Map& args) {
    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    std::shared_ptr<Block::Interface> interface;
    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        if (!impl->blocks.contains(name)) {
            JST_ERROR("[FLOWGRAPH] Cannot run '{}' on block '{}' because the block doesn't exist.", action, name);
            return Result::ERROR;
        }
        const auto& block = impl->blocks.at(name);
        if (block->state() != Block::State::Created || block->frozen()) {
            JST_ERROR("[FLOWGRAPH] Cannot run '{}' on block '{}' because the block is not running.", action, name);
            return Result::ERROR;
        }
        interface = block->interface();
    }

    if (interface) {
        const auto& handlers = interface->impl->handlers;
        if (const auto handler = handlers.find(action); handler != handlers.end()) {
            return handler->second(args);
        }
    }

    JST_ERROR("[FLOWGRAPH] Block '{}' has no action '{}'.", name, action);
    return Result::ERROR;
}

Result Flowgraph::blockSetErroredFromModules(const std::unordered_set<std::string>& moduleNames) {
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    if (moduleNames.empty()) {
        JST_ERROR("[FLOWGRAPH] Cannot mark blocks errored without failed modules.");
        return Result::ERROR;
    }

    const std::string diagnostic = Logging::LastError();
    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    std::vector<std::pair<std::string, std::shared_ptr<Block>>> failedBlocks;
    std::unordered_set<std::string> failedBlockNames;
    std::vector<BlockState> downstreamStates;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        for (const auto& [name, candidate] : impl->blocks) {
            for (const auto& [_, entry] : candidate->impl->_modules) {
                if (entry.module && moduleNames.contains(entry.module->name())) {
                    if (!failedBlockNames.contains(name)) {
                        failedBlocks.push_back({name, candidate});
                        failedBlockNames.insert(name);
                    }
                    break;
                }
            }
        }

        if (failedBlocks.empty()) {
            JST_ERROR("[FLOWGRAPH] Failed modules do not belong to active blocks.");
            return Result::ERROR;
        }

        std::unordered_set<std::string> downstreamNames;
        for (const auto& [name, _] : failedBlocks) {
            for (const auto& depName : impl->collectDownstream(name)) {
                if (!failedBlockNames.contains(depName)) {
                    downstreamNames.insert(depName);
                }
            }
        }

        for (const auto& depName : impl->blockOrder) {
            if (!downstreamNames.contains(depName) || !impl->blocks.contains(depName)) {
                continue;
            }

            const auto& dep = impl->blocks.at(depName);

            BlockState state;
            state.name = depName;
            state.type = dep->config().type();
            state.device = dep->device();
            state.runtime = dep->runtime();
            state.provider = dep->provider();
            JST_CHECK(dep->config().serialize(state.config));
            state.notices = dep->notices();

            for (const auto& [slot, link] : dep->inputs()) {
                if (link.external.has_value()) {
                    state.inputs[slot].requested(link.external->block, link.external->port);
                }
            }

            downstreamStates.push_back(std::move(state));
        }

        for (const auto& [name, block] : failedBlocks) {
            Flowgraph::View::BlockData transient;
            JST_CHECK(impl->view->block(name, transient));
            transient.state = Block::State::Errored;
            transient.diagnostic = diagnostic;
            transient.outputs.clear();
            impl->transientBlocks[name] = std::move(transient);
            impl->blocks.erase(name);
        }
    }

    Result cleanupResult = Result::SUCCESS;
    for (const auto& [_, block] : failedBlocks) {
        while (!block->impl->_moduleOrder.empty()) {
            const auto childModuleName = block->impl->_moduleOrder.back();
            const auto result = block->impl->moduleDestroy(childModuleName, false);
            if (result != Result::SUCCESS && result != Result::RELOAD && cleanupResult == Result::SUCCESS) {
                cleanupResult = result;
            }
        }
    }

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        for (const auto& [name, block] : failedBlocks) {
            block->impl->_diagnostic = diagnostic;
            block->impl->_state = Block::State::Errored;
            block->impl->_outputs.clear();
            impl->transientBlocks.erase(name);
            impl->blocks[name] = block;
        }
    }

    for (const auto& state : std::ranges::reverse_view(downstreamStates)) {
        JST_CHECK(blockDestroy(state.name, false));
    }

    for (const auto& state : downstreamStates) {
        {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
            impl->blockNotices[state.name] = state.notices;
        }
        const auto result = blockCreate(state.name, state.type, state.config,
                                        state.inputs, state.device, state.runtime, state.provider);
        {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
            impl->blockNotices.erase(state.name);
        }
        JST_CHECK_ALLOW(result, Result::INCOMPLETE);
    }

    if (cleanupResult != Result::SUCCESS && cleanupResult != Result::RELOAD) {
        JST_ERROR("[FLOWGRAPH] Failed to clean up modules after runtime failure.");
    }

    return Result::SUCCESS;
}

Result Flowgraph::retryIncompleteBlocks() {
    const auto environmentKeyEpoch = [&]() -> U64 {
        std::shared_lock lock(impl->environmentMutex);
        return impl->environmentKeySequence;
    };

    if (environmentKeyEpoch() == impl->environmentRetrySequence.load()) {
        return Result::SUCCESS;
    }

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    const U64 epoch = environmentKeyEpoch();
    if (epoch == impl->environmentRetrySequence.load()) {
        return Result::SUCCESS;
    }
    impl->environmentRetrySequence.store(epoch);

    std::vector<std::string> incompleteBlocks;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        for (const auto& name : impl->blockOrder) {
            if (!impl->blocks.contains(name)) {
                continue;
            }

            const auto& block = impl->blocks.at(name);
            if (block->state() != Block::State::Incomplete) {
                continue;
            }

            bool connected = true;
            for (const auto& [key, _] : block->interface()->inputs()) {
                if (!block->inputs().contains(key)) {
                    connected = false;
                    break;
                }
            }
            if (!connected) {
                continue;
            }

            incompleteBlocks.push_back(name);
        }
    }

    if (incompleteBlocks.empty()) {
        return Result::SUCCESS;
    }

    JST_INFO("[FLOWGRAPH] Environment changed. Retrying {} incomplete block(s).", incompleteBlocks.size());

    for (const auto& name : incompleteBlocks) {
        std::vector<BlockState> previousStates;

        {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

            if (!impl->blocks.contains(name) ||
                impl->blocks.at(name)->state() != Block::State::Incomplete) {
                continue;
            }

            if (CaptureAffectedBlockStates(*impl, name, previousStates) != Result::SUCCESS) {
                JST_WARN("[FLOWGRAPH] Retry of incomplete block '{}' failed.", name);
                continue;
            }
        }

        if (ReconstructBlocks(*this, impl, previousStates, previousStates) != Result::SUCCESS) {
            JST_WARN("[FLOWGRAPH] Retry of incomplete block '{}' failed.", name);
        }
    }

    return Result::SUCCESS;
}

Result Flowgraph::importFromFile(const std::string& path) {
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");
    {
        std::unique_lock metadataLock(impl->metadataMutex);
        impl->path = path;
    }

    const auto flowgraphPath = Platform::PathFromUtf8(path);

    std::ifstream file(flowgraphPath, std::ios::binary);
    if (!file) {
        JST_ERROR("[FLOWGRAPH] Can't open flowgraph file '{}'.", path);
        return Result::ERROR;
    }

    std::vector<char> blob((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();

    return importFromBlob(blob);
}

Result Flowgraph::ReadTitle(const std::string& path, std::string& title) {
    title.clear();

    std::ifstream file(Platform::PathFromUtf8(path), std::ios::binary);
    if (!file) {
        JST_ERROR("[FLOWGRAPH] Can't open flowgraph file '{}'.", path);
        return Result::ERROR;
    }

    const std::string yamlText((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    Parser::Map root;
    JST_CHECK(Parser::YamlDecode(yamlText, root));
    return Parser::Deserialize(root, "title", title);
}

Result Flowgraph::ReadPlugins(const std::vector<char>& blob, std::vector<std::string>& plugins) {
    plugins.clear();

    Parser::Map root;
    JST_CHECK(Parser::YamlDecode(std::string(blob.begin(), blob.end()), root));
    JST_CHECK(MigrateFlowgraphVersion100To200(root));

    std::string version = "2";
    JST_CHECK(Parser::Deserialize(root, "version", version));
    if (version != "2") {
        return Result::SUCCESS;
    }

    return Parser::Deserialize(root, "plugins", plugins);
}

Result Flowgraph::importFromBlob(const std::vector<char>& blob) {
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.")

    std::string yamlText(blob.begin(), blob.end());
    Parser::Map root;
    JST_CHECK(Parser::YamlDecode(yamlText, root));

    JST_CHECK(MigrateFlowgraphVersion100To200(root));
    JST_CHECK(MigrateSoapyBlocks(root));
    JST_CHECK(MigrateDuplicateBlocks(root));

    FlowgraphDocument document;
    JST_CHECK(document.decode(root));

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);

    if (document.version != "2") {
        JST_ERROR("[FLOWGRAPH] Invalid flowgraph version '{}'.", document.version);
        return Result::ERROR;
    }

    std::vector<std::string> missingPlugins;
    for (const auto& id : document.plugins.value_or(std::vector<std::string>{})) {
        if (Plugin::Path(id).empty()) {
            missingPlugins.push_back("'" + id + "'");
        }
    }
    if (!missingPlugins.empty()) {
        JST_ERROR("[FLOWGRAPH] This flowgraph needs {} {}. Install {} and open it again.",
                  missingPlugins.size() == 1 ? "the plugin" : "the plugins",
                  Text::Join(missingPlugins, ", "),
                  missingPlugins.size() == 1 ? "it" : "them");
        return Result::ERROR;
    }

    for (const auto& blockEntry : document.graph) {
        if (!blockEntry.input.has_value()) {
            continue;
        }

        for (const auto& [slot, encodedSource] : *blockEntry.input) {
            if (encodedSource.type() != typeid(std::string)) {
                JST_ERROR("[FLOWGRAPH] Block '{}' input '{}' reference must be a string.",
                          blockEntry.name,
                          slot);
                return Result::ERROR;
            }
        }
    }

    struct NodeDef {
        std::string type;
        DeviceType device = DeviceType::CPU;
        RuntimeType runtime = RuntimeType::NATIVE;
        ProviderType provider = "generic";
        bool frozen = false;
        Parser::Map config;
        std::unordered_map<std::string, BlockEndpoint> inputs;
        Parser::Map meta;
    };

    std::unordered_map<std::string, NodeDef> nodes;
    std::vector<std::string> nodeOrder;
    nodeOrder.reserve(document.graph.size());

    for (const auto& blockEntry : document.graph) {
        if (blockEntry.name.empty() || blockEntry.name.find('.') != std::string::npos) {
            JST_ERROR("[FLOWGRAPH] Invalid block name '{}' found.", blockEntry.name);
            return Result::ERROR;
        }

        NodeDef def;
        def.type = blockEntry.module;
        def.device = blockEntry.device;
        def.runtime = blockEntry.runtime;
        def.provider = blockEntry.provider;
        def.frozen = blockEntry.frozen.value_or(false);
        if (blockEntry.config.has_value()) {
            def.config = *blockEntry.config;
        }
        if (blockEntry.meta.has_value()) {
            def.meta = *blockEntry.meta;
        }

        if (def.type.empty()) {
            JST_ERROR("[FLOWGRAPH] Block '{}' is missing 'module'.", blockEntry.name);
            return Result::ERROR;
        }
        if (blockEntry.input.has_value()) {
            for (const auto& [slot, encodedSource] : *blockEntry.input) {
                const auto& source = std::any_cast<const std::string&>(encodedSource);
                const auto ref = FlowgraphDocument::ParseReference(source);
                if (!ref.has_value()) {
                    JST_ERROR("[FLOWGRAPH] Block '{}' input '{}' has invalid link '{}'.",
                              blockEntry.name,
                              slot,
                              source);
                    return Result::ERROR;
                }

                def.inputs[slot] = ref.value();
            }
        }

        if (nodes.contains(blockEntry.name)) {
            JST_ERROR("[FLOWGRAPH] Duplicate block '{}' found in flowgraph document.", blockEntry.name);
            return Result::ERROR;
        }

        nodes[blockEntry.name] = std::move(def);
        nodeOrder.push_back(blockEntry.name);
    }

    std::unordered_map<std::string, size_t> indegree;
    std::unordered_map<std::string, std::vector<std::string>> dependents;
    std::unordered_set<std::string> existingBlocks;

    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

        existingBlocks.reserve(impl->blocks.size());
        for (const auto& entry : impl->blocks) {
            existingBlocks.insert(entry.first);
        }
    }

    for (const auto& name : nodeOrder) {
        if (existingBlocks.contains(name)) {
            JST_ERROR("[FLOWGRAPH] Block '{}' already exists.", name);
            return Result::ERROR;
        }
        indegree[name] = 0;
    }

    for (const auto& name : nodeOrder) {
        const auto& def = nodes.at(name);
        for (const auto& [_, input] : def.inputs) {
            if (!nodes.contains(input.block) && !existingBlocks.contains(input.block)) {
                JST_ERROR("[FLOWGRAPH] Block '{}' depends on missing block '{}'.", name, input.block);
                return Result::ERROR;
            }

            // Only track dependencies within the YAML blob for topological sort.
            if (nodes.contains(input.block)) {
                indegree[name] += 1;
                dependents[input.block].push_back(name);
            }
        }
    }

    std::queue<std::string> ready;
    for (const auto& name : nodeOrder) {
        if (indegree.at(name) == 0) {
            ready.push(name);
        }
    }

    std::vector<std::string> order;
    while (!ready.empty()) {
        const auto current = ready.front();
        ready.pop();
        order.push_back(current);

        for (const auto& next : dependents[current]) {
            if (--indegree[next] == 0) {
                ready.push(next);
            }
        }
    }

    if (order.size() != nodes.size()) {
        JST_ERROR("[FLOWGRAPH] Detected a cycle or unresolved dependency while importing flowgraph.");
        return Result::ERROR;
    }

    std::stable_partition(order.begin(), order.end(), [&](const auto& name) {
        const auto dependent = dependents.find(name);
        return nodes.at(name).inputs.empty() &&
               (dependent == dependents.end() || dependent->second.empty());
    });

    std::vector<std::string> createdBlocks;
    createdBlocks.reserve(order.size());
    std::vector<std::pair<std::string, std::optional<Parser::Map>>> previousBlockMetadata;
    previousBlockMetadata.reserve(order.size());

    for (const auto& name : order) {
        const auto& def = nodes.at(name);

        TensorMap requestedInputs;
        for (const auto& [slot, ref] : def.inputs) {
            requestedInputs[slot].requested(ref.block, ref.port);
        }

        if (!def.meta.empty()) {
            std::unique_lock metadataLock(impl->metadataMutex);
            const auto previous = impl->blockMetadataValues.find(name);
            previousBlockMetadata.push_back({
                name,
                previous == impl->blockMetadataValues.end()
                    ? std::nullopt
                    : std::optional<Parser::Map>{previous->second},
            });
            impl->blockMetadataValues[name] = def.meta;
        }

        const auto result = blockCreate(name,
                                        def.type,
                                        def.config,
                                        requestedInputs,
                                        def.device,
                                        def.runtime,
                                        def.provider,
                                        def.frozen);
        if (result != Result::SUCCESS) {
            for (auto created = createdBlocks.rbegin();
                 created != createdBlocks.rend();
                 ++created) {
                if (blockDestroy(*created, false) != Result::SUCCESS) {
                    JST_ERROR("[FLOWGRAPH] Failed to roll back imported block '{}'.",
                              *created);
                }
            }

            {
                std::unique_lock metadataLock(impl->metadataMutex);
                for (auto& [metadataName, previous] : previousBlockMetadata) {
                    if (previous.has_value()) {
                        impl->blockMetadataValues[metadataName] = std::move(*previous);
                    } else {
                        impl->blockMetadataValues.erase(metadataName);
                    }
                }
            }
            return result;
        }

        createdBlocks.push_back(name);
    }

    {
        std::unique_lock metadataLock(impl->metadataMutex);

        if (document.title.has_value()) {
            impl->title = *document.title;
        }
        if (document.summary.has_value()) {
            impl->summary = *document.summary;
        }
        if (document.author.has_value()) {
            impl->author = *document.author;
        }
        if (document.license.has_value()) {
            impl->license = *document.license;
        }
        if (document.description.has_value()) {
            impl->description = *document.description;
        }

        if (document.meta.has_value()) {
            impl->metadataValues = *document.meta;
        }

        if (!document.extra.empty()) {
            impl->extraValues = std::move(document.extra);
        }
    }

    return Result::SUCCESS;
}

Result Flowgraph::exportToFile(const std::string& path) {
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");
    std::string exportPath;
    {
        std::unique_lock metadataLock(impl->metadataMutex);
        impl->path = path;
        exportPath = impl->path;
    }

    if (exportPath.empty()) {
        JST_ERROR("[FLOWGRAPH] Filepath is empty.");
        return Result::ERROR;
    }

    JST_INFO("[FLOWGRAPH] Exporting flowgraph to file '{}'.", exportPath);

    std::vector<char> blob;
    JST_CHECK(exportToBlob(blob));

    const auto flowgraphPath = Platform::PathFromUtf8(exportPath);

    const auto parent = flowgraphPath.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            JST_ERROR("[FLOWGRAPH] Cannot create parent directory for '{}'.", exportPath);
            return Result::ERROR;
        }
    }

    std::ofstream file(flowgraphPath, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!file) {
        JST_ERROR("[FLOWGRAPH] Can't open flowgraph file '{}'.", exportPath);
        return Result::ERROR;
    }

    file.write(blob.data(), static_cast<std::streamsize>(blob.size()));
    file.close();

    return Result::SUCCESS;
}

Result Flowgraph::exportToBlob(std::vector<char>& blob) {
    JST_ASSERT(impl->created.load(), "[FLOWGRAPH] Flowgraph not created.");

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);
    JST_CHECK(processConfigChanges());
    std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);

    std::string title;
    std::string summary;
    std::string author;
    std::string license;
    std::string description;
    Parser::Map metadataValues;
    std::unordered_map<std::string, Parser::Map> blockMetadataValues;
    Parser::Map extraValues;
    {
        std::shared_lock metadataLock(impl->metadataMutex);
        title = impl->title;
        summary = impl->summary;
        author = impl->author;
        license = impl->license;
        description = impl->description;
        metadataValues = impl->metadataValues;
        blockMetadataValues = impl->blockMetadataValues;
        extraValues = impl->extraValues;
    }

    FlowgraphDocument document;
    document.version = "2";
    if (!title.empty()) {
        document.title = title;
    }
    if (!summary.empty()) {
        document.summary = summary;
    }
    if (!author.empty()) {
        document.author = author;
    }
    if (!license.empty()) {
        document.license = license;
    }
    if (!description.empty()) {
        document.description = description;
    }
    document.meta = FlowgraphDocument::CompactMeta(metadataValues);
    document.extra = std::move(extraValues);

    const auto outputLookup = BuildOutputLookup(impl->blockOrder, impl->blocks);

    std::set<std::string> plugins;
    auto recordOwner = [&](const std::string& owner) {
        if (!owner.empty()) {
            plugins.insert(owner);
        }
    };
    for (const auto& name : impl->blockOrder) {
        const auto& block = impl->blocks.at(name);
        recordOwner(Plugin::Owner(block->config().type(), ""));
        recordOwner(Plugin::Owner("", block->provider()));
        for (const auto& moduleName : block->modules()) {
            if (const auto module = block->impl->moduleHandle(moduleName)) {
                recordOwner(Plugin::ModuleOwner(module->config().type(),
                                                module->device(),
                                                module->runtime(),
                                                module->provider()));
            }
        }
        const auto registrations = Registry::ListAvailableBlocks(block->config().type());
        if (!registrations.empty()) {
            for (const auto& requirement : registrations.front().moduleRequirements) {
                if (requirement.conditional) {
                    continue;
                }
                const DeviceType requiredDevice = (requirement.device != DeviceType::None)
                                                      ? requirement.device
                                                      : block->device();
                const RuntimeType requiredRuntime = (requirement.runtime != RuntimeType::NONE)
                                                        ? requirement.runtime
                                                        : block->runtime();
                const auto& requiredProvider = !requirement.provider.empty()
                                                   ? requirement.provider
                                                   : block->provider();
                recordOwner(Plugin::ModuleOwner(requirement.type, requiredDevice, requiredRuntime, requiredProvider));
            }
        }
    }
    if (!plugins.empty()) {
        document.plugins = std::vector<std::string>(plugins.begin(), plugins.end());
    }

    for (const auto& name : impl->blockOrder) {
        const auto& block = impl->blocks.at(name);
        FlowgraphDocument::Block blockDocument;

        blockDocument.name = name;
        blockDocument.module = block->config().type();
        blockDocument.device = block->device();
        blockDocument.runtime = block->runtime();
        blockDocument.provider = block->provider();
        if (block->frozen()) {
            blockDocument.frozen = true;
        }

        Parser::Map config;
        JST_CHECK(block->config(config));
        if (!config.empty()) {
            blockDocument.config = std::move(config);
        }

        Parser::Map inputs;

        for (const auto& [slot, link] : block->inputs()) {
            const U64 tensorId = link.tensor.id();

            std::string producerBlock;
            std::string producerPort;

            if (link.external.has_value()) {
                producerBlock = link.external->block;
                producerPort = link.external->port;
            }

            if (tensorId != 0 && outputLookup.contains(tensorId)) {
                producerBlock = outputLookup.at(tensorId).block;
                producerPort = outputLookup.at(tensorId).port;
            }

            if (producerBlock.empty() || producerPort.empty()) {
                JST_ERROR("[FLOWGRAPH] Cannot resolve connection for input '{}.{}'.", name, slot);
                return Result::ERROR;
            }

            inputs[slot] = FlowgraphDocument::Reference({producerBlock, producerPort});
        }

        if (!inputs.empty()) {
            blockDocument.input = std::move(inputs);
        }

        if (blockMetadataValues.contains(name)) {
            blockDocument.meta = FlowgraphDocument::CompactMeta(blockMetadataValues.at(name));
        }

        document.graph.push_back(std::move(blockDocument));
    }

    std::string yamlText;
    JST_CHECK(document.encode(yamlText));

    blob.assign(yamlText.begin(), yamlText.end());

    return Result::SUCCESS;
}

Result Flowgraph::processConfigChanges() {
    if (!impl->configChangesPending->load()) {
        return Result::SUCCESS;
    }

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);
    if (!impl->created.load() || !impl->configChangesPending->exchange(false)) {
        return Result::SUCCESS;
    }

    struct Edit {
        std::string name;
        std::shared_ptr<Block> block;
        std::vector<std::shared_ptr<Module>> sources;
        Parser::Map config;
    };
    std::vector<Edit> edits;
    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        for (const auto& name : impl->blockOrder) {
            const auto found = impl->blocks.find(name);
            if (found == impl->blocks.end()) {
                continue;
            }
            Edit edit{name, found->second, {}, {}};
            for (const auto& moduleName : edit.block->impl->_moduleOrder) {
                const auto module = edit.block->impl->_modules.at(moduleName).module;
                auto& source = *module->impl;
                std::lock_guard queueLock(source._configChangeMutex);
                if (source._pendingConfigChanges.empty()) {
                    continue;
                }
                for (const auto& entry : source._pendingConfigChanges) {
                    edit.config[entry.key] = entry.value;
                }
                source._pendingConfigChanges.clear();
                source._configChangeInFlight = true;
                edit.sources.push_back(module);
            }
            if (!edit.config.empty()) {
                edits.push_back(std::move(edit));
            }
        }
    }

    // Never hold block/queue locks while synchronizing with the scheduler.
    for (const auto& edit : edits) {
        bool current = false;
        {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
            const auto found = impl->blocks.find(edit.name);
            current = found != impl->blocks.end() && found->second == edit.block;
        }
        // An earlier edit can recreate a downstream block. Its old requests
        // must not be applied to the replacement, even if the name matches.
        Result result = current ? blockReconfigure(edit.name, edit.config)
                                : Result::ERROR;
        if (current) {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
            const auto found = impl->blocks.find(edit.name);
            if (found != impl->blocks.end() &&
                found->second->state() == Block::State::Errored) {
                result = Result::ERROR;
            }
        }
        for (const auto& module : edit.sources) {
            std::lock_guard queueLock(module->impl->_configChangeMutex);
            module->impl->_configChangeInFlight = false;
            module->impl->_configChangeResult = result;
        }
        if (current && result != Result::SUCCESS && result != Result::RELOAD) {
            JST_WARN("[FLOWGRAPH] Could not apply module configuration edit for '{}'.",
                     edit.name);
        } else if (current) {
            ++impl->moduleConfigEdits;
        }
    }
    // Like an editor command, an unsuccessful edit does not stop the graph.
    return Result::SUCCESS;
}

Result Flowgraph::processModuleNotifications() {
    if (!impl->notificationsPending->load()) {
        return Result::SUCCESS;
    }

    std::lock_guard<std::recursive_mutex> mutationLock(impl->mutationMutex);
    if (!impl->created.load() || !impl->notificationsPending->exchange(false)) {
        return Result::SUCCESS;
    }

    struct Notice {
        std::string name;
        std::weak_ptr<Block> block;
        Parser::Map notifications;
    };
    std::vector<Notice> notices;
    Impl::ModuleNotificationStates pendingStates;
    {
        std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
        for (const auto& name : impl->blockOrder) {
            const auto found = impl->blocks.find(name);
            if (found == impl->blocks.end()) {
                continue;
            }
            const auto& block = found->second;
            Notice notice{name, block, {}};
            for (const auto& moduleName : block->impl->_moduleOrder) {
                auto& source = *block->impl->_modules.at(moduleName).module->impl;
                std::lock_guard queueLock(source._notificationMutex);
                for (const auto& [key, value] : source._notifications) {
                    notice.notifications[key] = value;
                }
                if (source._pendingNotificationState) {
                    pendingStates[name][moduleName] = std::move(source._pendingNotificationState);
                }
                source._notifications.clear();
            }
            if (!notice.notifications.empty()) {
                notices.push_back(std::move(notice));
            }
        }
    }

    for (const auto& notice : notices) {
        std::vector<BlockState> previousStates;
        {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
            const auto found = impl->blocks.find(notice.name);
            if (found == impl->blocks.end() || found->second != notice.block.lock()) {
                continue;
            }
            if (CaptureAffectedBlockStates(*impl, notice.name, previousStates) != Result::SUCCESS) {
                JST_WARN("[FLOWGRAPH] Could not read block '{}' to apply a module notification.", notice.name);
                continue;
            }
        }

        Parser::Map merged = previousStates.front().notices;
        bool changed = false;
        for (const auto& [key, value] : notice.notifications) {
            if (!merged.contains(key) || !Parser::Equal(merged.at(key), value)) {
                merged[key] = value;
                changed = true;
            }
        }
        if (!changed) {
            pendingStates.erase(notice.name);
            continue;
        }

        JST_INFO("[FLOWGRAPH] Block '{}' requested recreation from a module notification.", notice.name);
        auto nextStates = previousStates;
        nextStates.front().notices = std::move(merged);
        const auto result = ReconstructBlocks(*this,
                                              impl,
                                              previousStates,
                                              nextStates,
                                              false,
                                              &pendingStates);
        bool recreated = ReconstructionStepSucceeded(result);
        if (recreated) {
            std::lock_guard<std::recursive_mutex> lock(impl->blockMutex);
            const auto found = impl->blocks.find(notice.name);
            recreated = found != impl->blocks.end() && found->second->state() != Block::State::Errored;
        }
        if (recreated) {
            ++impl->notifyRecreates;
        } else {
            JST_WARN("[FLOWGRAPH] Could not recreate block '{}' after a module notification.", notice.name);
        }
    }

    return Result::SUCCESS;
}

Result Flowgraph::compute() {
    if (!impl->created.load()) {
        return Result::SUCCESS;
    }

    JST_CHECK(processConfigChanges());
    JST_CHECK(processModuleNotifications());
    JST_CHECK(retryIncompleteBlocks());

    if (impl->scheduler) {
        std::unordered_set<std::string> failedModules;
        const auto result = impl->scheduler->compute(failedModules);
        if (result == Result::ERROR && !failedModules.empty()) {
            JST_CHECK(blockSetErroredFromModules(failedModules));
            return Result::SUCCESS;
        }

        JST_CHECK(result);
    }

    return Result::SUCCESS;
}

Result Flowgraph::present() {
    if (!impl->created.load()) {
        return Result::SUCCESS;
    }

    if (impl->scheduler) {
        std::unordered_set<std::string> failedModules;
        const auto result = impl->scheduler->present(failedModules);
        if (result == Result::ERROR && !failedModules.empty()) {
            JST_CHECK(blockSetErroredFromModules(failedModules));
            return Result::SUCCESS;
        }

        JST_CHECK(result);
    }

    return Result::SUCCESS;
}

std::string Flowgraph::title() const {
    std::shared_lock metadataLock(impl->metadataMutex);
    return impl->title;
}

std::string Flowgraph::summary() const {
    std::shared_lock metadataLock(impl->metadataMutex);
    return impl->summary;
}

std::string Flowgraph::author() const {
    std::shared_lock metadataLock(impl->metadataMutex);
    return impl->author;
}

std::string Flowgraph::license() const {
    std::shared_lock metadataLock(impl->metadataMutex);
    return impl->license;
}

std::string Flowgraph::description() const {
    std::shared_lock metadataLock(impl->metadataMutex);
    return impl->description;
}

std::string Flowgraph::path() const {
    std::shared_lock metadataLock(impl->metadataMutex);
    return impl->path;
}

Result Flowgraph::setTitle(const std::string& title) {
    std::unique_lock metadataLock(impl->metadataMutex);
    impl->title = title;
    return Result::SUCCESS;
}

Result Flowgraph::setSummary(const std::string& summary) {
    std::unique_lock metadataLock(impl->metadataMutex);
    impl->summary = summary;
    return Result::SUCCESS;
}

Result Flowgraph::setAuthor(const std::string& author) {
    std::unique_lock metadataLock(impl->metadataMutex);
    impl->author = author;
    return Result::SUCCESS;
}

Result Flowgraph::setLicense(const std::string& license) {
    std::unique_lock metadataLock(impl->metadataMutex);
    impl->license = license;
    return Result::SUCCESS;
}

Result Flowgraph::setDescription(const std::string& description) {
    std::unique_lock metadataLock(impl->metadataMutex);
    impl->description = description;
    return Result::SUCCESS;
}

Flowgraph::Metadata& Flowgraph::metadata() {
    return *impl->metadata;
}

const Flowgraph::Metadata& Flowgraph::metadata() const {
    return *impl->metadata;
}

Flowgraph::Environment& Flowgraph::environment() {
    return *impl->environment;
}

const Flowgraph::Environment& Flowgraph::environment() const {
    return *impl->environment;
}

Flowgraph::View& Flowgraph::view() {
    return *impl->view;
}

const Flowgraph::View& Flowgraph::view() const {
    return *impl->view;
}

}  // namespace Jetstream
