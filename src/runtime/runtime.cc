#include "jetstream/runtime.hh"
#include "jetstream/detail/runtime_impl.hh"
#include "jetstream/module.hh"
#include "jetstream/module_context.hh"
#include "jetstream/scheduler_context.hh"
#include "jetstream/runtime_context.hh"
#include "timing.hh"

#include <algorithm>

namespace Jetstream {
namespace {

constexpr U64 kMaxVariantsPerModule = 64;
constexpr U64 kMaxStagesPerEntry = 1024;

}  // namespace

#ifdef JETSTREAM_BACKEND_CPU_AVAILABLE
std::shared_ptr<Runtime::Impl> NativeCpuRuntimeFactory();
std::shared_ptr<Runtime::Impl> PythonRuntimeFactory();
#endif

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
std::shared_ptr<Runtime::Impl> NativeCudaRuntimeFactory();
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
std::shared_ptr<Runtime::Impl> NativeVulkanRuntimeFactory();
#endif

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
std::shared_ptr<Runtime::Impl> NativeMetalRuntimeFactory();
#endif

Runtime::Runtime(const std::string& name, const DeviceType& device, const RuntimeType& type) {
    switch (device) {
#ifdef JETSTREAM_BACKEND_CPU_AVAILABLE
        case DeviceType::CPU:
            switch (type) {
                case RuntimeType::NATIVE:
                    impl = NativeCpuRuntimeFactory();
                    impl->name = name;
                    impl->device = device;
                    impl->backend = type;
                    return;
                case RuntimeType::PYTHON:
                    impl = PythonRuntimeFactory();
                    impl->name = name;
                    impl->device = device;
                    impl->backend = type;
                    return;
                case RuntimeType::MLIR:
                    return;
                default:
                    JST_FATAL("[RUNTIME] Unknown runtime type.");
                    throw Result::FATAL;
            }
#endif
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
        case DeviceType::CUDA:
            switch (type) {
                case RuntimeType::NATIVE:
                    impl = NativeCudaRuntimeFactory();
                    impl->name = name;
                    impl->device = device;
                    impl->backend = type;
                    return;
                case RuntimeType::MLIR:
                    return;
                default:
                    JST_FATAL("[RUNTIME] Unknown runtime type.");
                    throw Result::FATAL;
            }
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        case DeviceType::Vulkan:
            switch (type) {
                case RuntimeType::NATIVE:
                    impl = NativeVulkanRuntimeFactory();
                    impl->name = name;
                    impl->device = device;
                    impl->backend = type;
                    return;
                default:
                    JST_FATAL("[RUNTIME] Unknown runtime type.");
                    throw Result::FATAL;
            }
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
        case DeviceType::Metal:
            switch (type) {
                case RuntimeType::NATIVE:
                    impl = NativeMetalRuntimeFactory();
                    impl->name = name;
                    impl->device = device;
                    impl->backend = type;
                    return;
                default:
                    JST_FATAL("[RUNTIME] Unknown runtime type.");
                    throw Result::FATAL;
            }
#endif
        default:
            JST_FATAL("[RUNTIME] Unknown device type.");
            throw Result::FATAL;
    }
}

Result Runtime::create(const Modules& modules, const std::shared_ptr<TimingControl>& timing) {
    JST_DEBUG("[RUNTIME] Creating runtime.");
    const auto result = impl->create(modules);
    if (result != Result::SUCCESS && result != Result::RELOAD) {
        return result;
    }

    impl->timingControl = timing ? timing : std::make_shared<TimingControl>();
    for (const auto& [_, module] : modules) {
        module->setSettled(false);
    }

    return result;
}

std::shared_ptr<Runtime::TimingRequest> Runtime::requestTiming() {
    return impl->timingControl ? std::make_shared<TimingRequest>(impl->timingControl) : nullptr;
}

Runtime::Timing Runtime::timing() const {
    return impl->timingControl ? impl->timingControl->snapshot() : Timing{};
}

void Runtime::Timing::summarize() {
    totalMs = unlisted.totalMs;
    calls = unlisted.calls;
    skipped = unlisted.skipped;
    launches = unlisted.launches;
    savedLaunches = unlisted.savedLaunches;
    for (const auto& entry : entries) {
        totalMs += entry.totalMs;
        calls += entry.calls;
        skipped += entry.skipped;
        launches += entry.launches() * entry.calls;
        if (entry.fused()) {
            savedLaunches += (entry.stages.size() - entry.launches()) * entry.calls;
        }
    }
    std::ranges::sort(entries, [](const auto& left, const auto& right) {
        return left.totalMs == right.totalMs ? left.id < right.id : left.totalMs > right.totalMs;
    });
}

Runtime::Timing Runtime::TimingControl::snapshot(const std::string& block) {
    Timing result;
    std::vector<std::pair<std::shared_ptr<Module>, U64>> modules;
    {
        std::lock_guard lock(mutex);
        result.session = session.load(std::memory_order_acquire);
        if (!result.session) {
            return result;
        }
        const auto elapsed = std::chrono::steady_clock::now() - started;
        result.elapsedMs = std::chrono::duration<F64, std::milli>(elapsed).count();
        result.workCycles = workCycles;
        if (block.empty()) {
            result.nodes = nodes;
            result.links = links;
            result.waits = waits;
            for (auto& node : result.nodes) {
                const auto owner = owners.find(node.module);
                if (owner != owners.end() && !owner->second.block.empty()) {
                    node.block = owner->second.block;
                    node.module = owner->second.localName;
                }
            }
        }
        if (const auto found = unlisted.find(block); found != unlisted.end()) {
            result.unlisted = found->second;
        }
        result.entries.reserve(nextId);
        for (const auto& [_, variants] : entries) {
            for (const auto& entry : variants) {
                if (!block.empty() && std::ranges::none_of(entry.stages, [&](const auto& stage) {
                    const auto owner = owners.find(stage.module);
                    return owner != owners.end() && owner->second.block == block;
                })) {
                    continue;
                }
                result.entries.push_back(entry);
            }
        }
        for (auto& entry : result.entries) {
            for (auto& stage : entry.stages) {
                const auto owner = owners.find(stage.module);
                if (owner != owners.end() && !owner->second.block.empty()) {
                    stage.block = owner->second.block;
                    stage.module = owner->second.localName;
                }
            }
        }
        modules.reserve(owners.size());
        for (const auto& [name, owner] : owners) {
            if (block.empty() || owner.block == block) {
                if (auto module = owner.module.lock()) {
                    const auto index = indices.find(name);
                    modules.emplace_back(std::move(module), index == indices.end() ? nodes.size() : index->second);
                }
            }
        }
    }
    for (const auto& [module, index] : modules) {
        const auto settled = module->settled();
        result.settled += settled;
        if (index < result.nodes.size()) {
            result.nodes[index].settled = settled;
        }
    }
    result.summarize();
    return result;
}

Result Runtime::destroy() {
    JST_DEBUG("[RUNTIME] Destroying runtime.");
    return impl->destroy();
}

Runtime::Context::Plan* Runtime::Context::preparePlan() {
    return nullptr;
}

void Runtime::Context::computeCommit() {}

void Runtime::Context::recordKernel(const std::string& name) {
    if (trace) {
        trace->push_back({.kernel = name, .launch = trace->size() + 1});
    }
}

Runtime::Context::Diagnostic Runtime::Context::diagnostic() const {
    return {};
}

Result Runtime::compute(const std::vector<std::string>& modules,
                        std::unordered_set<std::string>& skippedModules,
                        std::unordered_set<std::string>& stalledModules,
                        std::unordered_set<std::string>& failedModules) {
    failedModules.clear();

    if (impl->presentRunning.load(std::memory_order_acquire)) {
        JST_ERROR("[RUNTIME] Cannot call compute() while present() is running.");
        return Result::ERROR;
    }

    impl->computeRunning.store(true, std::memory_order_release);
    const U64 timingSession = impl->timingControl ? impl->timingControl->session.load(std::memory_order_acquire) : 0;

    // Commit each GPU segment before planning a repeated module.

    Result result = Result::SUCCESS;
    auto first = modules.begin();
    if (impl->device != DeviceType::CPU) {
        for (auto it = first; it != modules.end(); ++it) {
            if (std::find(first, it, *it) == it) {
                continue;
            }

            result = impl->compute({first, it}, skippedModules, stalledModules, failedModules, timingSession);
            if (result != Result::SUCCESS) {
                break;
            }
            first = it;
        }
    }

    if (result == Result::SUCCESS) {
        result = first == modules.begin()
                     ? impl->compute(modules, skippedModules, stalledModules, failedModules, timingSession)
                     : impl->compute({first, modules.end()}, skippedModules, stalledModules, failedModules, timingSession);
    }

    impl->computeRunning.store(false, std::memory_order_release);

    if (result == Result::SUCCESS) {
        failedModules.clear();
    }

    return result == Result::DEVICE_ERROR ? Result::ERROR : result;
}

Runtime::Impl::Execution Runtime::Impl::Sequence::next(U64& index) {
    Execution execution{.module = modules.at(names[index]).get()};
    if (cursor == steps.size()) {
        steps.clear();
        stages.clear();
        cursor = 0;

        // Collect consecutive eligible plans.

        for (U64 i = index; i < names.size(); ++i) {
            const auto& name = names[i];
            const auto it = modules.find(name);
            if (it == modules.end() || skipped.contains(name) || stalled.contains(name) ||
                hasSkippedInputs(it->second, skipped, stalled)) {
                break;
            }
            auto* plan = it->second->context()->runtime()->preparePlan();
            if (!plan || !plan->size()) {
                break;
            }
            for (U64 j = 0; j < plan->size(); ++j) {
                steps.push_back({plan, j});
                if (timingSession) {
                    stages.push_back({.module = it->second.get(), .kernel = plan->kernelName(j)});
                }
            }
        }
    }
    if (steps.empty()) {
        return execution;
    }

    // Attribute each launch to its first dispatch.

    auto* owner = steps[cursor].plan;
    execution.planned = true;
    execution.continuation = steps[cursor].index != 0;
    while (cursor < steps.size() && steps[cursor].plan == owner) {
        const auto count = owner->prepare(std::span(steps).subspan(cursor));
        if (timingSession) {
            const auto launch = execution.stages.empty() ? 1 : execution.stages.back().launch + 1;
            for (U64 i = cursor; i < cursor + count; ++i) {
                stages[i].launch = launch;
                execution.stages.push_back(std::move(stages[i]));
            }
        }
        for (U64 i = cursor + 1; i < cursor + count; ++i) {
            if (steps[i].index == 0) {
                execution.partners.push_back(modules.at(names[index + 1 + execution.partners.size()]).get());
            }
        }
        cursor += count;
    }

    // Keep partially covered modules for the next launch.

    execution.included = execution.partners.size();
    if (cursor < steps.size() && steps[cursor].index != 0) {
        --execution.included;
    }
    index += execution.included;
    return execution;
}

void Runtime::Impl::Execution::fail(std::unordered_set<std::string>& failed) const {
    failed.insert(module->name());
    for (const auto* partner : partners) {
        failed.insert(partner->name());
    }
}

void Runtime::Impl::Execution::commit() const {
    if (!planned) {
        return;
    }
    module->context()->runtime()->computeCommit();
    for (U64 i = 0; i < included; ++i) {
        partners[i]->context()->runtime()->computeCommit();
    }
}

void Runtime::Impl::recordRetry(const std::string& module, U64 session, Result result) {
    if (!session) {
        return;
    }
    std::lock_guard lock(timingControl->mutex);
    const auto index = timingControl->indices.find(module);
    if (session == timingControl->session.load(std::memory_order_acquire) && index != timingControl->indices.end()) {
        auto& activity = timingControl->nodes[index->second].activity;
        activity.timeouts += result == Result::TIMEOUT;
        activity.yields += result == Result::YIELD;
    }
}

void Runtime::Impl::recordWait(U64 session, const char* label, F64 elapsedMs) {
    std::lock_guard lock(timingControl->mutex);
    if (session == timingControl->session.load(std::memory_order_acquire)) {
        auto& wait = timingControl->waits[name];
        wait.label = label;
        ++wait.calls;
        wait.totalMs += elapsedMs;
        wait.peakMs = std::max(wait.peakMs, elapsedMs);
    }
}

void Runtime::Impl::record(const Execution& execution, U64 session, F32 elapsedMs, bool skipped, bool estimated) {
    const auto& module = execution.module;

    // Account for each distinct submission once, including partial fusion.

    std::lock_guard lock(timingControl->mutex);
    if (session != timingControl->session.load(std::memory_order_acquire)) {
        return;
    }
    auto& variants = timingControl->entries[module->name()];
    const auto& stages = execution.stages;
    const auto mapGroup = [&](U64 id) {
        const auto assign = [&](const Module* contributor, bool continuation) {
            const auto index = timingControl->indices.find(contributor->name());
            if (index != timingControl->indices.end()) {
                auto& node = timingControl->nodes[index->second];
                if (!continuation) {
                    node.firstGroup = id;
                }
                node.lastGroup = id;
            }
        };
        assign(module, execution.continuation);
        for (const auto* partner : execution.partners) {
            assign(partner, false);
        }
    };
    auto entry = std::ranges::find_if(variants, [&](const auto& candidate) {
        if (estimated != candidate.estimated) {
            return false;
        }
        if (stages.empty()) {
            return !candidate.launches();
        }
        return std::ranges::equal(candidate.stages, stages, [&](const auto& left, const auto& right) {
            return left.launch == right.launch && left.kernel == right.kernel &&
                   left.module == (right.module ? right.module : module)->name();
        });
    });
    if (entry == variants.end()) {
        // Keep totals exact even when a dynamic plan exceeds the detail budget.

        if (variants.size() >= kMaxVariantsPerModule || stages.size() > kMaxStagesPerEntry) {
            mapGroup(0);
            const U64 launches = stages.empty() ? 0 : stages.back().launch;
            const auto accumulate = [&](Timing::Totals& totals) {
                totals.totalMs += elapsedMs;
                ++totals.calls;
                totals.skipped += skipped;
                totals.launches += launches;
                totals.savedLaunches += stages.size() - launches;
            };
            accumulate(timingControl->unlisted[""]);
            std::unordered_set<std::string> blocks;
            const auto include = [&](const Module* contributor) {
                const auto owner = timingControl->owners.find(contributor->name());
                if (owner != timingControl->owners.end() && !owner->second.block.empty() &&
                    blocks.insert(owner->second.block).second) {
                    accumulate(timingControl->unlisted[owner->second.block]);
                }
            };
            include(module);
            for (const auto* partner : execution.partners) {
                include(partner);
            }
            return;
        }
        auto& added = variants.emplace_back();
        added.id = ++timingControl->nextId;
        added.runtime = name;
        added.device = GetDevicePrettyName(device);
        added.backend = GetRuntimePrettyName(backend);
        added.estimated = estimated;
        added.stages.reserve(stages.size());
        for (const auto& stage : stages) {
            added.stages.push_back({.module = (stage.module ? stage.module : module)->name(),
                                    .kernel = stage.kernel,
                                    .launch = stage.launch});
        }
        if (stages.empty()) {
            added.stages.push_back({.module = module->name()});
        }
        entry = std::prev(variants.end());
    }
    mapGroup(entry->id);
    ++entry->calls;
    entry->skipped += skipped;
    entry->totalMs += elapsedMs;
    entry->lastMs = elapsedMs;
    entry->peakMs = std::max(entry->peakMs, elapsedMs);
    const auto elapsed = std::chrono::steady_clock::now() - timingControl->started;
    entry->lastAtMs = std::chrono::duration<F64, std::milli>(elapsed).count();
}

bool Runtime::Impl::hasSkippedInputs(const std::shared_ptr<Module>& module,
                                     const std::unordered_set<std::string>& skippedModules,
                                     const std::unordered_set<std::string>& stalledModules) {
    if (skippedModules.empty() && stalledModules.empty()) {
        return false;
    }

    if ((module->taint() & Module::Taint::BUFFERED) != Module::Taint::CLEAN) {
        const auto& context = module->context();
        if (context && context->scheduler() && !context->scheduler()->bufferHasInput()) {
            return false;
        }
    }

    for (const auto& [_, link] : module->inputs()) {
        if (!link.producer.has_value()) {
            continue;
        }

        if (skippedModules.contains(link.producer->module) ||
            stalledModules.contains(link.producer->module)) {
            return true;
        }
    }

    return false;
}

const char* GetRuntimeName(const RuntimeType& runtime) {
    switch (runtime) {
        case RuntimeType::NATIVE:
            return "native";
        case RuntimeType::MLIR:
            return "mlir";
        case RuntimeType::PYTHON:
            return "python";
        default:
            return "none";
    }
}

const char* GetRuntimePrettyName(const RuntimeType& runtime){
    switch (runtime) {
        case RuntimeType::NATIVE:
            return "Native";
        case RuntimeType::MLIR:
            return "MLIR";
        case RuntimeType::PYTHON:
            return "Python";
        default:
            return "None";
    }
}

RuntimeType StringToRuntime(const std::string& runtime) {
    if (runtime == "native") {
        return RuntimeType::NATIVE;
    } else if (runtime == "mlir") {
        return RuntimeType::MLIR;
    } else if (runtime == "python") {
        return RuntimeType::PYTHON;
    } else {
        return RuntimeType::NONE;
    }
}

}  // namespace Jetstream
