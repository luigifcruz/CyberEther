#include "jetstream/runtime.hh"
#include "jetstream/detail/runtime_impl.hh"
#include "jetstream/module.hh"
#include "jetstream/module_context.hh"
#include "jetstream/scheduler_context.hh"
#include "jetstream/runtime_context.hh"
#include "timing.hh"

#include <algorithm>

namespace Jetstream {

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
    Module::Timing initial;
    initial.runtime = impl->name;
    initial.device = GetDevicePrettyName(impl->device);
    initial.backend = GetRuntimePrettyName(impl->backend);
    for (const auto& [name, module] : modules) {
        module->timing(initial, impl->timingControl);
    }

    return result;
}

std::shared_ptr<Runtime::TimingRequest> Runtime::requestTiming() {
    return impl->timingControl ? std::make_shared<TimingRequest>(impl->timingControl) : nullptr;
}

Result Runtime::destroy() {
    JST_DEBUG("[RUNTIME] Destroying runtime.");
    return impl->destroy();
}

Runtime::Context::Plan* Runtime::Context::preparePlan() {
    return nullptr;
}

void Runtime::Context::computeCommit() {}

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
            }
        }
    }
    if (steps.empty()) {
        return execution;
    }

    // Attribute each launch to its first dispatch.

    auto* owner = steps[cursor].plan;
    execution.planned = true;
    execution.fused = steps[cursor].index != 0;
    while (cursor < steps.size() && steps[cursor].plan == owner) {
        const auto count = owner->prepare(std::span(steps).subspan(cursor));
        execution.fused |= count > 1;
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

void Runtime::Impl::Execution::record(U64 session, F32 elapsedMs, bool skipped) const {
    std::string names;
    for (const auto* partner : partners) {
        if (!names.empty()) {
            names += ", ";
        }
        names += partner->name();
    }
    module->recordCycle(elapsedMs, skipped, fused, names, false, session);
    for (U64 i = 0; i < included; ++i) {
        partners[i]->recordCycle(0.0f, false, true, module->name(), true, session);
    }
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
