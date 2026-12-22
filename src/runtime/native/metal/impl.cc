#include <jetstream/backend/base.hh>
#include <jetstream/backend/devices/metal/base.hh>
#include <jetstream/detail/runtime_impl.hh>
#include <jetstream/module.hh>
#include <jetstream/module_context.hh>
#include <jetstream/runtime_context_native_metal.hh>
#include <jetstream/scheduler_context.hh>

#include <chrono>

namespace Jetstream {

namespace {

constexpr F64 kMillisecondsPerSecond = 1e3;

}  // namespace

struct NativeMetalRuntime : public Runtime::Impl {
 public:
    virtual ~NativeMetalRuntime() {
        (void)destroy();
    }

    Result create(const Runtime::Modules& modules) override;
    Result destroy() override;

    Result compute(const std::vector<std::string>& modules,
                   std::unordered_set<std::string>& skippedModules,
                   std::unordered_set<std::string>& stalledModules,
                   std::unordered_set<std::string>& failedModules,
                   U64 timingSession) override;

 private:
    static inline std::shared_ptr<NativeMetalRuntimeContext> getRuntimeContext(const std::shared_ptr<Module>& module) {
        if (!module || !module->context()) {
            return nullptr;
        }
        return std::dynamic_pointer_cast<NativeMetalRuntimeContext>(module->context()->runtime());
    }

    static inline Result initializeModule(const std::shared_ptr<Module>& module) {
        auto ctx = getRuntimeContext(module);
        if (!ctx) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Module is missing NativeMetalRuntimeContext.");
            return Result::ERROR;
        }
        return ctx->computeInitialize();
    }

    static inline Result deinitializeModule(const std::shared_ptr<Module>& module) {
        auto ctx = getRuntimeContext(module);
        if (!ctx) {
            return Result::SUCCESS;
        }
        return ctx->computeDeinitialize();
    }

    Runtime::Modules modulesMap;
    std::vector<std::string> moduleNames;

    MTL::CommandQueue* commandQueue = nullptr;
};

Result NativeMetalRuntime::create(const Runtime::Modules& modules) {
    if (commandQueue != nullptr) {
        JST_CHECK(destroy());
    }

    const auto& state = Backend::State<DeviceType::Metal>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Metal backend is not available.");
        return Result::ERROR;
    }

    // Create command queue.

    commandQueue = state->getDevice()->newCommandQueue();
    if (!commandQueue) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Failed to create Metal command queue.");
        return Result::ERROR;
    }

    modulesMap.clear();
    moduleNames.clear();

    const auto cleanupModule = [&](const std::string& name,
                                   const std::shared_ptr<Module>& module) {
        const auto result = deinitializeModule(module);
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Failed to clean up module '{}' while creating runtime '{}'.",
                      name, this->name);
        }
    };

    const auto cleanupRuntime = [&]() {
        const auto result = destroy();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Failed to clean up partially created runtime '{}'.",
                      this->name);
        }
    };

    for (const auto& [name, module] : modules) {
        if (!module || module->device() != DeviceType::Metal ||
            module->runtime() != RuntimeType::NATIVE ||
            !getRuntimeContext(module)) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Module '{}' is incompatible "
                      "(DeviceType::{}, RuntimeType::{}).", name,
                      module ? module->device() : DeviceType::None,
                      module ? module->runtime() : RuntimeType::NONE);
            cleanupRuntime();
            return Result::ERROR;
        }

        try {
            const auto result = initializeModule(module);
            if (result != Result::SUCCESS && result != Result::RELOAD) {
                cleanupModule(name, module);
                cleanupRuntime();
                return result;
            }
        } catch (...) {
            cleanupModule(name, module);
            cleanupRuntime();
            throw;
        }

        modulesMap[name] = module;
        moduleNames.push_back(name);
    }

    return Result::SUCCESS;
}

Result NativeMetalRuntime::destroy() {
    if (commandQueue == nullptr && moduleNames.empty()) {
        return Result::SUCCESS;
    }

    Result result = Result::SUCCESS;

    for (auto it = moduleNames.rbegin(); it != moduleNames.rend(); ++it) {
        const auto& module = modulesMap.at(*it);
        const auto deinitializeResult = deinitializeModule(module);
        if (result == Result::SUCCESS && deinitializeResult != Result::SUCCESS &&
            deinitializeResult != Result::RELOAD) {
            result = deinitializeResult;
        }
    }

    if (commandQueue != nullptr) {
        commandQueue->release();
        commandQueue = nullptr;
    }

    modulesMap.clear();
    moduleNames.clear();

    return result;
}

Result NativeMetalRuntime::compute(const std::vector<std::string>& modules,
                                   std::unordered_set<std::string>& skippedModules,
                                   std::unordered_set<std::string>& stalledModules,
                                   std::unordered_set<std::string>& failedModules,
                                   U64 timingSession) {
    if (commandQueue == nullptr) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Runtime is not initialized.");
        return Result::ERROR;
    }

    const auto& state = Backend::State<DeviceType::Metal>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Metal backend is not available.");
        return Result::ERROR;
    }

    const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    const auto& targetNames = modules.empty() ? moduleNames : modules;
    struct CommittedEntry {
        const std::string& name;
        MTL::CommandBuffer* commandBuffer = nullptr;
        bool completed = false;
        Execution execution;
    };
    std::vector<CommittedEntry> committedEntries;
    Sequence sequence{modulesMap, targetNames, skippedModules, stalledModules, timingSession};

    Result moduleResult = Result::SUCCESS;

    // Submit modules.

    using Clock = std::chrono::steady_clock;
    const auto t0 = timingSession ? Clock::now() : Clock::time_point{};
    U64 completed = 0;
    for (U64 index = 0; index < targetNames.size(); ++index) {
        const auto& name = targetNames[index];
        if (!modulesMap.contains(name)) {
            failedModules.insert(name);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Context for module '{}' not found.", name);
            moduleResult = Result::ERROR;
            break;
        }

        const auto& module = modulesMap.at(name);

        if (skippedModules.contains(name) || stalledModules.contains(name)) {
            continue;
        }

        if (hasSkippedInputs(module, skippedModules, stalledModules)) {
            stalledModules.insert(name);
            continue;
        }

        MTL::CommandBuffer* commandBuffer = commandQueue->commandBuffer();
        if (!commandBuffer) {
            failedModules.insert(name);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Failed to create command buffer for module '{}'.", name);
            moduleResult = Result::ERROR;
            break;
        }

        const auto context = getRuntimeContext(module);
        if (!context) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Module is missing NativeMetalRuntimeContext.");
            failedModules.insert(name);
            moduleResult = Result::ERROR;
            break;
        }
        auto execution = sequence.next(index);
        const auto result = execution.submit(context, commandBuffer, timingSession);

        if (result == Result::YIELD || result == Result::TIMEOUT) {
            recordRetry(name, timingSession, result);
            commandBuffer->commit();
            committedEntries.push_back({name, commandBuffer, false, std::move(execution)});
            stalledModules.insert(name);
            continue;
        }

        if (result != Result::SUCCESS && result != Result::RELOAD && result != Result::SKIP) {
            execution.fail(failedModules);
            moduleResult = result;
            break;
        }

        commandBuffer->commit();
        committedEntries.push_back({name, commandBuffer, true, std::move(execution)});
        ++completed;

        if (result == Result::SKIP) {
            skippedModules.insert(name);
        }
    }

    // Wait for completion once at the end of the cycle and check every committed buffer.

    const auto waitStart = timingSession ? Clock::now() : Clock::time_point{};
    if (!committedEntries.empty()) {
        committedEntries.back().commandBuffer->waitUntilCompleted();
        const auto waitEnd = timingSession ? Clock::now() : Clock::time_point{};
        for (const auto& entry : committedEntries) {
            if (entry.commandBuffer->status() == MTL::CommandBufferStatusError) {
                const NS::Error* error = entry.commandBuffer->error();
                JST_ERROR("[RUNTIME_IMPL_NATIVE_METAL] Command buffer execution failed for '{}': {}",
                          entry.name,
                          error ? error->localizedDescription()->utf8String() : "unknown error");
                entry.execution.fail(failedModules);
                moduleResult = Result::DEVICE_ERROR;
            }
        }
        if (timingSession && moduleResult != Result::DEVICE_ERROR) {
            recordWait(timingSession, "Command buffer", std::chrono::duration<F64, std::milli>(waitEnd - waitStart).count());
        }
    }

    if (moduleResult == Result::DEVICE_ERROR) {
        return moduleResult;
    }

    // Commit completed plans and register timings.

    const F32 fallbackMs = timingSession && completed
                               ? std::chrono::duration<F32, std::milli>(Clock::now() - t0).count() / static_cast<F32>(completed)
                               : 0.0f;
    for (const auto& entry : committedEntries) {
        if (!entry.completed) {
            continue;
        }
        entry.execution.commit();
        if (!timingSession) {
            continue;
        }
        const F64 startTime = entry.commandBuffer->GPUStartTime();
        const F64 endTime = entry.commandBuffer->GPUEndTime();
        const bool measured = endTime >= startTime && startTime > 0.0;
        const F32 elapsedMs = measured ? static_cast<F32>((endTime - startTime) * kMillisecondsPerSecond) : fallbackMs;
        record(entry.execution, timingSession, elapsedMs, skippedModules.contains(entry.name), !measured);
    }

    return moduleResult;
}

std::shared_ptr<Runtime::Impl> NativeMetalRuntimeFactory() {
    return std::make_shared<NativeMetalRuntime>();
}

}  // namespace Jetstream
