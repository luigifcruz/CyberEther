#include <jetstream/detail/runtime_impl.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/backend/base.hh>
#include <jetstream/backend/devices/cuda/helpers.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/module.hh>

#include <chrono>

namespace Jetstream {

struct NativeCudaRuntime : public Runtime::Impl {
 public:
    virtual ~NativeCudaRuntime() = default;

    Result create(const Runtime::Modules& modules) override;
    Result destroy() override;

    Result compute(const std::vector<std::string>& modules,
                   std::unordered_set<std::string>& skippedModules,
                   std::unordered_set<std::string>& stalledModules,
                   std::unordered_set<std::string>& failedModules,
                   U64 timingSession) override;

 private:
    static inline std::shared_ptr<NativeCudaRuntimeContext> getRuntimeContext(const std::shared_ptr<Module>& module) {
        return std::dynamic_pointer_cast<NativeCudaRuntimeContext>(module->context()->runtime());
    }

    Result createEvents();

    Runtime::Modules modulesMap;
    std::vector<std::string> moduleNames;

    cudaStream_t stream = nullptr;
    std::unordered_map<std::string, std::pair<cudaEvent_t, cudaEvent_t>> eventMap;
    U64 eventSession = 0;
};

Result NativeCudaRuntime::create(const Runtime::Modules& modules) {
    JST_CHECK(Backend::State<DeviceType::CUDA>()->activate());

    // Create stream.

    JST_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), [&]{
        JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't create stream: {}", err);
    });

    // Initialize modules.

    modulesMap.clear();
    moduleNames.clear();
    eventMap.clear();
    eventSession = 0;

    const auto cleanupModule = [&](const std::string& name,
                                   const std::shared_ptr<Module>& module) -> void {
        const auto result = getRuntimeContext(module)->computeDeinitialize();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Failed to clean up module '{}' while creating runtime '{}'.",
                      name, this->name);
        }
    };

    const auto cleanupRuntime = [&]() -> void {
        const auto result = destroy();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Failed to clean up partially created runtime '{}'.",
                      this->name);
        }
    };

    for (const auto& [name, module] : modules) {
        // Check module and runtime compatibility.

        if (module->device() != DeviceType::CUDA || module->runtime() != RuntimeType::NATIVE) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Module '{}' is incompatible "
                      "(DeviceType::{}, RuntimeType::{}).", name, module->device(), module->runtime());
            cleanupRuntime();
            return Result::ERROR;
        }

        // Initialize module.

        const auto result = getRuntimeContext(module)->computeInitialize();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            cleanupModule(name, module);
            cleanupRuntime();
            return result;
        }

        // Save module state.

        modulesMap[name] = module;
        moduleNames.push_back(name);
    }

    return Result::SUCCESS;
}

Result NativeCudaRuntime::createEvents() {
    for (const auto& name : moduleNames) {
        if (eventMap.contains(name)) {
            continue;
        }

        // Create events for module.

        cudaEvent_t startEvent = nullptr;
        cudaEvent_t endEvent = nullptr;

        auto result = cudaEventCreate(&startEvent);
        const bool startCreated = result == cudaSuccess && startEvent;
        if (startCreated) {
            result = cudaEventCreate(&endEvent);
        }

        if (result != cudaSuccess || !endEvent) {
            // Clean up a partial pair and check for pending device errors.

            const auto pending = cudaGetLastError();
            if (startCreated) {
                JST_CUDA_CHECK(cudaEventDestroy(startEvent), [&]{
                    JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't destroy start event for '{}': {}.", name, err);
                });
            }

            if (pending != cudaSuccess && pending != result) {
                JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Runtime execution failed: {}.", cudaGetErrorString(pending));
                return Result::DEVICE_ERROR;
            }

            const auto* event = startCreated ? "end" : "start";
            if (result != cudaSuccess && result != cudaErrorMemoryAllocation &&
                result != cudaErrorNotSupported && result != cudaErrorInvalidValue) {
                JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't create {} event for '{}': {}.",
                          event,
                          name,
                          cudaGetErrorString(result));
                return Result::DEVICE_ERROR;
            }

            JST_WARN("[RUNTIME_IMPL_NATIVE_CUDA] Using wall time because the {} event for '{}' could not be created: {}.",
                     event,
                     name,
                     result == cudaSuccess ? "missing handle" : cudaGetErrorString(result));

            return Result::SUCCESS;
        }

        eventMap[name] = {startEvent, endEvent};
    }

    return Result::SUCCESS;
}

Result NativeCudaRuntime::destroy() {
    JST_CHECK(Backend::State<DeviceType::CUDA>()->activate());

    // Deinitalize modules.

    Result result = Result::SUCCESS;
    for (auto it = moduleNames.rbegin(); it != moduleNames.rend(); ++it) {
        const auto& name = *it;
        const auto& module = modulesMap.at(name);

        // Deinitialize module.

        const auto deinitializeResult =
            getRuntimeContext(module)->computeDeinitialize();
        if (result == Result::SUCCESS && deinitializeResult != Result::SUCCESS &&
            deinitializeResult != Result::RELOAD) {
            result = deinitializeResult;
        }

        // Destroy events.

        const auto events = eventMap.find(name);
        if (events == eventMap.end()) {
            continue;
        }
        const auto& [startEvent, endEvent] = events->second;

        const auto startEventResult = cudaEventDestroy(startEvent);
        if (startEventResult != cudaSuccess) {
            if (result == Result::SUCCESS) {
                result = Result::ERROR;
            }
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't destroy start event for '{}': {}",
                      name, cudaGetErrorString(startEventResult));
        }

        const auto endEventResult = cudaEventDestroy(endEvent);
        if (endEventResult != cudaSuccess) {
            if (result == Result::SUCCESS) {
                result = Result::ERROR;
            }
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't destroy end event for '{}': {}",
                      name, cudaGetErrorString(endEventResult));
        }
    }

    // Destroy stream.

    if (stream != nullptr) {
        const auto streamResult = cudaStreamDestroy(stream);
        if (streamResult != cudaSuccess) {
            if (result == Result::SUCCESS) {
                result = Result::ERROR;
            }
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't destroy stream: {}",
                      cudaGetErrorString(streamResult));
        }
        stream = nullptr;
    }

    // Clear module state.

    modulesMap.clear();
    moduleNames.clear();
    eventMap.clear();

    return result;
}

Result NativeCudaRuntime::compute(const std::vector<std::string>& modules,
                                  std::unordered_set<std::string>& skippedModules,
                                  std::unordered_set<std::string>& stalledModules,
                                  std::unordered_set<std::string>& failedModules,
                                  U64 timingSession) {
    JST_CHECK(Backend::State<DeviceType::CUDA>()->activate());

    // Create timing events.

    if (timingSession && eventSession != timingSession && eventMap.size() != moduleNames.size()) {
        JST_CHECK(createEvents());
        eventSession = timingSession;
    }

    const bool useEvents = timingSession && eventMap.size() == moduleNames.size();
    const auto& targetNames = modules.empty() ? moduleNames : modules;
    std::vector<std::pair<const std::string&, Execution>> executedModules;
    Sequence sequence{modulesMap, targetNames, skippedModules, stalledModules, timingSession};

    using Clock = std::chrono::steady_clock;
    const auto t0 = timingSession && !useEvents ? Clock::now() : Clock::time_point{};
    Result moduleResult = Result::SUCCESS;

    for (U64 index = 0; index < targetNames.size(); ++index) {
        const auto& name = targetNames[index];
        if (!modulesMap.contains(name)) {
            failedModules.insert(name);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Context for module '{}' not found.", name);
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

        auto execution = sequence.next(index);
        const auto* events = useEvents ? &eventMap.at(name) : nullptr;
        if (events) {
            JST_CUDA_CHECK(cudaEventRecord(events->first, stream), [&]{
                execution.fail(failedModules);
                JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't record start event for '{}': {}", name, err);
            });
        }

        const auto result = execution.submit(getRuntimeContext(module), stream, timingSession);

        if (result == Result::YIELD || result == Result::TIMEOUT) {
            recordRetry(name, timingSession, result);
            stalledModules.insert(name);
            continue;
        }

        if (result != Result::SUCCESS && result != Result::RELOAD && result != Result::SKIP) {
            execution.fail(failedModules);
            moduleResult = result;
            break;
        }

        if (events) {
            JST_CUDA_CHECK(cudaEventRecord(events->second, stream), [&]{
                execution.fail(failedModules);
                JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't record end event for '{}': {}", name, err);
            });
        }

        JST_CUDA_CHECK(cudaGetLastError(), [&]{
            execution.fail(failedModules);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Module kernel execution failed: {}", err);
        });

        executedModules.emplace_back(name, std::move(execution));

        if (result == Result::SKIP) {
            skippedModules.insert(name);
        }
    }

    // Wait for all blocks to finish.

    const auto waitStart = timingSession ? Clock::now() : Clock::time_point{};
    JST_CUDA_CHECK(cudaStreamSynchronize(stream), [&]{
        for (const auto& entry : executedModules) {
            entry.second.fail(failedModules);
        }
        JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't synchronize stream: {}", err);
    });

    const auto waitEnd = timingSession ? Clock::now() : Clock::time_point{};

    // Check for any errors.

    JST_CUDA_CHECK(cudaGetLastError(), [&]{
        for (const auto& entry : executedModules) {
            entry.second.fail(failedModules);
        }
        JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Runtime execution failed: {}", err);
    });

    if (moduleResult == Result::DEVICE_ERROR) {
        return moduleResult;
    }

    // Commit completed plans.

    for (const auto& entry : executedModules) {
        entry.second.commit();
    }

    // Register timings.

    if (!timingSession) {
        return moduleResult;
    }
    recordWait(timingSession, "Stream sync", std::chrono::duration<F64, std::milli>(waitEnd - waitStart).count());
    if (executedModules.empty()) {
        return moduleResult;
    }

    if (!useEvents) {
        const F32 wallMs = std::chrono::duration<F32, std::milli>(Clock::now() - t0).count();
        const F32 elapsedMs = wallMs / static_cast<F32>(executedModules.size());
        for (const auto& [name, execution] : executedModules) {
            record(execution, timingSession, elapsedMs, skippedModules.contains(name), true);
        }
        return moduleResult;
    }

    for (const auto& [name, execution] : executedModules) {
        const auto& [startEvent, endEvent] = eventMap.at(name);

        F32 elapsedMs = 0;
        JST_CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, startEvent, endEvent), [&]{
            execution.fail(failedModules);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't get elapsed time for '{}': {}", name, err);
        });

        record(execution, timingSession, elapsedMs, skippedModules.contains(name));
    }

    return moduleResult;
}

std::shared_ptr<Runtime::Impl> NativeCudaRuntimeFactory() {
    return std::make_shared<NativeCudaRuntime>();
}

}  // namespace Jetstream
