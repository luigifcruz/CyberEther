#include <jetstream/detail/runtime_impl.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/runtime_context_samurai.hh>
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
                   std::unordered_set<std::string>& failedModules) override;

 private:
    static inline std::shared_ptr<NativeCudaRuntimeContext> getRuntimeContext(const std::shared_ptr<Module>& module) {
        return std::dynamic_pointer_cast<NativeCudaRuntimeContext>(module->context()->runtime());
    }

    static inline std::shared_ptr<SamuraiRuntimeContext> getSamuraiContext(const std::shared_ptr<Module>& module) {
        return std::dynamic_pointer_cast<SamuraiRuntimeContext>(module->context()->runtime());
    }

    static inline Result initializeModule(const std::shared_ptr<Module>& module) {
        if (auto samurai = getSamuraiContext(module)) {
            samurai->setTargetDevice(DeviceType::CUDA);
            return samurai->computeInitialize();
        }
        return getRuntimeContext(module)->computeInitialize();
    }

    static inline Result submitModule(const std::shared_ptr<Module>& module, const cudaStream_t& s) {
        if (auto samurai = getSamuraiContext(module)) {
            return samurai->computeSubmit(static_cast<void*>(s));
        }
        return getRuntimeContext(module)->computeSubmit(s);
    }

    static inline Result deinitializeModule(const std::shared_ptr<Module>& module) {
        if (auto samurai = getSamuraiContext(module)) {
            return samurai->computeDeinitialize();
        }
        return getRuntimeContext(module)->computeDeinitialize();
    }

    Runtime::Modules modulesMap;
    std::vector<std::string> moduleNames;

    cudaStream_t stream = nullptr;
    std::unordered_map<std::string, std::pair<cudaEvent_t, cudaEvent_t>> eventMap;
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

    const auto cleanupModule = [&](const std::string& name,
                                   const std::shared_ptr<Module>& module) -> void {
        const auto result = deinitializeModule(module);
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

        const auto result = initializeModule(module);
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            cleanupModule(name, module);
            cleanupRuntime();
            return result;
        }

        Module::Timing timing;
        timing.runtime = this->name;
        timing.device = GetDevicePrettyName(device);
        timing.backend = GetRuntimePrettyName(backend);
        module->timing(timing);

        // Create events for module.

        cudaEvent_t startEvent;
        cudaEvent_t endEvent;

        JST_CUDA_CHECK(cudaEventCreate(&startEvent), [&]{
            cleanupModule(name, module);
            cleanupRuntime();
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't create start event for '{}': {}", name, err);
        });

        JST_CUDA_CHECK(cudaEventCreate(&endEvent), [&]{
            cudaEventDestroy(startEvent);
            cleanupModule(name, module);
            cleanupRuntime();
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't create end event for '{}': {}", name, err);
        });

        // Save module state.

        modulesMap[name] = module;
        moduleNames.push_back(name);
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

        const auto deinitializeResult = deinitializeModule(module);
        if (result == Result::SUCCESS && deinitializeResult != Result::SUCCESS &&
            deinitializeResult != Result::RELOAD) {
            result = deinitializeResult;
        }

        // Destroy events.

        auto& [startEvent, endEvent] = eventMap.at(name);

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
                                  std::unordered_set<std::string>& failedModules) {
    JST_CHECK(Backend::State<DeviceType::CUDA>()->activate());

    const auto& targetNames = modules.empty() ? moduleNames : modules;
    std::vector<std::string> executedModules;

    for (const auto& name : targetNames) {
        if (!modulesMap.contains(name)) {
            failedModules.insert(name);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Context for module '{}' not found.", name);
            return Result::ERROR;
        }

        const auto& module = modulesMap.at(name);

        if (skippedModules.contains(name) || stalledModules.contains(name)) {
            continue;
        }

        if (hasSkippedInputs(module, skippedModules, stalledModules)) {
            stalledModules.insert(name);
            continue;
        }

        auto& [startEvent, endEvent] = eventMap[name];

        JST_CUDA_CHECK(cudaEventRecord(startEvent, stream), [&]{
            failedModules.insert(name);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't record start event for '{}': {}", name, err);
        });

        const auto result = submitModule(module, stream);

        if (result == Result::YIELD || result == Result::TIMEOUT) {
            stalledModules.insert(name);
            continue;
        }

        if (result != Result::SUCCESS && result != Result::RELOAD && result != Result::SKIP) {
            failedModules.insert(name);
            return result;
        }

        JST_CUDA_CHECK(cudaEventRecord(endEvent, stream), [&]{
            failedModules.insert(name);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't record end event for '{}': {}", name, err);
        });

        JST_CUDA_CHECK(cudaGetLastError(), [&]{
            failedModules.insert(name);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Module kernel execution failed: {}", err);
        });

        executedModules.push_back(name);

        if (result == Result::SKIP) {
            skippedModules.insert(name);
        }
    }

    // Wait for all blocks to finish.

    JST_CUDA_CHECK(cudaStreamSynchronize(stream), [&]{
        JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't synchronize stream: {}", err);
    });

    // Check for any errors.

    JST_CUDA_CHECK(cudaGetLastError(), [&]{
        JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Runtime execution failed: {}", err);
    });

    // Register timings.

    for (const auto& name : executedModules) {
        auto& [startEvent, endEvent] = eventMap[name];

        F32 elapsedMs = 0;
        JST_CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, startEvent, endEvent), [&]{
            failedModules.insert(name);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_CUDA] Can't get elapsed time for '{}': {}", name, err);
        });

        modulesMap.at(name)->recordCycle(elapsedMs, skippedModules.contains(name));
    }

    return Result::SUCCESS;
}

std::shared_ptr<Runtime::Impl> NativeCudaRuntimeFactory() {
    return std::make_shared<NativeCudaRuntime>();
}

}  // namespace Jetstream
