#include <jetstream/backend/base.hh>
#include <jetstream/backend/devices/vulkan/base.hh>
#include <jetstream/backend/devices/vulkan/helpers.hh>
#include <jetstream/detail/runtime_impl.hh>
#include <jetstream/module.hh>
#include <jetstream/module_context.hh>
#include <jetstream/runtime_context_native_vulkan.hh>
#include <jetstream/scheduler_context.hh>

#include <chrono>
#include <mutex>

namespace Jetstream {

namespace {

constexpr U32 kQueriesPerModule = 2;
constexpr U32 kUntimed = ~0u;
constexpr F64 kNanosecondsPerMillisecond = 1e6;

}  // namespace

struct NativeVulkanRuntime : public Runtime::Impl {
 public:
    virtual ~NativeVulkanRuntime() {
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
    static inline std::shared_ptr<NativeVulkanRuntimeContext> getRuntimeContext(const std::shared_ptr<Module>& module) {
        if (!module || !module->context()) {
            return nullptr;
        }
        return std::dynamic_pointer_cast<NativeVulkanRuntimeContext>(module->context()->runtime());
    }

    static inline Result initializeModule(const std::shared_ptr<Module>& module) {
        auto ctx = getRuntimeContext(module);
        if (!ctx) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Module is missing NativeVulkanRuntimeContext.");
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

    static VkResult waitForFenceHybrid(VkDevice device, VkFence fence) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
        for (;;) {
            const VkResult status = vkGetFenceStatus(device, fence);
            if (status != VK_NOT_READY) {
                return status;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
        }
        return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    void resetPendingTouchedContexts() {
        for (const auto& ctx : pendingTouchedContexts) {
            ctx->resetDescriptorPools();
        }
        pendingTouchedContexts.clear();
    }

    Runtime::Modules modulesMap;
    std::vector<std::string> moduleNames;
    std::vector<std::shared_ptr<NativeVulkanRuntimeContext>> pendingTouchedContexts;

    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    U32 queryCount = 0;
    U64 querySession = 0;
    F32 timestampPeriod = 0.0f;
    U64 timestampMask = 0;
    bool submissionPending = false;
};

Result NativeVulkanRuntime::create(const Runtime::Modules& modules) {
    if (commandPool != VK_NULL_HANDLE || fence != VK_NULL_HANDLE) {
        JST_CHECK(destroy());
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Vulkan backend is not available.");
        return Result::ERROR;
    }

    VkDevice vkDevice = state->getDevice();

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = state->getComputeQueueFamily();
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool createdPool = VK_NULL_HANDLE;
    if (vkCreateCommandPool(vkDevice, &poolInfo, nullptr, &createdPool) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to create command pool.");
        return Result::ERROR;
    }

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = createdPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer allocatedCmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(vkDevice, &allocInfo, &allocatedCmd) != VK_SUCCESS) {
        vkDestroyCommandPool(vkDevice, createdPool, nullptr);
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to allocate command buffer.");
        return Result::ERROR;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence createdFence = VK_NULL_HANDLE;
    if (vkCreateFence(vkDevice, &fenceInfo, nullptr, &createdFence) != VK_SUCCESS) {
        vkDestroyCommandPool(vkDevice, createdPool, nullptr);
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to create fence.");
        return Result::ERROR;
    }

    commandPool = createdPool;
    commandBuffer = allocatedCmd;
    fence = createdFence;

    modulesMap.clear();
    moduleNames.clear();

    const auto cleanupModule = [&](const std::string& name,
                                   const std::shared_ptr<Module>& module) {
        const auto result = deinitializeModule(module);
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to clean up module '{}' while creating runtime '{}'.",
                      name, this->name);
        }
    };

    const auto cleanupRuntime = [&]() {
        const auto result = destroy();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to clean up partially created runtime '{}'.",
                      this->name);
        }
    };

    for (const auto& [name, module] : modules) {
        if (!module || module->device() != DeviceType::Vulkan ||
            module->runtime() != RuntimeType::NATIVE ||
            !getRuntimeContext(module)) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Module '{}' is incompatible "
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

    // Check timestamp support.

    querySession = 0;
    const auto& limits = state->getPhysicalDeviceProperties().limits;
    const U32 timestampBits = state->getComputeTimestampValidBits();
    if (limits.timestampComputeAndGraphics && limits.timestampPeriod > 0.0f && timestampBits > 0 &&
        !moduleNames.empty()) {
        queryCount = static_cast<U32>(moduleNames.size() * kQueriesPerModule);
        timestampPeriod = limits.timestampPeriod;
        timestampMask = timestampBits >= 64 ? ~U64{0} : (U64{1} << timestampBits) - 1;
    }

    return Result::SUCCESS;
}

Result NativeVulkanRuntime::destroy() {
    if (commandPool == VK_NULL_HANDLE && fence == VK_NULL_HANDLE &&
        moduleNames.empty() && !submissionPending) {
        return Result::SUCCESS;
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    Result result = Result::SUCCESS;
    bool queueIdle = true;

    if (state->isAvailable() && (submissionPending || commandPool != VK_NULL_HANDLE || fence != VK_NULL_HANDLE)) {
        VkDevice device = state->getDevice();
        if (submissionPending && fence != VK_NULL_HANDLE) {
            const VkResult waitRes = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
            if (waitRes == VK_SUCCESS || waitRes == VK_ERROR_DEVICE_LOST) {
                submissionPending = false;
                if (waitRes == VK_ERROR_DEVICE_LOST) {
                    result = Result::ERROR;
                }
            } else {
                result = Result::ERROR;
            }
        }
        const VkResult idleRes = Backend::QueueWaitIdle(state->getComputeQueue());
        if (idleRes == VK_SUCCESS || idleRes == VK_ERROR_DEVICE_LOST) {
            submissionPending = false;
            queueIdle = true;
            if (idleRes == VK_ERROR_DEVICE_LOST) {
                result = Result::ERROR;
            }
        } else {
            queueIdle = false;
            result = Result::ERROR;
        }
    }

    if (queueIdle) {
        for (auto it = moduleNames.rbegin(); it != moduleNames.rend(); ++it) {
            const auto& module = modulesMap.at(*it);
            const auto deinitializeResult = deinitializeModule(module);
            if (result == Result::SUCCESS && deinitializeResult != Result::SUCCESS &&
                deinitializeResult != Result::RELOAD) {
                result = deinitializeResult;
            }
        }

        if (state->isAvailable()) {
            VkDevice device = state->getDevice();
            if (fence != VK_NULL_HANDLE) {
                vkDestroyFence(device, fence, nullptr);
                fence = VK_NULL_HANDLE;
            }
            if (queryPool != VK_NULL_HANDLE) {
                vkDestroyQueryPool(device, queryPool, nullptr);
                queryPool = VK_NULL_HANDLE;
            }
            queryCount = 0;
            if (commandPool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, commandPool, nullptr);
                commandPool = VK_NULL_HANDLE;
                commandBuffer = VK_NULL_HANDLE;
            }
        }

        modulesMap.clear();
        moduleNames.clear();
        pendingTouchedContexts.clear();
    }

    return result;
}

Result NativeVulkanRuntime::compute(const std::vector<std::string>& modules,
                                    std::unordered_set<std::string>& skippedModules,
                                    std::unordered_set<std::string>& stalledModules,
                                    std::unordered_set<std::string>& failedModules,
                                    U64 timingSession) {
    if (commandBuffer == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Runtime is not initialized.");
        return Result::ERROR;
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Vulkan backend is not available.");
        return Result::ERROR;
    }

    VkDevice device = state->getDevice();
    VkQueue queue = state->getComputeQueue();

    if (submissionPending) {
        if (vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Previous compute submission is still pending.");
            return Result::ERROR;
        }
        submissionPending = false;
        resetPendingTouchedContexts();
    }

    // Create timestamp queries.

    if (timingSession && queryCount && queryPool == VK_NULL_HANDLE && querySession != timingSession) {
        VkQueryPoolCreateInfo queryInfo{};
        queryInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queryInfo.queryCount = queryCount;

        VkQueryPool createdPool = VK_NULL_HANDLE;
        const auto result = vkCreateQueryPool(device, &queryInfo, nullptr, &createdPool);
        if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            JST_WARN("[RUNTIME_IMPL_NATIVE_VULKAN] Using wall time because timestamp query pool allocation failed: {}.",
                     JstVkResultToString(result));
            querySession = timingSession;
        } else if (result != VK_SUCCESS) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to create timestamp query pool: {} ({}).",
                      JstVkResultToString(result),
                      static_cast<I32>(result));
            return result == VK_ERROR_DEVICE_LOST ? Result::DEVICE_ERROR : Result::ERROR;
        } else if (createdPool == VK_NULL_HANDLE) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Timestamp query pool creation returned a null handle.");
            return Result::ERROR;
        } else {
            queryPool = createdPool;
        }
    }

    if (vkResetCommandBuffer(commandBuffer, 0) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to reset command buffer.");
        return Result::ERROR;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to begin command buffer.");
        return Result::ERROR;
    }

    const bool useQueries = timingSession && queryPool != VK_NULL_HANDLE;
    if (useQueries) {
        vkCmdResetQueryPool(commandBuffer, queryPool, 0, queryCount);
    }

    const auto& targetNames = modules.empty() ? moduleNames : modules;
    std::vector<std::pair<const std::string&, Execution>> executedModules;
    Sequence sequence{modulesMap, targetNames, skippedModules, stalledModules, timingSession};
    std::vector<U32> executedQueries;
    U32 nextQuery = 0;

    using Clock = std::chrono::steady_clock;
    const auto t0 = timingSession ? Clock::now() : Clock::time_point{};
    Result moduleResult = Result::SUCCESS;

    for (U64 index = 0; index < targetNames.size(); ++index) {
        const auto& name = targetNames[index];
        if (!modulesMap.contains(name)) {
            failedModules.insert(name);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Context for module '{}' not found.", name);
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

        const auto context = getRuntimeContext(module);
        if (!context) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Module is missing NativeVulkanRuntimeContext.");
            failedModules.insert(name);
            moduleResult = Result::ERROR;
            break;
        }
        pendingTouchedContexts.push_back(context);

        auto execution = sequence.next(index);
        const U32 startQuery = nextQuery;
        const bool timed = useQueries && startQuery + 1 < queryCount;
        if (timed) {
            vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, startQuery);
        }

        const auto result = execution.submit(context, commandBuffer, timingSession);

        if (timed) {
            vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, startQuery + 1);
            nextQuery += kQueriesPerModule;
        }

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

        executedModules.emplace_back(name, std::move(execution));
        if (timingSession) {
            executedQueries.push_back(timed ? startQuery : kUntimed);
        }
        if (result == Result::SKIP) {
            skippedModules.insert(name);
        }
    }

    if (moduleResult == Result::DEVICE_ERROR) {
        resetPendingTouchedContexts();
        return moduleResult;
    }

    // Ensure GPU compute and transfer writes are visible to subsequent host reads / transfers.
    VkMemoryBarrier hostBarrier{};
    hostBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    hostBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,
                         1, &hostBarrier,
                         0, nullptr,
                         0, nullptr);

    if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to end command buffer.");
        resetPendingTouchedContexts();
        return Result::ERROR;
    }

    if (vkResetFences(device, 1, &fence) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to reset fence.");
        resetPendingTouchedContexts();
        return Result::ERROR;
    }

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    const VkResult submitRes = Backend::QueueSubmit(queue, submitInfo, fence);
    if (submitRes != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to submit compute command buffer.");
        if (submitRes == VK_ERROR_DEVICE_LOST) {
            submissionPending = true;
        } else {
            resetPendingTouchedContexts();
        }
        return Result::ERROR;
    }
    submissionPending = true;

    const auto waitStart = timingSession ? Clock::now() : Clock::time_point{};
    if (waitForFenceHybrid(device, fence) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed while waiting for compute fence.");
        return Result::ERROR;
    }
    submissionPending = false;

    if (timingSession) {
        recordWait(timingSession, "Fence", std::chrono::duration<F64, std::milli>(Clock::now() - waitStart).count());
    }
    resetPendingTouchedContexts();

    // Commit completed plans.

    for (const auto& entry : executedModules) {
        entry.second.commit();
    }

    // Register timings.

    if (!timingSession) {
        return moduleResult;
    }

    std::vector<U64> timestamps;
    if (nextQuery > 0) {
        timestamps.resize(nextQuery);
        const VkResult queryResult = vkGetQueryPoolResults(device, queryPool, 0, nextQuery,
                                                           timestamps.size() * sizeof(U64), timestamps.data(),
                                                           sizeof(U64), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (queryResult != VK_SUCCESS) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Can't read module timestamps.");
            timestamps.clear();
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const F32 wallMs = std::chrono::duration<F32, std::milli>(t1 - t0).count();
    const F32 fallbackMs = executedModules.empty() ? 0.0f : (wallMs / static_cast<F32>(executedModules.size()));

    for (std::size_t i = 0; i < executedModules.size(); ++i) {
        const auto& [name, execution] = executedModules[i];
        const U32 startQuery = executedQueries[i];
        F32 elapsedMs = fallbackMs;
        const bool measured = startQuery != kUntimed && startQuery + 1 < timestamps.size();
        if (measured) {
            const U64 ticks = (timestamps[startQuery + 1] - timestamps[startQuery]) & timestampMask;
            elapsedMs = static_cast<F32>(static_cast<F64>(ticks) * timestampPeriod / kNanosecondsPerMillisecond);
        }
        record(execution, timingSession, elapsedMs, skippedModules.contains(name), !measured);
    }

    return moduleResult;
}

std::shared_ptr<Runtime::Impl> NativeVulkanRuntimeFactory() {
    return std::make_shared<NativeVulkanRuntime>();
}

}  // namespace Jetstream
