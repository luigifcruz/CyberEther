#ifndef JETSTREAM_BACKEND_DEVICE_VULKAN_HELPERS_HH
#define JETSTREAM_BACKEND_DEVICE_VULKAN_HELPERS_HH

#include <set>
#include <mutex>
#include <optional>
#include <vector>
#include <thread>
#include <functional>
#include <string>

#include "jetstream/types.hh"
#include "jetstream/macros.hh"
#include "jetstream/platform.hh"

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

#include "jetstream/logger.hh"

static inline const char* JstVkResultToString(VkResult input_value) {
    switch ((VkResult)input_value) {
        case VK_ERROR_DEVICE_LOST:
            return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_EXTENSION_NOT_PRESENT:
            return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT:
            return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_FORMAT_NOT_SUPPORTED:
            return "VK_ERROR_FORMAT_NOT_SUPPORTED";
        case VK_ERROR_FRAGMENTATION_EXT:
            return "VK_ERROR_FRAGMENTATION_EXT";
        case VK_ERROR_FRAGMENTED_POOL:
            return "VK_ERROR_FRAGMENTED_POOL";
        case VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT:
            return "VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT";
        case VK_ERROR_INCOMPATIBLE_DISPLAY_KHR:
            return "VK_ERROR_INCOMPATIBLE_DISPLAY_KHR";
        case VK_ERROR_INCOMPATIBLE_DRIVER:
            return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_INITIALIZATION_FAILED:
            return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_INVALID_DEVICE_ADDRESS_EXT:
            return "VK_ERROR_INVALID_DEVICE_ADDRESS_EXT";
        case VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT:
            return "VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT";
        case VK_ERROR_INVALID_EXTERNAL_HANDLE:
            return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
        case VK_ERROR_INVALID_SHADER_NV:
            return "VK_ERROR_INVALID_SHADER_NV";
        case VK_ERROR_LAYER_NOT_PRESENT:
            return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_MEMORY_MAP_FAILED:
            return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_NATIVE_WINDOW_IN_USE_KHR:
            return "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR";
        case VK_ERROR_NOT_PERMITTED_EXT:
            return "VK_ERROR_NOT_PERMITTED_EXT";
        case VK_ERROR_OUT_OF_DATE_KHR:
            return "VK_ERROR_OUT_OF_DATE_KHR";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY:
            return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_OUT_OF_HOST_MEMORY:
            return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_POOL_MEMORY:
            return "VK_ERROR_OUT_OF_POOL_MEMORY";
        case VK_ERROR_SURFACE_LOST_KHR:
            return "VK_ERROR_SURFACE_LOST_KHR";
        case VK_ERROR_TOO_MANY_OBJECTS:
            return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_VALIDATION_FAILED_EXT:
            return "VK_ERROR_VALIDATION_FAILED_EXT";
        case VK_EVENT_RESET:
            return "VK_EVENT_RESET";
        case VK_EVENT_SET:
            return "VK_EVENT_SET";
        case VK_INCOMPLETE:
            return "VK_INCOMPLETE";
        case VK_NOT_READY:
            return "VK_NOT_READY";
        case VK_SUBOPTIMAL_KHR:
            return "VK_SUBOPTIMAL_KHR";
        case VK_SUCCESS:
            return "VK_SUCCESS";
        case VK_TIMEOUT:
            return "VK_TIMEOUT";
        default:
            return "Unhandled VkResult";
    }
}

#ifndef JST_VK_CHECK
#define JST_VK_CHECK(f, callback) { \
    VkResult err = (f); \
    if (err != VK_SUCCESS) { \
    callback(); \
    JST_ERROR("[VULKAN] Error code: {}", JstVkResultToString(err)); \
    return Result::ERROR; \
    } \
}
#endif  // JST_VK_CHECK

#ifndef JST_VK_CHECK_THROW
#define JST_VK_CHECK_THROW(f, callback) { \
    VkResult err = (f); \
    if (err != VK_SUCCESS) { \
    callback(); \
    JST_FATAL("[VULKAN] Error code: {}", JstVkResultToString(err)); \
    JST_CHECK_THROW(Result::FATAL); \
    } \
}
#endif  // JST_VK_CHECK_THROW

namespace Jetstream::Backend {

JETSTREAM_API VkResult QueueSubmit(VkQueue queue, const VkSubmitInfo& submitInfo, VkFence fence);
JETSTREAM_API VkResult QueuePresent(VkQueue queue, const VkPresentInfoKHR& presentInfo);
JETSTREAM_API VkResult QueueWaitIdle(VkQueue queue);
JETSTREAM_API VkResult DeviceWaitIdle(VkDevice device);
JETSTREAM_API std::optional<U32> QueueFamilyForQueue(VkDevice device, VkPhysicalDevice physicalDevice, VkQueue queue);

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicFamily;
    std::optional<uint32_t> computeFamily;
    std::optional<uint32_t> presentFamily;
    U32 computeTimestampValidBits = 0;

    bool isComplete() const {
        return graphicFamily.has_value() &&
               computeFamily.has_value() &&
               presentFamily.has_value();
    }
};

inline QueueFamilyIndices SelectQueueFamilies(const std::vector<VkQueueFamilyProperties>& families) {
    QueueFamilyIndices indices;

    for (U32 i = 0; i < families.size(); ++i) {
        const auto& family = families[i];
        if (family.queueCount == 0 || !(family.queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            continue;
        }

        // The renderer also dispatches compute work on its graphics queue.
        if (family.queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            if (!indices.graphicFamily) {
                indices.graphicFamily = i;
                indices.presentFamily = i;
            }
        } else if (!indices.computeFamily ||
                   (indices.computeTimestampValidBits == 0 && family.timestampValidBits > 0)) {
            indices.computeFamily = i;
            indices.computeTimestampValidBits = family.timestampValidBits;
        }
    }

    if (!indices.computeFamily && indices.graphicFamily) {
        indices.computeFamily = indices.graphicFamily;
        indices.computeTimestampValidBits = families[*indices.graphicFamily].timestampValidBits;
    }

    return indices;
}

inline QueueFamilyIndices FindQueueFamilies(const VkPhysicalDevice& device) {
    U32 count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());

    return SelectQueueFamilies(families);
}

inline bool HasMemoryType(const VkPhysicalDevice& device, const U32& typeFilter, const VkMemoryPropertyFlags& properties) {
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(device, &memProperties);

    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
            return true;
        }
    }

    return false;
}

inline U32 FindMemoryType(const VkPhysicalDevice& device, const U32& typeFilter, const VkMemoryPropertyFlags& properties) {
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(device, &memProperties);

    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }

    JST_FATAL("[VULKAN] Failed to find suitable memory type!");
    JST_CHECK_THROW(Result::FATAL);

    return 0;
}

inline VkShaderModule LoadShader(const std::vector<U8>& data, VkDevice device) {
    VkShaderModule shaderModule;
    VkShaderModuleCreateInfo moduleCreateInfo{};
    moduleCreateInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    moduleCreateInfo.codeSize = data.size() - 1;  // -1 to remove terminator
    moduleCreateInfo.pCode = reinterpret_cast<const U32*>(data.data());

    JST_VK_CHECK_THROW(vkCreateShaderModule(device, &moduleCreateInfo, nullptr, &shaderModule), [&]{
        JST_FATAL("[VULKAN] Can't create shader module.");
    });

    return shaderModule;
}

inline Result ExecuteOnce(VkDevice& device,
                          VkQueue& queue,
                          VkFence& fence,
                          VkCommandBuffer& commandBuffer,
                          std::function<Result(VkCommandBuffer&)> func,
                          const std::vector<VkSemaphore>& waitSemaphores = {},
                          const std::vector<VkPipelineStageFlags>& waitSemaphoresStageMasks = {},
                          bool* submitted = nullptr) {
    if (submitted) {
        *submitted = false;
    }
    VkCommandBufferBeginInfo cmdBeginInfo = {};
    cmdBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cmdBeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    JST_VK_CHECK(vkBeginCommandBuffer(commandBuffer, &cmdBeginInfo), [&]{
        JST_ERROR("[VULKAN] Failed to begin one time command buffer.");
    });

    JST_CHECK(func(commandBuffer));

    JST_VK_CHECK(vkEndCommandBuffer(commandBuffer), [&]{
        JST_ERROR("[VULKAN] Failed to end one time command buffer.");
    });

    JST_ASSERT(waitSemaphores.size() == waitSemaphoresStageMasks.size(), "Unexpected number of wait semaphores.");

    VkSubmitInfo submitInfo = {};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.pNext = nullptr;
    submitInfo.waitSemaphoreCount = waitSemaphores.size();
    submitInfo.pWaitSemaphores = waitSemaphores.data();
    submitInfo.pWaitDstStageMask = waitSemaphoresStageMasks.data();
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    submitInfo.signalSemaphoreCount = 0;
    submitInfo.pSignalSemaphores = nullptr;

    const VkResult submitRes = QueueSubmit(queue, submitInfo, fence);
    if (submitted && (submitRes == VK_SUCCESS || submitRes == VK_ERROR_DEVICE_LOST)) {
        *submitted = true;
    }
    if (submitRes != VK_SUCCESS) {
        JST_ERROR("[VULKAN] Can't submit one time queue.");
        return Result::ERROR;
    }

    const VkResult waitRes = vkWaitForFences(device, 1, &fence, true, UINT64_MAX);
    if (waitRes != VK_SUCCESS) {
        if (waitRes != VK_ERROR_DEVICE_LOST) {
            const VkResult idleRes = QueueWaitIdle(queue);
            if (idleRes == VK_SUCCESS) {
                if (vkResetFences(device, 1, &fence) != VK_SUCCESS) {
                    JST_ERROR("[VULKAN] Failed to reset one time fence after queue idle.");
                }
                if (vkResetCommandBuffer(commandBuffer, 0) != VK_SUCCESS) {
                    JST_ERROR("[VULKAN] Failed to reset one time command buffer after queue idle.");
                }
            }
        }
        JST_ERROR("[VULKAN] Can't wait for one time queue.");
        return Result::ERROR;
    }
    JST_VK_CHECK(vkResetFences(device, 1, &fence), [&]{
        JST_ERROR("[VULKAN] Can't reset one time fence.");
    });
    JST_VK_CHECK(vkResetCommandBuffer(commandBuffer, 0), [&]{
        JST_ERROR("[VULKAN] Can't reset one time command buffer.");
    });

    return Result::SUCCESS;
}

inline Result SubmitOnce(VkDevice device,
                         VkPhysicalDevice physicalDevice,
                         VkQueue queue,
                         const std::function<Result(VkCommandBuffer&)>& func) {
    struct Scope {
        VkDevice device;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool safeToDestroy = true;

        ~Scope() {
            if (!safeToDestroy) {
                return;
            }
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, pool, nullptr);
        }
    } scope{device};

    const auto family = QueueFamilyForQueue(device, physicalDevice, queue);
    if (!family) {
        JST_ERROR("[VULKAN] Can't identify the queue family for a one time submission.");
        return Result::ERROR;
    }

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = *family;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool createdPool = VK_NULL_HANDLE;
    JST_VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &createdPool), [&]{
        JST_ERROR("[VULKAN] Failed to create one time command pool.");
    });
    scope.pool = createdPool;

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo commandInfo{};
    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandInfo.commandPool = scope.pool;
    commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;
    JST_VK_CHECK(vkAllocateCommandBuffers(device, &commandInfo, &commandBuffer), [&]{
        JST_ERROR("[VULKAN] Failed to allocate one time command buffer.");
    });

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence createdFence = VK_NULL_HANDLE;
    JST_VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &createdFence), [&]{
        JST_ERROR("[VULKAN] Failed to create one time fence.");
    });
    scope.fence = createdFence;

    bool submitted = false;
    const Result res = ExecuteOnce(device, queue, scope.fence, commandBuffer, func, {}, {}, &submitted);
    if (res != Result::SUCCESS && submitted) {
        const VkResult idleRes = QueueWaitIdle(queue);
        scope.safeToDestroy = (idleRes == VK_SUCCESS || idleRes == VK_ERROR_DEVICE_LOST);
    }
    return res;
}

struct HostVisibleBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    U8* mapped = nullptr;
};

inline void DestroyHostVisibleBuffer(VkDevice device, HostVisibleBuffer& buffer) {
    if (buffer.mapped) vkUnmapMemory(device, buffer.memory);
    if (buffer.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, buffer.buffer, nullptr);
    if (buffer.memory != VK_NULL_HANDLE) vkFreeMemory(device, buffer.memory, nullptr);
    buffer = {};
}

inline Result CreateHostVisibleBuffer(VkDevice device,
                                      VkPhysicalDevice physicalDevice,
                                      const U64& size,
                                      const VkBufferUsageFlags& usage,
                                      HostVisibleBuffer& buffer) {
    HostVisibleBuffer created;
    const auto release = [&]{
        DestroyHostVisibleBuffer(device, created);
    };

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    JST_VK_CHECK(vkCreateBuffer(device, &bufferInfo, nullptr, &created.buffer), [&]{
        release();
        JST_ERROR("[VULKAN] Failed to create a {} byte host-visible buffer.", size);
    });

    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(device, created.buffer, &requirements);

    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = FindMemoryType(
        physicalDevice, requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    JST_VK_CHECK(vkAllocateMemory(device, &allocation, nullptr, &created.memory), [&]{
        release();
        JST_ERROR("[VULKAN] Failed to allocate host-visible buffer memory.");
    });

    JST_VK_CHECK(vkBindBufferMemory(device, created.buffer, created.memory, 0), [&]{
        release();
        JST_ERROR("[VULKAN] Failed to bind host-visible buffer memory.");
    });

    void* mapped = nullptr;
    JST_VK_CHECK(vkMapMemory(device, created.memory, 0, VK_WHOLE_SIZE, 0, &mapped), [&]{
        release();
        JST_ERROR("[VULKAN] Failed to map host-visible buffer memory.");
    });
    created.mapped = static_cast<U8*>(mapped);

    buffer = created;
    return Result::SUCCESS;
}

inline Result TransitionImageLayout(VkCommandBuffer& commandBuffer,
                                    VkImage& image,
                                    const VkImageLayout& oldLayout,
                                    const VkImageLayout& newLayout) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;

    VkPipelineStageFlags sourceStage = 0;
    VkPipelineStageFlags destinationStage = 0;

    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
        newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

        sourceStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        destinationStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
               newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        sourceStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        destinationStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
               newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

        sourceStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        destinationStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
               newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        sourceStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        destinationStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    } else {
        JST_ERROR("[VULKAN] Unsupported layout transition!");
        JST_CHECK(Result::ERROR);
    }

    vkCmdPipelineBarrier(
        commandBuffer,
        sourceStage, destinationStage,
        0,
        0, nullptr,
        0, nullptr,
        1, &barrier
    );

    return Result::SUCCESS;
}

inline bool WindowMightBeWayland() {
#ifdef JST_OS_LINUX
    // Try to get the session type from the environment variables.

    std::string environmentValue;
    if (Platform::EnvironmentVariable("XDG_SESSION_TYPE", environmentValue) == Result::SUCCESS) {
        if (environmentValue == "wayland" &&
            Platform::EnvironmentVariable("WAYLAND_DISPLAY", environmentValue) == Result::SUCCESS) {
            return true;
        } else if (environmentValue == "x11" &&
                   Platform::EnvironmentVariable("DISPLAY", environmentValue) == Result::SUCCESS) {
            return false;
        }
    }

    if (Platform::EnvironmentVariable("WAYLAND_DISPLAY", environmentValue) == Result::SUCCESS) {
        return true;
    }

    if (Platform::EnvironmentVariable("DISPLAY", environmentValue) == Result::SUCCESS) {
        return false;
    }

    // If we can't get the session type, default to true.
    return true;
#else
    return false;
#endif
}

}  // namespace Jetstream::Backend

#endif
