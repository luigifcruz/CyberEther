#include "buffer_backend.hh"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <vector>

#if !defined(JST_OS_WINDOWS)
#include <unistd.h>
#endif

#include "jetstream/backend/base.hh"
#include "jetstream/backend/devices/vulkan/base.hh"
#include "jetstream/backend/devices/vulkan/helpers.hh"
#include "jetstream/logger.hh"
#include "jetstream/memory/macros.hh"
#include "jetstream/memory/devices/vulkan/buffer.hh"

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
#include "backend/devices/selection.hh"
#include "jetstream/backend/devices/cuda/base.hh"
#include "jetstream/backend/devices/cuda/helpers.hh"
#include "jetstream/memory/devices/cuda/buffer.hh"
#endif

namespace Jetstream::detail {

namespace {

#if !defined(JST_OS_WINDOWS)
constexpr U32 kNvidiaVendorId = 0x10DE;
#endif

constexpr VkMemoryPropertyFlags kHostMemory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

constexpr VkMemoryPropertyFlags kUnsupportedMemory = VK_MEMORY_PROPERTY_PROTECTED_BIT |
                                                     VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
                                                     VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;

VkResult CreateBuffer(Jetstream::Backend::Vulkan& state, VkBufferCreateInfo info, VkBuffer& buffer) {
    const U32 families[] = {state.getGraphicsQueueFamily(), state.getComputeQueueFamily()};
    if (families[0] != families[1]) {
        info.sharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = 2;
        info.pQueueFamilyIndices = families;
    } else {
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    return vkCreateBuffer(state.getDevice(), &info, nullptr, &buffer);
}

std::vector<U32> MemoryTypeCandidates(const VkPhysicalDeviceMemoryProperties& properties,
                                      const VkMemoryRequirements& requirements,
                                      const VkMemoryPropertyFlags& required,
                                      const VkMemoryPropertyFlags& preferred,
                                      const VkMemoryPropertyFlags& avoided) {
    std::vector<std::pair<U32, U32>> ranked;
    for (U32 i = 0; i < properties.memoryTypeCount; i++) {
        const auto& type = properties.memoryTypes[i];
        const auto flags = type.propertyFlags;
        if (!(requirements.memoryTypeBits & (1 << i)) || (flags & required) != required) {
            continue;
        }
        if (flags & kUnsupportedMemory) {
            continue;
        }
        if (properties.memoryHeaps[type.heapIndex].size < requirements.size) {
            continue;
        }

        U32 score = 0;
        score += ((flags & avoided) == 0) ? 2 : 0;
        score += ((flags & preferred) == preferred) ? 1 : 0;
        ranked.push_back({score, i});
    }

    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    std::vector<U32> candidates;
    for (const auto& [score, index] : ranked) {
        candidates.push_back(index);
    }
    return candidates;
}

Location MemoryTypeLocation(const VkMemoryPropertyFlags& flags) {
    Location location = Location::None;
    if ((flags & kHostMemory) == kHostMemory) {
        location = location | Location::Host;
    }
    if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
        location = location | Location::Device;
    }
    return location;
}

class VulkanBackend final : public VulkanBufferBackend, public Backend {
 public:
    VulkanBackend() = default;
    ~VulkanBackend() override {
        destroy();
    }

    DeviceType device() const override {
        return DeviceType::Vulkan;
    }

    Result create(const U64& bytes, const Buffer::Config& config) override {
        destroy();

        sizeBytes = bytes;
        borrowed = false;
        ownsMemory = true;

        if (bytes == 0) {
            return Result::SUCCESS;
        }

        // Check if Vulkan is available.

        const auto& state = Jetstream::Backend::State<DeviceType::Vulkan>();
        if (!state->isAvailable()) {
            JST_ERROR("[MEMORY:BUFFER:VULKAN] Vulkan is not available.");
            return Result::ERROR;
        }

        // Get device types.

        auto& device = state->getDevice();
        auto& physicalDevice = state->getPhysicalDevice();
        auto& queue = state->getComputeQueue();
        auto& fence = state->getDefaultFence();
        auto& commandBuffer = state->getDefaultCommandBuffer();
        const auto& unified = state->hasUnifiedMemory();
#if !defined(JST_OS_WINDOWS)
        VkPhysicalDeviceProperties physicalDeviceProperties;
        vkGetPhysicalDeviceProperties(physicalDevice, &physicalDeviceProperties);
        const bool canExport = state->canExportDeviceMemory() && physicalDeviceProperties.vendorID == kNvidiaVendorId;
#endif

        U64 alignedSize = 0;
        if (!CheckedPageAlignedSize(bytes, alignedSize)) {
            JST_ERROR("[MEMORY:BUFFER:VULKAN] Allocation size {} is too large.", bytes);
            return Result::ERROR;
        }

        // Create buffer object.

        VkBufferCreateInfo bufferInfo = {};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = alignedSize;
        bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bufferInfo.pNext = nullptr;

#if !defined(JST_OS_WINDOWS)
        VkExternalMemoryBufferCreateInfo extBufferCreateInfo = {};
        if (canExport) {
            extBufferCreateInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            extBufferCreateInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            bufferInfo.pNext = &extBufferCreateInfo;
        }
#endif

        JST_VK_CHECK(CreateBuffer(*state, bufferInfo, _buffer), [&]{
            JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to create buffer.");
        });

        // Allocate backing memory.

        VkMemoryRequirements memoryRequirements;
        vkGetBufferMemoryRequirements(device, _buffer, &memoryRequirements);

        VkPhysicalDeviceMemoryProperties memoryTypes;
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryTypes);
        std::vector<U32> candidates;
        if (unified) {
            candidates = MemoryTypeCandidates(memoryTypes,
                                              memoryRequirements,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | kHostMemory,
                                              VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                              0);
        } else if (config.residency == Residency::Device) {
            candidates = MemoryTypeCandidates(memoryTypes,
                                              memoryRequirements,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                              0,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        } else {
            if (config.residency == Residency::Shared) {
                candidates = MemoryTypeCandidates(memoryTypes,
                                                  memoryRequirements,
                                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | kHostMemory,
                                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                                  0);
            }
            const auto hostCandidates = MemoryTypeCandidates(memoryTypes,
                                                             memoryRequirements,
                                                             kHostMemory,
                                                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            candidates.insert(candidates.end(), hostCandidates.begin(), hostCandidates.end());
        }

        if (candidates.empty()) {
            JST_ERROR("[MEMORY:BUFFER:VULKAN] No memory type for {} residency.", config.residency);
            return Result::ERROR;
        }

        VkMemoryAllocateInfo memoryAllocateInfo = {};
        memoryAllocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        memoryAllocateInfo.allocationSize = memoryRequirements.size;
        memoryAllocateInfo.pNext = nullptr;

#if !defined(JST_OS_WINDOWS)
        VkExportMemoryAllocateInfo exportInfo = {};
        if (canExport) {
            exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
            exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            memoryAllocateInfo.pNext = &exportInfo;
        }
        exported = canExport;
#endif

        VkResult allocation = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        for (const auto& typeIndex : candidates) {
            memoryAllocateInfo.memoryTypeIndex = typeIndex;
            allocation = vkAllocateMemory(device, &memoryAllocateInfo, nullptr, &_memory);
            if (allocation == VK_SUCCESS) {
                locationState = MemoryTypeLocation(memoryTypes.memoryTypes[typeIndex].propertyFlags);
                break;
            }
        }

        JST_VK_CHECK(allocation, [&]{
            JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to allocate buffer memory.");
        });

        JST_TRACE("[MEMORY:BUFFER:VULKAN] Using {} memory for {} residency.", locationState, config.residency);

        JST_VK_CHECK(vkBindBufferMemory(device, _buffer, _memory, 0), [&]{
            JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to bind memory to the buffer.");
        });

        // Map memory for CPU access if host accessible.

        if (hostAccessible()) {
            JST_VK_CHECK(vkMapMemory(device, _memory, 0, alignedSize, 0, &mappedPtr), [&] {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to map buffer memory.");
            });
        }

        // Null out array using command buffer.

        JST_CHECK(Jetstream::Backend::ExecuteOnce(device, queue, fence, commandBuffer, [&](VkCommandBuffer& cmd){
            vkCmdFillBuffer(cmd, _buffer, 0, VK_WHOLE_SIZE, 0);
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                    VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                     VK_PIPELINE_STAGE_HOST_BIT,
                                 0,
                                 1, &barrier,
                                 0, nullptr,
                                 0, nullptr);
            return Result::SUCCESS;
        }));

        return Result::SUCCESS;
    }

    Result create(void* pointer, const U64& bytes) override {
        (void)pointer;
        (void)bytes;
        JST_ERROR("[MEMORY:BUFFER:VULKAN] Borrowed host-pointer create is only supported on CPU buffers.");
        return Result::ERROR;
    }

    Result create(const Backend& source) override {
        // Vulkan can mirror CPU buffers by creating a new Vulkan buffer
        // that wraps the same memory (if host-accessible).

        if (source.device() == DeviceType::CPU) {
            JST_TRACE("[MEMORY:BUFFER:VULKAN] Mirroring CPU buffer.");

            // For CPU -> Vulkan, we need to create a new Vulkan buffer
            // that uses the CPU memory. This is not directly supported,
            // so we return an error for now.
            JST_TRACE("[MEMORY:BUFFER:VULKAN] Cannot mirror from CPU device directly.");
            return Result::ERROR;
        }

#if defined(JETSTREAM_BACKEND_CUDA_AVAILABLE) && !defined(JST_OS_WINDOWS)
        if (source.device() == DeviceType::CUDA) {
            JST_TRACE("[MEMORY:BUFFER:VULKAN] Importing CUDA buffer.");

            const auto* cudaBackend = dynamic_cast<const CudaBufferBackend*>(&source);
            if (!cudaBackend) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] CUDA backend does not expose interop metadata.");
                return Result::ERROR;
            }

            if (!cudaBackend->exportableDeviceMemory()) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] CUDA source buffer is not exportable.");
                return Result::ERROR;
            }

            const auto& vkState = Jetstream::Backend::State<DeviceType::Vulkan>();
            const auto& cudaState = Jetstream::Backend::State<DeviceType::CUDA>();
            if (!vkState->canImportDeviceMemory() || !cudaState->canExportDeviceMemory()) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] CUDA/Vulkan device memory interop not supported.");
                return Result::ERROR;
            }

            const auto vulkanUuid = vkState->getDeviceUuid();
            if (vulkanUuid.empty()) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Vulkan device UUID is unavailable for CUDA interop.");
                return Result::ERROR;
            }

            CUuuid cudaUuid{};
            JST_CUDA_CHECK(cuDeviceGetUuid(&cudaUuid, cudaState->getDevice()), [&] {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to query CUDA device UUID: {}.", err);
            });
            const auto formattedCudaUuid = Jetstream::Backend::FormatDeviceUuid(
                reinterpret_cast<const U8*>(cudaUuid.bytes));
            if (formattedCudaUuid != vulkanUuid) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] CUDA device '{}' does not match Vulkan device '{}'.",
                          formattedCudaUuid,
                          vulkanUuid);
                return Result::ERROR;
            }

            U64 alignedSize = 0;
            if (!CheckedPageAlignedSize(source.size(), alignedSize)) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Source buffer is too large to import.");
                return Result::ERROR;
            }

            // Create Vulkan buffer object.
            VkExternalMemoryBufferCreateInfo extBufferCreateInfo = {};
            extBufferCreateInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            extBufferCreateInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

            VkBufferCreateInfo bufferInfo = {};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.size = alignedSize;
            bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                               VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
            bufferInfo.pNext = &extBufferCreateInfo;

            auto& device = vkState->getDevice();
            auto& physicalDevice = vkState->getPhysicalDevice();

            JST_VK_CHECK(CreateBuffer(*vkState, bufferInfo, _buffer), [&] {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to create Vulkan buffer for CUDA import.");
            });

            VkMemoryRequirements memoryRequirements;
            vkGetBufferMemoryRequirements(device, _buffer, &memoryRequirements);

            VkMemoryPropertyFlags memoryProperties = 0;
            if (source.location() == Location::Unified) {
                memoryProperties |= VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                memoryProperties |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
                memoryProperties |= VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                locationState = Location::Unified;
            } else if (source.location() == Location::Host) {
                memoryProperties |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
                memoryProperties |= VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                locationState = Location::Host;
            } else {
                memoryProperties |= VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                locationState = Location::Device;
            }

            VkImportMemoryFdInfoKHR importInfo = {};
            importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
            importInfo.fd = -1;
            importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

            VkMemoryAllocateInfo memoryAllocateInfo = {};
            memoryAllocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            memoryAllocateInfo.allocationSize = memoryRequirements.size;
            memoryAllocateInfo.memoryTypeIndex = Jetstream::Backend::FindMemoryType(physicalDevice,
                                                                         memoryRequirements.memoryTypeBits,
                                                                         memoryProperties);
            memoryAllocateInfo.pNext = &importInfo;

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
            JST_CHECK(source.exportFd(importInfo.fd));
#else
            JST_CUDA_CHECK(cuMemExportToShareableHandle(&importInfo.fd,
                                                        cudaBackend->allocationHandle(),
                                                        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                                        0), [&] {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to export CUDA memory handle: {}.", err);
            });
#endif
            if (importInfo.fd < 0) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Exported CUDA memory produced an invalid descriptor.");
                return Result::ERROR;
            }
            JST_VK_CHECK(vkAllocateMemory(device, &memoryAllocateInfo, nullptr, &_memory), [&] {
                if (close(importInfo.fd) != 0) {
                    JST_WARN("[MEMORY:BUFFER:VULKAN] Failed to close imported CUDA descriptor: {}.",
                             std::strerror(errno));
                }
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to allocate imported Vulkan memory.");
            });

            JST_VK_CHECK(vkBindBufferMemory(device, _buffer, _memory, 0), [&] {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to bind imported memory.");
            });

            if (hostAccessible()) {
                JST_VK_CHECK(vkMapMemory(device, _memory, 0, alignedSize, 0, &mappedPtr), [&] {
                    JST_ERROR("[MEMORY:BUFFER:VULKAN] Failed to map imported CUDA memory.");
                });
            }

            sizeBytes = source.size();
            borrowed = true;
            ownsMemory = true;
            importedFromCuda = true;
            importedCudaHandle = static_cast<U64>(cudaBackend->allocationHandle());
            importedIdentity = source.storageIdentity();
            return Result::SUCCESS;
        }
#endif

        JST_TRACE("[MEMORY:BUFFER:VULKAN] Cannot mirror from device {}.", source.device());
        return Result::ERROR;
    }

    Result copyFrom(const Backend& source, void* context) override {
        JST_TRACE("[MEMORY:BUFFER:VULKAN] Copying buffer.");

        if (source.size() == 0) {
            return Result::SUCCESS;
        }

        if (source.device() == DeviceType::Vulkan) {
            const auto* srcImpl = dynamic_cast<const VulkanBackend*>(&source);
            const bool sameBuffer = (srcImpl && srcImpl->_buffer != VK_NULL_HANDLE && srcImpl->_buffer == _buffer);
            const bool sameMemory = (srcImpl && _memory != VK_NULL_HANDLE && srcImpl->_memory == _memory);
            bool sameImportedCuda = false;
            if (importedFromCuda && srcImpl && srcImpl->importedFromCuda) {
                if (importedIdentity && srcImpl->importedIdentity) {
                    sameImportedCuda = (importedIdentity == srcImpl->importedIdentity);
                } else if (!importedIdentity && !srcImpl->importedIdentity) {
                    sameImportedCuda = (importedCudaHandle != 0 && importedCudaHandle == srcImpl->importedCudaHandle);
                }
            }
            if (sameBuffer || sameMemory || sameImportedCuda) {
                return Result::SUCCESS;
            }
        }

        if (context != nullptr && source.device() == DeviceType::Vulkan) {
            const auto* srcVk = dynamic_cast<const VulkanBufferBackend*>(&source);
            if (!srcVk || srcVk->buffer() == VK_NULL_HANDLE || _buffer == VK_NULL_HANDLE) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Missing Vulkan buffer handle for command buffer copy.");
                return Result::ERROR;
            }
            auto commandBuffer = static_cast<VkCommandBuffer>(context);
            VkMemoryBarrier preBarrier{};
            preBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            preBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            preBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(commandBuffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,
                                 1, &preBarrier,
                                 0, nullptr,
                                 0, nullptr);

            VkBufferCopy region{};
            region.srcOffset = 0;
            region.dstOffset = 0;
            region.size = source.size();
            vkCmdCopyBuffer(commandBuffer, srcVk->buffer(), _buffer, 1, &region);

            VkMemoryBarrier postBarrier{};
            postBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            postBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            postBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                        VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                                        VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(commandBuffer,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT |
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,
                                 1, &postBarrier,
                                 0, nullptr,
                                 0, nullptr);
            return Result::SUCCESS;
        }

        if (!mappedPtr || source.hostAddress() == nullptr) {
            if (source.device() != DeviceType::Vulkan) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Buffer is not host accessible for cross-device copy.");
                return Result::ERROR;
            }

            const auto& state = Jetstream::Backend::State<DeviceType::Vulkan>();
            if (!state->isAvailable()) {
                JST_ERROR("[MEMORY:BUFFER:VULKAN] Vulkan is not available.");
                return Result::ERROR;
            }

            auto& device = state->getDevice();
            auto& physicalDevice = state->getPhysicalDevice();
            auto& queue = state->getComputeQueue();
            return Jetstream::Backend::SubmitOnce(device,
                                                  physicalDevice,
                                                  queue,
                                                  [&](VkCommandBuffer& commandBuffer) {
                return copyFrom(source, static_cast<void*>(commandBuffer));
            });
        }

        std::memcpy(mappedPtr, source.rawHandle(), source.size());
        return Result::SUCCESS;
    }

    void* rawHandle() override {
        JST_ASSERT_THROW(hostAccessible(), "[MEMORY:BUFFER:VULKAN] Buffer is not host accessible.");
        return mappedPtr;
    }

    const void* rawHandle() const override {
        JST_ASSERT_THROW(hostAccessible(), "[MEMORY:BUFFER:VULKAN] Buffer is not host accessible.");
        return mappedPtr;
    }

    const void* hostAddress() const override {
        return hostAccessible() ? mappedPtr : nullptr;
    }

    bool isBorrowed() const override {
        return borrowed;
    }

    Location location() const override {
        return locationState;
    }

    U64 size() const override {
        return sizeBytes;
    }

    VkBuffer buffer() const override {
        return _buffer;
    }

    VkDeviceMemory memory() const override {
        return _memory;
    }

    bool exportable() const override {
        return exported;
    }

    std::shared_ptr<const void> storageIdentity() const override {
        return importedIdentity;
    }

    void destroy() override {
        if (_memory != VK_NULL_HANDLE) {
            auto& device = Jetstream::Backend::State<DeviceType::Vulkan>()->getDevice();

            if (mappedPtr && (ownsMemory || importedFromCuda)) {
                vkUnmapMemory(device, _memory);
                mappedPtr = nullptr;
            }

            if (ownsMemory) {
                vkFreeMemory(device, _memory, nullptr);
            }
            _memory = VK_NULL_HANDLE;
        }

        if (_buffer != VK_NULL_HANDLE) {
            auto& device = Jetstream::Backend::State<DeviceType::Vulkan>()->getDevice();

            if (ownsMemory) {
                vkDestroyBuffer(device, _buffer, nullptr);
            }
            _buffer = VK_NULL_HANDLE;
        }

        sizeBytes = 0;
        ownsMemory = true;
        borrowed = false;
        locationState = Location::None;
        importedFromCuda = false;
        importedCudaHandle = 0;
        importedIdentity.reset();
        exported = false;
    }

 private:
    bool hostAccessible() const {
        return (locationState & Location::Host) != Location::None;
    }

    VkBuffer _buffer = VK_NULL_HANDLE;
    VkDeviceMemory _memory = VK_NULL_HANDLE;
    void* mappedPtr = nullptr;
    U64 sizeBytes = 0;
    bool ownsMemory = true;
    bool borrowed = false;
    Location locationState = Location::None;
    bool importedFromCuda = false;
    U64 importedCudaHandle = 0;
    std::shared_ptr<const void> importedIdentity;
    bool exported = false;
};

}  // namespace

std::unique_ptr<Backend> CreateVulkanBackend() {
    return std::make_unique<VulkanBackend>();
}

}  // namespace Jetstream::detail
