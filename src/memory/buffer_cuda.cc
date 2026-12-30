#include "buffer_backend.hh"

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <mutex>

#if !defined(JST_OS_WINDOWS)
#include <fcntl.h>
#include <unistd.h>
#endif

#include "jetstream/backend/base.hh"
#include "jetstream/backend/devices/cuda/helpers.hh"
#include "jetstream/logger.hh"
#include "jetstream/memory/macros.hh"
#include "jetstream/memory/devices/cuda/buffer.hh"

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include "backend/devices/selection.hh"
#include "jetstream/backend/devices/vulkan/helpers.hh"
#include "jetstream/memory/devices/vulkan/buffer.hh"
#endif

namespace Jetstream::detail {

namespace {

void WarnCudaError(const CUresult status, const char* action) {
    if (status == CUDA_SUCCESS) {
        return;
    }
    const char* err = nullptr;
    if (cuGetErrorString(status, &err) != CUDA_SUCCESS || err == nullptr) {
        JST_WARN("[MEMORY:BUFFER:CUDA] Failed to {} (CUDA error {}).", action, static_cast<I32>(status));
        return;
    }
    JST_WARN("[MEMORY:BUFFER:CUDA] Failed to {}: {}.", action, err);
}

class CudaBackend final : public CudaBufferBackend, public Backend {
 public:
    CudaBackend() = default;
    ~CudaBackend() override {
        destroy();
    }

    DeviceType device() const override {
        return DeviceType::CUDA;
    }

    Result create(const U64& bytes, const Buffer::Config& config) override {
        destroy();

        sizeBytes = bytes;
        borrowed = false;
        ownsMemory = true;
        externalDevice = DeviceType::None;

        if (bytes == 0) {
            return Result::SUCCESS;
        }

        const auto& state = Jetstream::Backend::State<DeviceType::CUDA>();
        if (!state->isAvailable()) {
            JST_ERROR("[MEMORY:BUFFER:CUDA] CUDA is not available.");
            return Result::ERROR;
        }

        if (config.residency != Residency::Device) {
            if (!CheckedPageAlignedSize(bytes, allocBytes)) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Allocation size {} is too large.", bytes);
                return Result::ERROR;
            }
            if (config.residency == Residency::Host && !state->hasUnifiedMemory()) {
                JST_CUDA_CHECK(cudaHostAlloc(&buffer, allocBytes,
                                             cudaHostAllocMapped | cudaHostAllocPortable), [&] {
                    JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to allocate pinned host memory: {}.", err);
                });
                allocationKind = AllocationKind::Pinned;
                locationState = Location::Host;
            } else {
                JST_CUDA_CHECK(cudaMallocManaged(&buffer, allocBytes), [&] {
                    JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to allocate managed memory: {}.", err);
                });
                allocationKind = AllocationKind::Managed;
                locationState = Location::Unified;
            }
#if !defined(JST_OS_WINDOWS)
        } else if (state->canExportDeviceMemory()) {
            return createVirtualMemory(bytes, -1, false);
#endif
        } else {
            if (!CheckedPageAlignedSize(bytes, allocBytes)) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Allocation size {} is too large.", bytes);
                return Result::ERROR;
            }
            JST_CUDA_CHECK(cudaMalloc(&buffer, allocBytes), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to allocate device memory: {}.", err);
            });
            allocationKind = AllocationKind::Device;
            locationState = Location::Device;
        }

        if (allocationKind == AllocationKind::Pinned) {
            std::memset(buffer, 0, allocBytes);
        } else {
            JST_CUDA_CHECK(cudaMemset(buffer, 0, allocBytes), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to clear memory: {}.", err);
            });
        }

        if (allocationKind == AllocationKind::Managed) {
            JST_CUDA_CHECK(cudaDeviceSynchronize(), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to synchronize after clearing memory: {}.", err);
            });
        }

        return Result::SUCCESS;
    }

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
    Result createShared(const U64& bytes, const I32 importFd) override {
        destroy();

        sizeBytes = bytes;
        borrowed = false;
        ownsMemory = true;
        externalDevice = DeviceType::None;

        const auto& state = Jetstream::Backend::State<DeviceType::CUDA>();
        if (!state->isAvailable()) {
            JST_ERROR("[MEMORY:BUFFER:CUDA] CUDA is not available.");
            return Result::ERROR;
        }

        const bool canShare = importFd >= 0 ? state->canImportDeviceMemory() : state->canExportDeviceMemory();
        if (!canShare) {
            return Result::SKIP;
        }

        return createVirtualMemory(bytes, importFd, true);
    }
#endif

    Result create(void* pointer, const U64& bytes) override {
        (void)pointer;
        (void)bytes;
        JST_ERROR("[MEMORY:BUFFER:CUDA] Borrowed raw-pointer create is not supported.");
        return Result::ERROR;
    }

    Result create(const Backend& source) override {
        destroy();

        if (source.size() == 0) {
            sizeBytes = 0;
            return Result::SUCCESS;
        }

        const auto& state = Jetstream::Backend::State<DeviceType::CUDA>();
        if (!state->isAvailable()) {
            JST_ERROR("[MEMORY:BUFFER:CUDA] CUDA is not available.");
            return Result::ERROR;
        }

        if (source.device() == DeviceType::CPU) {
            if (!state->canImportHostMemory()) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] CUDA cannot import host memory.");
                return Result::ERROR;
            }

            void* hostPtr = const_cast<void*>(source.rawHandle());
            if (!hostPtr) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] CPU source buffer has null pointer.");
                return Result::ERROR;
            }

            U64 alignedSize = 0;
            if (!CheckedPageAlignedSize(source.size(), alignedSize)) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Source buffer is too large to import.");
                return Result::ERROR;
            }

            if (!JST_IS_ALIGNED(hostPtr)) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] CPU source pointer must be page aligned.");
                return Result::ERROR;
            }

            bool needsHostRegistration = true;
            cudaPointerAttributes attributes = {};
            const auto attrStatus = cudaPointerGetAttributes(&attributes, hostPtr);
            if (attrStatus == cudaSuccess) {
#if CUDART_VERSION >= 10000
                needsHostRegistration = (attributes.type == cudaMemoryTypeUnregistered);
#else
                needsHostRegistration = false;
#endif
            } else if (attrStatus == cudaErrorInvalidValue) {
                cudaGetLastError();
                needsHostRegistration = true;
            } else {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to query host pointer attributes: {}.", cudaGetErrorString(attrStatus));
                return Result::ERROR;
            }

            if (needsHostRegistration) {
                JST_CUDA_CHECK(cudaHostRegister(hostPtr, alignedSize, cudaHostRegisterPortable), [&] {
                    JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to register host memory: {}.", err);
                });
                hostRegistrationOwned = true;
            }

            buffer = hostPtr;
            allocBytes = alignedSize;
            sizeBytes = source.size();
            borrowed = true;
            ownsMemory = false;
            locationState = source.location();
            externalDevice = DeviceType::CPU;
            allocationKind = AllocationKind::ImportedHost;
            importedIdentity = source.storageIdentity();

            return Result::SUCCESS;
        }

#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) && !defined(JST_OS_WINDOWS)
        if (source.device() == DeviceType::Vulkan) {
            if (!state->canImportDeviceMemory()) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] CUDA cannot import device memory.");
                return Result::ERROR;
            }

            const auto* vulkanBackend = dynamic_cast<const VulkanBufferBackend*>(&source);
            if (!vulkanBackend) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Vulkan source backend doesn't expose Vulkan interop.");
                return Result::ERROR;
            }

            const auto& vkState = Jetstream::Backend::State<DeviceType::Vulkan>();
            if (!vulkanBackend->exportable()) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Vulkan buffer was not allocated for export.");
                return Result::ERROR;
            }

            const auto vulkanUuid = vkState->getDeviceUuid();
            if (vulkanUuid.empty()) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Vulkan device UUID is unavailable for CUDA interop.");
                return Result::ERROR;
            }

            CUuuid cudaUuid{};
            JST_CUDA_CHECK(cuDeviceGetUuid(&cudaUuid, state->getDevice()), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to query CUDA device UUID: {}.", err);
            });
            const auto formattedCudaUuid = Jetstream::Backend::FormatDeviceUuid(
                reinterpret_cast<const U8*>(cudaUuid.bytes));
            if (formattedCudaUuid != vulkanUuid) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] CUDA device '{}' does not match Vulkan device '{}'.",
                          formattedCudaUuid,
                          vulkanUuid);
                return Result::ERROR;
            }

            U64 alignedSize = 0;
            if (!CheckedPageAlignedSize(source.size(), alignedSize)) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Source buffer is too large to import.");
                return Result::ERROR;
            }

            auto& device = vkState->getDevice();

            VkMemoryGetFdInfoKHR fdInfo = {};
            fdInfo.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
            fdInfo.memory = vulkanBackend->memory();
            fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

            auto vkGetMemoryFdKHR = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
                vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR"));
            if (!vkGetMemoryFdKHR) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to load vkGetMemoryFdKHR.");
                return Result::ERROR;
            }

            JST_CHECK(captureDriverContext(*state));

            I32 importedFd = -1;
            JST_VK_CHECK(vkGetMemoryFdKHR(device, &fdInfo, &importedFd), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to export Vulkan memory handle.");
            });
            if (importedFd < 0) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Exported Vulkan memory produced an invalid descriptor.");
                return Result::ERROR;
            }

            CUDA_EXTERNAL_MEMORY_HANDLE_DESC handleDesc = {};
            handleDesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
            handleDesc.handle.fd = importedFd;
            handleDesc.size = alignedSize;

            JST_CUDA_CHECK(cuImportExternalMemory(&externalMemory, &handleDesc), [&] {
                if (close(importedFd) != 0) {
                    JST_WARN("[MEMORY:BUFFER:CUDA] Failed to close imported Vulkan descriptor: {}.",
                             std::strerror(errno));
                }
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to import Vulkan external memory: {}.", err);
            });
            if (externalMemory == nullptr) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Imported Vulkan external memory handle is null.");
                return Result::ERROR;
            }

            CUDA_EXTERNAL_MEMORY_BUFFER_DESC mappedBufferDesc = {};
            mappedBufferDesc.offset = 0;
            mappedBufferDesc.size = alignedSize;

            JST_CUDA_CHECK(cuExternalMemoryGetMappedBuffer(&importedVulkanPtr, externalMemory, &mappedBufferDesc), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to map imported memory into CUDA: {}.", err);
            });
            if (importedVulkanPtr == 0) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Mapped Vulkan external memory pointer is null.");
                return Result::ERROR;
            }

            buffer = reinterpret_cast<void*>(importedVulkanPtr);
            allocBytes = mappedBufferDesc.size;
            sizeBytes = source.size();
            borrowed = true;
            ownsMemory = false;
            locationState = Location::Device;
            externalDevice = DeviceType::Vulkan;
            allocationKind = AllocationKind::ImportedVulkan;
            importedIdentity = source.storageIdentity();

            return Result::SUCCESS;
        }
#endif

        JST_ERROR("[MEMORY:BUFFER:CUDA] Cannot mirror from device {}.", source.device());
        return Result::ERROR;
    }

    Result copyFrom(const Backend& source, void* context) override {
        JST_TRACE("[MEMORY:BUFFER:CUDA] Copying buffer.");

        if (sizeBytes == 0) {
            return Result::SUCCESS;
        }

        const auto selfIdentity = storageIdentity();
        if (source.rawHandle() == buffer ||
            (selfIdentity && selfIdentity == source.storageIdentity())) {
            return Result::SUCCESS;
        }

        auto stream = static_cast<cudaStream_t>(context);

        if (stream) {
            JST_CUDA_CHECK(cudaMemcpyAsync(buffer,
                                           source.rawHandle(),
                                           source.size(),
                                           cudaMemcpyDefault,
                                           stream), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] cudaMemcpyAsync failed: {}.", err);
            });
        } else {
            JST_CUDA_CHECK(cudaMemcpy(buffer, source.rawHandle(), source.size(), cudaMemcpyDefault), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] cudaMemcpy failed: {}.", err);
            });
            if ((locationState & Location::Host) != Location::None) {
                JST_CUDA_CHECK(cudaDeviceSynchronize(), [&] {
                    JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to synchronize after copying to host-accessible memory: {}.", err);
                });
            }
        }

        return Result::SUCCESS;
    }

    void* rawHandle() override {
        return buffer;
    }

    const void* rawHandle() const override {
        return buffer;
    }

    const void* hostAddress() const override {
        return (locationState == Location::Host || locationState == Location::Unified) ? buffer : nullptr;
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

    bool deviceNative() const override {
        return allocationKind == AllocationKind::Device ||
               allocationKind == AllocationKind::VirtualMemory ||
               allocationKind == AllocationKind::Managed;
    }

    bool exportableDeviceMemory() const override {
        return allocationKind == AllocationKind::VirtualMemory;
    }

    CUmemGenericAllocationHandle allocationHandle() const override {
        return allocHandle;
    }

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
    Result exportFd(I32& fd) const override {
        fd = -1;
        if (!exportableDeviceMemory()) {
            return Result::SKIP;
        }

        std::lock_guard<std::mutex> lock(exportMutex);
        if (!sharedFd) {
            I32 rawFd = -1;
            JST_CUDA_CHECK(cuMemExportToShareableHandle(&rawFd,
                                                        allocHandle,
                                                        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                                        0), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to export device memory: {}.", err);
            });
            if (rawFd < 0) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Exported device memory produced an invalid descriptor.");
                return Result::ERROR;
            }
            auto rawGuard = SharedFd::MakeGuard(rawFd);
            if (fcntl(rawFd, F_SETFD, FD_CLOEXEC) < 0) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to set close-on-exec on the exported descriptor: {}.",
                          std::strerror(errno));
                return Result::ERROR;
            }
            JST_CHECK(SharedFd::Adopt(rawFd, sharedFd));
        }

        return sharedFd->duplicate(fd);
    }
#endif

    std::shared_ptr<const void> storageIdentity() const override {
        if (importedIdentity) {
            return importedIdentity;
        }
#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
        std::lock_guard<std::mutex> lock(exportMutex);
        return sharedFd;
#else
        return nullptr;
#endif
    }

    void destroy() override {
        const bool needsDriverContext = (allocationKind == AllocationKind::VirtualMemory ||
                                         devicePtr != 0 ||
                                         allocHandle != 0
#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) && !defined(JST_OS_WINDOWS)
                                         || importedVulkanPtr != 0 ||
                                         externalMemory != nullptr
#endif
        );
        bool contextReady = false;
        bool contextPushed = false;
        if (needsDriverContext) {
            if (owningContext == nullptr) {
                JST_WARN("[MEMORY:BUFFER:CUDA] Missing owning CUDA context during cleanup.");
            } else {
                const CUresult pushStatus = cuCtxPushCurrent(owningContext);
                if (pushStatus == CUDA_SUCCESS) {
                    contextReady = true;
                    contextPushed = true;
                } else {
                    WarnCudaError(pushStatus, "push owning CUDA context during cleanup");
                }
            }
        }

        if (contextReady) {
#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) && !defined(JST_OS_WINDOWS)
            if (importedVulkanPtr) {
                WarnCudaError(cuMemFree(importedVulkanPtr), "free imported Vulkan device memory");
            }
            if (externalMemory != nullptr) {
                WarnCudaError(cuDestroyExternalMemory(externalMemory), "destroy external memory");
            }
#endif

            if (allocationKind == AllocationKind::VirtualMemory) {
                WarnCudaError(cuMemUnmap(devicePtr, allocBytes), "unmap device memory");
            }
            if (devicePtr) {
                WarnCudaError(cuMemAddressFree(devicePtr, allocBytes), "free virtual address range");
            }
            if (allocHandle) {
                WarnCudaError(cuMemRelease(allocHandle), "release device memory handle");
            }
        }

#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) && !defined(JST_OS_WINDOWS)
        importedVulkanPtr = 0;
        externalMemory = nullptr;
#endif

        if (contextPushed) {
            CUcontext popped = nullptr;
            const CUresult popStatus = cuCtxPopCurrent(&popped);
            if (popStatus != CUDA_SUCCESS) {
                WarnCudaError(popStatus, "pop owning CUDA context during cleanup");
            } else if (popped != owningContext) {
                JST_WARN("[MEMORY:BUFFER:CUDA] Unexpected CUDA context popped during cleanup.");
            }
        }

        if (hostRegistrationOwned && buffer) {
            auto status = cudaHostUnregister(buffer);
            if (status != cudaSuccess) {
                JST_WARN("[MEMORY:BUFFER:CUDA] Failed to unregister host memory: {}.", cudaGetErrorString(status));
            }
            hostRegistrationOwned = false;
        }
#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
        {
            std::lock_guard<std::mutex> lock(exportMutex);
            sharedFd.reset();
        }
#endif
        importedIdentity.reset();
        owningContext = nullptr;
        if (ownsMemory && buffer) {
            switch (allocationKind) {
                case AllocationKind::Managed:
                case AllocationKind::Device:
                    cudaFree(buffer);
                    break;
                case AllocationKind::Pinned:
                    cudaFreeHost(buffer);
                    break;
                default:
                    break;
            }
        }

        buffer = nullptr;
        devicePtr = 0;
        allocHandle = 0;
        sizeBytes = 0;
        allocBytes = 0;
        ownsMemory = true;
        borrowed = false;
        locationState = Location::None;
        externalDevice = DeviceType::None;
        allocationKind = AllocationKind::None;
    }

 private:
    Result captureDriverContext(const Jetstream::Backend::CUDA& state) {
        CUcontext current = nullptr;
        JST_CUDA_CHECK(cuCtxGetCurrent(&current), [&] {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to query current CUDA context: {}.", err);
        });
        if (current != nullptr) {
            CUdevice currentDevice = 0;
            JST_CUDA_CHECK(cuCtxGetDevice(&currentDevice), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to query current CUDA device: {}.", err);
            });
            if (currentDevice != state.getDevice()) {
                current = nullptr;
            }
        }
        if (current == nullptr) {
            JST_CHECK(state.activate());
            JST_CUDA_CHECK(cuCtxGetCurrent(&current), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to query activated CUDA context: {}.", err);
            });
            if (current == nullptr) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] CUDA context is not active.");
                return Result::ERROR;
            }
        }
        owningContext = current;

        return Result::SUCCESS;
    }

#if !defined(JST_OS_WINDOWS)
    Result createVirtualMemory(const U64& bytes, const I32 importFd, const bool synchronizeAfterClear) {
        const auto& state = Jetstream::Backend::State<DeviceType::CUDA>();
        JST_CHECK(captureDriverContext(*state));

        CUmemAllocationProp allocationProp = {};
        allocationProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        allocationProp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        allocationProp.location.id = state->getDeviceId();
        allocationProp.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        allocationProp.allocFlags.gpuDirectRDMACapable =
            state->hasRdmaMemorySupport() ? 1 : 0;

        U64 granularity = 0;
        JST_CUDA_CHECK(cuMemGetAllocationGranularity(&granularity,
                                                     &allocationProp,
                                                     CU_MEM_ALLOC_GRANULARITY_MINIMUM), [&] {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to get allocation granularity: {}.", err);
        });

        if (!CheckedRoundUp(bytes, granularity, allocBytes)) {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Allocation size {} is too large.", bytes);
            return Result::ERROR;
        }

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
        if (importFd >= 0) {
            const auto handle = reinterpret_cast<void*>(static_cast<std::intptr_t>(importFd));
            JST_CUDA_CHECK(cuMemImportFromShareableHandle(&allocHandle,
                                                          handle,
                                                          CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to import device memory: {}.", err);
            });
            if (allocHandle == 0) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Imported device memory produced a null handle.");
                return Result::ERROR;
            }
            CUmemAllocationProp imported{};
            JST_CUDA_CHECK(cuMemGetAllocationPropertiesFromHandle(&imported, allocHandle), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to identify imported memory: {}.", err);
            });
            bool compatible = imported.location.type == allocationProp.location.type &&
                              imported.location.id == allocationProp.location.id;
#if CUDA_VERSION >= 12020
            compatible |= imported.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA && state->hasUnifiedMemory();
#endif
            if (!compatible) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Imported location {}:{} does not match device {}.",
                          static_cast<U32>(imported.location.type),
                          imported.location.id,
                          allocationProp.location.id);
                return Result::ERROR;
            }
            if (imported.type != allocationProp.type) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Expected allocation type {}, got {}.",
                          static_cast<U32>(allocationProp.type),
                          static_cast<U32>(imported.type));
                return Result::ERROR;
            }
            JST_CHECK(SharedFd::Acquire(importFd, sharedFd));
        } else {
            JST_CUDA_CHECK(cuMemCreate(&allocHandle, allocBytes, &allocationProp, 0), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to allocate device memory: {}.", err);
            });
            if (allocHandle == 0) {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Device memory allocation produced a null handle.");
                return Result::ERROR;
            }
        }
#else
        (void)importFd;
        JST_CUDA_CHECK(cuMemCreate(&allocHandle, allocBytes, &allocationProp, 0), [&] {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to allocate device memory: {}.", err);
        });
        if (allocHandle == 0) {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Device memory allocation produced a null handle.");
            return Result::ERROR;
        }
#endif

        JST_CUDA_CHECK(cuMemAddressReserve(&devicePtr, allocBytes, 0, 0, 0), [&] {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to reserve virtual address space: {}.", err);
        });
        if (devicePtr == 0) {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Virtual address reservation produced a null address.");
            return Result::ERROR;
        }

        JST_CUDA_CHECK(cuMemMap(devicePtr, allocBytes, 0, allocHandle, 0), [&] {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to map allocated memory: {}.", err);
        });
        allocationKind = AllocationKind::VirtualMemory;

        CUmemAccessDesc accessDesc = {};
        accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        accessDesc.location.id = state->getDeviceId();
        accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        JST_CUDA_CHECK(cuMemSetAccess(devicePtr, allocBytes, &accessDesc, 1), [&] {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to set memory access flags: {}.", err);
        });

        buffer = reinterpret_cast<void*>(devicePtr);
        locationState = Location::Device;
        if (importFd >= 0) {
            return Result::SUCCESS;
        }

        JST_CUDA_CHECK(cudaMemset(buffer, 0, allocBytes), [&] {
            JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to clear memory: {}.", err);
        });

        if (synchronizeAfterClear) {
            JST_CUDA_CHECK(cudaDeviceSynchronize(), [&] {
                JST_ERROR("[MEMORY:BUFFER:CUDA] Failed to synchronize after clearing memory: {}.", err);
            });
        }

        return Result::SUCCESS;
    }
#endif

    enum class AllocationKind {
        None,
        Device,
        Managed,
        Pinned,
        VirtualMemory,
        ImportedHost,
        ImportedVulkan,
    };

    void* buffer = nullptr;
    CUdeviceptr devicePtr = 0;
    CUmemGenericAllocationHandle allocHandle = 0;
    CUcontext owningContext = nullptr;
    std::shared_ptr<const void> importedIdentity;
#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
    mutable std::mutex exportMutex;
    mutable std::shared_ptr<SharedFd> sharedFd;
#endif

#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) && !defined(JST_OS_WINDOWS)
    CUexternalMemory externalMemory = nullptr;
    CUdeviceptr importedVulkanPtr = 0;
#endif

    U64 sizeBytes = 0;
    U64 allocBytes = 0;
    bool ownsMemory = true;
    bool borrowed = false;
    bool hostRegistrationOwned = false;
    Location locationState = Location::None;
    DeviceType externalDevice = DeviceType::None;
    AllocationKind allocationKind = AllocationKind::None;
};

}  // namespace

std::unique_ptr<Backend> CreateCudaBackend() {
    return std::make_unique<CudaBackend>();
}

}  // namespace Jetstream::detail

#endif  // JETSTREAM_BACKEND_CUDA_AVAILABLE
