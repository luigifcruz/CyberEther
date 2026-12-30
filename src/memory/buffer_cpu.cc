#include "buffer_backend.hh"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "jetstream/logger.hh"
#include "jetstream/memory/macros.hh"

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
#include "jetstream/backend/devices/metal/base.hh"
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include "jetstream/backend/devices/vulkan/base.hh"
#include "jetstream/backend/devices/vulkan/helpers.hh"
#endif

#ifdef JST_OS_WINDOWS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef ERROR
#undef FATAL
#endif

namespace Jetstream::detail {

namespace {

class CpuBackend final : public Backend {
 public:
    CpuBackend() = default;
    ~CpuBackend() override {
        destroy();
    }

    DeviceType device() const override {
        return DeviceType::CPU;
    }

    Result create(const U64& bytes, const Buffer::Config&) override {
        destroy();

        sizeBytes = bytes;
        borrowed = false;
        ownsMemory = true;
        locationState = Location::Host;

        if (bytes == 0) {
            dataPtr = nullptr;
            return Result::SUCCESS;
        }

        U64 alignedBytes = 0;
        if (!CheckedPageAlignedSize(bytes, alignedBytes) || alignedBytes > std::numeric_limits<std::size_t>::max()) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Allocation size {} is too large.", bytes);
            return Result::ERROR;
        }
        const auto allocationSize = static_cast<std::size_t>(alignedBytes);

#ifdef JST_OS_WINDOWS
        dataPtr = VirtualAlloc(nullptr, allocationSize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!dataPtr) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Failed to allocate {} bytes.", bytes);
            return Result::ERROR;
        }
#else
        void* ptr = nullptr;
        if (posix_memalign(&ptr, JST_PAGESIZE(), allocationSize) != 0) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Failed to allocate {} bytes.", bytes);
            return Result::ERROR;
        }
        dataPtr = ptr;
#endif
        std::memset(dataPtr, 0, bytes);
        return Result::SUCCESS;
    }

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
    Result createShared(const U64& bytes, const I32 importFd) override {
        destroy();

        sizeBytes = bytes;
        borrowed = false;
        ownsMemory = true;
        locationState = Location::Host;

        U64 alignedBytes = 0;
        if (!CheckedPageAlignedSize(bytes, alignedBytes) || alignedBytes > std::numeric_limits<std::size_t>::max()) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Allocation size {} is too large.", bytes);
            return Result::ERROR;
        }

        return mapShared(importFd, bytes);
    }
#endif

    Result create(void* pointer, const U64& bytes) override {
        destroy();

        if (bytes > 0 && pointer == nullptr) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Cannot borrow null pointer with non-zero size.");
            return Result::ERROR;
        }

        dataPtr = bytes == 0 ? nullptr : pointer;
        sizeBytes = bytes;
        borrowed = true;
        ownsMemory = false;
        locationState = Location::Host;
        externalDevice = DeviceType::CPU;

        return Result::SUCCESS;
    }

    Result create(const Backend& source) override {
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
        if (source.device() == DeviceType::Metal) {
            JST_TRACE("[MEMORY:BUFFER:CPU] Mirroring Metal buffer.");

            if (source.location() == Location::Unified) {
                const auto* metalBuffer = static_cast<const MTL::Buffer*>(source.rawHandle());
                dataPtr = const_cast<MTL::Buffer*>(metalBuffer)->contents();
                if (!dataPtr) {
                    JST_ERROR("[MEMORY:BUFFER:CPU] Metal buffer has no CPU-accessible contents.");
                    return Result::ERROR;
                }

                sizeBytes = source.size();
                borrowed = true;
                ownsMemory = false;
                locationState = Location::Unified;
                externalDevice = DeviceType::Metal;
                importedIdentity = source.storageIdentity();

                return Result::SUCCESS;
            }
        }
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        if (source.device() == DeviceType::Vulkan) {
            JST_TRACE("[MEMORY:BUFFER:CPU] Mirroring Vulkan buffer.");

            // The Vulkan backend already maps memory, so we can just use its pointer.
            dataPtr = const_cast<void*>(source.rawHandle());
            if (!dataPtr) {
                JST_ERROR("[MEMORY:BUFFER:CPU] Vulkan buffer has no CPU-accessible contents.");
                return Result::ERROR;
            }

            sizeBytes = source.size();
            borrowed = true;
            ownsMemory = false;
            locationState = source.location();
            externalDevice = DeviceType::Vulkan;
            importedIdentity = source.storageIdentity();

            return Result::SUCCESS;
        }
#endif

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
        if (source.device() == DeviceType::CUDA) {
            JST_TRACE("[MEMORY:BUFFER:CPU] Mirroring CUDA buffer.");

            if ((source.location() & Location::Host) == Location::None) {
                JST_ERROR("[MEMORY:BUFFER:CPU] CUDA buffer is not host accessible.");
                return Result::ERROR;
            }

            dataPtr = const_cast<void*>(source.rawHandle());
            if (!dataPtr) {
                JST_ERROR("[MEMORY:BUFFER:CPU] CUDA buffer has no host-accessible pointer.");
                return Result::ERROR;
            }

            sizeBytes = source.size();
            borrowed = true;
            ownsMemory = false;
            locationState = source.location();
            externalDevice = DeviceType::CUDA;
            importedIdentity = source.storageIdentity();

            return Result::SUCCESS;
        }
#endif

        JST_ERROR("[MEMORY:BUFFER:CPU] Cannot mirror from device {}.", source.device());
        return Result::ERROR;
    }

    Result copyFrom(const Backend& source, void*) override {
        JST_TRACE("[MEMORY:BUFFER:CPU] Copying buffer.");
#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
        const auto dstShared = SharedFd::FindForRange(dataPtr, sizeBytes);
        if (dstShared && dstShared == SharedFd::FindForRange(source.rawHandle(), source.size())) {
            std::vector<U8> staging(source.size());
            std::memcpy(staging.data(), source.rawHandle(), source.size());
            std::memcpy(dataPtr, staging.data(), source.size());

            return Result::SUCCESS;
        }
#endif
        std::memmove(dataPtr, source.rawHandle(), source.size());

        return Result::SUCCESS;
    }

    void* rawHandle() override {
        return dataPtr;
    }

    const void* rawHandle() const override {
        return dataPtr;
    }

    const void* hostAddress() const override {
        return dataPtr;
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

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
    Result exportFd(I32& fd) const override {
        fd = -1;
        if (!sharedFd) {
            return Result::SKIP;
        }

        return sharedFd->duplicate(fd);
    }
#endif

    std::shared_ptr<const void> storageIdentity() const override {
        if (importedIdentity) {
            return importedIdentity;
        }
#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
        return sharedFd;
#else
        return nullptr;
#endif
    }

    void destroy() override {
#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
        if (sharedFd && dataPtr && mappedBytes > 0) {
            sharedFd->unregisterMapping(dataPtr, mappedBytes);
        }
        if (mappedBytes > 0) {
            if (dataPtr) {
                if (munmap(dataPtr, static_cast<std::size_t>(mappedBytes)) != 0) {
                    JST_WARN("[MEMORY:BUFFER:CPU] Failed to unmap shared memory: {}.", std::strerror(errno));
                }
                dataPtr = nullptr;
            }
            mappedBytes = 0;
        }
        sharedFd.reset();
#endif
        importedIdentity.reset();
#ifdef JST_OS_WINDOWS
        if (dataPtr && ownsMemory) {
            VirtualFree(dataPtr, 0, MEM_RELEASE);
        }
#else
        if (dataPtr && ownsMemory) {
            std::free(dataPtr);
        }
#endif
        dataPtr = nullptr;
        sizeBytes = 0;
        ownsMemory = true;
        borrowed = false;
        locationState = Location::Host;
        externalDevice = DeviceType::None;
    }

 private:
#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
    std::shared_ptr<SharedFd> sharedFd;
    U64 mappedBytes = 0;

    Result mapShared(const I32 source, const U64 bytes) {
        constexpr I32 kSeals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
        if (bytes > static_cast<U64>(std::numeric_limits<off_t>::max())) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Shared allocation size {} exceeds the file size limit.", bytes);
            return Result::ERROR;
        }
        if (source < 0) {
            I32 createdFd = memfd_create("jetstream", MFD_CLOEXEC | MFD_ALLOW_SEALING);
            if (createdFd < 0) {
                JST_ERROR("[MEMORY:BUFFER:CPU] Failed to create a shared descriptor: {}.", std::strerror(errno));
                return Result::ERROR;
            }
            auto createdGuard = SharedFd::MakeGuard(createdFd);
            if (ftruncate(createdFd, static_cast<off_t>(bytes)) != 0) {
                JST_ERROR("[MEMORY:BUFFER:CPU] Failed to resize the shared allocation to {} bytes: {}.",
                          bytes,
                          std::strerror(errno));
                return Result::ERROR;
            }
            if (fcntl(createdFd, F_ADD_SEALS, kSeals) != 0) {
                JST_ERROR("[MEMORY:BUFFER:CPU] Failed to seal the shared allocation: {}.", std::strerror(errno));
                return Result::ERROR;
            }
            auto* mapping = mmap(nullptr,
                                 static_cast<std::size_t>(bytes),
                                 PROT_READ | PROT_WRITE,
                                 MAP_SHARED,
                                 createdFd,
                                 0);
            if (mapping == MAP_FAILED) {
                JST_ERROR("[MEMORY:BUFFER:CPU] Failed to map {} shared bytes: {}.", bytes, std::strerror(errno));
                return Result::ERROR;
            }
            mappedBytes = bytes;
            dataPtr = mapping;
            JST_CHECK(SharedFd::Adopt(createdFd, sharedFd));
            sharedFd->registerMapping(dataPtr, mappedBytes);

            return Result::SUCCESS;
        }

        const auto seals = fcntl(source, F_GET_SEALS);
        if (seals < 0) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Failed to query the shared allocation seals: {}.", std::strerror(errno));
            return Result::ERROR;
        }
        if ((seals & kSeals) != kSeals) {
            JST_ERROR("[MEMORY:BUFFER:CPU] The shared allocation lacks the required size seals.");
            return Result::ERROR;
        }
        struct stat info{};
        if (fstat(source, &info) != 0) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Failed to inspect the shared allocation: {}.", std::strerror(errno));
            return Result::ERROR;
        }
        if (!S_ISREG(info.st_mode)) {
            JST_ERROR("[MEMORY:BUFFER:CPU] The shared descriptor must refer to a regular file.");
            return Result::ERROR;
        }
        if (info.st_size != static_cast<off_t>(bytes)) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Expected {} shared bytes, got {}.", bytes, info.st_size);
            return Result::ERROR;
        }
        auto* mapping = mmap(nullptr,
                             static_cast<std::size_t>(bytes),
                             PROT_READ | PROT_WRITE,
                             MAP_SHARED,
                             source,
                             0);
        if (mapping == MAP_FAILED) {
            JST_ERROR("[MEMORY:BUFFER:CPU] Failed to map {} shared bytes: {}.", bytes, std::strerror(errno));
            return Result::ERROR;
        }
        mappedBytes = bytes;
        dataPtr = mapping;
        JST_CHECK(SharedFd::Acquire(source, sharedFd));
        sharedFd->registerMapping(dataPtr, mappedBytes);

        return Result::SUCCESS;
    }
#endif

    void* dataPtr = nullptr;
    U64 sizeBytes = 0;
    bool ownsMemory = true;
    bool borrowed = false;
    Location locationState = Location::Host;
    DeviceType externalDevice = DeviceType::None;
    std::shared_ptr<const void> importedIdentity;
};

}  // namespace

std::unique_ptr<Backend> CreateCpuBackend() {
    return std::make_unique<CpuBackend>();
}

}  // namespace Jetstream::detail
