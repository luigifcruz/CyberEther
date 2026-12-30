#include "jetstream/memory/buffer.hh"

#include <utility>

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <linux/kcmp.h>
#include <mutex>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>
#endif

#include "jetstream/logger.hh"
#include "buffer_backend.hh"
#include "jetstream/types.hh"

namespace Jetstream {

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
namespace detail {

struct SharedFd::Impl {
    I32 fd = -1;
    bool isRegularFile = false;
    bool registered = false;
    U64 device = 0;
    U64 inode = 0;
    std::vector<std::pair<std::uintptr_t, U64>> mappings;

    ~Impl() {
        if (fd >= 0) {
            if (close(fd) != 0) {
                JST_WARN("[MEMORY:BUFFER] Failed to close shared descriptor: {}.", std::strerror(errno));
            }
            fd = -1;
        }
    }

    static std::mutex& RegistryMutex() {
        static auto* mutex = new std::mutex();
        return *mutex;
    }

    static std::vector<std::weak_ptr<SharedFd>>& RegistryEntries() {
        static auto* entries = new std::vector<std::weak_ptr<SharedFd>>();
        return *entries;
    }
};

namespace {

void CloseGuardedFd(I32* fd) {
    if (fd && *fd >= 0) {
        if (close(*fd) != 0) {
            JST_WARN("[MEMORY:BUFFER] Failed to close shared descriptor: {}.", std::strerror(errno));
        }
        *fd = -1;
    }
}

Result SameOpenFileDescription(const I32 lhs, const I32 rhs, bool& same) {
    same = false;
    if (lhs < 0 || rhs < 0) {
        JST_ERROR("[MEMORY:BUFFER] Invalid shared descriptor comparison ({}, {}).", lhs, rhs);
        return Result::ERROR;
    }

    const pid_t pid = getpid();
    const long comparison = syscall(SYS_kcmp, pid, pid, KCMP_FILE, lhs, rhs);
    if (comparison < 0) {
        JST_ERROR("[MEMORY:BUFFER] Failed to compare shared descriptors: {}.", std::strerror(errno));
        return Result::ERROR;
    }

    same = (comparison == 0);

    return Result::SUCCESS;
}

}  // namespace

SharedFd::Guard SharedFd::MakeGuard(I32& fd) {
    return Guard(&fd, &CloseGuardedFd);
}

Result SharedFd::Adopt(I32& fd, std::shared_ptr<SharedFd>& token) {
    return resolve(fd, true, token);
}

Result SharedFd::Acquire(const I32 fd, std::shared_ptr<SharedFd>& token) {
    I32 borrowedFd = fd;
    return resolve(borrowedFd, false, token);
}

std::shared_ptr<const void> SharedFd::FindForRange(const void* pointer, const U64 sizeBytes) {
    if (pointer == nullptr || sizeBytes == 0) {
        return nullptr;
    }

    const auto maxAddress = std::numeric_limits<std::uintptr_t>::max();
    const auto queryStart = reinterpret_cast<std::uintptr_t>(pointer);
    if (sizeBytes > maxAddress - queryStart) {
        return nullptr;
    }
    const auto queryEnd = queryStart + static_cast<std::uintptr_t>(sizeBytes);

    std::vector<std::shared_ptr<SharedFd>> retained;
    std::unique_lock<std::mutex> lock(Impl::RegistryMutex());
    auto& entries = Impl::RegistryEntries();

    std::erase_if(entries, [](const std::weak_ptr<SharedFd>& entry) {
        return entry.expired();
    });

    retained.reserve(entries.size());
    for (const auto& entry : entries) {
        auto existing = entry.lock();
        if (!existing || !existing->impl) {
            continue;
        }
        retained.push_back(std::move(existing));
        const auto& candidate = retained.back();

        for (const auto& [mappingStart, mappingSize] : candidate->impl->mappings) {
            if (mappingSize == 0 || mappingSize > maxAddress - mappingStart) {
                continue;
            }
            const auto mappingEnd = mappingStart + static_cast<std::uintptr_t>(mappingSize);
            if (queryStart < mappingEnd && mappingStart < queryEnd) {
                auto match = candidate;
                lock.unlock();
                return match;
            }
        }
    }

    return nullptr;
}

Result SharedFd::resolve(I32& fd, const bool adopt, std::shared_ptr<SharedFd>& token) {
    token.reset();

    if (fd < 0) {
        JST_ERROR("[MEMORY:BUFFER] Invalid shared descriptor {}.", fd);
        return Result::ERROR;
    }

    struct stat info{};
    if (fstat(fd, &info) != 0) {
        JST_ERROR("[MEMORY:BUFFER] Failed to inspect shared descriptor: {}.", std::strerror(errno));
        return Result::ERROR;
    }

    const bool isRegularFile = S_ISREG(info.st_mode);
    const U64 device = static_cast<U64>(info.st_dev);
    const U64 inode = static_cast<U64>(info.st_ino);

    std::vector<std::shared_ptr<SharedFd>> retained;
    std::unique_lock<std::mutex> lock(Impl::RegistryMutex());
    auto& entries = Impl::RegistryEntries();

    std::erase_if(entries, [](const std::weak_ptr<SharedFd>& entry) {
        return entry.expired();
    });

    if (!adopt) {
        if (!isRegularFile) {
            bool selfMatches = false;
            JST_CHECK(SameOpenFileDescription(fd, fd, selfMatches));
            if (!selfMatches) {
                JST_ERROR("[MEMORY:BUFFER] Shared descriptor identity check failed.");
                return Result::ERROR;
            }
        }

        retained.reserve(entries.size());
        for (const auto& entry : entries) {
            auto existing = entry.lock();
            if (!existing || !existing->impl) {
                continue;
            }
            retained.push_back(std::move(existing));
            const auto& candidate = retained.back();

            bool same = false;
            if (isRegularFile) {
                same = candidate->impl->isRegularFile &&
                       candidate->impl->device == device &&
                       candidate->impl->inode == inode;
            } else if (!candidate->impl->isRegularFile) {
                JST_CHECK(SameOpenFileDescription(fd, candidate->impl->fd, same));
            }

            if (same) {
                token = candidate;
                lock.unlock();

                return Result::SUCCESS;
            }
        }
    }

    entries.reserve(entries.size() + 1);

    auto state = std::make_unique<Impl>();
    state->isRegularFile = isRegularFile;
    state->device = device;
    state->inode = inode;

    if (adopt) {
        state->fd = fd;
        fd = -1;
    } else {
        const I32 duplicated = fcntl(fd, F_DUPFD_CLOEXEC, 0);
        if (duplicated < 0) {
            JST_ERROR("[MEMORY:BUFFER] Failed to duplicate shared descriptor: {}.", std::strerror(errno));
            return Result::ERROR;
        }
        state->fd = duplicated;
    }

    auto created = std::shared_ptr<SharedFd>(new SharedFd(std::move(state)));
    entries.push_back(created);
    created->impl->registered = true;
    token = std::move(created);
    lock.unlock();

    return Result::SUCCESS;
}

SharedFd::SharedFd(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}

SharedFd::~SharedFd() {
    if (!impl || !impl->registered) {
        return;
    }

    std::lock_guard<std::mutex> lock(Impl::RegistryMutex());
    std::erase_if(Impl::RegistryEntries(), [](const std::weak_ptr<SharedFd>& entry) {
        return entry.expired();
    });
}

Result SharedFd::duplicate(I32& fd) const {
    fd = -1;
    if (!impl || impl->fd < 0) {
        JST_ERROR("[MEMORY:BUFFER] Shared descriptor is not initialized.");
        return Result::ERROR;
    }

    fd = fcntl(impl->fd, F_DUPFD_CLOEXEC, 0);
    if (fd < 0) {
        JST_ERROR("[MEMORY:BUFFER] Failed to duplicate shared descriptor: {}.", std::strerror(errno));
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

void SharedFd::registerMapping(const void* pointer, const U64 sizeBytes) {
    if (!impl || pointer == nullptr || sizeBytes == 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(Impl::RegistryMutex());
    impl->mappings.emplace_back(reinterpret_cast<std::uintptr_t>(pointer), sizeBytes);
}

void SharedFd::unregisterMapping(const void* pointer, const U64 sizeBytes) {
    if (!impl || pointer == nullptr || sizeBytes == 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(Impl::RegistryMutex());
    const auto target = std::pair{reinterpret_cast<std::uintptr_t>(pointer), sizeBytes};
    const auto it = std::find(impl->mappings.begin(), impl->mappings.end(), target);
    if (it != impl->mappings.end()) {
        impl->mappings.erase(it);
    }
}

}  // namespace detail
#endif

namespace {

std::unique_ptr<detail::Backend> MakeBackend(DeviceType device) {
    switch (device) {
        case DeviceType::CPU:
            return detail::CreateCpuBackend();
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
        case DeviceType::CUDA:
            return detail::CreateCudaBackend();
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
        case DeviceType::Metal:
            return detail::CreateMetalBackend();
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        case DeviceType::Vulkan:
            return detail::CreateVulkanBackend();
#endif
        default:
            return nullptr;
    }
}

}  // namespace

struct Buffer::Impl {
    DeviceType nativeDevice = DeviceType::None;
    std::shared_ptr<detail::Backend> backend;
};

Buffer::Buffer() {
    ensureImpl();
}

Buffer::~Buffer() = default;

void Buffer::ensureImpl() {
    if (!impl) {
        impl = std::make_shared<Impl>();
    }
}

Result Buffer::create(const DeviceType& device, const U64& sizeBytes, const Config& config) {
    ensureImpl();

    if (impl->backend) {
        JST_ERROR("[MEMORY:BUFFER] Buffer already initialized on {}.", impl->backend->device());
        return Result::ERROR;
    }

    auto backend = MakeBackend(device);
    if (!backend) {
        JST_ERROR("[MEMORY:BUFFER] Unsupported device {}.", device);
        return Result::ERROR;
    }

    JST_CHECK(backend->create(sizeBytes, config));
    impl->nativeDevice = device;
    impl->backend = std::move(backend);

    return Result::SUCCESS;
}

Result Buffer::createShared(const DeviceType& device, const U64& sizeBytes, const I32 importFd) {
    ensureImpl();

    if (impl->backend) {
        JST_ERROR("[MEMORY:BUFFER] Buffer already initialized on {}.", impl->backend->device());
        return Result::ERROR;
    }

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
    if (device != DeviceType::CPU && device != DeviceType::CUDA) {
        JST_ERROR("[MEMORY:BUFFER] Shared allocations are unavailable on {}.", device);
        return Result::ERROR;
    }
    if (importFd < -1) {
        JST_ERROR("[MEMORY:BUFFER] Invalid import descriptor {}.", importFd);
        return Result::ERROR;
    }
    if (!sizeBytes) {
        JST_ERROR("[MEMORY:BUFFER] A shared allocation cannot have zero bytes.");
        return Result::ERROR;
    }

    auto backend = MakeBackend(device);
    if (!backend) {
        JST_ERROR("[MEMORY:BUFFER] Unsupported device {}.", device);
        return Result::ERROR;
    }

    JST_CHECK(backend->createShared(sizeBytes, importFd));
    impl->nativeDevice = device;
    impl->backend = std::move(backend);

    return Result::SUCCESS;
#else
    (void)device;
    (void)sizeBytes;
    (void)importFd;

    return Result::SKIP;
#endif
}

Result Buffer::create(const DeviceType& device, void* pointer, const U64& sizeBytes) {
    ensureImpl();

    if (impl->backend) {
        JST_ERROR("[MEMORY:BUFFER] Buffer already initialized on {}.", impl->backend->device());
        return Result::ERROR;
    }

    auto backend = MakeBackend(device);
    if (!backend) {
        JST_ERROR("[MEMORY:BUFFER] Unsupported device {}.", device);
        return Result::ERROR;
    }

    JST_CHECK(backend->create(pointer, sizeBytes));
    impl->nativeDevice = device;
    impl->backend = std::move(backend);

    return Result::SUCCESS;
}

Result Buffer::create(const DeviceType& device, const Buffer& source) {
    ensureImpl();

    if (!source.valid()) {
        JST_ERROR("[MEMORY:BUFFER] Source buffer not initialized.");
        return Result::ERROR;
    }

    if (impl->backend) {
        JST_ERROR("[MEMORY:BUFFER] Buffer already initialized ({}).", impl->backend->device());
        return Result::ERROR;
    }

    if (source.device() == device) {
        JST_ERROR("[MEMORY:BUFFER] Source and destination buffer devices are the same.");
        return Result::ERROR;
    }

    auto backend = MakeBackend(device);
    if (!backend) {
        return Result::ERROR;
    }

    if (source.sizeBytes() != 0) {
        JST_CHECK(backend->create(*source.impl->backend));
    }

    impl->nativeDevice = source.nativeDevice();
    impl->backend = std::move(backend);

    return Result::SUCCESS;
}

Result Buffer::exportFd(I32& fd) const {
    fd = -1;
    if (!valid()) {
        JST_ERROR("[MEMORY:BUFFER] Cannot export an uninitialized buffer.");
        return Result::ERROR;
    }

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
    return impl->backend->exportFd(fd);
#else
    return Result::SKIP;
#endif
}

Result Buffer::copyFrom(const Buffer& source, void* context) {
    ensureImpl();

    // Check if source buffer is valid.

    if (!source.valid()) {
        JST_ERROR("[MEMORY:BUFFER] Source buffer not initialized.");
        return Result::ERROR;
    }

    // Check if destination buffer is valid.

    if (impl->backend) {
        // Backend already allocated, reuse it.

        if (source.sizeBytes() != sizeBytes()) {
            JST_ERROR("[MEMORY:BUFFER] Source buffer size does not match destination buffer size.");
            return Result::ERROR;
        }

        if (source.device() != device()) {
            JST_ERROR("[MEMORY:BUFFER] Source and destination buffer devices are not the same.");
            return Result::ERROR;
        }
    } else {
        // Backend not allocated, create a new one and allocate memory for it.
        JST_CHECK(create(source.device(), source.sizeBytes()));
    }

    // Return success if source buffer is empty.

    if (source.sizeBytes() == 0) {
        return Result::SUCCESS;
    }

    const auto selfIdentity = storageIdentity();
    if (selfIdentity && selfIdentity == source.storageIdentity()) {
        return Result::SUCCESS;
    }

    // Copy data from source buffer to destination buffer.
    JST_CHECK(impl->backend->copyFrom(*source.impl->backend, context));

    return Result::SUCCESS;
}

Result Buffer::destroy() {
    if (!impl) {
        return Result::SUCCESS;
    }
    impl->backend.reset();
    impl->nativeDevice = DeviceType::None;
    return Result::SUCCESS;
}

bool Buffer::valid() const {
    return impl && impl->backend != nullptr;
}

bool Buffer::isBorrowed() const {
    return impl && impl->backend ? impl->backend->isBorrowed() : false;
}

U64 Buffer::sizeBytes() const {
    return impl && impl->backend ? impl->backend->size() : 0;
}

DeviceType Buffer::device() const {
    return impl && impl->backend ? impl->backend->device() : DeviceType::None;
}

DeviceType Buffer::nativeDevice() const {
    return impl ? impl->nativeDevice : DeviceType::None;
}

Location Buffer::location() const {
    return impl && impl->backend ? impl->backend->location() : Location::None;
}

void* Buffer::data() {
    return impl && impl->backend ? impl->backend->rawHandle() : nullptr;
}

const void* Buffer::data() const {
    return impl && impl->backend ? impl->backend->rawHandle() : nullptr;
}

const void* Buffer::hostData() const {
    return impl && impl->backend ? impl->backend->hostAddress() : nullptr;
}

void* Buffer::backend() const {
    return impl && impl->backend ? dynamic_cast<void*>(impl->backend.get()) : nullptr;
}

std::shared_ptr<void> Buffer::ownershipToken() const {
    return impl ? impl->backend : nullptr;
}

std::shared_ptr<const void> Buffer::storageIdentity() const {
    return impl && impl->backend ? impl->backend->storageIdentity() : nullptr;
}

bool Buffer::sharesStorage(const Buffer& other) const {
    const auto lhsIdentity = storageIdentity();
    const auto rhsIdentity = other.storageIdentity();
    if (lhsIdentity && rhsIdentity) {
        return lhsIdentity == rhsIdentity;
    }
#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
    const auto resolvedLhs = lhsIdentity ? lhsIdentity : detail::SharedFd::FindForRange(hostData(), sizeBytes());
    const auto resolvedRhs = rhsIdentity ? rhsIdentity : detail::SharedFd::FindForRange(other.hostData(), other.sizeBytes());
    if (resolvedLhs && resolvedRhs && resolvedLhs == resolvedRhs) {
        return true;
    }
#endif
    return false;
}

}  // namespace Jetstream
