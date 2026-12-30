#ifndef JETSTREAM_MEMORY_BUFFER_BACKEND_HH
#define JETSTREAM_MEMORY_BUFFER_BACKEND_HH

#include <memory>

#include "jetstream/types.hh"
#include "jetstream/memory/types.hh"
#include "jetstream/memory/buffer.hh"

namespace Jetstream::detail {

#ifdef JETSTREAM_MEMORY_FD_AVAILABLE
class SharedFd {
 public:
    using Guard = std::unique_ptr<I32, void (*)(I32*)>;

    static Guard MakeGuard(I32& fd);
    static Result Adopt(I32& fd, std::shared_ptr<SharedFd>& token);
    static Result Acquire(I32 fd, std::shared_ptr<SharedFd>& token);
    static std::shared_ptr<const void> FindForRange(const void* pointer, U64 sizeBytes);

    ~SharedFd();

    SharedFd(const SharedFd&) = delete;
    SharedFd& operator=(const SharedFd&) = delete;

    Result duplicate(I32& fd) const;
    void registerMapping(const void* pointer, U64 sizeBytes);
    void unregisterMapping(const void* pointer, U64 sizeBytes);

 private:
    struct Impl;
    std::unique_ptr<Impl> impl;

    explicit SharedFd(std::unique_ptr<Impl> impl);
    static Result resolve(I32& fd, bool adopt, std::shared_ptr<SharedFd>& token);
};
#endif

struct Backend {
    virtual ~Backend() = default;

    virtual DeviceType device() const = 0;

    virtual Result create(const U64& bytes, const Buffer::Config& config) = 0;
    virtual Result createShared(const U64&, I32) { return Result::SKIP; }
    virtual Result create(void* pointer, const U64& bytes) = 0;
    virtual Result create(const Backend& source) = 0;
    virtual void destroy() = 0;

    virtual Result copyFrom(const Backend& source, void* context) = 0;
    virtual Result exportFd(I32&) const { return Result::SKIP; }
    virtual std::shared_ptr<const void> storageIdentity() const { return nullptr; }

    virtual void* rawHandle() = 0;
    virtual const void* rawHandle() const = 0;
    virtual const void* hostAddress() const = 0;

    virtual bool isBorrowed() const = 0;
    virtual Location location() const = 0;
    virtual U64 size() const = 0;
};

std::unique_ptr<Backend> CreateCpuBackend();
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
std::unique_ptr<Backend> CreateCudaBackend();
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
std::unique_ptr<Backend> CreateMetalBackend();
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
std::unique_ptr<Backend> CreateVulkanBackend();
#endif

}  // namespace Jetstream::detail

#endif  // JETSTREAM_MEMORY_BUFFER_BACKEND_HH
