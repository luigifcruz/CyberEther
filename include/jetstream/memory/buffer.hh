#ifndef JETSTREAM_MEMORY_BUFFER_HH
#define JETSTREAM_MEMORY_BUFFER_HH

#include <memory>

#include "jetstream/types.hh"
#include "jetstream/memory/types.hh"

namespace Jetstream {

class JETSTREAM_API Buffer {
 public:
    struct Config {
        Residency residency;
    };

    Buffer();
    Buffer(const Buffer& other) = default;
    Buffer(Buffer&& other) noexcept = default;
    Buffer& operator=(const Buffer& other) = default;
    Buffer& operator=(Buffer&& other) noexcept = default;
    ~Buffer();

    Result create(const DeviceType& device, const U64& sizeBytes, const Config& config = {});
    Result create(const DeviceType& device, void* pointer, const U64& sizeBytes);
    Result create(const DeviceType& device, const Buffer& source);
    Result createShared(const DeviceType& device, const U64& sizeBytes, I32 importFd = -1);

    Result copyFrom(const Buffer& source, void* context = nullptr);
    Result exportFd(I32& fd) const;

    Result destroy();

    bool valid() const;
    bool isBorrowed() const;

    U64 sizeBytes() const;
    DeviceType device() const;
    DeviceType nativeDevice() const;
    Location location() const;

    void* data();
    const void* data() const;
    const void* hostData() const;

    void* backend() const;

 private:
    friend class Tensor;

    struct Impl;
    std::shared_ptr<Impl> impl;

    void ensureImpl();
    std::shared_ptr<void> ownershipToken() const;
    std::shared_ptr<const void> storageIdentity() const;
    bool sharesStorage(const Buffer& other) const;
};

}  // namespace Jetstream

#endif  // JETSTREAM_MEMORY_BUFFER_HH
