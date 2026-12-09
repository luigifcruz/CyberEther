#include "buffer_backend.hh"

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE

#include <cstring>

#include "jetstream/backend/base.hh"
#include "jetstream/backend/devices/metal/base.hh"
#include "jetstream/logger.hh"
#include "jetstream/memory/macros.hh"

namespace Jetstream::detail {

namespace {

class MetalBackend final : public Backend {
 public:
    MetalBackend() = default;
    ~MetalBackend() override {
        destroy();
    }

    DeviceType device() const override {
        return DeviceType::Metal;
    }

    Result create(const U64& bytes, const Buffer::Config&) override {
        destroy();

        sizeBytes = bytes;
        borrowed = false;

        if (bytes == 0) {
            return Result::SUCCESS;
        }

        auto* metalDevice = FetchDevice();
        if (!metalDevice) {
            return Result::ERROR;
        }

        U64 aligned = 0;
        if (!CheckedPageAlignedSize(bytes, aligned)) {
            JST_ERROR("[MEMORY:BUFFER:METAL] Allocation size {} is too large.", bytes);
            return Result::ERROR;
        }
        buffer = metalDevice->newBuffer(aligned, MTL::ResourceStorageModeShared);
        if (!buffer) {
            JST_ERROR("[MEMORY:BUFFER:METAL] Failed to allocate {} bytes.", bytes);
            return Result::ERROR;
        }

        if (auto* contents = buffer->contents()) {
            std::memset(contents, 0, bytes);
        }

        return Result::SUCCESS;
    }

    Result create(void* pointer, const U64& bytes) override {
        (void)pointer;
        (void)bytes;
        JST_ERROR("[MEMORY:BUFFER:METAL] Borrowed host-pointer create is only supported on CPU buffers.");
        return Result::ERROR;
    }

    Result create(const Backend& source) override {
        // TODO: Implement Vulkan -> Metal.

        if (source.device() == DeviceType::CPU) {
            JST_TRACE("[MEMORY:BUFFER:METAL] Mirroring CPU buffer.");

            if (!JST_IS_ALIGNED(source.rawHandle())) {
                JST_ERROR("[MEMORY:BUFFER:METAL] Mirroring requires page-aligned host memory.");
                return Result::ERROR;
            }

            auto* metalDevice = FetchDevice();
            if (!metalDevice) {
                return Result::ERROR;
            }
            U64 aligned = 0;
            if (!CheckedPageAlignedSize(source.size(), aligned)) {
                JST_ERROR("[MEMORY:BUFFER:METAL] Source buffer is too large to mirror.");
                return Result::ERROR;
            }
            buffer = metalDevice->newBuffer(const_cast<void*>(source.rawHandle()), aligned, MTL::ResourceStorageModeShared, nullptr);
            if (!buffer) {
                JST_ERROR("[MEMORY:BUFFER:METAL] Failed to wrap shared host memory.");
                return Result::ERROR;
            }

            sizeBytes = source.size();
            borrowed = true;

            return Result::SUCCESS;
        }

        JST_ERROR("[MEMORY:BUFFER:METAL] Cannot mirror from device {}.", source.device());
        return Result::ERROR;
    }

    Result copyFrom(const Backend& source, void* context) override {
        JST_TRACE("[MEMORY:BUFFER:METAL] Copying buffer.");

        if (source.size() == 0) {
            return Result::SUCCESS;
        }

        const auto* sourceBuffer = static_cast<const MTL::Buffer*>(source.rawHandle());
        if (!sourceBuffer || !buffer) {
            JST_ERROR("[MEMORY:BUFFER:METAL] Invalid source or destination Metal buffer for copy.");
            return Result::ERROR;
        }

        const void* srcContents = const_cast<MTL::Buffer*>(sourceBuffer)->contents();
        void* dstContents = buffer->contents();
        if (sourceBuffer == buffer || (srcContents != nullptr && srcContents == dstContents)) {
            return Result::SUCCESS;
        }

        const U64 copySize = source.size();
        if (copySize > sourceBuffer->length() || copySize > buffer->length()) {
            JST_ERROR("[MEMORY:BUFFER:METAL] Copy size {} exceeds Metal buffer storage.", copySize);
            return Result::ERROR;
        }

#ifndef JST_OS_IOS
        constexpr U64 kBlitAlignment = 4;
        if ((copySize % kBlitAlignment) != 0) {
            if (context != nullptr) {
                JST_ERROR("[MEMORY:BUFFER:METAL] Async Metal blit copy requires a 4-byte aligned size on macOS (got {} bytes).",
                          copySize);
                return Result::ERROR;
            }
            if (!srcContents || !dstContents) {
                JST_ERROR("[MEMORY:BUFFER:METAL] Unaligned copy of {} bytes requires host-accessible Metal buffers.",
                          copySize);
                return Result::ERROR;
            }
            std::memmove(dstContents, srcContents, copySize);
            return Result::SUCCESS;
        }
#endif

        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

        if (context != nullptr) {
            auto* commandBuffer = static_cast<MTL::CommandBuffer*>(context);
            auto* blitEncoder = commandBuffer->blitCommandEncoder();
            if (!blitEncoder) {
                JST_ERROR("[MEMORY:BUFFER:METAL] Failed to create blit encoder for copy.");
                return Result::ERROR;
            }

            blitEncoder->copyFromBuffer(sourceBuffer, 0, buffer, 0, copySize);
            blitEncoder->endEncoding();

            return Result::SUCCESS;
        }

        auto* metalDevice = FetchDevice();
        if (!metalDevice) {
            return Result::ERROR;
        }

        // TODO: Cache the command queue for reuse.

        auto commandQueue = NS::TransferPtr(metalDevice->newCommandQueue());
        if (!commandQueue) {
            JST_ERROR("[MEMORY:BUFFER:METAL] Failed to create command queue for copy.");
            return Result::ERROR;
        }

        auto* commandBuffer = commandQueue->commandBuffer();
        if (!commandBuffer) {
            JST_ERROR("[MEMORY:BUFFER:METAL] Failed to create command buffer for copy.");
            return Result::ERROR;
        }

        auto* blitEncoder = commandBuffer->blitCommandEncoder();
        if (!blitEncoder) {
            JST_ERROR("[MEMORY:BUFFER:METAL] Failed to create blit encoder for copy.");
            return Result::ERROR;
        }

        blitEncoder->copyFromBuffer(sourceBuffer, 0, buffer, 0, copySize);
        blitEncoder->endEncoding();

        commandBuffer->commit();
        commandBuffer->waitUntilCompleted();

        if (commandBuffer->status() != MTL::CommandBufferStatusCompleted) {
            const NS::Error* error = commandBuffer->error();
            JST_ERROR("[MEMORY:BUFFER:METAL] Buffer copy failed: {}",
                      error ? error->localizedDescription()->utf8String() : "unknown error");
            return Result::ERROR;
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
        return buffer ? buffer->contents() : nullptr;
    }

    bool isBorrowed() const override {
        return borrowed;
    }

    Location location() const override {
        return Location::Unified;
    }

    U64 size() const override {
        return sizeBytes;
    }

    void destroy() override {
        if (buffer) {
            buffer->release();
            buffer = nullptr;
        }
        borrowed = false;
        sizeBytes = 0;
    }

 private:
    static MTL::Device* FetchDevice() {
        const auto& state = Jetstream::Backend::State<DeviceType::Metal>();
        if (!state || !state->isAvailable()) {
            JST_ERROR("[MEMORY:BUFFER:METAL] Metal backend is not available.");
            return nullptr;
        }

        auto* metalDevice = state->getDevice();
        if (!metalDevice) {
            JST_ERROR("[MEMORY:BUFFER:METAL] Failed to retrieve Metal device.");
            return nullptr;
        }

        return metalDevice;
    }

    MTL::Buffer* buffer = nullptr;
    U64 sizeBytes = 0;
    bool borrowed = false;
};

}  // namespace

std::unique_ptr<Backend> CreateMetalBackend() {
    return std::make_unique<MetalBackend>();
}

}  // namespace Jetstream::detail

#endif  // JETSTREAM_BACKEND_METAL_AVAILABLE
