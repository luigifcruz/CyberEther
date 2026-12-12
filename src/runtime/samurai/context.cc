#include "jetstream/runtime_context_samurai.hh"
#include "jetstream/logger.hh"

#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) || defined(JETSTREAM_BACKEND_METAL_AVAILABLE)
#include "jetstream/backend/base.hh"
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include "jetstream/backend/devices/vulkan/base.hh"
#endif

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
#include "jetstream/backend/devices/metal/base.hh"
#endif

#include <cstdint>
#include <limits>
#include <unordered_map>

namespace Jetstream {

namespace {

struct KernelMeta {
    Extent3D<U64> block = {1, 1, 1};
    std::vector<Samurai::ParamLayout> params;
    U32 bufferParamCount = 0;
    U32 pushConstantBytes = 0;
};

using KernelMap = std::unordered_map<std::string, KernelMeta>;

Result RegisterKernel(KernelMap& kernels, const std::string& name, const Samurai::Artifact& artifact) {
    KernelMeta meta;
    meta.block = {artifact.workgroupSize.x, artifact.workgroupSize.y, artifact.workgroupSize.z};
    meta.params = artifact.params;
    meta.pushConstantBytes = artifact.pushConstantBytes;
    for (const auto& p : meta.params) {
        if (p.isBuffer) {
            ++meta.bufferParamCount;
        }
    }
    kernels.emplace(name, std::move(meta));

    return Result::SUCCESS;
}

Result CheckKernelAbsent(const KernelMap& kernels, const std::string& name) {
    if (kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel name '{}' already exists.", name);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result FindKernel(const KernelMap& kernels, const std::string& name, const KernelMeta*& meta) {
    const auto it = kernels.find(name);
    if (it == kernels.end()) {
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel name '{}' doesn't exist.", name);
        return Result::ERROR;
    }
    meta = &it->second;

    return Result::SUCCESS;
}

Result CheckArguments(const KernelMeta& meta,
                      const std::string& name,
                      const std::vector<const Tensor*>& buffers,
                      const void* scalars,
                      const U32 scalarBytes) {
    if (buffers.size() != meta.bufferParamCount) {
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel '{}' expects {} buffers, got {}.",
                  name, meta.bufferParamCount, buffers.size());
        return Result::ERROR;
    }
    if (meta.pushConstantBytes > 0 && (!scalars || scalarBytes < meta.pushConstantBytes)) {
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel '{}' expects {} scalar bytes, got {}.",
                  name, meta.pushConstantBytes, scalarBytes);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

}  // namespace

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE

struct SamuraiRuntimeContext<DeviceType::CUDA>::Impl {
    KernelMap kernels;
};

SamuraiRuntimeContext<DeviceType::CUDA>::SamuraiRuntimeContext() : pimpl(std::make_unique<Impl>()) {}

SamuraiRuntimeContext<DeviceType::CUDA>::~SamuraiRuntimeContext() = default;

Result SamuraiRuntimeContext<DeviceType::CUDA>::createKernel(const std::string& name,
                                                             const std::string& source,
                                                             const Samurai::SpecMap& specs) {
    Samurai::Artifact artifact;

    return createKernel(name, source, specs, artifact);
}

Result SamuraiRuntimeContext<DeviceType::CUDA>::createKernel(const std::string& name,
                                                             const std::string& source,
                                                             const Samurai::SpecMap& specs,
                                                             Samurai::Artifact& artifact) {
    Samurai::Diagnostic diagnostic;
    return createKernel(name, source, specs, artifact, diagnostic);
}

Result SamuraiRuntimeContext<DeviceType::CUDA>::createKernel(const std::string& name,
                                                             const std::string& source,
                                                             const Samurai::SpecMap& specs,
                                                             Samurai::Artifact& artifact,
                                                             Samurai::Diagnostic& diagnostic) {
    diagnostic = {};
    JST_CHECK(CheckKernelAbsent(pimpl->kernels, name));

    Samurai::Artifact compiled;
    JST_CHECK(createKernelFromSamurai(name, source, specs, compiled, diagnostic));
    JST_CHECK(RegisterKernel(pimpl->kernels, name, compiled));
    artifact = std::move(compiled);

    return Result::SUCCESS;
}

Result SamuraiRuntimeContext<DeviceType::CUDA>::scheduleKernel(const std::string& name,
                                                               const Handle& handle,
                                                               const Extent3D<U64>& grid,
                                                               const std::vector<const Tensor*>& buffers,
                                                               const void* scalars,
                                                               const U32 scalarBytes) {
    const KernelMeta* meta = nullptr;
    JST_CHECK(FindKernel(pimpl->kernels, name, meta));
    JST_CHECK(CheckArguments(*meta, name, buffers, scalars, scalarBytes));

    std::vector<void*> ptrSlots(meta->bufferParamCount, nullptr);
    std::vector<void*> args(meta->params.size(), nullptr);
    U32 bufIdx = 0;
    const auto* scalarBase = static_cast<const std::uint8_t*>(scalars);
    for (const auto& p : meta->params) {
        if (p.isBuffer) {
            const Tensor* tensor = buffers[bufIdx];
            if (!tensor || !tensor->buffer().data()) {
                JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Missing CUDA buffer for param '{}'.", p.name);
                return Result::ERROR;
            }
            const auto* base = static_cast<const std::uint8_t*>(tensor->buffer().data());
            const U64 byteOffset = p.isMutable ? tensor->offsetBytes() : 0;
            ptrSlots[bufIdx] = const_cast<std::uint8_t*>(base + byteOffset);
            args[p.cudaArgIndex] = &ptrSlots[bufIdx];
            ++bufIdx;
        } else {
            args[p.cudaArgIndex] = const_cast<std::uint8_t*>(scalarBase + p.pushConstantOffset);
        }
    }

    return NativeCudaRuntimeContext::scheduleKernel(name, handle, grid, meta->block, args.data());
}

Result SamuraiRuntimeContext<DeviceType::CUDA>::destroyKernel(const std::string& name) {
    const KernelMeta* meta = nullptr;
    JST_CHECK(FindKernel(pimpl->kernels, name, meta));
    JST_CHECK(NativeCudaRuntimeContext::destroyKernel(name));
    pimpl->kernels.erase(name);

    return Result::SUCCESS;
}

Extent3D<U64> SamuraiRuntimeContext<DeviceType::CUDA>::maxGridSize() const {
    return {std::numeric_limits<I32>::max(), 65535, 65535};
}

U64 SamuraiRuntimeContext<DeviceType::CUDA>::copyAlignment() const {
    return 1;
}

#endif  // JETSTREAM_BACKEND_CUDA_AVAILABLE

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE

struct SamuraiRuntimeContext<DeviceType::Vulkan>::Impl {
    KernelMap kernels;
};

SamuraiRuntimeContext<DeviceType::Vulkan>::SamuraiRuntimeContext() : pimpl(std::make_unique<Impl>()) {}

SamuraiRuntimeContext<DeviceType::Vulkan>::~SamuraiRuntimeContext() = default;

Result SamuraiRuntimeContext<DeviceType::Vulkan>::createKernel(const std::string& name,
                                                               const std::string& source,
                                                               const Samurai::SpecMap& specs) {
    Samurai::Artifact artifact;

    return createKernel(name, source, specs, artifact);
}

Result SamuraiRuntimeContext<DeviceType::Vulkan>::createKernel(const std::string& name,
                                                               const std::string& source,
                                                               const Samurai::SpecMap& specs,
                                                               Samurai::Artifact& artifact) {
    Samurai::Diagnostic diagnostic;
    return createKernel(name, source, specs, artifact, diagnostic);
}

Result SamuraiRuntimeContext<DeviceType::Vulkan>::createKernel(const std::string& name,
                                                               const std::string& source,
                                                               const Samurai::SpecMap& specs,
                                                               Samurai::Artifact& artifact,
                                                               Samurai::Diagnostic& diagnostic) {
    diagnostic = {};
    JST_CHECK(CheckKernelAbsent(pimpl->kernels, name));

    Samurai::Artifact compiled;
    JST_CHECK(createKernelFromSamurai(name, source, specs, compiled, diagnostic));
    JST_CHECK(RegisterKernel(pimpl->kernels, name, compiled));
    artifact = std::move(compiled);

    return Result::SUCCESS;
}

Result SamuraiRuntimeContext<DeviceType::Vulkan>::scheduleKernel(const std::string& name,
                                                                 const Handle& handle,
                                                                 const Extent3D<U64>& grid,
                                                                 const std::vector<const Tensor*>& buffers,
                                                                 const void* scalars,
                                                                 const U32 scalarBytes) {
    const KernelMeta* meta = nullptr;
    JST_CHECK(FindKernel(pimpl->kernels, name, meta));
    JST_CHECK(CheckArguments(*meta, name, buffers, scalars, scalarBytes));

    std::vector<BufferBinding> bindings;
    bindings.reserve(meta->bufferParamCount);
    U32 bufIdx = 0;
    for (const auto& p : meta->params) {
        if (!p.isBuffer) {
            continue;
        }
        const Tensor* tensor = buffers[bufIdx++];
        if (!tensor) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Missing Vulkan tensor for param '{}'.", p.name);
            return Result::ERROR;
        }
        auto binding = makeBufferBinding(*tensor, !p.isMutable);
        if (binding.buffer == VK_NULL_HANDLE && !binding.empty) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Invalid Vulkan buffer binding for param '{}'.", p.name);
            return Result::ERROR;
        }
        bindings.push_back(binding);
    }

    return NativeVulkanRuntimeContext::scheduleKernel(name, handle, grid, bindings, scalars, meta->pushConstantBytes);
}

Result SamuraiRuntimeContext<DeviceType::Vulkan>::destroyKernel(const std::string& name) {
    const KernelMeta* meta = nullptr;
    JST_CHECK(FindKernel(pimpl->kernels, name, meta));
    JST_CHECK(NativeVulkanRuntimeContext::destroyKernel(name));
    pimpl->kernels.erase(name);

    return Result::SUCCESS;
}

Extent3D<U64> SamuraiRuntimeContext<DeviceType::Vulkan>::maxGridSize() const {
    const auto& limits = Backend::State<DeviceType::Vulkan>()->getPhysicalDeviceProperties().limits;

    return {
        limits.maxComputeWorkGroupCount[0],
        limits.maxComputeWorkGroupCount[1],
        limits.maxComputeWorkGroupCount[2],
    };
}

U64 SamuraiRuntimeContext<DeviceType::Vulkan>::copyAlignment() const {
    return 1;
}

#endif  // JETSTREAM_BACKEND_VULKAN_AVAILABLE

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE

struct SamuraiRuntimeContext<DeviceType::Metal>::Impl {
    KernelMap kernels;
};

SamuraiRuntimeContext<DeviceType::Metal>::SamuraiRuntimeContext() : pimpl(std::make_unique<Impl>()) {}

SamuraiRuntimeContext<DeviceType::Metal>::~SamuraiRuntimeContext() = default;

Result SamuraiRuntimeContext<DeviceType::Metal>::createKernel(const std::string& name,
                                                              const std::string& source,
                                                              const Samurai::SpecMap& specs) {
    Samurai::Artifact artifact;

    return createKernel(name, source, specs, artifact);
}

Result SamuraiRuntimeContext<DeviceType::Metal>::createKernel(const std::string& name,
                                                              const std::string& source,
                                                              const Samurai::SpecMap& specs,
                                                              Samurai::Artifact& artifact) {
    Samurai::Diagnostic diagnostic;
    return createKernel(name, source, specs, artifact, diagnostic);
}

Result SamuraiRuntimeContext<DeviceType::Metal>::createKernel(const std::string& name,
                                                              const std::string& source,
                                                              const Samurai::SpecMap& specs,
                                                              Samurai::Artifact& artifact,
                                                              Samurai::Diagnostic& diagnostic) {
    diagnostic = {};
    JST_CHECK(CheckKernelAbsent(pimpl->kernels, name));

    Samurai::Artifact compiled;
    JST_CHECK(createKernelFromSamurai(name, source, specs, compiled, diagnostic));
    JST_CHECK(RegisterKernel(pimpl->kernels, name, compiled));
    artifact = std::move(compiled);

    return Result::SUCCESS;
}

Result SamuraiRuntimeContext<DeviceType::Metal>::scheduleKernel(const std::string& name,
                                                                const Handle& handle,
                                                                const Extent3D<U64>& grid,
                                                                const std::vector<const Tensor*>& buffers,
                                                                const void* scalars,
                                                                const U32 scalarBytes) {
    const KernelMeta* meta = nullptr;
    JST_CHECK(FindKernel(pimpl->kernels, name, meta));
    JST_CHECK(CheckArguments(*meta, name, buffers, scalars, scalarBytes));

    std::vector<BufferBinding> bindings;
    bindings.reserve(meta->bufferParamCount);
    U32 bufIdx = 0;
    for (const auto& p : meta->params) {
        if (!p.isBuffer) {
            continue;
        }
        const Tensor* tensor = buffers[bufIdx++];
        if (!tensor) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Missing Metal tensor for param '{}'.", p.name);
            return Result::ERROR;
        }
        auto binding = makeBufferBinding(*tensor, !p.isMutable);
        if (binding.buffer == nullptr && !binding.empty) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Invalid Metal buffer binding for param '{}'.", p.name);
            return Result::ERROR;
        }
        bindings.push_back(binding);
    }

    return NativeMetalRuntimeContext::scheduleKernel(name, handle, grid, bindings, scalars, meta->pushConstantBytes);
}

Result SamuraiRuntimeContext<DeviceType::Metal>::destroyKernel(const std::string& name) {
    const KernelMeta* meta = nullptr;
    JST_CHECK(FindKernel(pimpl->kernels, name, meta));
    JST_CHECK(NativeMetalRuntimeContext::destroyKernel(name));
    pimpl->kernels.erase(name);

    return Result::SUCCESS;
}

Extent3D<U64> SamuraiRuntimeContext<DeviceType::Metal>::maxGridSize() const {
    constexpr U64 kMaxGridCoord = std::numeric_limits<U32>::max();
    const auto& state = Backend::State<DeviceType::Metal>();
    if (!state->isAvailable()) {
        return {kMaxGridCoord, kMaxGridCoord, kMaxGridCoord};
    }

    const MTL::Size maxThreads = state->getMaxThreadsPerThreadgroup();
    return {
        (maxThreads.width > 0) ? (kMaxGridCoord / maxThreads.width) : kMaxGridCoord,
        (maxThreads.height > 0) ? (kMaxGridCoord / maxThreads.height) : kMaxGridCoord,
        (maxThreads.depth > 0) ? (kMaxGridCoord / maxThreads.depth) : kMaxGridCoord,
    };
}

U64 SamuraiRuntimeContext<DeviceType::Metal>::copyAlignment() const {
#ifndef JST_OS_IOS
    return 4;
#else
    return 1;
#endif
}

#endif  // JETSTREAM_BACKEND_METAL_AVAILABLE

}  // namespace Jetstream
