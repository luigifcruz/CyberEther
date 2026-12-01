#include "jetstream/runtime_context_samurai.hh"
#include "jetstream/backend/base.hh"
#include "jetstream/logger.hh"

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
#include "jetstream/runtime_context_native_cuda.hh"
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include "jetstream/runtime_context_native_vulkan.hh"
#endif

#include <cstdint>
#include <unordered_map>

namespace Jetstream {

struct SamuraiRuntimeContext::Impl {
    struct KernelMeta {
        Extent3D<U64> block = {1, 1, 1};
        std::vector<Samurai::ParamLayout> params;
        U32 bufferParamCount = 0;
        U32 pushConstantBytes = 0;
    };

    DeviceType target = DeviceType::None;
    std::unordered_map<std::string, KernelMeta> kernels;

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
    NativeCudaRuntimeContext cudaCtx;
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    NativeVulkanRuntimeContext vulkanCtx;
#endif
};

SamuraiRuntimeContext::SamuraiRuntimeContext() : pimpl(std::make_unique<Impl>()) {}

SamuraiRuntimeContext::~SamuraiRuntimeContext() = default;

void SamuraiRuntimeContext::setTargetDevice(const DeviceType& targetDevice) {
    pimpl->target = targetDevice;
}

DeviceType SamuraiRuntimeContext::targetDevice() const {
    return pimpl->target;
}

Result SamuraiRuntimeContext::createKernel(const std::string& name,
                                           const std::string& source,
                                           const Samurai::SpecMap& specs) {
    if (pimpl->kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel '{}' already exists.", name);
        return Result::ERROR;
    }

    Samurai::Options options;
    Samurai::Artifact artifact;

    if (pimpl->target == DeviceType::CUDA) {
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
        options.target = Samurai::Target::PTX;
        options.arch = jst::fmt::format("sm_{}", Backend::State<DeviceType::CUDA>()->getComputeCapability());
        JST_CHECK(Samurai::Compile(source, specs, options, artifact));
        JST_CHECK(pimpl->cudaCtx.createKernelFromPtx(name, artifact.ptx, artifact.kernelName));
#else
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] CUDA backend is not available.");
        return Result::ERROR;
#endif
    } else if (pimpl->target == DeviceType::Vulkan) {
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        options.target = Samurai::Target::SPIRV;
        JST_CHECK(Samurai::Compile(source, specs, options, artifact));
        const auto& vkState = Backend::State<DeviceType::Vulkan>();
        if (!vkState->isAvailable()) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Vulkan backend is not available.");
            return Result::ERROR;
        }
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(vkState->getPhysicalDevice(), &props);
        const auto& wg = artifact.workgroupSize;
        if (wg.x == 0 || wg.y == 0 || wg.z == 0 ||
            wg.x > props.limits.maxComputeWorkGroupSize[0] ||
            wg.y > props.limits.maxComputeWorkGroupSize[1] ||
            wg.z > props.limits.maxComputeWorkGroupSize[2] ||
            static_cast<U64>(wg.x) * static_cast<U64>(wg.y) * static_cast<U64>(wg.z) >
                props.limits.maxComputeWorkGroupInvocations) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Workgroup size ({}, {}, {}) exceeds Vulkan device limits for '{}'.",
                      wg.x, wg.y, wg.z, name);
            return Result::ERROR;
        }
        if (artifact.sharedMemoryBytes > props.limits.maxComputeSharedMemorySize) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Shared memory {} bytes exceeds maxComputeSharedMemorySize ({}) for '{}'.",
                      artifact.sharedMemoryBytes, props.limits.maxComputeSharedMemorySize, name);
            return Result::ERROR;
        }
        JST_CHECK(pimpl->vulkanCtx.createKernelFromSpirv(name,
                                                         artifact.spirv,
                                                         artifact.kernelName,
                                                         artifact.params,
                                                         artifact.pushConstantBytes));
#else
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Vulkan backend is not available.");
        return Result::ERROR;
#endif
    } else {
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Unsupported target device '{}'.", pimpl->target);
        return Result::ERROR;
    }

    Impl::KernelMeta meta;
    meta.block = {artifact.workgroupSize.x, artifact.workgroupSize.y, artifact.workgroupSize.z};
    meta.params = std::move(artifact.params);
    meta.pushConstantBytes = artifact.pushConstantBytes;
    for (const auto& p : meta.params) {
        if (p.isBuffer) {
            ++meta.bufferParamCount;
        }
    }
    pimpl->kernels.emplace(name, std::move(meta));
    return Result::SUCCESS;
}

Result SamuraiRuntimeContext::scheduleKernel(const std::string& name,
                                             void* submitContext,
                                             const Extent3D<U64>& grid,
                                             const std::vector<const Tensor*>& buffers,
                                             const void* scalars,
                                             const U32 scalarBytes) {
    const auto it = pimpl->kernels.find(name);
    if (it == pimpl->kernels.end()) {
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel '{}' does not exist.", name);
        return Result::ERROR;
    }

    const auto& meta = it->second;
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

    if (pimpl->target == DeviceType::CUDA) {
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
        std::vector<void*> ptrSlots(meta.bufferParamCount, nullptr);
        std::vector<void*> args(meta.params.size(), nullptr);
        U32 bufIdx = 0;
        const auto* scalarBase = static_cast<const std::uint8_t*>(scalars);
        for (const auto& p : meta.params) {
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
        return pimpl->cudaCtx.scheduleKernel(name,
                                             static_cast<cudaStream_t>(submitContext),
                                             grid,
                                             meta.block,
                                             args.data());
#else
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] CUDA backend is not available.");
        return Result::ERROR;
#endif
    }

    if (pimpl->target == DeviceType::Vulkan) {
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        std::vector<NativeVulkanRuntimeContext::BufferBinding> bindings;
        bindings.reserve(meta.bufferParamCount);
        U32 bufIdx = 0;
        for (const auto& p : meta.params) {
            if (!p.isBuffer) {
                continue;
            }
            const Tensor* tensor = buffers[bufIdx++];
            if (!tensor) {
                JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Missing Vulkan tensor for param '{}'.", p.name);
                return Result::ERROR;
            }
            auto binding = NativeVulkanRuntimeContext::makeBufferBinding(*tensor, !p.isMutable);
            if (binding.buffer == VK_NULL_HANDLE && !binding.empty) {
                JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Invalid Vulkan buffer binding for param '{}'.", p.name);
                return Result::ERROR;
            }
            bindings.push_back(binding);
        }
        return pimpl->vulkanCtx.scheduleKernel(name,
                                               static_cast<VkCommandBuffer>(submitContext),
                                               grid,
                                               bindings,
                                               scalars,
                                               meta.pushConstantBytes);
#else
        JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Vulkan backend is not available.");
        return Result::ERROR;
#endif
    }

    JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Unsupported target device '{}'.", pimpl->target);
    return Result::ERROR;
}

Result SamuraiRuntimeContext::destroyKernel(const std::string& name) {
    if (!pimpl->kernels.contains(name)) {
        return Result::SUCCESS;
    }

    Result result = Result::SUCCESS;
    if (pimpl->target == DeviceType::CUDA) {
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
        result = pimpl->cudaCtx.destroyKernel(name);
#endif
    } else if (pimpl->target == DeviceType::Vulkan) {
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        result = pimpl->vulkanCtx.destroyKernel(name);
#endif
    }
    if (result == Result::SUCCESS) {
        pimpl->kernels.erase(name);
    }
    return result;
}

void SamuraiRuntimeContext::resetDescriptorPools() {
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    if (pimpl->target == DeviceType::Vulkan) {
        pimpl->vulkanCtx.resetDescriptorPools();
    }
#endif
}

Result SamuraiRuntimeContext::computeInitialize() {
    return Result::SUCCESS;
}

Result SamuraiRuntimeContext::computeSubmit(void*) {
    return Result::SUCCESS;
}

Result SamuraiRuntimeContext::computeDeinitialize() {
    return Result::SUCCESS;
}

}  // namespace Jetstream
