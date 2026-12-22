#include <jetstream/backend/base.hh>
#include <jetstream/backend/devices/metal/base.hh>
#include <jetstream/backend/devices/metal/helpers.hh>
#include <jetstream/logger.hh>
#include <jetstream/runtime_context_native_metal.hh>

#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace Jetstream {

namespace {

constexpr U32 kMaxInlineBytes = 4096;
constexpr U64 kEmptyDummyBytes = 16;
constexpr NS::UInteger kRequiredSimdWidth = 32;
constexpr U32 kMaxMetalBufferBindings = 31;

U64 ParamAlignment(const DataType dtype) {
    switch (dtype) {
        case DataType::I8:
        case DataType::U8:
            return 1;
        case DataType::I16:
        case DataType::U16:
        case DataType::F16:
            return 2;
        case DataType::I32:
        case DataType::U32:
        case DataType::F32:
        case DataType::CF16:
            return 4;
        case DataType::I64:
        case DataType::U64:
        case DataType::F64:
        case DataType::CF32:
        case DataType::CF64:
            return 8;
        case DataType::None:
        default:
            return 16;
    }
}

}  // namespace

struct NativeMetalRuntimeContext::Impl {
    struct KernelState {
        MTL::ComputePipelineState* pipelineState = nullptr;
        std::vector<U32> bufferBindings;
        std::vector<U64> bufferAlignments;
        Extent3D<U32> workgroupSize = {1, 1, 1};
        U32 pushConstantBytes = 0;
        U32 scalarBinding = 0;
    };

    std::unordered_map<std::string, KernelState> kernels;
    Buffer emptyDummyBuffer;
};

NativeMetalRuntimeContext::NativeMetalRuntimeContext()
    : pimpl(std::make_unique<Impl>()) {
}

NativeMetalRuntimeContext::~NativeMetalRuntimeContext() {
    if (!pimpl || pimpl->kernels.empty()) {
        return;
    }

    std::vector<std::string> names;
    names.reserve(pimpl->kernels.size());
    for (const auto& [name, _] : pimpl->kernels) {
        names.push_back(name);
    }
    for (const auto& name : names) {
        destroyKernel(name);
    }
}

NativeMetalRuntimeContext::BufferBinding NativeMetalRuntimeContext::makeBufferBinding(const Tensor& tensor,
                                                                                      const bool ignoreOffset) {
    BufferBinding binding{};
    if (tensor.device() != DeviceType::Metal || tensor.buffer().device() != DeviceType::Metal) {
        return binding;
    }

    const U64 bufferSize = tensor.buffer().sizeBytes();
    const U64 offset = ignoreOffset ? 0 : tensor.offsetBytes();
    if (offset > bufferSize) {
        return binding;
    }

    const U64 elemSize = tensor.elementSize();
    if (elemSize > 0 && (offset % elemSize) != 0) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Buffer offset {} is not aligned to element size {}.",
                  offset, elemSize);
        return binding;
    }

    auto* metalBuffer = static_cast<MTL::Buffer*>(const_cast<void*>(tensor.buffer().data()));
    if (bufferSize == 0) {
        if (tensor.size() == 0 && metalBuffer == nullptr) {
            binding.empty = true;
            binding.offset = 0;
            return binding;
        }
        return binding;
    }

    if (!metalBuffer) {
        return binding;
    }

    binding.buffer = metalBuffer;
    binding.offset = offset;

    return binding;
}

Result NativeMetalRuntimeContext::createKernelFromMsl(const std::string& name,
                                                      const std::string& msl,
                                                      const std::string& entryPoint,
                                                      const std::vector<Samurai::ParamLayout>& params,
                                                      const Extent3D<U32>& workgroupSize,
                                                      const U32 pushConstantBytes,
                                                      const bool usesSubgroupOps,
                                                      const std::optional<U32> scalarBindingOpt) {
    if (pimpl->kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Kernel name '{}' already exists.", name);
        return Result::ERROR;
    }
    if (msl.empty()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Empty MSL source for '{}'.", name);
        return Result::ERROR;
    }
    if (pushConstantBytes > kMaxInlineBytes) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Push constant size {} exceeds Metal inline limit ({}) for '{}'.",
                  pushConstantBytes, kMaxInlineBytes, name);
        return Result::ERROR;
    }

    const auto& state = Backend::State<DeviceType::Metal>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Metal backend is not available.");
        return Result::ERROR;
    }

    const MTL::Size maxThreads = state->getMaxThreadsPerThreadgroup();
    if (workgroupSize.x == 0 || workgroupSize.y == 0 || workgroupSize.z == 0 ||
        workgroupSize.x > maxThreads.width ||
        workgroupSize.y > maxThreads.height ||
        workgroupSize.z > maxThreads.depth) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Workgroup size ({}, {}, {}) exceeds device limits for '{}'.",
                  workgroupSize.x, workgroupSize.y, workgroupSize.z, name);
        return Result::ERROR;
    }

    std::vector<U32> bufferBindings;
    std::vector<U64> bufferAlignments;
    std::unordered_set<U32> usedBindings;
    for (const auto& p : params) {
        if (!p.isBuffer) {
            continue;
        }
        if (p.binding >= kMaxMetalBufferBindings) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Buffer binding {} exceeds Metal limit ({}) for '{}'.",
                      p.binding, kMaxMetalBufferBindings, name);
            return Result::ERROR;
        }
        if (!usedBindings.insert(p.binding).second) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Duplicate buffer binding {} for '{}'.", p.binding, name);
            return Result::ERROR;
        }
        bufferBindings.push_back(p.binding);
        bufferAlignments.push_back((p.elementAlignment != 0) ? static_cast<U64>(p.elementAlignment)
                                                             : ParamAlignment(p.dataType));
    }

    const U32 scalarBinding = scalarBindingOpt.value_or(static_cast<U32>(bufferBindings.size()));
    if (pushConstantBytes > 0) {
        if (scalarBinding >= kMaxMetalBufferBindings) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Scalar binding {} exceeds Metal limit ({}) for '{}'.",
                      scalarBinding, kMaxMetalBufferBindings, name);
            return Result::ERROR;
        }
        if (usedBindings.contains(scalarBinding)) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Scalar binding {} collides with a buffer binding for '{}'.",
                      scalarBinding, name);
            return Result::ERROR;
        }
    }

    const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    MTL::Device* device = state->getDevice();

    MTL::Function* function = Backend::LoadShader(msl, device, entryPoint, false);
    if (!function) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Failed to compile or load entry point '{}' for '{}'.",
                  entryPoint, name);
        return Result::ERROR;
    }

    NS::Error* error = nullptr;
    MTL::ComputePipelineState* pipelineState = device->newComputePipelineState(function, &error);
    function->release();

    if (!pipelineState) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Failed to create compute pipeline for '{}': {}",
                  name, error ? error->localizedDescription()->utf8String() : "unknown error");
        return Result::ERROR;
    }

    const U64 totalThreads = static_cast<U64>(workgroupSize.x) *
                             static_cast<U64>(workgroupSize.y) *
                             static_cast<U64>(workgroupSize.z);
    if (totalThreads > pipelineState->maxTotalThreadsPerThreadgroup()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Workgroup thread count {} exceeds pipeline limit ({}) for '{}'.",
                  totalThreads, pipelineState->maxTotalThreadsPerThreadgroup(), name);
        pipelineState->release();
        return Result::ERROR;
    }

    if (usesSubgroupOps && pipelineState->threadExecutionWidth() != kRequiredSimdWidth) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Kernel '{}' requires SIMD width {}, got {}.",
                  name, kRequiredSimdWidth, pipelineState->threadExecutionWidth());
        pipelineState->release();
        return Result::ERROR;
    }

    if (pimpl->emptyDummyBuffer.sizeBytes() == 0) {
        const Result dummyResult = pimpl->emptyDummyBuffer.create(DeviceType::Metal, kEmptyDummyBytes);
        if (dummyResult != Result::SUCCESS) {
            pipelineState->release();
            return dummyResult;
        }
    }

    Impl::KernelState kernel;
    kernel.pipelineState = pipelineState;
    kernel.bufferBindings = std::move(bufferBindings);
    kernel.bufferAlignments = std::move(bufferAlignments);
    kernel.workgroupSize = workgroupSize;
    kernel.pushConstantBytes = pushConstantBytes;
    kernel.scalarBinding = scalarBinding;

    pimpl->kernels.emplace(name, std::move(kernel));

    return Result::SUCCESS;
}

Result NativeMetalRuntimeContext::createKernelFromSamurai(const std::string& name,
                                                          const std::string& source,
                                                          const Samurai::SpecMap& specs) {
    Samurai::Artifact artifact;
    return createKernelFromSamurai(name, source, specs, artifact);
}

Result NativeMetalRuntimeContext::createKernelFromSamurai(const std::string& name,
                                                          const std::string& source,
                                                          const Samurai::SpecMap& specs,
                                                          Samurai::Artifact& artifact) {
    Samurai::Diagnostic diagnostic;
    return createKernelFromSamurai(name, source, specs, artifact, diagnostic);
}

Result NativeMetalRuntimeContext::createKernelFromSamurai(const std::string& name,
                                                          const std::string& source,
                                                          const Samurai::SpecMap& specs,
                                                          Samurai::Artifact& artifact,
                                                          Samurai::Diagnostic& diagnostic) {
    Samurai::Options options;
    options.target = Samurai::Target::MSL;

    JST_CHECK(Samurai::Compile(source, specs, options, artifact, diagnostic));

    if (artifact.usesPointerMemory) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Pointer-memory kernels are not supported on Metal for '{}'.", name);
        return Result::ERROR;
    }

    const auto& state = Backend::State<DeviceType::Metal>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Metal backend is not available.");
        return Result::ERROR;
    }

    const U64 maxThreadgroupMemory = state->getMaxThreadgroupMemoryLength();
    if (artifact.sharedMemoryBytes > maxThreadgroupMemory) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Shared memory {} bytes exceeds maxThreadgroupMemoryLength ({}) for '{}'.",
                  artifact.sharedMemoryBytes, maxThreadgroupMemory, name);
        return Result::ERROR;
    }

    return createKernelFromMsl(name,
                               artifact.msl,
                               artifact.kernelName,
                               artifact.params,
                               artifact.workgroupSize,
                               artifact.pushConstantBytes,
                               artifact.usesSubgroupOps);
}

Result NativeMetalRuntimeContext::scheduleKernel(const std::string& name,
                                                 MTL::CommandBuffer* const& commandBuffer,
                                                 const Extent3D<U64>& grid,
                                                 const std::vector<BufferBinding>& buffers,
                                                 const void* pushConstants,
                                                 const U32 pushConstantBytes) {
    const auto it = pimpl->kernels.find(name);
    if (it == pimpl->kernels.end()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Kernel name '{}' doesn't exist.", name);
        return Result::ERROR;
    }

    if (!commandBuffer) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Null Metal command buffer for '{}'.", name);
        return Result::ERROR;
    }

    auto& kernel = it->second;
    if (buffers.size() != kernel.bufferBindings.size()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Kernel '{}' expects {} buffer bindings, got {}.",
                  name, kernel.bufferBindings.size(), buffers.size());
        return Result::ERROR;
    }
    if (pushConstantBytes != kernel.pushConstantBytes) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Kernel '{}' expects {} push constant bytes, got {}.",
                  name, kernel.pushConstantBytes, pushConstantBytes);
        return Result::ERROR;
    }
    if (pushConstantBytes > 0 && pushConstants == nullptr) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Kernel '{}' requires non-null push constant data.", name);
        return Result::ERROR;
    }

    if (grid.x == 0 || grid.y == 0 || grid.z == 0) {
        return Result::SUCCESS;
    }

    constexpr U64 kMaxGridCoord = std::numeric_limits<U32>::max();
    if (grid.x > kMaxGridCoord || grid.y > kMaxGridCoord || grid.z > kMaxGridCoord ||
        grid.x > kMaxGridCoord / kernel.workgroupSize.x ||
        grid.y > kMaxGridCoord / kernel.workgroupSize.y ||
        grid.z > kMaxGridCoord / kernel.workgroupSize.z) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Dispatch grid ({}, {}, {}) exceeds 32-bit Metal coordinate limits for '{}'.",
                  grid.x, grid.y, grid.z, name);
        return Result::ERROR;
    }

    for (std::size_t i = 0; i < buffers.size(); ++i) {
        if (!buffers[i].buffer) {
            if (!buffers[i].empty) {
                JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Null Metal buffer at binding {} for '{}'.", i, name);
                return Result::ERROR;
            }
            if (pimpl->emptyDummyBuffer.sizeBytes() == 0) {
                JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Missing dummy buffer for empty binding {} in '{}'.", i, name);
                return Result::ERROR;
            }
            continue;
        }
        const U64 length = static_cast<U64>(buffers[i].buffer->length());
        if (buffers[i].offset > length) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Buffer offset {} exceeds buffer length {} at binding {} for '{}'.",
                      buffers[i].offset, length, i, name);
            return Result::ERROR;
        }
        const U64 align = kernel.bufferAlignments[i];
        if (align > 0 && (buffers[i].offset % align) != 0) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Buffer offset {} is not aligned to {} bytes at binding {} for '{}'.",
                      buffers[i].offset, align, i, name);
            return Result::ERROR;
        }
    }

    MTL::ComputeCommandEncoder* encoder = commandBuffer->computeCommandEncoder();
    if (!encoder) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Failed to create compute command encoder for '{}'.", name);
        return Result::ERROR;
    }

    encoder->setComputePipelineState(kernel.pipelineState);

    for (std::size_t i = 0; i < buffers.size(); ++i) {
        MTL::Buffer* metalBuffer = buffers[i].buffer;
        U64 offset = buffers[i].offset;

        if (!metalBuffer) {
            metalBuffer = static_cast<MTL::Buffer*>(const_cast<void*>(pimpl->emptyDummyBuffer.data()));
            offset = 0;
        }

        encoder->setBuffer(metalBuffer, static_cast<NS::UInteger>(offset), kernel.bufferBindings[i]);
    }

    if (pushConstantBytes > 0) {
        encoder->setBytes(pushConstants, pushConstantBytes, kernel.scalarBinding);
    }

    encoder->dispatchThreadgroups(
        MTL::Size::Make(grid.x, grid.y, grid.z),
        MTL::Size::Make(kernel.workgroupSize.x, kernel.workgroupSize.y, kernel.workgroupSize.z));
    encoder->endEncoding();
    recordKernel(name);

    return Result::SUCCESS;
}

Result NativeMetalRuntimeContext::destroyKernel(const std::string& name) {
    const auto it = pimpl->kernels.find(name);
    if (it == pimpl->kernels.end()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_METAL] Kernel name '{}' doesn't exist.", name);
        return Result::ERROR;
    }

    if (it->second.pipelineState) {
        it->second.pipelineState->release();
        it->second.pipelineState = nullptr;
    }

    pimpl->kernels.erase(it);

    return Result::SUCCESS;
}

Result NativeMetalRuntimeContext::computeInitialize() {
    return Result::SUCCESS;
}

Result NativeMetalRuntimeContext::computeSubmit(MTL::CommandBuffer* const&) {
    return Result::SUCCESS;
}

Result NativeMetalRuntimeContext::submitPlan(MTL::CommandBuffer* const&) {
    return Result::ERROR;
}

Result NativeMetalRuntimeContext::computeDeinitialize() {
    return Result::SUCCESS;
}

}  // namespace Jetstream
