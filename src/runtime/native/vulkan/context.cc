#include <jetstream/backend/base.hh>
#include <jetstream/backend/devices/vulkan/base.hh>
#include <jetstream/backend/devices/vulkan/helpers.hh>
#include <jetstream/logger.hh>
#include <jetstream/memory/devices/vulkan/buffer.hh>
#include <jetstream/runtime_context_native_vulkan.hh>

#include <algorithm>
#include <array>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "samurai/spirv/constants.hh"

namespace Jetstream {

struct NativeVulkanRuntimeContext::Impl {
    struct KernelState {
        VkShaderModule shaderModule = VK_NULL_HANDLE;
        VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::vector<VkDescriptorPool> descriptorPools;
        std::size_t activePoolIndex = 0;
        std::vector<U32> bufferBindings;
        std::vector<VkDescriptorSet> descriptorSets;
        std::vector<std::vector<BufferBinding>> boundBuffers;
        U32 pushConstantBytes = 0;
    };

    std::unordered_map<std::string, KernelState> kernels;
    Buffer emptyDummyBuffer;
};

namespace {

namespace spv = detail::samurai::Spirv::spv;

constexpr U32 kSetsPerDescriptorPool = 32;
constexpr U32 kRequiredSubgroupSize = 32;
constexpr U32 kSubgroupNativeIntWidth = 32;
constexpr U32 kHalfFloatWidth = 16;

bool BindingsEqual(const std::vector<NativeVulkanRuntimeContext::BufferBinding>& a,
                   const std::vector<NativeVulkanRuntimeContext::BufferBinding>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].buffer != b[i].buffer || a[i].offset != b[i].offset || a[i].range != b[i].range) {
            return false;
        }
    }
    return true;
}

VkDescriptorPool CreateDescriptorPool(VkDevice device, const std::size_t bindingCount) {
    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = static_cast<U32>(bindingCount) * kSetsPerDescriptorPool;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = kSetsPerDescriptorPool;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;

    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return pool;
}

}  // namespace

NativeVulkanRuntimeContext::NativeVulkanRuntimeContext()
    : pimpl(std::make_unique<Impl>()) {
}

NativeVulkanRuntimeContext::~NativeVulkanRuntimeContext() {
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

NativeVulkanRuntimeContext::BufferBinding NativeVulkanRuntimeContext::makeBufferBinding(const Tensor& tensor,
                                                                                        const bool ignoreOffset) {
    BufferBinding binding{};
    if (tensor.device() != DeviceType::Vulkan || tensor.buffer().device() != DeviceType::Vulkan) {
        return binding;
    }
    auto* vkBackend = static_cast<VulkanBufferBackend*>(tensor.buffer().backend());
    if (!vkBackend) {
        return binding;
    }
    const U64 bufferSize = tensor.buffer().sizeBytes();
    U64 offset = ignoreOffset ? 0 : tensor.offsetBytes();
    if (offset > bufferSize) {
        return binding;
    }
    U64 endBytes = bufferSize;
    if (tensor.size() > 0) {
        const U64 elemSize = tensor.elementSize();
        U64 maxElem = tensor.offset();
        for (Index d = 0; d < tensor.rank(); ++d) {
            const U64 extent = tensor.shape(d);
            if (extent > 1) {
                const U64 step = tensor.stride(d);
                if (step > (std::numeric_limits<U64>::max() - maxElem) / (extent - 1)) {
                    return binding;
                }
                maxElem += (extent - 1) * step;
            }
        }
        if (elemSize == 0 || maxElem >= std::numeric_limits<U64>::max() ||
            (maxElem + 1) > bufferSize / elemSize) {
            return binding;
        }
        endBytes = (maxElem + 1) * elemSize;
    }
    if (bufferSize == 0) {
        if (tensor.size() == 0 && vkBackend->buffer() == VK_NULL_HANDLE) {
            binding.empty = true;
            binding.offset = 0;
            binding.range = VK_WHOLE_SIZE;
            return binding;
        }
        return binding;
    }
    U64 range = (tensor.size() > 0 && endBytes > offset) ? (endBytes - offset) : 0;
    if (range == 0) {
        offset = 0;
        range = std::min<U64>(bufferSize, 16);
    }
    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (state->isAvailable()) {
        const auto& props = state->getPhysicalDeviceProperties();
        if (range > props.limits.maxStorageBufferRange) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Buffer range {} exceeds maxStorageBufferRange ({}).",
                      range, props.limits.maxStorageBufferRange);
            return binding;
        }
    }
    binding.buffer = vkBackend->buffer();
    binding.offset = static_cast<VkDeviceSize>(offset);
    binding.range = (range > 0) ? static_cast<VkDeviceSize>(range) : VK_WHOLE_SIZE;
    return binding;
}

Result NativeVulkanRuntimeContext::createKernelFromSpirv(const std::string& name,
                                                         const std::vector<U32>& spirv,
                                                         const std::string& entryPoint,
                                                         const std::vector<Samurai::ParamLayout>& params,
                                                         const U32 pushConstantBytes) {
    if (pimpl->kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Kernel '{}' already exists.", name);
        return Result::ERROR;
    }
    if (spirv.empty()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Empty SPIR-V module for '{}'.", name);
        return Result::ERROR;
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Vulkan backend is not available.");
        return Result::ERROR;
    }
    VkDevice device = state->getDevice();
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(state->getPhysicalDevice(), &props);
    if ((pushConstantBytes % 4u) != 0 || pushConstantBytes > props.limits.maxPushConstantsSize) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Invalid push constant size {} for '{}' (max {}).",
                  pushConstantBytes, name, props.limits.maxPushConstantsSize);
        return Result::ERROR;
    }

    bool needsInt64 = false;
    bool needsIntegerDotProduct = false;
    bool needsFloat16 = false;
    bool needsRoundingModeRte16 = false;
    bool needsDenormPreserve16 = false;
    bool needsFloat64 = false;
    bool needsInt16 = false;
    bool needsInt8 = false;
    bool needsBuf16 = false;
    bool needsBuf8 = false;
    bool needsPushConst16 = false;
    bool needsPushConst8 = false;
    bool needsSubgroupBasic = false;
    bool needsSubgroupArithmetic = false;
    bool needsSubgroupBallot = false;
    bool needsSubgroupShuffle = false;
    bool needsSubgroupExtended = false;
    bool needsPtrAddr = false;
    std::unordered_set<U32> extendedTypes;
    if (spirv.size() >= spv::HeaderWordCount && spirv[0] == spv::MagicNumber) {
        std::size_t idx = spv::HeaderWordCount;
        while (idx < spirv.size()) {
            const U32 word = spirv[idx];
            const U32 wc = word >> spv::WordCountShift;
            const U32 op = word & spv::OpCodeMask;
            if (wc == 0 || idx + wc > spirv.size()) {
                break;
            }
            if (op == spv::OpCapability && wc >= 2) {
                switch (spirv[idx + 1]) {
                    case spv::CapFloat16: needsFloat16 = true; break;
                    case spv::CapFloat64: needsFloat64 = true; break;
                    case spv::CapInt64: needsInt64 = true; break;
                    case spv::CapInt16: needsInt16 = true; break;
                    case spv::CapInt8: needsInt8 = true; break;
                    case spv::CapDotProduct:
                    case spv::CapDotProductInput4x8BitPacked: needsIntegerDotProduct = true; break;
                    case spv::CapGroupNonUniform: needsSubgroupBasic = true; break;
                    case spv::CapGroupNonUniformArithmetic: needsSubgroupArithmetic = true; break;
                    case spv::CapGroupNonUniformBallot: needsSubgroupBallot = true; break;
                    case spv::CapGroupNonUniformShuffle: needsSubgroupShuffle = true; break;
                    case spv::CapStorageBuffer16BitAccess: needsBuf16 = true; break;
                    case spv::CapStoragePushConstant16: needsPushConst16 = true; break;
                    case spv::CapStorageBuffer8BitAccess: needsBuf8 = true; break;
                    case spv::CapStoragePushConstant8: needsPushConst8 = true; break;
                    case spv::CapRoundingModeRTE: needsRoundingModeRte16 = true; break;
                    case spv::CapPhysicalStorageBufferAddresses: needsPtrAddr = true; break;
                    default: break;
                }
            } else if (op == spv::OpExecutionMode && wc >= 4 && spirv[idx + 3] == spv::Float16BitWidth) {
                needsRoundingModeRte16 |= spirv[idx + 2] == spv::ExecModeRoundingModeRTE;
                needsDenormPreserve16 |= spirv[idx + 2] == spv::ExecModeDenormPreserve;
            } else if (wc >= 3 && ((op == spv::OpTypeInt && spirv[idx + 2] != kSubgroupNativeIntWidth) ||
                                   (op == spv::OpTypeFloat && spirv[idx + 2] == kHalfFloatWidth))) {
                extendedTypes.insert(spirv[idx + 1]);
            } else if ((op == spv::OpGroupNonUniformShuffle ||
                        op == spv::OpGroupNonUniformShuffleXor ||
                        op == spv::OpGroupNonUniformIAdd ||
                        op == spv::OpGroupNonUniformFAdd ||
                        op == spv::OpGroupNonUniformSMin ||
                        op == spv::OpGroupNonUniformUMin ||
                        op == spv::OpGroupNonUniformFMin ||
                        op == spv::OpGroupNonUniformSMax ||
                        op == spv::OpGroupNonUniformUMax ||
                        op == spv::OpGroupNonUniformFMax) &&
                       wc >= 3 && extendedTypes.contains(spirv[idx + 1])) {
                needsSubgroupExtended = true;
            }
            idx += wc;
        }
    }
    if (needsPtrAddr) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] PhysicalStorageBufferAddresses is not enabled for '{}'.", name);
        return Result::ERROR;
    }
    for (const auto& p : params) {
        if (p.isBuffer) {
            continue;
        }
        if (p.dataType == DataType::I8 || p.dataType == DataType::U8 ||
            p.dataType == DataType::CI8 || p.dataType == DataType::CU8) {
            needsPushConst8 = true;
        } else if (p.dataType == DataType::I16 || p.dataType == DataType::U16 ||
                   p.dataType == DataType::F16 || p.dataType == DataType::CF16 ||
                   p.dataType == DataType::CI16 || p.dataType == DataType::CU16) {
            needsPushConst16 = true;
        }
    }
    if (needsSubgroupBasic || needsSubgroupArithmetic || needsSubgroupBallot || needsSubgroupShuffle) {
        VkPhysicalDeviceSubgroupProperties subgroupProps{};
        subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &subgroupProps;
        vkGetPhysicalDeviceProperties2(state->getPhysicalDevice(), &props2);
        const bool computeStage = (subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        if (!computeStage ||
            (needsSubgroupBasic && !(subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT)) ||
            (needsSubgroupArithmetic && !(subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) ||
            (needsSubgroupBallot && !(subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT)) ||
            (needsSubgroupShuffle && !(subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) ||
            ((needsSubgroupArithmetic || needsSubgroupBallot || needsSubgroupShuffle) &&
             subgroupProps.subgroupSize != kRequiredSubgroupSize)) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Device lacks required subgroup features for '{}'.", name);
            return Result::ERROR;
        }
    }
    if (needsInt64 && !state->supportsShaderInt64()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Device lacks shaderInt64 for '{}'.", name);
        return Result::ERROR;
    }
    if (needsIntegerDotProduct && !state->supportsShaderIntegerDotProduct()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Device lacks shaderIntegerDotProduct for '{}'.", name);
        return Result::ERROR;
    }
    if (needsFloat16 && !state->supportsShaderFloat16()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Device lacks shaderFloat16 for '{}'.", name);
        return Result::ERROR;
    }
    if (needsRoundingModeRte16 && !state->supportsShaderRoundingModeRTEFloat16()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Device lacks shaderRoundingModeRTEFloat16 for '{}'.", name);
        return Result::ERROR;
    }
    if (needsDenormPreserve16 && !state->supportsShaderDenormPreserveFloat16()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Device lacks shaderDenormPreserveFloat16 for '{}'.", name);
        return Result::ERROR;
    }
    if (needsBuf16 && !state->supportsStorageBuffer16BitAccess()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Device lacks storageBuffer16BitAccess for '{}'.", name);
        return Result::ERROR;
    }
    if (needsFloat64 && !state->supportsShaderFloat64()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Device lacks shaderFloat64 for '{}'.", name);
        return Result::ERROR;
    }
    if (needsInt16 || needsInt8 ||
        needsBuf8 || needsPushConst8 || needsPushConst16 || needsSubgroupExtended) {
        VkPhysicalDevice16BitStorageFeatures storage16{};
        storage16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        VkPhysicalDevice8BitStorageFeatures storage8{};
        storage8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
        VkPhysicalDeviceShaderFloat16Int8Features float16Int8{};
        float16Int8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures subgroupExtended{};
        subgroupExtended.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
        storage16.pNext = &storage8;
        storage8.pNext = &float16Int8;
        float16Int8.pNext = &subgroupExtended;
        VkPhysicalDeviceFeatures2 feats2{};
        feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feats2.pNext = &storage16;
        vkGetPhysicalDeviceFeatures2(state->getPhysicalDevice(), &feats2);
        if ((needsInt16 && !feats2.features.shaderInt16) ||
            (needsInt8 && !float16Int8.shaderInt8) ||
            (needsBuf8 && !storage8.storageBuffer8BitAccess) ||
            (needsPushConst16 && !storage16.storagePushConstant16) ||
            (needsPushConst8 && !storage8.storagePushConstant8) ||
            (needsSubgroupExtended && !subgroupExtended.shaderSubgroupExtendedTypes)) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Device lacks required SPIR-V shader/storage features for '{}'.", name);
            return Result::ERROR;
        }
    }

    Impl::KernelState kernel;
    kernel.pushConstantBytes = pushConstantBytes;

    const auto rollback = [&]() {
        if (kernel.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, kernel.pipeline, nullptr);
        }
        if (kernel.pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, kernel.pipelineLayout, nullptr);
        }
        for (VkDescriptorPool pool : kernel.descriptorPools) {
            if (pool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, pool, nullptr);
            }
        }
        if (kernel.descriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, kernel.descriptorSetLayout, nullptr);
        }
        if (kernel.shaderModule != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, kernel.shaderModule, nullptr);
        }
    };

    VkShaderModuleCreateInfo shaderInfo{};
    shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderInfo.codeSize = spirv.size() * sizeof(U32);
    shaderInfo.pCode = spirv.data();
    VkShaderModule shaderModule = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &shaderInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Failed to create shader module for '{}'.", name);
        rollback();
        return Result::ERROR;
    }
    kernel.shaderModule = shaderModule;

    std::vector<VkDescriptorSetLayoutBinding> layoutBindings;
    for (const auto& p : params) {
        if (!p.isBuffer) {
            continue;
        }
        kernel.bufferBindings.push_back(p.binding);
        VkDescriptorSetLayoutBinding b{};
        b.binding = p.binding;
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        layoutBindings.push_back(b);
    }
    if (layoutBindings.size() > props.limits.maxPerStageDescriptorStorageBuffers ||
        layoutBindings.size() > props.limits.maxDescriptorSetStorageBuffers ||
        layoutBindings.size() > props.limits.maxPerStageResources) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Storage buffer binding count {} exceeds device limits for '{}'.",
                  layoutBindings.size(), name);
        rollback();
        return Result::ERROR;
    }

    VkDescriptorSetLayoutCreateInfo dslInfo{};
    dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslInfo.bindingCount = static_cast<U32>(layoutBindings.size());
    dslInfo.pBindings = layoutBindings.data();
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(device, &dslInfo, nullptr, &descriptorSetLayout) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Failed to create descriptor set layout for '{}'.", name);
        rollback();
        return Result::ERROR;
    }
    kernel.descriptorSetLayout = descriptorSetLayout;

    if (!layoutBindings.empty()) {
        VkDescriptorPool pool = CreateDescriptorPool(device, layoutBindings.size());
        if (pool == VK_NULL_HANDLE) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Failed to create descriptor pool for '{}'.", name);
            rollback();
            return Result::ERROR;
        }
        kernel.descriptorPools.push_back(pool);
    }

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0;
    pcRange.size = pushConstantBytes;

    VkPipelineLayoutCreateInfo plInfo{};
    plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &kernel.descriptorSetLayout;
    if (pushConstantBytes > 0) {
        plInfo.pushConstantRangeCount = 1;
        plInfo.pPushConstantRanges = &pcRange;
    }
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(device, &plInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Failed to create pipeline layout for '{}'.", name);
        rollback();
        return Result::ERROR;
    }
    kernel.pipelineLayout = pipelineLayout;

    VkComputePipelineCreateInfo pipeInfo{};
    pipeInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeInfo.stage.module = kernel.shaderModule;
    pipeInfo.stage.pName = entryPoint.c_str();
    pipeInfo.layout = kernel.pipelineLayout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(device, state->getPipelineCache(), 1, &pipeInfo, nullptr, &pipeline) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Failed to create compute pipeline for '{}'.", name);
        rollback();
        return Result::ERROR;
    }
    kernel.pipeline = pipeline;

    pimpl->kernels[name] = std::move(kernel);
    return Result::SUCCESS;
}

Result NativeVulkanRuntimeContext::createKernelFromSamurai(const std::string& name,
                                                           const std::string& source,
                                                           const Samurai::SpecMap& specs) {
    Samurai::Artifact artifact;
    return createKernelFromSamurai(name, source, specs, artifact);
}

Result NativeVulkanRuntimeContext::createKernelFromSamurai(const std::string& name,
                                                           const std::string& source,
                                                           const Samurai::SpecMap& specs,
                                                           Samurai::Artifact& artifact) {
    Samurai::Diagnostic diagnostic;
    return createKernelFromSamurai(name, source, specs, artifact, diagnostic);
}

Result NativeVulkanRuntimeContext::createKernelFromSamurai(const std::string& name,
                                                           const std::string& source,
                                                           const Samurai::SpecMap& specs,
                                                           Samurai::Artifact& artifact,
                                                           Samurai::Diagnostic& diagnostic) {
    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Vulkan backend is not available.");
        return Result::ERROR;
    }

    Samurai::Options options;
    options.target = Samurai::Target::SPIRV;
    options.preserveFloat16Denorms = state->supportsShaderDenormPreserveFloat16();
    options.shaderIntegerDotProduct = state->supportsIntegerDotProduct4x8BitPackedSignedAccelerated();

    JST_CHECK(Samurai::Compile(source, specs, options, artifact, diagnostic));

    const auto& props = state->getPhysicalDeviceProperties();
    const auto& wg = artifact.workgroupSize;
    if (wg.x == 0 || wg.y == 0 || wg.z == 0 ||
        wg.x > props.limits.maxComputeWorkGroupSize[0] ||
        wg.y > props.limits.maxComputeWorkGroupSize[1] ||
        wg.z > props.limits.maxComputeWorkGroupSize[2] ||
        static_cast<U64>(wg.x) * static_cast<U64>(wg.y) * static_cast<U64>(wg.z) >
            props.limits.maxComputeWorkGroupInvocations) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Workgroup size ({}, {}, {}) exceeds device limits for '{}'.",
                  wg.x, wg.y, wg.z, name);
        return Result::ERROR;
    }
    if (artifact.sharedMemoryBytes > props.limits.maxComputeSharedMemorySize) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Shared memory {} bytes exceeds maxComputeSharedMemorySize ({}) for '{}'.",
                  artifact.sharedMemoryBytes, props.limits.maxComputeSharedMemorySize, name);
        return Result::ERROR;
    }

    return createKernelFromSpirv(name,
                                 artifact.spirv,
                                 artifact.kernelName,
                                 artifact.params,
                                 artifact.pushConstantBytes);
}

Result NativeVulkanRuntimeContext::scheduleKernel(const std::string& name,
                                                  const VkCommandBuffer& commandBuffer,
                                                  const Extent3D<U64>& grid,
                                                  const std::vector<BufferBinding>& buffers,
                                                  const void* pushConstants,
                                                  const U32 pushConstantBytes) {
    const auto it = pimpl->kernels.find(name);
    if (it == pimpl->kernels.end()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Kernel '{}' does not exist.", name);
        return Result::ERROR;
    }

    auto& kernel = it->second;
    if (buffers.size() != kernel.bufferBindings.size()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Kernel '{}' expects {} buffer bindings, got {}.",
                  name, kernel.bufferBindings.size(), buffers.size());
        return Result::ERROR;
    }
    if (pushConstantBytes != kernel.pushConstantBytes) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Kernel '{}' expects {} push constant bytes, got {}.",
                  name, kernel.pushConstantBytes, pushConstantBytes);
        return Result::ERROR;
    }
    if (pushConstantBytes > 0 && pushConstants == nullptr) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Kernel '{}' requires non-null push constant data.", name);
        return Result::ERROR;
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    VkDevice device = state->getDevice();
    const auto& props = state->getPhysicalDeviceProperties();
    if (grid.x > props.limits.maxComputeWorkGroupCount[0] ||
        grid.y > props.limits.maxComputeWorkGroupCount[1] ||
        grid.z > props.limits.maxComputeWorkGroupCount[2]) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Grid ({}, {}, {}) exceeds Vulkan workgroup count limits for '{}'.",
                  grid.x, grid.y, grid.z, name);
        return Result::ERROR;
    }

    const VkDeviceSize minAlign = props.limits.minStorageBufferOffsetAlignment;
    std::vector<BufferBinding> effectiveBuffers = buffers;
    for (std::size_t i = 0; i < effectiveBuffers.size(); ++i) {
        if (effectiveBuffers[i].buffer == VK_NULL_HANDLE) {
            if (!effectiveBuffers[i].empty) {
                JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Null VkBuffer at binding {} for '{}'.", i, name);
                return Result::ERROR;
            }
            if (pimpl->emptyDummyBuffer.sizeBytes() == 0) {
                JST_CHECK(pimpl->emptyDummyBuffer.create(DeviceType::Vulkan, 16));
            }
            auto* dummyVk = static_cast<VulkanBufferBackend*>(pimpl->emptyDummyBuffer.backend());
            if (!dummyVk || dummyVk->buffer() == VK_NULL_HANDLE) {
                JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Failed to prepare placeholder buffer for empty binding {} of '{}'.", i, name);
                return Result::ERROR;
            }
            effectiveBuffers[i].buffer = dummyVk->buffer();
            effectiveBuffers[i].offset = 0;
            effectiveBuffers[i].range = 16;
            effectiveBuffers[i].empty = false;
            continue;
        }
        if (effectiveBuffers[i].range == 0) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Zero buffer range at binding {} for '{}'.", i, name);
            return Result::ERROR;
        }
        if (minAlign > 0 && (effectiveBuffers[i].offset % minAlign) != 0) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Unaligned buffer offset {} (alignment {}) at binding {} for '{}'.",
                      effectiveBuffers[i].offset, minAlign, i, name);
            return Result::ERROR;
        }
        if (effectiveBuffers[i].range != VK_WHOLE_SIZE && effectiveBuffers[i].range > props.limits.maxStorageBufferRange) {
            JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Buffer range {} exceeds maxStorageBufferRange ({}) at binding {} for '{}'.",
                      effectiveBuffers[i].range, props.limits.maxStorageBufferRange, i, name);
            return Result::ERROR;
        }
    }

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.pipeline);

    if (!effectiveBuffers.empty()) {
        VkDescriptorSet descSet = VK_NULL_HANDLE;
        for (std::size_t i = 0; i < kernel.boundBuffers.size(); ++i) {
            if (BindingsEqual(kernel.boundBuffers[i], effectiveBuffers)) {
                descSet = kernel.descriptorSets[i];
                break;
            }
        }
        if (descSet == VK_NULL_HANDLE) {
            VkDescriptorSetAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            allocInfo.descriptorPool = kernel.descriptorPools[kernel.activePoolIndex];
            allocInfo.descriptorSetCount = 1;
            allocInfo.pSetLayouts = &kernel.descriptorSetLayout;
            VkResult allocRes = vkAllocateDescriptorSets(device, &allocInfo, &descSet);
            while (allocRes == VK_ERROR_OUT_OF_POOL_MEMORY || allocRes == VK_ERROR_FRAGMENTED_POOL) {
                ++kernel.activePoolIndex;
                if (kernel.activePoolIndex == kernel.descriptorPools.size()) {
                    VkDescriptorPool newPool = CreateDescriptorPool(device, kernel.bufferBindings.size());
                    if (newPool == VK_NULL_HANDLE) {
                        --kernel.activePoolIndex;
                        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Failed to grow descriptor pool for '{}'.", name);
                        return Result::ERROR;
                    }
                    kernel.descriptorPools.push_back(newPool);
                }
                allocInfo.descriptorPool = kernel.descriptorPools[kernel.activePoolIndex];
                allocRes = vkAllocateDescriptorSets(device, &allocInfo, &descSet);
            }
            if (allocRes != VK_SUCCESS) {
                JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Failed to allocate descriptor set for '{}'.", name);
                return Result::ERROR;
            }

            constexpr std::size_t kStackBindings = 16;
            const std::size_t bufCount = effectiveBuffers.size();
            std::array<VkDescriptorBufferInfo, kStackBindings> stackBufInfos{};
            std::array<VkWriteDescriptorSet, kStackBindings> stackWrites{};
            std::vector<VkDescriptorBufferInfo> heapBufInfos;
            std::vector<VkWriteDescriptorSet> heapWrites;
            VkDescriptorBufferInfo* bufInfos = stackBufInfos.data();
            VkWriteDescriptorSet* writes = stackWrites.data();
            if (bufCount > kStackBindings) {
                heapBufInfos.resize(bufCount);
                heapWrites.resize(bufCount);
                bufInfos = heapBufInfos.data();
                writes = heapWrites.data();
            }
            for (std::size_t i = 0; i < bufCount; ++i) {
                bufInfos[i].buffer = effectiveBuffers[i].buffer;
                bufInfos[i].offset = effectiveBuffers[i].offset;
                bufInfos[i].range = effectiveBuffers[i].range;

                writes[i] = {};
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = descSet;
                writes[i].dstBinding = kernel.bufferBindings[i];
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &bufInfos[i];
            }
            vkUpdateDescriptorSets(device, static_cast<U32>(bufCount), writes, 0, nullptr);
            kernel.descriptorSets.push_back(descSet);
            kernel.boundBuffers.push_back(std::move(effectiveBuffers));
        }

        vkCmdBindDescriptorSets(commandBuffer,
                                VK_PIPELINE_BIND_POINT_COMPUTE,
                                kernel.pipelineLayout,
                                0, 1, &descSet,
                                0, nullptr);
    }

    if (pushConstantBytes > 0 && pushConstants != nullptr) {
        vkCmdPushConstants(commandBuffer,
                           kernel.pipelineLayout,
                           VK_SHADER_STAGE_COMPUTE_BIT,
                           0,
                           pushConstantBytes,
                           pushConstants);
    }

    vkCmdDispatch(commandBuffer,
                  static_cast<U32>(grid.x),
                  static_cast<U32>(grid.y),
                  static_cast<U32>(grid.z));

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(commandBuffer,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,
                         1, &barrier,
                         0, nullptr,
                         0, nullptr);

    return Result::SUCCESS;
}

Result NativeVulkanRuntimeContext::destroyKernel(const std::string& name) {
    const auto it = pimpl->kernels.find(name);
    if (it == pimpl->kernels.end()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_VULKAN] Kernel '{}' does not exist.", name);
        return Result::ERROR;
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (state->isAvailable()) {
        VkDevice device = state->getDevice();
        const auto& kernel = it->second;
        if (kernel.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, kernel.pipeline, nullptr);
        }
        if (kernel.pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, kernel.pipelineLayout, nullptr);
        }
        for (VkDescriptorPool pool : kernel.descriptorPools) {
            if (pool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, pool, nullptr);
            }
        }
        if (kernel.descriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, kernel.descriptorSetLayout, nullptr);
        }
        if (kernel.shaderModule != VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, kernel.shaderModule, nullptr);
        }
    }

    pimpl->kernels.erase(it);
    return Result::SUCCESS;
}

void NativeVulkanRuntimeContext::resetDescriptorPools() {
    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (!state->isAvailable()) {
        return;
    }
    VkDevice device = state->getDevice();
    for (auto& [_, kernel] : pimpl->kernels) {
        for (VkDescriptorPool pool : kernel.descriptorPools) {
            if (pool != VK_NULL_HANDLE) {
                vkResetDescriptorPool(device, pool, 0);
            }
        }
        kernel.activePoolIndex = 0;
        kernel.descriptorSets.clear();
        kernel.boundBuffers.clear();
    }
}

Result NativeVulkanRuntimeContext::computeInitialize() {
    return Result::SUCCESS;
}

Result NativeVulkanRuntimeContext::computeSubmit(const VkCommandBuffer&) {
    return Result::SUCCESS;
}

Result NativeVulkanRuntimeContext::submitPlan(const VkCommandBuffer&) {
    return Result::ERROR;
}

Result NativeVulkanRuntimeContext::computeDeinitialize() {
    return Result::SUCCESS;
}

}  // namespace Jetstream
