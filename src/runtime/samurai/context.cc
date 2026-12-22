#include "jetstream/runtime_context_samurai.hh"
#include "jetstream/logger.hh"
#include "samurai/fusion.hh"

#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) || defined(JETSTREAM_BACKEND_METAL_AVAILABLE)
#include "jetstream/backend/base.hh"
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include "jetstream/backend/devices/vulkan/base.hh"
#endif

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
#include "jetstream/backend/devices/metal/base.hh"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <string_view>
#include <unordered_map>

namespace Jetstream {

namespace {

using detail::samurai::Fusion;
using detail::samurai::Kernel;
using Buffers = std::vector<const Tensor*>;

constexpr U32 kMaxVariants = 32;
std::atomic<U64> launches{0};
std::atomic<U64> horizontal{0};
std::atomic<U64> vertical{0};

bool FusionEnabled() {
    const char* value = std::getenv("JETSTREAM_SAMURAI_FUSION");
    return !value || std::string_view(value) != "0";
}

struct KernelMeta {
    std::string name;
    std::shared_ptr<const Kernel> program;
    Extent3D<U64> block;
    std::vector<Samurai::ParamLayout> params;
    U32 bufferParamCount = 0;
    U32 pushConstantBytes = 0;

    KernelMeta(const std::string& name, const Samurai::Artifact& artifact)
        : name(name),
          program(Kernel::FromArtifact(artifact)),
          block{artifact.workgroupSize.x, artifact.workgroupSize.y, artifact.workgroupSize.z},
          params(artifact.params),
          pushConstantBytes(artifact.pushConstantBytes) {
        for (const auto& param : params) {
            bufferParamCount += param.isBuffer;
        }
    }
};

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
Result Load(NativeCudaRuntimeContext& context, const std::string& name, const Samurai::Artifact& artifact) {
    constexpr U32 kPortableParameterBytes = 4096;
    if (artifact.params.size() > kPortableParameterBytes / sizeof(U64)) {
        return Result::SKIP;
    }

    return context.createKernelFromPtx(name, artifact.ptx, artifact.kernelName);
}

Result Launch(NativeCudaRuntimeContext& context,
              const KernelMeta& kernel,
              const cudaStream_t& handle,
              const Extent3D<U64>& grid,
              const Buffers& buffers,
              const void* scalars) {
    std::vector<void*> pointers(kernel.bufferParamCount);
    std::vector<void*> args(kernel.params.size());
    for (const auto& param : kernel.params) {
        if (param.isBuffer) {
            const auto* tensor = buffers[param.binding];
            const auto* base = static_cast<const U8*>(tensor->buffer().data());
            if (!base) {
                JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Missing CUDA buffer for param '{}'.", param.name);
                return Result::ERROR;
            }
            pointers[param.binding] = const_cast<U8*>(base + (param.isMutable ? tensor->offsetBytes() : 0));
            args[param.cudaArgIndex] = &pointers[param.binding];
        } else {
            args[param.cudaArgIndex] = const_cast<U8*>(static_cast<const U8*>(scalars) + param.pushConstantOffset);
        }
    }

    return context.scheduleKernel(kernel.name, handle, grid, kernel.block, args.data());
}
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
Result Load(NativeVulkanRuntimeContext& context, const std::string& name, const Samurai::Artifact& artifact) {
    const auto& limits = Backend::State<DeviceType::Vulkan>()->getPhysicalDeviceProperties().limits;
    const auto buffers = std::count_if(artifact.params.begin(), artifact.params.end(), [](const auto& param) {
        return param.isBuffer;
    });
    if (artifact.pushConstantBytes > limits.maxPushConstantsSize ||
        buffers > limits.maxPerStageDescriptorStorageBuffers || buffers > limits.maxDescriptorSetStorageBuffers) {
        return Result::SKIP;
    }

    return context.createKernelFromSpirv(name,
                                         artifact.spirv,
                                         artifact.kernelName,
                                         artifact.params,
                                         artifact.pushConstantBytes);
}
#endif

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
Result Load(NativeMetalRuntimeContext& context, const std::string& name, const Samurai::Artifact& artifact) {
    return context.createKernelFromMsl(name,
                                       artifact.msl,
                                       artifact.kernelName,
                                       artifact.params,
                                       artifact.workgroupSize,
                                       artifact.pushConstantBytes);
}
#endif

#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) || defined(JETSTREAM_BACKEND_METAL_AVAILABLE)
template<typename Native, typename Handle>
Result Launch(Native& context,
              const KernelMeta& kernel,
              const Handle& handle,
              const Extent3D<U64>& grid,
              const Buffers& buffers,
              const void* scalars) {
    std::vector<typename Native::BufferBinding> bindings;
    bindings.reserve(kernel.bufferParamCount);
    for (const auto& param : kernel.params) {
        if (!param.isBuffer) {
            continue;
        }
        auto binding = context.makeBufferBinding(*buffers[param.binding], !param.isMutable);
        if (!binding.buffer && !binding.empty) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Invalid buffer binding for param '{}'.", param.name);
            return Result::ERROR;
        }
        bindings.push_back(binding);
    }

    return context.scheduleKernel(kernel.name, handle, grid, bindings, scalars, kernel.pushConstantBytes);
}
#endif

struct Command {
    const KernelMeta* kernel = nullptr;
    Extent3D<U64> grid;
    Buffers buffers;
    std::vector<U8> scalars;
    bool boundary = false;
    U64 saved = 0;
    bool forwarded = false;

    bool eligible() const {
        if (!kernel->program || grid.y != 1 || grid.z != 1 || !grid.x ||
            grid.x > std::numeric_limits<U32>::max() / kernel->block.x) {
            return false;
        }
        for (const auto* tensor : buffers) {
            const auto& buffer = tensor->buffer();
            if (!buffer.backend() || buffer.isBorrowed() || buffer.device() != buffer.nativeDevice()) {
                return false;
            }
        }
        return true;
    }

    bool zeroOffset(U32 input) const {
        for (const auto offset : kernel->program->inputs[input].zeroOffsets) {
            U64 value;
            std::memcpy(&value, scalars.data() + offset, sizeof(value));
            if (value) {
                return false;
            }
        }
        return true;
    }
};

struct Candidate {
    struct Binding {
        const void* storage;
        bool write;
        U32 stage;
        U32 index;
    };

    Fusion& fusion;

    // Keep even the forwarded reads in the alias history. Each edge can
    // remove at most one binding from the emitted kernel.
    std::array<Binding, Fusion::MaxBuffers + Fusion::MaxStages - 1> bindings;
    std::array<Command*, Fusion::MaxStages> commands;
    Fusion::BufferBudget budget;

    bool append(Command& command) {
        auto& stages = fusion.dispatches;
        const U32 stage = stages.size();
        U64 count = budget.original;
        if (stage >= commands.size() || count + command.buffers.size() > bindings.size() ||
            !command.eligible() || (stage && commands[stage - 1]->boundary)) {
            return false;
        }

        // Check storage dependencies against all prior bindings.

        const auto& program = *command.kernel->program;
        if (command.buffers.size() != program.ir.bufParams.size()) {
            return false;
        }
        std::optional<U32> input;
        std::optional<U32> output;
        for (U32 i = 0; i < command.buffers.size(); ++i) {
            const auto* tensor = command.buffers[i];
            const auto* storage = tensor->buffer().backend();
            const bool write = command.kernel->params[i].isMutable;
            for (U32 j = 0; j < count; ++j) {
                const auto& prior = bindings[j];
                if (storage != prior.storage || (!write && !prior.write)) {
                    continue;
                }
                if (write || input || prior.stage + 1 != stage || tensor->offsetBytes() ||
                    commands[prior.stage]->buffers[prior.index]->offsetBytes() || !command.zeroOffset(i)) {
                    return false;
                }
                const auto& producer = *stages.back().program;
                if ((!producer.barrier && producer.output != prior.index) ||
                    (!program.barrier && !program.inputs[i].pointwise)) {
                    return false;
                }
                if (producer.barrier || program.barrier) {
                    const auto& pass = producer.barrier ? *commands[prior.stage] : command;
                    const auto& map = producer.barrier ? program : producer;
                    if (!map.elementwise || map.bound != tensor->size() ||
                        map.bound != commands[prior.stage]->buffers[prior.index]->size() ||
                        *map.bound > Fusion::MaxMappedElements ||
                        std::any_of(pass.scalars.begin(), pass.scalars.end(), [](U8 byte) { return byte != 0; })) {
                        return false;
                    }
                }
                output = prior.index;
                input = i;
            }
            bindings[count++] = {storage, write, stage, i};
        }
        if ((stage > 1 && (!input || !stages.front().output)) ||
            !budget.append(program, input.has_value())) {
            return false;
        }
        if (stage) {
            stages.back().output = output;
        }
        stages.push_back({command.kernel->program, static_cast<U32>(command.grid.x), input, {}});
        commands[stage] = &command;
        return true;
    }

    void combine(const KernelMeta& kernel) {
        const auto& stages = fusion.dispatches;
        auto& first = *commands.front();
        first.saved = stages.size() - 1;
        first.forwarded = stages.front().output.has_value();
        first.kernel = &kernel;
        first.buffers.reserve(kernel.bufferParamCount);
        first.scalars.reserve(kernel.pushConstantBytes);
        for (U64 i = 1; i < stages.size(); ++i) {
            auto& command = *commands[i];
            const auto& stage = stages[i];
            if (!first.forwarded) {
                first.grid.x = std::max(first.grid.x, command.grid.x);
            } else if (stage.program->barrier) {
                first.grid = command.grid;
            }
            for (U32 j = 0; j < command.buffers.size(); ++j) {
                if (stage.input != j) {
                    first.buffers.push_back(command.buffers[j]);
                }
            }
            first.scalars.resize(detail::samurai::ScalarBase(first.scalars.size(), *stage.program));
            first.scalars.insert(first.scalars.end(), command.scalars.begin(), command.scalars.end());
            command.kernel = nullptr;
        }
    }
};

struct Variant {
    Fusion fusion;
    std::optional<KernelMeta> kernel;
};

template<DeviceType D, typename Native>
struct ComputePlan : Runtime::Context::Plan, Samurai::Plan {
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Native& context;
    std::unordered_map<std::string, KernelMeta> kernels;
    std::deque<Variant> variants;
    Fusion fusion;
    std::vector<Command> commands;
    U64 count = 0;
    bool valid = true;
    const bool enabled = FusionEnabled();

    explicit ComputePlan(Native& context) : context(context) {}

    Result create(const std::string& name,
                  const std::string& source,
                  const Samurai::SpecMap& specs,
                  Samurai::Artifact& artifact,
                  Samurai::Diagnostic& diagnostic) {
        if (kernels.contains(name)) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel name '{}' already exists.", name);
            return Result::ERROR;
        }
        JST_CHECK(context.createKernelFromSamurai(name, source, specs, artifact, diagnostic));
        kernels.try_emplace(name, name, artifact);

        return Result::SUCCESS;
    }

    Result destroy(const std::string& name) {
        if (!kernels.contains(name)) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel name '{}' doesn't exist.", name);
            return Result::ERROR;
        }
        commands.clear();
        fusion.dispatches.clear();
        for (auto& variant : variants) {
            if (variant.kernel) {
                JST_CHECK(context.destroyKernel(variant.kernel->name));
                variant.kernel.reset();
            }
        }
        variants.clear();
        JST_CHECK(context.destroyKernel(name));
        kernels.erase(name);

        return Result::SUCCESS;
    }

    const KernelMeta* bind(const std::string& name,
                           const Buffers& buffers,
                           const void* scalars,
                           U32 scalarBytes) const {
        const auto it = kernels.find(name);
        if (it == kernels.end()) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel name '{}' doesn't exist.", name);
            return nullptr;
        }
        const auto& meta = it->second;
        if (buffers.size() != meta.bufferParamCount) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel '{}' expects {} buffers, got {}.",
                      name,
                      meta.bufferParamCount,
                      buffers.size());
            return nullptr;
        }
        if (meta.pushConstantBytes && (!scalars || scalarBytes < meta.pushConstantBytes)) {
            JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Kernel '{}' expects {} scalar bytes, got {}.",
                      name,
                      meta.pushConstantBytes,
                      scalarBytes);
            return nullptr;
        }
        for (const auto* buffer : buffers) {
            if (!buffer || !buffer->validShape() || buffer->device() != D) {
                JST_ERROR("[RUNTIME_CONTEXT_SAMURAI] Invalid buffer for kernel '{}'.", name);
                return nullptr;
            }
        }
        return &meta;
    }

    Result schedule(const std::string& name,
                    const Handle& handle,
                    const Extent3D<U64>& grid,
                    const Buffers& buffers,
                    const void* scalars,
                    U32 scalarBytes) {
        const auto* kernel = bind(name, buffers, scalars, scalarBytes);
        if (!kernel) {
            return Result::ERROR;
        }
        JST_CHECK(Launch(context, *kernel, handle, grid, buffers, scalars));
        launches.fetch_add(1, std::memory_order_relaxed);

        return Result::SUCCESS;
    }

    void reset() {
        count = 0;
        valid = true;
    }

    U64 size() const override {
        return count;
    }

    std::string kernelName(U64 index) const override {
        const auto* kernel = commands[index].kernel;
        return kernel ? kernel->name : std::string{};
    }

    void append(const std::string& name,
                const Extent3D<U64>& grid,
                Bindings buffers,
                const void* scalars,
                U32 scalarBytes) override {
        if (count == commands.size()) {
            commands.emplace_back();
        }
        auto& command = commands[count++];
        command.buffers.assign(buffers.begin(), buffers.end());
        command.kernel = bind(name, command.buffers, scalars, scalarBytes);
        if (!command.kernel) {
            valid = false;
            return;
        }
        command.grid = grid;
        command.boundary = false;
        command.saved = 0;
        command.scalars.resize(command.kernel->pushConstantBytes);
        if (!command.scalars.empty()) {
            std::memcpy(command.scalars.data(), scalars, command.scalars.size());
        }
    }

    void barrier() override {
        if (count) {
            commands[count - 1].boundary = true;
        }
    }

    const KernelMeta* resolve() {
        // Normalize equal grids for variant lookup.

        auto& stages = fusion.dispatches;
        if (std::all_of(stages.begin(), stages.end(), [&](const auto& stage) {
                return !stage.program->barrier && stage.groups == stages.front().groups;
            })) {
            for (auto& stage : stages) {
                stage.groups = 1;
            }
        }
        for (const auto& variant : variants) {
            if (variant.fusion == fusion) {
                return variant.kernel ? &*variant.kernel : nullptr;
            }
        }
        if (variants.size() >= kMaxVariants) {
            return nullptr;
        }
        auto& variant = variants.emplace_back(Variant{fusion, {}});
        Samurai::Artifact artifact;
        const auto name = jst::fmt::format("__samurai_fused_{}", variants.size());
        if (kernels.contains(name) || detail::samurai::CompileFusion(fusion, artifact) != Result::SUCCESS ||
            Load(context, name, artifact) != Result::SUCCESS) {
            return nullptr;
        }
        return &variant.kernel.emplace(name, artifact);
    }

    U64 prepare(std::span<const Step> steps) override {
        if (!enabled || !valid || steps.size() < 2) {
            return 1;
        }
        auto& stages = fusion.dispatches;
        stages.clear();
        Candidate candidate{fusion};
        for (const auto& step : steps) {
            auto* plan = dynamic_cast<ComputePlan*>(step.plan);
            if (!plan || !plan->valid || !plan->enabled || !candidate.append(plan->commands[step.index])) {
                break;
            }
        }
        while (stages.size() > 1) {
            if (const auto* kernel = resolve()) {
                candidate.combine(*kernel);
                return stages.size();
            }
            stages.pop_back();
            stages.back().output.reset();
        }
        return 1;
    }

    Result submit(const Handle& handle) {
        if (!valid) {
            return Result::ERROR;
        }
        for (U64 i = 0; i < count; ++i) {
            const auto& command = commands[i];
            if (!command.kernel) {
                continue;
            }
            JST_CHECK(Launch(context, *command.kernel, handle, command.grid, command.buffers, command.scalars.data()));
            launches.fetch_add(1, std::memory_order_relaxed);
            if (command.saved) {
                (command.forwarded ? vertical : horizontal).fetch_add(command.saved, std::memory_order_relaxed);
            }
        }

        return Result::SUCCESS;
    }
};

}  // namespace

Samurai::FusionStats Samurai::GetFusionStats() {
    return {launches.load(std::memory_order_relaxed),
            horizontal.load(std::memory_order_relaxed),
            vertical.load(std::memory_order_relaxed)};
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE

struct SamuraiRuntimeContext<DeviceType::CUDA>::Impl : ComputePlan<DeviceType::CUDA, NativeCudaRuntimeContext> {
    using ComputePlan::ComputePlan;
};

SamuraiRuntimeContext<DeviceType::CUDA>::SamuraiRuntimeContext() : pimpl(std::make_unique<Impl>(*this)) {}

SamuraiRuntimeContext<DeviceType::CUDA>::~SamuraiRuntimeContext() = default;

void SamuraiRuntimeContext<DeviceType::CUDA>::computePlan(Samurai::Plan&) const {}

Runtime::Context::Plan* SamuraiRuntimeContext<DeviceType::CUDA>::preparePlan() {
    pimpl->reset();
    computePlan(*pimpl);

    return pimpl->size() ? pimpl.get() : nullptr;
}

Result SamuraiRuntimeContext<DeviceType::CUDA>::submitPlan(const Handle& handle) {
    return pimpl->submit(handle);
}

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
    return pimpl->create(name, source, specs, artifact, diagnostic);
}

Result SamuraiRuntimeContext<DeviceType::CUDA>::scheduleKernel(const std::string& name,
                                                               const Handle& handle,
                                                               const Extent3D<U64>& grid,
                                                               const Buffers& buffers,
                                                               const void* scalars,
                                                               const U32 scalarBytes) {
    return pimpl->schedule(name, handle, grid, buffers, scalars, scalarBytes);
}

Result SamuraiRuntimeContext<DeviceType::CUDA>::destroyKernel(const std::string& name) {
    return pimpl->destroy(name);
}

Extent3D<U64> SamuraiRuntimeContext<DeviceType::CUDA>::maxGridSize() const {
    return {std::numeric_limits<I32>::max(), 65535, 65535};
}

U64 SamuraiRuntimeContext<DeviceType::CUDA>::maxStorageBufferRange() const {
    return std::numeric_limits<U64>::max();
}

U64 SamuraiRuntimeContext<DeviceType::CUDA>::maxSharedMemoryBytes() const {
    constexpr U64 kDefaultStaticSharedMemoryBytes = 49152;
    return kDefaultStaticSharedMemoryBytes;
}

U64 SamuraiRuntimeContext<DeviceType::CUDA>::maxWorkgroupSize() const {
    constexpr U64 kDefaultMaxWorkgroupSize = 1024;
    return kDefaultMaxWorkgroupSize;
}

U64 SamuraiRuntimeContext<DeviceType::CUDA>::copyAlignment() const {
    return 1;
}

bool SamuraiRuntimeContext<DeviceType::CUDA>::supportsInt64() const {
    return true;
}

bool SamuraiRuntimeContext<DeviceType::CUDA>::supportsFloat16() const {
    return true;
}

bool SamuraiRuntimeContext<DeviceType::CUDA>::supportsFloat64() const {
    return true;
}

#endif  // JETSTREAM_BACKEND_CUDA_AVAILABLE

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE

struct SamuraiRuntimeContext<DeviceType::Vulkan>::Impl : ComputePlan<DeviceType::Vulkan, NativeVulkanRuntimeContext> {
    using ComputePlan::ComputePlan;
};

SamuraiRuntimeContext<DeviceType::Vulkan>::SamuraiRuntimeContext() : pimpl(std::make_unique<Impl>(*this)) {}

SamuraiRuntimeContext<DeviceType::Vulkan>::~SamuraiRuntimeContext() = default;

void SamuraiRuntimeContext<DeviceType::Vulkan>::computePlan(Samurai::Plan&) const {}

Runtime::Context::Plan* SamuraiRuntimeContext<DeviceType::Vulkan>::preparePlan() {
    pimpl->reset();
    computePlan(*pimpl);

    return pimpl->size() ? pimpl.get() : nullptr;
}

Result SamuraiRuntimeContext<DeviceType::Vulkan>::submitPlan(const Handle& handle) {
    return pimpl->submit(handle);
}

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
    return pimpl->create(name, source, specs, artifact, diagnostic);
}

Result SamuraiRuntimeContext<DeviceType::Vulkan>::scheduleKernel(const std::string& name,
                                                                 const Handle& handle,
                                                                 const Extent3D<U64>& grid,
                                                                 const Buffers& buffers,
                                                                 const void* scalars,
                                                                 const U32 scalarBytes) {
    return pimpl->schedule(name, handle, grid, buffers, scalars, scalarBytes);
}

Result SamuraiRuntimeContext<DeviceType::Vulkan>::destroyKernel(const std::string& name) {
    return pimpl->destroy(name);
}

Extent3D<U64> SamuraiRuntimeContext<DeviceType::Vulkan>::maxGridSize() const {
    const auto& limits = Backend::State<DeviceType::Vulkan>()->getPhysicalDeviceProperties().limits;

    return {
        limits.maxComputeWorkGroupCount[0],
        limits.maxComputeWorkGroupCount[1],
        limits.maxComputeWorkGroupCount[2],
    };
}

U64 SamuraiRuntimeContext<DeviceType::Vulkan>::maxStorageBufferRange() const {
    return Backend::State<DeviceType::Vulkan>()->getPhysicalDeviceProperties().limits.maxStorageBufferRange;
}

U64 SamuraiRuntimeContext<DeviceType::Vulkan>::maxSharedMemoryBytes() const {
    return Backend::State<DeviceType::Vulkan>()->getPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
}

U64 SamuraiRuntimeContext<DeviceType::Vulkan>::maxWorkgroupSize() const {
    const auto& limits = Backend::State<DeviceType::Vulkan>()->getPhysicalDeviceProperties().limits;
    return std::min(static_cast<U64>(limits.maxComputeWorkGroupInvocations),
                    static_cast<U64>(limits.maxComputeWorkGroupSize[0]));
}

U64 SamuraiRuntimeContext<DeviceType::Vulkan>::copyAlignment() const {
    return 1;
}

bool SamuraiRuntimeContext<DeviceType::Vulkan>::supportsInt64() const {
    return Backend::State<DeviceType::Vulkan>()->supportsShaderInt64();
}

bool SamuraiRuntimeContext<DeviceType::Vulkan>::supportsFloat16() const {
    const auto& state = Backend::State<DeviceType::Vulkan>();
    return state->supportsShaderFloat16() &&
           state->supportsStorageBuffer16BitAccess() &&
           state->supportsShaderRoundingModeRTEFloat16();
}

bool SamuraiRuntimeContext<DeviceType::Vulkan>::supportsFloat64() const {
    return Backend::State<DeviceType::Vulkan>()->supportsShaderFloat64();
}

#endif  // JETSTREAM_BACKEND_VULKAN_AVAILABLE

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE

struct SamuraiRuntimeContext<DeviceType::Metal>::Impl : ComputePlan<DeviceType::Metal, NativeMetalRuntimeContext> {
    using ComputePlan::ComputePlan;
};

SamuraiRuntimeContext<DeviceType::Metal>::SamuraiRuntimeContext() : pimpl(std::make_unique<Impl>(*this)) {}

SamuraiRuntimeContext<DeviceType::Metal>::~SamuraiRuntimeContext() = default;

void SamuraiRuntimeContext<DeviceType::Metal>::computePlan(Samurai::Plan&) const {}

Runtime::Context::Plan* SamuraiRuntimeContext<DeviceType::Metal>::preparePlan() {
    pimpl->reset();
    computePlan(*pimpl);

    return pimpl->size() ? pimpl.get() : nullptr;
}

Result SamuraiRuntimeContext<DeviceType::Metal>::submitPlan(const Handle& handle) {
    return pimpl->submit(handle);
}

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
    return pimpl->create(name, source, specs, artifact, diagnostic);
}

Result SamuraiRuntimeContext<DeviceType::Metal>::scheduleKernel(const std::string& name,
                                                                const Handle& handle,
                                                                const Extent3D<U64>& grid,
                                                                const Buffers& buffers,
                                                                const void* scalars,
                                                                const U32 scalarBytes) {
    return pimpl->schedule(name, handle, grid, buffers, scalars, scalarBytes);
}

Result SamuraiRuntimeContext<DeviceType::Metal>::destroyKernel(const std::string& name) {
    return pimpl->destroy(name);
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

U64 SamuraiRuntimeContext<DeviceType::Metal>::maxStorageBufferRange() const {
    return std::numeric_limits<U64>::max();
}

U64 SamuraiRuntimeContext<DeviceType::Metal>::maxSharedMemoryBytes() const {
    constexpr U64 kDefaultThreadgroupMemoryBytes = 32768;
    const auto& state = Backend::State<DeviceType::Metal>();
    if (!state->isAvailable()) {
        return kDefaultThreadgroupMemoryBytes;
    }

    const U64 maxLength = state->getMaxThreadgroupMemoryLength();
    return maxLength > 0 ? maxLength : kDefaultThreadgroupMemoryBytes;
}

U64 SamuraiRuntimeContext<DeviceType::Metal>::maxWorkgroupSize() const {
    constexpr U64 kDefaultMaxWorkgroupSize = 256;
    const auto& state = Backend::State<DeviceType::Metal>();
    if (!state->isAvailable()) {
        return kDefaultMaxWorkgroupSize;
    }

    const U64 width = static_cast<U64>(state->getMaxThreadsPerThreadgroup().width);
    return width > 0 ? width : kDefaultMaxWorkgroupSize;
}

U64 SamuraiRuntimeContext<DeviceType::Metal>::copyAlignment() const {
#ifndef JST_OS_IOS
    return 4;
#else
    return 1;
#endif
}

bool SamuraiRuntimeContext<DeviceType::Metal>::supportsInt64() const {
    return true;
}

bool SamuraiRuntimeContext<DeviceType::Metal>::supportsFloat16() const {
    return true;
}

bool SamuraiRuntimeContext<DeviceType::Metal>::supportsFloat64() const {
    return true;
}

#endif  // JETSTREAM_BACKEND_METAL_AVAILABLE

}  // namespace Jetstream
