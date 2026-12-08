---
name: runtime
description: >-
  Create or change a CyberEther runtime (Runtime::Impl per device in src/runtime/native/<device>/impl.cc)
  or runtime context (the base a module backend derives from, runtime_context_*.hh and context.cc),
  including the Samurai provider context. Covers create/destroy/compute, typed submit handles,
  synchronous vs GPU timing, kernel registries, the Result codes the loop honors, and the rule that a
  runtime only knows its own context. Load for any work under src/runtime or include/jetstream/runtime*.hh.
---

# Runtime

A **runtime** runs a list of modules on one device, once per scheduler cycle. A **runtime context** is the base a module's backend class derives from. The context provides:
- the compute hooks the runtime calls;
- the kernel helpers the module uses.

There is one pair per device, and each pair only knows itself. A provider (Samurai) is not a device. It has no runtime of its own, and its context plugs into each device's native context.

## Where it lives

| What | Path |
|---|---|
| Public runtime API, `RuntimeType` | `include/jetstream/runtime.hh` |
| Context base (`Runtime::Context`, `Diagnostic`) | `include/jetstream/runtime_context.hh` |
| Device contexts | `include/jetstream/runtime_context_native_{cpu,cuda,vulkan,metal}.hh`, `runtime_context_python.hh`, `runtime_context_samurai.hh` |
| `Runtime::Impl` base | `include/jetstream/detail/runtime_impl.hh` |
| Factory switch | `src/runtime/runtime.cc` |
| Device runtime | `src/runtime/native/<device>/impl.cc` |
| Device context | `src/runtime/native/<device>/context.cc` |
| Provider context | `include/jetstream/runtime_context_samurai.hh`, `src/runtime/samurai/context.cc` |
| Shared loop helpers (`hasSkippedInputs`, ...) | `include/jetstream/detail/runtime_impl.hh`, `src/runtime/runtime.cc` |
| Tests | `tests/core/runtime/` |

## Shape

### Runtime

```cpp
namespace Jetstream {

struct NativeCudaRuntime : public Runtime::Impl {
 public:
    virtual ~NativeCudaRuntime() = default;

    Result create(const Runtime::Modules& modules) override;
    Result destroy() override;

    Result compute(const std::vector<std::string>& modules,
                   std::unordered_set<std::string>& skippedModules,
                   std::unordered_set<std::string>& stalledModules,
                   std::unordered_set<std::string>& failedModules) override;

 private:
    static inline std::shared_ptr<NativeCudaRuntimeContext> getRuntimeContext(const std::shared_ptr<Module>& module) {
        return std::dynamic_pointer_cast<NativeCudaRuntimeContext>(module->context()->runtime());
    }

    Runtime::Modules modulesMap;
    std::vector<std::string> moduleNames;

    cudaStream_t stream = nullptr;
    std::unordered_map<std::string, std::pair<cudaEvent_t, cudaEvent_t>> eventMap;
};

// create(), destroy(), compute() ...

std::shared_ptr<Runtime::Impl> NativeCudaRuntimeFactory() {
    return std::make_shared<NativeCudaRuntime>();
}

}  // namespace Jetstream
```

Every runtime's `compute()` shares the same per-module logic:

1. For each module name, skip it if an input was skipped or stalled (`hasSkippedInputs`).
2. Call `getRuntimeContext(module)->computeSubmit(...)`.
3. Map the result:
   - `YIELD`/`TIMEOUT` go into `stalledModules`;
   - `SKIP` goes into `skippedModules`, after the module is counted as executed;
   - `SUCCESS`/`RELOAD` count as progress;
   - anything else goes into `failedModules` and is returned.

Timing depends on the kind of runtime:
- **Synchronous runtimes** (CPU, Python) call the parameterless `computeSubmit()`, measure wall-clock time around it, and call `module->recordCycle(...)` right away. There is no device wait.
- **GPU runtimes** (CUDA, Vulkan, Metal):
  1. submit each module's work (CUDA records start/end events for executed submits; Vulkan writes start/end timestamp queries when a query pool is available and has room, and drains any pending prior submission before submitting new work; Metal commits a command buffer per submitted module unless `computeSubmit` fails);
  2. wait once for the device after all submissions (on Metal, wait on the last committed command buffer);
  3. read each executed module's own elapsed time (CUDA/Vulkan markers with an averaged wall-time fallback if Vulkan timestamps are unavailable, or `GPUStartTime()`/`GPUEndTime()` on each Metal command buffer) and call `module->recordCycle(elapsedMs, skippedModules.contains(name))`.

The runtime uses short section comments (`// Create stream.`, `// Register timings.`), like its siblings.

### Context

```cpp
struct NativeCudaRuntimeContext : Runtime::Context {
 public:
    NativeCudaRuntimeContext();
    ~NativeCudaRuntimeContext();

    Result createKernel(const std::string& name, const std::string& source, ...);
    Result scheduleKernel(const std::string& name,
                          const cudaStream_t& stream,
                          const Extent3D<U64>& grid,
                          const Extent3D<U64>& block,
                          void** arguments);
    Result destroyKernel(const std::string& name);

    virtual Result computeInitialize();
    virtual Result computeSubmit(const cudaStream_t& stream);
    virtual Result computeDeinitialize();

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};
```

| Context | Submit hook |
|---|---|
| `NativeCpuRuntimeContext` | `computeSubmit()` |
| `NativeCudaRuntimeContext` | `computeSubmit(const cudaStream_t& stream)` |
| `NativeVulkanRuntimeContext` | `computeSubmit(const VkCommandBuffer& commandBuffer)` |
| `NativeMetalRuntimeContext` | `computeSubmit(MTL::CommandBuffer* const& commandBuffer)` |

### Provider context (Samurai)

A provider context is a template over the device. It derives from that device's native context, so the device's runtime sees an ordinary native context and never learns the provider exists:

```cpp
template<DeviceType D>
struct SamuraiRuntimeContext;

template<>
struct JETSTREAM_API SamuraiRuntimeContext<DeviceType::CUDA> : public NativeCudaRuntimeContext {
 public:
    using Handle = cudaStream_t;

    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs = {});
    Result scheduleKernel(const std::string& name,
                          const Handle& handle,
                          const Extent3D<U64>& grid,
                          const std::vector<const Tensor*>& buffers,
                          const void* scalars = nullptr,
                          U32 scalarBytes = 0);
    Result destroyKernel(const std::string& name);

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

// SamuraiRuntimeContext<DeviceType::Vulkan> : public NativeVulkanRuntimeContext, with Handle = VkCommandBuffer.
// SamuraiRuntimeContext<DeviceType::Metal>  : public NativeMetalRuntimeContext,  with Handle = MTL::CommandBuffer*.
```

The submit hook is inherited from the native context, `computeSubmit(const Handle& handle)`. The module side is in the `module` skill.

## Names

| Thing | Form | Example |
|---|---|---|
| Runtime | `Native<Device>Runtime` | `NativeVulkanRuntime` |
| Factory | `Native<Device>RuntimeFactory()` | `NativeCudaRuntimeFactory()` |
| Context | `Native<Device>RuntimeContext`, or `<Provider>RuntimeContext<D>` | `SamuraiRuntimeContext<DeviceType::CUDA>` |
| Context header | `runtime_context_native_<device>.hh`, or `runtime_context_<provider>.hh` | |
| Tags | `[RUNTIME_IMPL_NATIVE_<DEVICE>]` in `impl.cc`, `[RUNTIME_CONTEXT_NATIVE_<DEVICE>]` in `context.cc`, `[RUNTIME_CONTEXT_<PROVIDER>]` in a provider context | `[RUNTIME_CONTEXT_SAMURAI]` |
| Loop locals | `name`, `module`, `result`, `startEvent`, `endEvent`, `elapsedMs` | |
| Members | `modulesMap`, `moduleNames`, `eventMap`, `stream` | |

## Rules

- **A runtime knows only its own context.** `getRuntimeContext` casts to one type. A runtime never includes or `dynamic_cast`s to another context. A provider that runs on several runtimes is a template over the device that derives from each runtime's native context, as shown above.
- **Typed submit handles.** A context's `computeSubmit` takes the device's real handle type, never `void*`. A provider context names it as `Handle`.
- **Kernel registries behave the same everywhere.**
  - `createKernel` on an existing name, `scheduleKernel` on an unknown name, and `destroyKernel` on an unknown name all log `"Kernel name '{}' doesn't exist."` (or "already exists") and return `Result::ERROR`.
  - A module guards its own `destroyKernel` with a created flag. It does not rely on a silent no-op.
- **Timing is measured per module.** Use device events, timestamp queries, or per-command-buffer GPU timestamps (`GPUStartTime()`/`GPUEndTime()` on Metal). Only fall back to averaged wall time when hardware timestamps are unavailable (as Vulkan does).
- **Error messages keep their detail.** The incompatibility error names the module and its target: `"Module '{}' is incompatible (DeviceType::{}, RuntimeType::{})."`.
- **Cleanup on partial create.** On failure in `create()`, deinitialize the modules already initialized, then `destroy()`, as the CUDA runtime does with `cleanupModule` and `cleanupRuntime`.
- **Backend state through the backend.** Use `Backend::State<D>()->activate()`, the queue helpers and the cached properties. Never lock a queue mutex by hand, and never re-query what the backend caches.
- **Names match the siblings** for loop locals and members.

## Mistakes already made

| Done | Do instead |
|---|---|
| CUDA and Vulkan runtimes `dynamic_cast` to `SamuraiRuntimeContext` | Each runtime casts to its own context only |
| One `SamuraiRuntimeContext` with `computeSubmit(void* submitContext)` for every device | `SamuraiRuntimeContext<D>` deriving from `Native<D>RuntimeContext`, with the typed `Handle` |
| `SamuraiRuntimeContext::destroyKernel` returned `SUCCESS` for an unknown kernel | `ERROR`, like CUDA and Vulkan |
| The Vulkan runtime split the total time evenly across modules | Per-module timestamps |
| The Vulkan incompatibility message dropped the device and runtime | Same message as CUDA |
| `modName`, `res`, `perModuleMs` in the Vulkan loop | `name`, `result`, `elapsedMs` |
| SPIR-V parsed with raw numbers in the Samurai context | The named constants from `src/samurai/spirv/backend.cc`, moved to a shared `src/samurai/spirv/constants.hh` |
| Samurai's context lived in `src/runtime/native/samurai/`, next to the device folders | `src/runtime/samurai/` |

## Checklist

- [ ] `Runtime::Impl` subclass with `create`, `destroy`, `compute`, a factory, and the switch in `runtime.cc`.
- [ ] `compute` follows the shared per-module logic. GPU runtimes wait once after submitting (draining any pending prior work first if needed) and time each module on the device when timestamps are available. Synchronous runtimes time each call.
- [ ] The context has a typed submit hook, and the kernel registry errors on unknown names.
- [ ] No cast to another runtime's context. Providers are `<Provider>RuntimeContext<D>` over the native context.
- [ ] Tags, locals and members match the siblings.
- [ ] `tests/core/runtime` covers the new path.
