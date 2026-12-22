---
name: runtime
description: >-
  Create or change a CyberEther runtime (Runtime::Impl per device in src/runtime/native/<device>/impl.cc)
  or runtime context (the base a module backend derives from, runtime_context_*.hh and context.cc),
  including the Samurai provider context. Covers create/destroy/compute, provider-neutral compute plans,
  typed submit handles, fusion and GPU timing, kernel registries, the Result codes the loop honors,
  and the rule that a runtime only knows its own context. Load for any work under src/runtime or
  include/jetstream/runtime*.hh.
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
| Context base (`Runtime::Context`, `Plan`, `Diagnostic`) | `include/jetstream/runtime_context.hh` |
| Device contexts | `include/jetstream/runtime_context_native_{cpu,cuda,vulkan,metal}.hh`, `runtime_context_python.hh`, `runtime_context_samurai.hh` |
| `Runtime::Impl` base | `include/jetstream/detail/runtime_impl.hh` |
| Factory switch | `src/runtime/runtime.cc` |
| Device runtime | `src/runtime/native/<device>/impl.cc` |
| Device context | `src/runtime/native/<device>/context.cc` |
| Provider context | `include/jetstream/runtime_context_samurai.hh`, `src/runtime/samurai/context.cc` |
| Shared loop helpers (`hasSkippedInputs`, `Sequence`, `Execution`) | `include/jetstream/detail/runtime_impl.hh`, `src/runtime/runtime.cc` |
| Timing requests and sessions | `src/runtime/timing.hh` |
| Tests | `tests/core/runtime/`, `tests/core/samurai/fusion.cc` |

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
                   std::unordered_set<std::string>& failedModules,
                   U64 timingSession) override;

 private:
    static inline std::shared_ptr<NativeCudaRuntimeContext> getRuntimeContext(const std::shared_ptr<Module>& module) {
        return std::dynamic_pointer_cast<NativeCudaRuntimeContext>(module->context()->runtime());
    }

    Result createEvents();

    Runtime::Modules modulesMap;
    std::vector<std::string> moduleNames;

    cudaStream_t stream = nullptr;
    std::unordered_map<std::string, std::pair<cudaEvent_t, cudaEvent_t>> eventMap;
    U64 eventSession = 0;
};

// create(), destroy(), compute() ...

std::shared_ptr<Runtime::Impl> NativeCudaRuntimeFactory() {
    return std::make_shared<NativeCudaRuntime>();
}

}  // namespace Jetstream
```

Every runtime's `compute()` shares the same per-module logic:

1. Pass over skipped or stalled modules. If `hasSkippedInputs` is true, mark the module stalled.
2. Synchronous runtimes (CPU, Python) call `computeSubmit()`. GPU runtimes (CUDA, Vulkan, Metal) use `sequence.next(index)` and `execution.submit(context, handle, timingSession)` as described below.
3. Map the result:
   - `YIELD`/`TIMEOUT` go into `stalledModules`;
   - `SKIP` goes into `skippedModules`, after the module is counted as executed;
   - `SUCCESS`/`RELOAD` count as progress;
   - anything else goes into `failedModules` and is returned. `Runtime::compute()` translates `DEVICE_ERROR` to `ERROR` for the scheduler.

Timing is off by default. Hold the result of `requestTiming()` on a flowgraph, scheduler, or standalone runtime to collect statistics. Overlapping requests share a session. Releasing the last request ends it, and the next session starts with empty counters. The runtime reads the session once in `Runtime::compute()` and passes it to every segment. Use that value throughout the call so work in flight cannot enter a new session. A zero `timingSession` skips timing alone. Scheduling, static output settlement, GPU waits, and commits are independent of timing.

Read `flowgraph.view().timing()` or `timing()` on a standalone runtime or scheduler. Each entry aggregates calls with the same ordered stages, launch grouping, and measurement source. Calls beyond the detail limits contribute to `unlisted` and the totals. The scheduler records the block and local module names when adding a child. Rebuilding the runtimes starts a new session for active requests.

Synchronous runtimes (CPU, Python) measure wall-clock time around `computeSubmit()` only when `timingSession` is nonzero. They call `record({.module = module.get()}, timingSession, elapsedMs, result == Result::SKIP)` immediately for executed modules. There is no device wait.

The runtime uses short section comments (`// Create stream.`, `// Register timings.`), like its siblings.

### GPU compute plans

Use the provider-neutral helpers in `Runtime::Impl`. A GPU segment is one call to `Impl::compute()`; it can contain several runs of plans interleaved with imperative modules. `Runtime::compute()` finishes and commits the current segment before repeating a module name, so the next plan sees the updated state.

1. **Collect in order.** Construct `Sequence sequence{modulesMap, targetNames, skippedModules, stalledModules, timingSession}` once per segment. After the eligibility checks, `auto execution = sequence.next(index)` asks consecutive eligible contexts for `preparePlan()`. A missing, skipped or stalled module, a blocked input, or a null or empty plan ends the run.
2. **Prepare before timing.** `Sequence` flattens the plans into `Runtime::Context::Plan::Step` entries. It passes the remaining span to the first step's `plan->prepare(steps)`, which returns the number of consecutive steps consumed by one launch (at least one). `next` advances `index` over fully covered partners. A partially covered module keeps its remaining dispatches for its own execution.
3. **Submit once.** The call to `execution.submit(context, handle, timingSession)` runs `submitPlan(handle)` for a nonempty plan or `computeSubmit(handle)` otherwise. When profiling, `Sequence` captures `kernelName(index)` before preparation changes the plan. Steps consumed together get the same launch number. Native contexts call `recordKernel(name)` after each successful dispatch to trace imperative submissions. Keep the `Execution` and, when timing is enabled, its timing markers. On a submission error, `execution.fail(failedModules)` marks the owner and its partners.
4. **Wait, then commit.** Wait once for submitted work and check for errors. A GPU submission or execution failure prevents commits and timing updates for the entire segment. If a module rejects a frame, stop submitting modules, finish the earlier GPU work, and commit it before returning the module error. Record its duration before returning if timing is enabled. Call `execution.commit()` for each completed execution. It calls `computeCommit()` once per nonempty plan, including fully covered partners. Imperative, failed, skipped, and stalled modules do not commit.
5. **Record once when timing is enabled.** Call `record(execution, timingSession, elapsedMs, skippedModules.contains(name))`. Pass `true` as the last argument for an estimated duration. All launches in one measured submission share the duration. The entry lists the stages of every fully covered partner, so the shared launch counts once. A partially covered partner owns the time for its remaining launches in its own entry.

For a nonzero `timingSession`, time each execution with CUDA events, Vulkan timestamp queries, or `GPUStartTime()`/`GPUEndTime()` on its Metal command buffer. Allocate events and query pools on first use and release them in `destroy()`. If CUDA events or Vulkan timestamp queries cannot be allocated, warn and use averaged wall time. Always propagate device errors. Vulkan drains a pending prior submission before reuse. Metal waits on the last committed buffer and checks every committed buffer.

Time the existing host wait separately with `recordWait`. A successful wait still counts when every submission returned `YIELD` or `TIMEOUT`. Record those retries with `recordRetry` and leave completed calls and measured work unchanged. Never add a device synchronization for profiling.

GPU submit hooks propagate `Result::DEVICE_ERROR` for failed launches and library execution calls, even when the stream can still synchronize. The CUDA context returns it for `cuLaunchKernel` failures. Native modules return it for failures such as `cufftExecC2C`. Host validation and library setup failures return `Result::ERROR`.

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
    virtual Result submitPlan(const cudaStream_t& stream);
    virtual Result computeDeinitialize();

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};
```

| Context | Imperative submit hook |
|---|---|
| `NativeCpuRuntimeContext` | `computeSubmit()` |
| `NativeCudaRuntimeContext` | `computeSubmit(const cudaStream_t& stream)` |
| `NativeVulkanRuntimeContext` | `computeSubmit(const VkCommandBuffer& commandBuffer)` |
| `NativeMetalRuntimeContext` | `computeSubmit(MTL::CommandBuffer* const& commandBuffer)` |

`Runtime::Context::preparePlan()` defaults to `nullptr` and `computeCommit()` does nothing by default. Each native GPU context also declares `submitPlan` with the same handle type as `computeSubmit`.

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

    virtual void computePlan(Samurai::Plan& plan) const;
    Plan* preparePlan() final;
    Result submitPlan(const Handle& handle) final;

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

// SamuraiRuntimeContext<DeviceType::Vulkan> : public NativeVulkanRuntimeContext, with Handle = VkCommandBuffer.
// SamuraiRuntimeContext<DeviceType::Metal>  : public NativeMetalRuntimeContext,  with Handle = MTL::CommandBuffer*.
```

`ComputePlan` in `src/runtime/samurai/context.cc` implements both interfaces:

- **Module side (`Samurai::Plan`).** `preparePlan()` resets the commands and calls the port's side-effect-free `computePlan` for the current frame. `plan.dispatch` records the grid and tensor pointers and copies scalar bytes. `plan.barrier()` prevents fusion across a grid-wide dependency. No dispatches means `nullptr`, selecting the inherited `computeSubmit(const Handle& handle)`. See the `module` skill for port examples.
- **Runtime side (`Runtime::Context::Plan`).** Samurai checks bindings, aliases and offsets for the current dispatches, prepares eligible groups and caches compiled variants. If fusion is unavailable or a variant exceeds a backend limit, try a shorter group or submit the original dispatches. Invalid bindings are a submission error. Never replay `computeSubmit` to recover a plan.

Set `JETSTREAM_SAMURAI_FUSION=0` before creating contexts to run the same plans unfused. Compare deltas from `Samurai::GetFusionStats()` (process-wide launches and horizontal/vertical savings) and check intermediate as well as final outputs. `tests/core/samurai/fusion.cc` exercises both paths with test-only modules.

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
- **Typed submit handles.** GPU contexts use the device's real handle type for `computeSubmit` and `submitPlan`, never `void*`. A provider context names it as `Handle`.
- **Kernel registries behave the same everywhere.**
  - `createKernel` on an existing name, `scheduleKernel` on an unknown name, and `destroyKernel` on an unknown name all log `"Kernel name '{}' doesn't exist."` (or "already exists") and return `Result::ERROR`.
  - A module guards its own `destroyKernel` with a created flag. It does not rely on a silent no-op.
- **GPU time is charged once.** When timing is enabled, use `Runtime::Impl::record` for planned and imperative submissions so the flowgraph totals follow the actual launches. Measure on the device. Only fall back to averaged wall time when hardware timestamps are unavailable.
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
- [ ] The `compute` method follows the shared per-module logic. All runtimes time work only for a nonzero `timingSession`.
- [ ] The GPU runtimes use `Sequence` and `Execution`, wait once, and commit completed work after GPU success, even on a later module error. When timing is enabled, a fused launch counts once.
- [ ] GPU submit hooks use typed handles. The kernel registry errors on unknown names.
- [ ] No cast to another runtime's context. Providers are `<Provider>RuntimeContext<D>` over the native context.
- [ ] Tags, locals and members match the siblings.
- [ ] `tests/core/runtime/` covers the new runtime path. Check Samurai plan changes in `tests/core/samurai/fusion.cc` with fusion enabled and disabled.
