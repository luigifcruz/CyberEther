---
name: module
description: >-
  Create or change a CyberEther module, the compute unit a block runs. Covers module.hh config,
  the shared module_impl.hh/.cc (validate/define/create/reconfigure, validated* fields, taints),
  one backend file per target (module_impl_native_cpu.cc, module_impl_native_cuda.cc, ...),
  Samurai ports (module_impl_samurai.cc, device-neutral kernels, computePlan, computeCommit,
  automatic fusion, constant uploads), surface and streaming modules, computeSubmit return codes,
  registration and meson. Load for any module work.
---

# Module

A module is one compute step with typed inputs and outputs. It is split into three parts:
- a **config** (public);
- a **shared impl** with the rules every backend agrees on;
- **one file per backend** that does the math, plus at most one **Samurai port** that serves every GPU backend.

The full contract is in `docs/module-contract.md`. This page is the shape and the house rules.

## Where it lives

| What | Path |
|---|---|
| Config | `include/jetstream/domains/<domain>/<name>/module.hh`, exactly one registered module type per folder |
| Shared impl | `src/domains/<domain>/<name>/module_impl.hh`, `module_impl.cc` |
| Backend | `src/domains/<domain>/<name>/module_impl_native_cpu.cc`, `module_impl_native_cuda.cc`, `module_impl_native_vulkan.cc`, `module_impl_native_metal.cc` |
| Samurai port | `src/domains/<domain>/<name>/module_impl_samurai.cc` |
| Private helpers | next to the module that owns them, as `common.hh`/`common.cc` (or a descriptive file such as `schedule.hh`) |
| Benchmarks | `module_benchmarks.cc` |
| Tests | `module_tests.cc` (required for every new module) |
| Base classes | `include/jetstream/module.hh`, `include/jetstream/detail/module_impl.hh` |
| Runtime contexts | `include/jetstream/runtime_context_native_{cpu,cuda,vulkan,metal}.hh`, `runtime_context_samurai.hh` |
| Samurai language | `include/jetstream/samurai.hh`, `tests/core/samurai/compiler.cc`, the `samurai` skill (the compiler itself) |

## Shape

### `module.hh`

```cpp
#ifndef JETSTREAM_DOMAINS_DSP_FOLD_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_FOLD_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Fold : public Module::Config {
    U64 offset = 0;
    U64 size = 0;

    JST_MODULE_TYPE(fold);
    JST_MODULE_PARAMS(offset, size);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_FOLD_MODULE_HH
```

A public config holds only fields and macros, with no functions, helpers, enums or constants. It includes `"jetstream/module.hh"` (and `"jetstream/memory/types.hh"` when needed) in quotes, after any standard headers. Anything else goes in `module_impl.hh` or an anonymous namespace.

### `module_impl.hh`

```cpp
struct FoldImpl : public Module::Impl, public DynamicConfig<Fold> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    Tensor input;
    Tensor output;

    Index validatedResolvedAxis = 0;
    U64 validatedDecimationFactor = 0;

    Index resolvedAxis = 0;
    U64 decimationFactor = 0;
};
```

Order inside ` protected:`:
1. tensors (`input`, `output`);
2. `validated*` values computed by `validate()`;
3. the applied state `create()` copies them into.

Blank lines separate the groups.

### `module_impl.cc` (shared)

Abridged from `src/domains/dsp/fold/module_impl.cc`:

```cpp
Result FoldImpl::validate() {
    validatedResolvedAxis = 0;
    validatedDecimationFactor = 0;

    const auto& config = *candidate();

    if (config.size == 0) {
        JST_ERROR("[MODULE_FOLD] Size cannot be zero.");
        return Result::ERROR;
    }

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    SignalAxes axes;
    if (ResolveSignalAxes(inputTensor, axes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_FOLD] Input must contain valid signal axis metadata.");
        return Result::ERROR;
    }

    const U64 axisSize = inputTensor.shape(*axes.sample);
    if (axisSize % config.size != 0) {
        JST_ERROR("[MODULE_FOLD] Size ({}) is not a divisor of the input shape ({}).",
                  config.size, axisSize);
        return Result::ERROR;
    }

    validatedResolvedAxis = *axes.sample;
    validatedDecimationFactor = axisSize / config.size;

    return Result::SUCCESS;
}

Result FoldImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("buffer"));
    JST_CHECK(defineInterfaceOutput("buffer"));

    return Result::SUCCESS;
}

Result FoldImpl::create() {
    input = inputs().at("buffer").tensor;
    resolvedAxis = validatedResolvedAxis;
    decimationFactor = validatedDecimationFactor;

    auto outputShape = input.shape();
    outputShape[resolvedAxis] = size;

    JST_CHECK(output.create(input.device(), input.dtype(), outputShape));
    JST_CHECK(output.propagateAttributes(input));

    outputs()["buffer"].produced(name(), "buffer", output);

    return Result::SUCCESS;
}
```

### `module_impl_native_cpu.cc` (backend)

```cpp
#include <algorithm>

#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct FoldImplNativeCpu : public FoldImpl,
                           public NativeCpuRuntimeContext,
                           public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    Result kernelCF32();
    Result kernelF32();

    std::function<Result()> kernel;
};

Result FoldImplNativeCpu::validate() {
    JST_CHECK(FoldImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::CF32 &&
        inputTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_FOLD_NATIVE_CPU] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

// create(), computeSubmit(), kernels ...

JST_REGISTER_MODULE(FoldImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
```

Each backend derives from the shared impl, its runtime context and `Scheduler::Context`, and overrides that context's hooks:

| Context | Hooks |
|---|---|
| `NativeCpuRuntimeContext` | `computeInitialize()`, `computeSubmit()`, `computeDeinitialize()` |
| `NativeCudaRuntimeContext` | `computeSubmit(const cudaStream_t& stream)`, kernels via `createKernel`/`scheduleKernel`/`destroyKernel` |
| `NativeVulkanRuntimeContext` | `computeSubmit(const VkCommandBuffer& commandBuffer)` |
| `NativeMetalRuntimeContext` | `computeSubmit(MTL::CommandBuffer* const& commandBuffer)` |
| `SamuraiRuntimeContext<D>` | `computeInitialize()`, `computePlan(Samurai::Plan& plan) const`, optional `computeCommit()`, `computeDeinitialize()`; `computeSubmit(const Handle& handle)` for imperative work |

### `module_impl_samurai.cc` (Samurai port)

A Samurai port is one file that serves every GPU backend. It holds:
- a kernel written in Samurai's S-expression language;
- compile-time values, passed as **specs**;
- run-time values, passed as **scalars**.

The runtime compiles it to PTX, SPIR-V, or MSL. **The file knows nothing about the device it runs on.** No CUDA, Vulkan or Metal call ever appears in it.

The port is a class template over the device. `SamuraiRuntimeContext<D>` derives from that device's native context and names its submit handle as `Handle` (`cudaStream_t`, `VkCommandBuffer`, `MTL::CommandBuffer*`). The runtime only ever casts to its own native context.

#### Compute plans

Prefer a **compute plan** when kernel dispatches describe the whole frame. Do not merge kernels by hand to save launches. Give each dispatch its own bindings. Samurai can fuse adjacent dispatches within a plan or across modules while preserving intermediate outputs.

- Build specs in `create()` and create kernels in `computeInitialize()`. In `void computePlan(Samurai::Plan& plan) const`, describe this frame's kernels, grids, bindings and scalars in order. **Planning is side-effect free:** the runtime can inspect several plans before submitting any of them.
- `plan.dispatch(name, grid, {&input, &output}, scalars)` copies the scalar value or trivially copyable struct. Pass it directly, without `&` or `sizeof`, or omit it when there are no scalars. The plan keeps tensor pointers, so use member tensors whose storage and layouts stay valid through submission.
- Put `plan.barrier()` between passes when the next pass needs results from other workgroups. It keeps the launches separate without waiting on the host. See `CheckTransform` in `tests/core/samurai/fusion.cc`.
- Advance local state in `void computeCommit() override`. After successful GPU completion the runtime commits each completed nonempty plan once, including fully fused modules, even if a later module rejected the frame. Failed, skipped, and stalled modules do not commit. In `tests/core/samurai/fusion.cc`, `CheckTransform` checks that `PlannedStage` increments its counter once for two passes.
- **An empty plan selects `computeSubmit(const Handle& handle)`.** Use it for ordered copies, host effects such as publishing control attributes needed later in the same frame, or work that can return `SKIP`, `YIELD` or `TIMEOUT`. Decide before the first dispatch: a nonempty plan replaces `computeSubmit` even with `JETSTREAM_SAMURAI_FUSION=0`. For a plan-only port the inherited submit hook returns `SUCCESS` without doing work.

Below is `src/domains/core/multiply/module_impl_samurai.cc` with `validate()` omitted. In the same domain, `arithmetic` selects one of two kernels and `samurai` passes a dynamic list of buffer pointers.

```cpp
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kMultiplyKernelName = "multiply_kernel";
constexpr const char* kMultiplyKernelSource = R"samurai(
(kernel multiply_kernel
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool) (T Type)
        (SHAPE (Array U64)) (STRIDE_A (Array U64)) (STRIDE_B (Array U64)))
  (params
    (a       (Buf T))
    (b       (Buf T))
    (out     (MutBuf T))
    (offsetA U64)
    (offsetB U64))
  (let ((idx gid.x))
    (when (< idx N)
      (when-const (== CONTIGUOUS 1)
        (store out idx (* (load a (+ offsetA idx)) (load b (+ offsetB idx)))))
      (when-const (== CONTIGUOUS 0)
        (let ((rem idx)
              (ia offsetA)
              (ib offsetB))
          (unroll (axis (- RANK 1) -1 -1)
            (let ((dim (at SHAPE axis))
                  (coord (% rem dim)))
              (set! rem (/ rem dim))
              (+= ia (* coord (at STRIDE_A axis)))
              (+= ib (* coord (at STRIDE_B axis)))))
          (store out idx (* (load a ia) (load b ib))))))))
)samurai";

struct MultiplyScalars {
    U64 offsetA;
    U64 offsetB;
};

}  // namespace

template<DeviceType D>
struct MultiplyImplSamurai : public MultiplyImpl,
                             public SamuraiRuntimeContext<D>,
                             public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    void computePlan(Samurai::Plan& plan) const override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result MultiplyImplSamurai<D>::create() {
    JST_CHECK(MultiplyImpl::create());

    const bool bothContiguous = a.contiguous() && b.contiguous() &&
                                a.shape() == c.shape() && b.shape() == c.shape();
    specs = {
        {"N", c.size()},
        {"RANK", static_cast<U64>(c.rank())},
        {"CONTIGUOUS", bothContiguous},
        {"T", c.dtype()},
        {"SHAPE", std::vector<U64>(c.shape().begin(), c.shape().end())},
        {"STRIDE_A", std::vector<U64>(a.stride().begin(), a.stride().end())},
        {"STRIDE_B", std::vector<U64>(b.stride().begin(), b.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result MultiplyImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kMultiplyKernelName, kMultiplyKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
void MultiplyImplSamurai<D>::computePlan(Samurai::Plan& plan) const {
    const U64 elementCount = c.size();
    if (elementCount == 0) {
        return;
    }

    const MultiplyScalars scalars{a.offset(), b.offset()};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    plan.dispatch(kMultiplyKernelName, grid, {&a, &b, &c}, scalars);
}

template<DeviceType D>
Result MultiplyImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kMultiplyKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(MultiplyImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(MultiplyImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(MultiplyImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
```

```meson
if cfg_lst.get('JETSTREAM_SAMURAI_AVAILABLE', false)
    src_lst += files(['module_impl_samurai.cc'])
endif
```

`JETSTREAM_SAMURAI_AVAILABLE` is set by `src/samurai/meson.build` when CUDA, Vulkan, or Metal is available. The per-device `#ifdef` around each registration line is the one place a port names a device.

#### Constant tables

There is exactly one way to get host data into a port: a constant table, built once in `create()`. Build it on a CPU tensor, then copy it into a `Shared` tensor:

```cpp
Tensor offsetsCpu;
JST_CHECK(offsetsCpu.create(DeviceType::CPU, DataType::U64, offsetsShape));
// fill offsetsCpu.data<U64>() ...

Buffer::Config tableConfig{};
tableConfig.residency = Residency::Shared;
JST_CHECK(offsetsTensor.create(this->device(), DataType::U64, offsetsShape, tableConfig));
JST_CHECK(offsetsTensor.copyFrom(offsetsCpu));
```

Nothing is uploaded from the host during compute. A value that changes every frame is computed in the kernel from inputs and scalars. For example, `phase_correction` computes its phase inside the kernel from a phase and an increment passed as scalars. It does not upload a phase table.

### Surface modules (views)

A module that draws declares `Taint::SURFACE` and owns its render resources, like `src/domains/visualization/constellation`:

```cpp
JST_CHECK(defineTaint(Module::Taint::SURFACE));
```

```cpp
 protected:
    std::shared_ptr<Render::Surface> renderSurface;

    Result createPresent();
    Result destroyPresent();
    Result present();
```

Copy `constellation` or `frame` for the full shape: present resources, surface interaction state and theme.

### Streaming sources

A module that receives from hardware or a network reads on a background thread into a `Tools::CircularBuffer`, as `src/domains/io/udp_receiver` does.
- Readouts come from `Tools::Snapshot<T>` members (`bufferFill`, `throughputMBs`).
- `hasPendingCompute()` answers immediately with `SUCCESS` or `TIMEOUT`.
- The thread calls `Scheduler::Context::NotifyPendingCompute()` after pushing a batch.

### Control data between modules

Control data that belongs to a frame travels as derived attributes on the output tensor that carries the frame. That covers how many items in the frame are valid, lock state, an offset, and signaling a later stage needs. The producer registers the attribute once in `create()`, backed by state it updates in `computeSubmit()`. The consumer reads it while computing the same frame.

```cpp
// Producer: module_impl.hh
struct SegmentState {
    std::atomic<U64> segmentCount{0};
    std::atomic<bool> locked{false};
};

std::shared_ptr<SegmentState> segmentState;

// Producer: create()
segmentState = std::make_shared<SegmentState>();
JST_CHECK(segments.setDerivedAttribute("segmentCount", [state = segmentState]() -> std::any {
    return state->segmentCount.load(std::memory_order_relaxed);
}));

// Producer: computeSubmit()
segmentState->segmentCount.store(segmentCount, std::memory_order_relaxed);

// Consumer: computeSubmit()
std::optional<U64> segmentCount;
JST_CHECK(ReadAttribute(segments, "segmentCount", segmentCount));
```

- **Frames stay aligned.** The scheduler holds a producer until every consumer has finished reading its frame, derived-attribute readers included (`docs/module-contract.md`). A consumer always reads the values of the frame it holds.
- **The value is known on the host** when `computeSubmit()` returns. A value only a GPU kernel knows cannot be an attribute. Keep the bookkeeping that decides it on the host.
- **Capture the state by value,** never `this`.
- **Never pass control data** through a class or instance shared between modules, a getter one module calls on another, or an extra tensor whose only job is to carry a few values.
- Values for the UI are readouts, not control data (see Readout state below).
- **Upward changes:** `requestConfigChange(edit)` is for persisted, user-facing settings, written through `moduleBindConfigEdit`, such as a view's markers. `notifyBlock(key, value)` is for ephemeral structure detected in the signal; the block reads it as `notice<T>(key, default)`, rebuilds once when it changes, and never saves it. Notify only once the value has held for several frames, from information the stream keeps repeating: a rebuild drops undelivered reports, and the new instances must report the value again.
- **Live resources:** When a layout change requires a rebuild, `notifyBlock(key, value, state)` can carry a live session across that rebuild. The replacement module with the same name takes the last supplied state once with `takeNotificationState()` in `create()`. The flowgraph discards state if the merged notices are unchanged or the rebuild fails, including on rollback. Handle `Result::SKIP` for a standalone module. Keep per-frame values in derived attributes.

## Names

| Thing | Form | Example |
|---|---|---|
| Type (folder, `JST_MODULE_TYPE`) | snake_case, the same as the folder | `phase_correction` |
| Config | PascalCase in `Jetstream::Modules` | `Modules::PhaseCorrection` |
| Shared impl | `<Config>Impl` | `PhaseCorrectionImpl` |
| Backend impl | `<Config>ImplNative<Device>` | `FoldImplNativeCpu`, `MultiplyImplNativeCuda` |
| Samurai port | `<Config>ImplSamurai<D>`, a template over `DeviceType` | `MultiplyImplSamurai<DeviceType::CUDA>` |
| Backend file | `module_impl_native_<device>.cc` | `module_impl_native_cuda.cc` |
| Samurai file | `module_impl_samurai.cc` | |
| Validated values | `validated<Field>` | `validatedDecimationFactor` |
| Config fields | camelCase nouns, counts as `<thing>Count`, no `num` prefix | `inputCount`, `fftSize`, `sampleRate` |
| Kernel constants | `k<Name>KernelName`, `k<Name>KernelSource`, the same in CUDA and Samurai files | `kMultiplyKernelName` |
| Kernel name | the CUDA sibling's kernel name when one exists, otherwise `<name>_kernel` | `"multiply_kernel"`, `"duplicate_strided"`, `"lineplot_update"` |
| Samurai spec keys | UPPER_CASE | `N`, `RANK`, `CONTIGUOUS`, `T`, `SHAPE`, `STRIDE_A` |
| Samurai scalar struct | `<Config>Scalars`, fields in kernel `params` order | `MultiplyScalars` |
| Host staging tensor, device table | `<thing>Cpu`, `<thing>Tensor` | `offsetsCpu`, `offsetsTensor` |
| Created flag | `kernelCreated`, or one flag per kernel | |
| Control attribute key | camelCase full words, named for the value, with no standard prefix | `segmentCount`, `firstFieldSegment`, `plpStart` |
| Tags | `[MODULE_<TYPE>]` in shared code, and the file suffix in other files | `[MODULE_FOLD]`, `[MODULE_FOLD_NATIVE_CPU]`, `[MODULE_FOLD_SAMURAI]` |

The tag uses the type the code registers, not the folder it happens to sit in. With one type per folder, the two are the same.

## Rules

- **One module type per folder.** Each `<domain>/<name>/module.hh` declares exactly one `JST_MODULE_TYPE`, equal to `<name>`. Helpers go in the folder of the module that owns them, and only that module uses them.
- **One module per file.** Each source file implements one module. A backend file registers that module for its target, and a Samurai port registers the same module once per device. A second module always gets its own folder.
- **Constants live in `src/`.** Values the module uses are `k` constants in an anonymous namespace, or members in `module_impl.hh`. Never in `module.hh`.
- **Modules are self-contained.** A module never:
  - includes another module's folder (`#include "../<other>/..."`);
  - shares a class, an instance or state with another module;
  - reads another module's constants or tables.

  Code that several modules need is a missing module, or a mode of an existing one. It is never a helper-only folder (`*_common/`) or a shared class.
- **Reuse before you write.** Before writing a signal-processing step, search `src/domains` for a module that already does it: FFT, resampling, filtering, demapping, deinterleaving, Viterbi, LDPC, BCH, Reed-Solomon, CRC, descrambling. Wire that module in the block, or add a mode to it with its own tests. Never write a second implementation inside another module.
- **Standard-specific modules hold only what the standard defines:** its tables, framing and signaling. The generic math around them comes from the generic modules.
- **Don't over-split.** Split out a step only when it is a meaningful stage that other chains would plausibly reuse, or when a generic module or a `BUFFERED` boundary has to sit before it. Small steps that support a module's own job stay inside it. Likewise, a new mode should fit its module, and one that keeps needing exceptions to the module's state or taints probably wants its own module.
- **No dead code.** A private function that nothing calls is deleted, not kept for later.
- **Control data rides on the frame.** Values a later module needs for the same frame are derived attributes on the tensor that carries it, as in [Control data between modules](#control-data-between-modules).
- **Reusable modules have their own block,** in the same folder and change, so they can be used on their own in custom chains. Internal stages that only one standard uses, such as `atsc3_frame_sync` and `dab_demod`, stay module-only. They split into separate modules only when a generic module or a `BUFFERED` boundary sits between them. The user-facing entry points for a standard are its composite `*_receiver` and `*_channel` blocks. Surface modules drawn by other blocks, such as `signal_view`, also stay module-only.
- **Validation ownership.**
  - Shared `validate()` checks config ranges, axes, rank and derived sizes.
  - Backend `validate() final` calls the shared one first, tolerates an invalid or empty input, then checks dtypes, device limits and representable sizes. A value narrowed to a smaller type for a kernel (`U64` to `U32`) is checked here first.
  - `create()` validates nothing. It consumes `validated*` values.
- **Validate from `candidate()`.** Tolerate a missing or empty input by returning `SUCCESS`, so the framework emits the standard error.
- **Config strings are parsed in `validate()`,** with `std::from_chars`, into `validated*` values that `create()` consumes. Never parse config during compute, and never with `std::sto*` inside a `try`/`catch`.
- **One check per `JST_ERROR`.** Each message names the setting and the value. Never join unrelated conditions behind one generic message.
- **No device in shared code.** The shared `module_impl.cc`:
  - never branches on `DeviceType`;
  - never checks `tensor.device()` against a specific device;
  - never allocates on a fixed device;
  - never includes a device header.

  If a step only works on one device, it lives in that device's backend file, or the block pins the child module's target.
- **Accept the views the framework allows.** If the module accepts strided or offset inputs (`DISCONTIGUOUS`, slices, broadcasts), every backend handles strides and offsets. Do not reject a valid view in shared code to make one backend simpler.
- **Attributes in `create()`.** `propagateAttributes()` and `setDerivedAttribute()` run in `create()`, never in `computeSubmit()`.
- **Shapes are fixed** from `create()` until `RECREATE`.
- **`computeSubmit()` return codes:**
  - `SUCCESS`: a new frame;
  - `SKIP`: nothing to emit this cycle;
  - `YIELD`/`TIMEOUT`: not ready;
  - `ERROR`: module failure, including host validation and library setup errors;
  - `DEVICE_ERROR`: GPU submission or execution failed. Propagate `scheduleKernel()` results with `JST_CHECK` or return them directly. Native CUDA modules return `DEVICE_ERROR` when a direct library execution call such as `cufftExecC2C` fails.

  Never block on external timing. Sources read on a background thread into a ring buffer.
- **`reconfigure()`** applies cheap edits in place and returns `SUCCESS`, or returns `Result::RECREATE`. When in doubt, recreate.
- **Taints** are declared in `define()`. They are the only way to relax the framework checks (`DISCONTIGUOUS`, `CROSS_DEVICE`). Use `STATELESS` and `STATIC_OUTPUT` only when strictly true.
- **One registration line per target,** at the end of the backend file. Hand-written kernels are `"generic"`, and Samurai ports are `"samurai"`.
- **meson:**
  - sources go in the folder's `files([...])` list;
  - a conditional backend is one line, `src_lst += files(['module_impl_native_cuda.cc'])`, inside its availability `if`;
  - a module with an optional dependency follows `io/audio`: gate on the loader flag, set `JETSTREAM_MODULE_<NAME>_AVAILABLE` (and `..._<DEVICE>_AVAILABLE`), and add `sum_lst += {'<Name>': ['CPU']}`;
  - blocks that need the module gate on that flag, never on raw OS checks.
- **Readout state** is declared in `define()`, after the ports, with one `defineReadout` per value:

  ```cpp
  JST_CHECK(defineReadout("bufferFill", [this]() -> std::any { return bufferFill.get(); }));
  ```

  - The key is camelCase and names the value (`bufferFill`, `passing`, `connected`). A block metric key names what the node shows, so it can differ (Squelch's `state` metric shows `passing`). Composite blocks look up the readout key.
  - The value has a public type: a scalar, `bool`, `std::string`, a `std::pair` of scalars, or `Parser::Map` for a table. Never a struct from `module_impl.hh`. Split one into several readouts instead.
  - The source is a `Tools::Snapshot<T>` member, an atomic, or a statistics call that is safe while compute runs, because the UI reads it then. A module never guards readout state with its own mutex.
  - There is no `getX()` getter for a readout. Blocks read it with `moduleReadout`, and tests with `module->readout(key, value)`.

### Samurai port

- **No device API.** The port has:
  - no `cuda*` or `vk*` call, and no `#include <cuda*.h>` or `<vulkan/...>`;
  - no `Backend::State<D>()` access;
  - no `DeviceType` branch.

  The one exception is the per-device `#ifdef` around each registration line. If the port needs something device-specific, the `SamuraiRuntimeContext<D>` or the backend must provide it. Add it there, not in the module.
- **No host waits.** Never call `cudaStreamSynchronize`, a blocking `cudaMemcpy`, `vkQueueWaitIdle` or a fence wait. The runtime is the only place that waits.
- **Constant tables are the only upload.** Build them once in `create()` with `Shared` + `copyFrom`. There are no host copies during compute, no `cudaMemcpy*`, no `detail::CopyTensorToDevice`, and no hand-mapped pointer. Per-frame values come from scalars and are computed in the kernel.
- **Kernel source is one raw string constant.** It is wrapped in `R"samurai( ... )samurai"`, and everything that varies goes in `(spec ...)`. Do not build source with string concatenation, `fmt`, or a `Build...Source()` function.

  **The one exception** is `BuildMixedRadixSharedFftSource()` in `fft`. It generates fully unrolled shared-memory FFT kernels (C2C, packed R2C/C2R, and strided tiled layouts) for each length. A spec-driven version produced bit-identical output but 0–15% more SASS: locals are zero-initialized, and a guard has to wrap each unrolled iteration. Keep this generator confined to `fft`, do not copy it into another port, and do not add a second exception without asking the user.
- **Kernel names follow the table.** The `(kernel name ...)` in the source matches the `k<Name>KernelName` constant.
- **Inputs are read one way:** through the member tensors the shared impl captured in `create()` (`input`, `a`, `b`), like the CUDA siblings. Do not re-fetch `inputs().at(...)` during compute.
- **`validate() final`** calls the shared `validate()` first, then checks dtypes, grid limits and scalar widths, like `module_impl_native_cuda.cc`. Grid limits come from `this->maxGridSize()`, never a hard-coded constant.
- **Specs are built in `create()`.** The kernel is created in `computeInitialize()` and destroyed in `computeDeinitialize()` behind `kernelCreated`.
- **Only imperative work takes a handle.** Declare `using Handle = typename SamuraiRuntimeContext<D>::Handle;` in the port only when overriding `computeSubmit`. Pass `handle` through to `this->scheduleKernel` untouched. Samurai never fuses imperative launches. See [Compute plans](#compute-plans) for the planned path.
- **Template bases need `this->`.** Members of `SamuraiRuntimeContext<D>` are reached as `this->createKernel`, `this->scheduleKernel`, `this->device()`.
- **Comments** are allowed in the kernel source when the math needs them. The C++ around it follows the `conventions` skill.
- **Size.** A port that needs many kernels may grow long. Keep its helpers in its anonymous namespace.

## Mistakes already made

| Done | Do instead |
|---|---|
| Shared `rrc_filter` and `overlap_add` `module_impl.cc` branched on `DeviceType` | Device paths in backend files |
| A shared `module_impl.cc` required `pc.device() != DeviceType::CPU`, and another allocated on `DeviceType::CPU` | Pin the child module's target in the block |
| Three shared `module_impl.cc` files checked dtypes | Dtype checks in each backend's `validate() final` |
| A module validated four tensors in one `if` with one message, "Invalid 'input' or 'mask' tensor." | One check and one message per rule |
| One `module.hh` declared two module types, and another declared three, none named after its folder | One type per folder, named after the folder |
| `atsc3_transport/module_impl_native_cpu.cc` implemented `atsc3_alp` and `atsc3_transport`. `dab_transport/module_impl_native_cpu.cc` implemented `dab_multiplex` and `dab_service`, and `dab_transport/dab_audio.cc` a third module. | One module per folder and per file |
| `mpegts_deframer` guarded its readout counters and program list with its own `std::mutex` | `Tools::Snapshot` members, as in `squelch` and the network receivers |
| Readouts were `getX()` getters on the impl, reached with `getImpl`. The `sdr` module returned a `LossSnapshot` struct a block could only name through `module_impl.hh` | `defineReadout` per value, public types only |
| `dab_transport` parsed its service selection during compute with `std::stoul` inside `catch (...)` | Parse in `validate()` with `std::from_chars` into a `validated*` value |
| `atsc3_common` held one 2,349-line `Atsc3Phy` class (private FFT, resampler, LDPC, BCH, NUC demapping, deinterleaving, channel estimation). Three modules and a block used it directly, two through their own stateful instance, and 420 of its lines were never called. | Each step in its own module, or a mode of the shared module that already does it. No shared class, no helper folder, no dead code |
| DAB transport carried its own K=7 Viterbi and RS(120,110), while `viterbi_decoder` has `dab_r1_4` and `outer_fec` has `dab_rs_120_110` | Wire `viterbi_decoder` and `outer_fec` |
| ATSC 3.0 stages shared L1 parameters through their own `Atsc3Phy` instances | Derived attributes on the tensor that carries the frame |
| Control attributes named `atsc1SegCount`, `atsc1PktCount` | `segmentCount`, `packetCount` |
| Reusable modules such as `mpegts_deframer` had no block and ran only inside receivers | A block for every reusable module |
| `[RECEIVER]` in a module's CPU backend | `[MODULE_<TYPE>_NATIVE_CPU]` |
| `numTaps`, `numChannels` | `tapCount`, `channelCount` |
| A module rejected nonzero-offset views in shared code | Handle the offset in every backend |
| A Samurai port narrowed `U64` row counts and offsets to `U32` without checking | Check representable widths in `validate() final` |
| Hand-written `XImplNativeVulkan` registered under `"samurai"` | `"generic"` |
| Multi-line meson entry for a single conditional source (12 Samurai ports) | One line |
| No blank line before the final return (79 of 110 functions in Samurai ports) | Blank line |
| Samurai ports gated in meson on "CUDA or Vulkan" | `JETSTREAM_SAMURAI_AVAILABLE` |
| Samurai ports named `module_impl_native_samurai.cc` and `XImplNativeSamurai`, putting a provider in the device slot | `module_impl_samurai.cc`, `XImplSamurai<D>` |
| `SamuraiRuntimeContext::computeSubmit(void* submitContext)` | `computePlan` for dispatches; the device's typed `Handle` for imperative work |
| Samurai: `rational_resampler`, `phase_correction`, `rrc_filter` called `cudaMemcpy`/`cudaMemcpyAsync` | Constant tables in `create()`; per-frame values computed in the kernel from scalars |
| Samurai: `fft` called `vkGetPhysicalDeviceProperties` | A query on `SamuraiRuntimeContext<D>`, backed by the backend's cached properties |
| Samurai: uploads done three ways (`cudaMemcpy`, `detail::CopyTensorToDevice`, `Shared` + `copyFrom`) | `Shared` + `copyFrom` in `create()` only |
| Samurai: `signal_view` picked residency with `device() == DeviceType::Vulkan ? Shared : Host` | One residency for every device |
| Samurai: source built three ways (raw constant, concatenation in `cast`, `remove_indices`, `BuildDuplicateSamuraiSource()`) | One raw constant plus specs (`fft`'s mixed-radix generator is the documented exception) |
| Samurai: `kKernelName` constants and `"<type>_samurai"` kernel names, while the CUDA siblings use `k<Name>KernelName` and `"<type>_kernel"` | The CUDA sibling's constant and kernel name |
| Samurai: inputs read through members in some ports and `inputs().at()` in `computeSubmit` in others | Members |
| `duplicate` logs `[DUPLICATE]` in every file (its block test asserts it), and `[DUPLICATE_SAMURAI]` in the port | `[MODULE_DUPLICATE]`, `[MODULE_DUPLICATE_NATIVE_CPU]`, `[MODULE_DUPLICATE_NATIVE_CUDA]`, `[MODULE_DUPLICATE_SAMURAI]`, with the test updated |

## Checklist

- [ ] One module type per folder and one module per file, named after the folder. `module.hh` has only fields and macros, and constants live in `src/`.
- [ ] A reusable module has its own block (see the `block` skill). Single-standard internal stages and surface modules drawn by other blocks stay module-only.
- [ ] Self-contained: no `#include "../` in `src/domains`, no class or state shared with another module, no other module's constants.
- [ ] No algorithm that an existing module already implements (search `src/domains` for it), and no dead code.
- [ ] Control data for a frame travels as derived attributes on that frame's tensor, with keys from the Names table.
- [ ] Shared impl: tensors, then `validated*`, then applied state. `validate` reads `candidate()`, and `create` consumes validated values.
- [ ] No `DeviceType`, fixed-device allocation, device header or dtype check in shared code.
- [ ] One backend file per target, named `<Config>ImplNative<Device>`, with `validate() final` calling the shared one first.
- [ ] Samurai port: `module_impl_samurai.cc`, `<Config>ImplSamurai<D>` over `SamuraiRuntimeContext<D>`, gated on `JETSTREAM_SAMURAI_AVAILABLE`.
- [ ] Samurai port: no device API or host waits, constant tables only, one raw source plus specs per kernel, inputs from members.
- [ ] Samurai compute: side-effect-free `computePlan`, `plan.barrier()` between grid-dependent passes, local state advanced in `computeCommit`. Imperative frames leave the plan empty and pass the typed handle through.
- [ ] Tags match the type and the file.
- [ ] Registration and meson lines match the siblings.
- [ ] `module_tests.cc` exists and loops over every implementation, with the provider in the section name (see the `testing` skill).
