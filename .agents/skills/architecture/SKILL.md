---
name: architecture
description: >-
  How CyberEther is layered and where new code goes. Covers the device/runtime/provider triple, which
  layer may call which, device-neutral code and the few places allowed to name a device, how host data
  reaches a device, and rules shared by every frontend (compositor, agent tools). Load before adding a
  new subsystem, a new device path, or anything that crosses layers; use it to pick the domain skill to
  load next.
---

# Architecture

CyberEther builds a flowgraph of **blocks**. Each block owns one or more **modules**. A module is one compute step bound to a device, a runtime and a provider. The scheduler hands modules to **runtimes**, which drive a **backend** (the device state). The **compositor** draws the UI with **Sakura** on top of **render**, which presents through a **viewport**.

## Where it lives

| Layer | Public | Private | Skill |
|---|---|---|---|
| Types, tensors, buffers | `include/jetstream/types.hh`, `memory/` | `src/memory/` | `memory` |
| Device backends | `include/jetstream/backend/` | `src/backend/` | `backend` |
| Runtimes and runtime contexts | `include/jetstream/runtime*.hh` | `src/runtime/` | `runtime` |
| Samurai kernel compiler | `include/jetstream/samurai.hh` | `src/samurai/` | `samurai` |
| Modules | `include/jetstream/domains/<domain>/<name>/module.hh` | `src/domains/<domain>/<name>/module_impl*.{hh,cc}` | `module` |
| Blocks | `include/jetstream/domains/<domain>/<name>/block.hh` | `src/domains/<domain>/<name>/block_impl.cc` | `block` |
| Flowgraph, registry, scheduler, plugins, instance | `include/jetstream/*.hh` | `src/*.cc` | `core` |
| Render devices and components | `include/jetstream/render/` | `src/render/` | `render` |
| Sakura UI toolkit | `include/jetstream/render/sakura/` | `src/render/sakura/` | `sakura` |
| Default compositor | `include/jetstream/compositor.hh` | `src/compositor/default/` | `compositor` |
| Viewports (window, headless, iOS, capture) | `include/jetstream/viewport/` | `src/viewport/` | `viewport` |
| Agent tools | `include/jetstream/agent/` | `src/agent/` | `core` |
| Out-of-tree plugins | `examples/plugins/blueprint/include/` | `examples/plugins/blueprint/src/` | `plugin` |
| Tests | | `tests/`, `src/domains/**/{module,block}_tests.cc` | `testing` |

Domains are `core`, `dsp`, `io`, `ml` and `visualization`. A new block or module goes in the domain where its siblings live. Its public header and private sources share the same `<domain>/<name>` path.

## Shape

### Who may call whom

```
compositor ─┬─> Sakura ──> render ──> backend
            ├─> flowgraph / registry / instance
agent tools ┘        │
                     └─> block ──> module ──> runtime context ──> backend
                                     │
                                     └─> memory (Tensor, Buffer)
viewport <── render (present, input)
```

A layer calls the layers below it, never above:
- a module never reaches a block;
- a block never reaches the compositor;
- a Sakura component never touches the viewport or the render window.

### How a module reaches a device

```
Registry picks the target ──> Runtime<D> ──> Native<D>RuntimeContext ──> module backend file
                                                  ^
                                                  └── SamuraiRuntimeContext<D> ──> Samurai port
```

The runtime for a device casts every module to that device's native context. A hand-written backend derives from the native context directly. A Samurai port derives from `SamuraiRuntimeContext<D>`, which derives from the same native context, so the runtime never knows the provider exists.

## Names

### The target triple

Every module implementation is registered for exactly one target:

| Part | Type | Values in use |
|---|---|---|
| Device | `DeviceType` | Modules register for `CPU` and `CUDA` (and `Vulkan` through Samurai). `Metal`, `Vulkan` and `WebGPU` are also render devices |
| Runtime | `RuntimeType` | `NATIVE`, `PYTHON` (`NONE` and `MLIR` exist in the enum, but no module uses them) |
| Provider | `ProviderType` (a `std::string`) | `"generic"` for a hand-written kernel, `"samurai"` for a kernel compiled by Samurai |

```cpp
JST_REGISTER_MODULE(FoldImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");
JST_REGISTER_MODULE(FoldImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
JST_REGISTER_MODULE(FoldImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
```

The provider names *who wrote the kernel*, not the device:
- a hand-written CUDA or Vulkan module is `"generic"`;
- only a Samurai port is `"samurai"`.

A block builds every child with the block's provider. When that provider has no module of the child's type, the child falls back to the device's `"generic"` module (`Registry::BuildBlockModule`). So a hand-written module stays `"generic"` even on a device where every other module is Samurai: the Vulkan view modules (`reshape`, `slice`, ...) are `"generic"`, and a Samurai block on Vulkan still uses them. Never register a hand-written module as `"samurai"` to make a block resolve.

A provider never takes a device's slot in a name:

| Thing | Device | Provider |
|---|---|---|
| Module file | `module_impl_native_cuda.cc` | `module_impl_samurai.cc` |
| Module class | `FoldImplNativeCuda` | `FoldImplSamurai<D>` |
| Runtime context | `NativeCudaRuntimeContext` in `runtime_context_native_cuda.hh` | `SamuraiRuntimeContext<D>` in `runtime_context_samurai.hh` |
| Runtime folder | `src/runtime/native/cuda/` | `src/runtime/samurai/` |
| Availability flag | `JETSTREAM_BACKEND_CUDA_AVAILABLE` | `JETSTREAM_SAMURAI_AVAILABLE` |
| Log tag | `[MODULE_FOLD_NATIVE_CUDA]` | `[MODULE_FOLD_SAMURAI]` |

## Rules

- **Choose the layer first,** then load that layer's skill. If a change spans layers, each part goes in its own layer.
- **Each runtime knows only its own context.** The CUDA runtime casts to `NativeCudaRuntimeContext` and nothing else. A provider is supported by deriving from that context, never by a runtime casting to a second context type.
- **Device-neutral code calls no device API.** Shared `module_impl.cc`, Samurai ports and blocks contain no:
  - `cuda*`, `vk*` or `MTL*` calls;
  - backend `#ifdef` (except around a Samurai port's per-device registration lines);
  - `DeviceType` branch.

  Device-specific code lives in the device's own file (`module_impl_native_cuda.cc`), or in a helper of the layer that owns the device (backend, memory, runtime context).
- **Places that do name devices.** Only code whose job is choosing or building a target may name devices:
  - `Registry` and target discovery;
  - `Instance` building a viewport and render window;
  - `Window::build` dispatching to `Factory<D>`;
  - registration lines.

  They select a target. They never run device-specific work.
- **Host data reaches a device once, at create time.** Constant tables are built on the CPU and copied into a `Residency::Shared` tensor in `create()`. Values that change every frame come from inputs and scalars and are computed on the device. The compute path never copies from the host and never synchronizes (`cudaStreamSynchronize`, `cudaMemcpy`, `vkQueueWaitIdle`). The runtime is the only place that waits.
- **Backend resources through the backend.**
  - Queues, properties and capabilities come from `Backend::State<D>()` accessors.
  - Every queue operation (one-shot submit, per-frame submit, present, wait-idle) goes through a backend helper that locks the queue itself.
  - Nobody locks a backend mutex by hand, or queries a property the backend already caches.
  - A Samurai port reaches none of this directly. It asks its runtime context.
- **Blocks compose, modules compute.** Each module is self-contained and does one step. A block that needs several steps wires several modules. Logic that several modules need becomes a module, or a mode of an existing one, never a shared class or a helper folder. The `module` and `block` skills have the details.
- **Frontend rules live in core.** Any rule the compositor and the agent tools both apply goes in `Registry`, `Flowgraph` or `Instance`, and both frontends call it. Examples: the default target for a block, target ordering, valid targets, naming. A rule written inside one frontend's picker or tool is a defect, even if it is correct.
- **Placement.** New public types go under `include/jetstream/`. Private helpers stay under `src/`, next to their only user. Nothing is added under `src/` or `include/` that is not code: no README, no design notes.
- **Availability.** Optional features compile only behind their availability flag, set in meson (`JETSTREAM_BACKEND_CUDA_AVAILABLE`, `JETSTREAM_VIEWPORT_GLFW_AVAILABLE`, `JETSTREAM_SAMURAI_AVAILABLE`, `JETSTREAM_MODULE_<NAME>_AVAILABLE`).

## Mistakes already made

| Done | Do instead |
|---|---|
| Shared `rrc_filter` and `overlap_add` `module_impl.cc` branched on `DeviceType` | Device code in `module_impl_native_<device>.cc`, or the Samurai port |
| A shared `module_impl.cc` required `pc.device() != DeviceType::CPU` | The block pins the child module's target |
| Samurai ports called `cudaMemcpy`, and `fft` called `vkGetPhysicalDeviceProperties` | Constant tables in `create()`, per-frame values computed in the kernel, properties through the runtime context |
| Three upload paths in Samurai ports (`cudaMemcpy`, `CopyTensorToDevice`, `Shared` + `copyFrom`) | Only `Shared` + `copyFrom`, in `create()` |
| CUDA and Vulkan runtimes `dynamic_cast` to `SamuraiRuntimeContext` | `SamuraiRuntimeContext<D>` derives from the native context, and each runtime casts to its own context only |
| The default-target rule lived in the compositor picker | `Registry`, used by both the picker and the agent tools |
| Render and viewport locked the Vulkan queue mutex by hand at 8 sites | Backend helpers that lock inside |
| Hand-written `XImplNativeVulkan` modules registered under `"samurai"` | `"generic"`, like their CUDA twins |
| Samurai's runtime folder (`src/runtime/native/samurai/`) and its module files (`module_impl_native_samurai.cc`, `XImplNativeSamurai`) took the device slot | The provider column of the naming table |
| No Samurai availability flag in meson | `JETSTREAM_SAMURAI_AVAILABLE` |

## Checklist

- [ ] The change sits in the right layer, and each layer only calls downward.
- [ ] No device API, backend `#ifdef` or `DeviceType` branch in device-neutral code. Device names appear only where a target is selected or built.
- [ ] Host data goes to a device only as constant tables in `create()`, with no copies or synchronization in compute.
- [ ] Every rule shared by two frontends lives in core.
- [ ] Registration uses the right provider string, and provider code uses provider names.
- [ ] Loaded the domain skill for every layer touched.
