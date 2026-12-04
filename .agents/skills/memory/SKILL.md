---
name: memory
description: >-
  Work with or extend CyberEther memory: Tensor, Buffer, residency (Device/Shared/Host), views,
  attributes, and copies across devices with copyFrom. Covers what copyFrom really does, the one
  host-to-device path (Shared tables in create()), per-frame data without uploads, the per-device
  buffer backends in src/memory, and the helpers that already exist. Load when allocating tensors,
  moving data between devices, or changing src/memory.
---

# Memory

A `Tensor` is:
- a shape, strides and an offset;
- a dtype;
- a shared `Buffer`;
- attributes (metadata such as `sampleRate`).

A `Buffer` has one backend per device it has been mapped to. Views (slice, squeeze, permute) share the buffer. Real copies are always an explicit `copyFrom`. The long-form guide is `docs/tensors.md`.

## Where it lives

| What | Path |
|---|---|
| Tensor | `include/jetstream/memory/tensor.hh`, `src/memory/tensor.cc` |
| Buffer and `Buffer::Config` | `include/jetstream/memory/buffer.hh`, `src/memory/buffer.cc` |
| Per-device buffer backends | `src/memory/buffer_backend.hh` (interface), `buffer_cpu.cc`, `buffer_cuda.cc`, `buffer_vulkan.cc`, `buffer_metal.cc` |
| Device-specific public buffer bits | `include/jetstream/memory/devices/<device>/buffer.hh` |
| Dtypes, `Residency`, `DataTypeSize`, `IsDataTypeComplex`, `NameToDataType` | `include/jetstream/memory/types.hh`, `src/memory/types.cc` |
| Attributes (`ReadAttribute`, derived attributes) | `include/jetstream/memory/attributes.hh` |
| Signal axes (`ResolveSignalAxes`, `SignalAxes`) | `include/jetstream/memory/axis.hh` |
| Checked arithmetic | `include/jetstream/tools/numeric.hh` (`CheckedAdd`, `CheckedMultiply`), `include/jetstream/memory/macros.hh` (`CheckedPageAlignedSize`) |
| Tests | `tests/core/memory/` |

## Shape

### Allocate once, in `create()`

```cpp
JST_CHECK(output.create(input.device(), input.dtype(), outputShape));
JST_CHECK(output.propagateAttributes(input));
```

### A constant table a GPU kernel reads

Fill it on the CPU, then copy it once into a `Shared` tensor. This is the precedent in `src/domains/core/duplicate`:

```cpp
Tensor shapeCpu;
JST_CHECK(shapeCpu.create(DeviceType::CPU, DataType::U64, metadataShape));
// fill shapeCpu.data<U64>()

Buffer::Config metadataConfig{};
metadataConfig.residency = Residency::Shared;
JST_CHECK(shapeTensor.create(device(), DataType::U64, metadataShape, metadataConfig));
JST_CHECK(shapeTensor.copyFrom(shapeCpu));
```

### What `copyFrom` actually does

`Tensor::copyFrom(source, context)` maps the destination onto the **source's** device and copies there:

| Source | Destination | What happens |
|---|---|---|
| CPU tensor | GPU tensor with `Shared` or `Host` residency | A synchronous host `memmove` into the CPU view. `context` is ignored |
| CPU tensor | GPU tensor with `Device` residency | Fails on discrete GPUs ("Source tensor device is not supported."), because there is no CPU view |
| GPU tensor | tensor on the same GPU | A device copy queued on `context` (the CUDA stream or Vulkan command buffer), if one is given |

So a host-to-device copy is never asynchronous. That is why host data reaches a device only once, in `create()`.

### Data that changes while running

There is no host upload in `computeSubmit`. Per-frame values come from:
- **inputs**, which already live on the device;
- **scalars**, passed with the kernel launch;
- **work in the kernel**, which computes the rest.

`phase_correction` computes its phase in the kernel from scalars instead of uploading a table.

A hand-written CUDA backend may copy between two tensors on the same device on its stream, as the CUDA `duplicate` does (`staging.copyFrom(input, stream)`). A Samurai port uses a kernel for that.

### Streamed every cycle from the CPU (CPU-side producers only)

A CPU module whose GPU consumer reads data written by the CPU every cycle allocates its output with `Residency::Host`, and the GPU reads it over the bus:

```cpp
JST_CHECK(stream.create(DeviceType::CUDA, DataType::CF32, {2048}, {.residency = Residency::Host}));
```

## Names

| Thing | Form | Example |
|---|---|---|
| Host-side staging tensor | `<thing>Cpu` | `shapeCpu`, `offsetsCpu` |
| Device tensor | `<thing>Tensor`, or the role name | `shapeTensor`, `staging`, `output` |
| Buffer config local | `<role>Config` | `metadataConfig`, `tableConfig` |
| Buffer backend files | `buffer_<device>.cc` | `buffer_vulkan.cc` |

## Rules

- **Residency picks the place:**
  - `Device` (default): the GPU only;
  - `Shared`: the CPU writes rarely and the GPU reads every frame (tables);
  - `Host`: the CPU touches it every frame.

  Residency is a request, so check `buffer().location()` when you need to know what you got.
- **Host data reaches a device once.** Constant tables are built on a CPU tensor and copied into a `Shared` tensor with `copyFrom` in `create()`. This is the only upload path. `detail::CopyTensorToDevice` is an internal of memory, not a module API.
- **No host copies and no synchronization in compute.** Never call a device copy API directly (`cudaMemcpy`, `vkCmdCopyBuffer` in a module). Same-device copies in a hand-written GPU backend use `copyFrom(source, stream)`.
- **Never write through `hostData()`.** Do not `const_cast` `buffer().hostData()` to write into a GPU tensor, and do not read `hostData()` of a tensor that lives on another device. Go through `copyFrom` in `create()`, or a kernel.
- **Allocate in `create()`, reuse every cycle.** Never allocate in `computeSubmit`.
- **Respect strides.** Check `contiguous()` before walking `data<T>()`, or use `at<T>()`.
- **Attributes are registered in `create()`.** Use `propagateAttributes()` and `setDerivedAttribute()`, never `setAttribute()` during compute. A derived attribute may return a new value every frame. That is how control data travels between modules (see "Control data between modules" in the `module` skill).
- **Reuse the type helpers.** `DataTypeSize`, `IsDataTypeComplex`, `NameToDataType` and the checked-arithmetic helpers already exist. Do not re-implement them anywhere, including in another subsystem's `types.hh`.
- **A new device** adds `buffer_<device>.cc` implementing the `buffer_backend.hh` interface, plus its row in the device mapping matrix in `docs/tensors.md`.

## Mistakes already made

| Done | Do instead |
|---|---|
| Samurai ports uploaded with `cudaMemcpy`, with `detail::CopyTensorToDevice`, and with `Shared` + `copyFrom` | `Shared` + `copyFrom` in `create()` only |
| `rrc_filter` refreshed coefficients with `cudaMemcpyAsync` during compute | Coefficients as a constant table, or computed in the kernel |
| `phase_correction` uploaded a phase per frame | The phase computed in the kernel from scalars |
| Two modules wrote into GPU tensors through `const_cast<void*>(buffer().hostData())`, and a third read `hostData()` of cross-device inputs | `copyFrom` in `create()`, or a kernel |
| `signal_view` chose `Shared` or `Host` by `DeviceType` | One residency choice that is right on every device |
| Samurai `types.hh` re-implemented `DataTypeSize`, `IsDataTypeComplex`, `NameToDataType` | Include `memory/types.hh` |

## Checklist

- [ ] Tensors allocated in `create()` with the right residency.
- [ ] Host data reaches the device only as `Shared` tables in `create()`. Per-frame values come from inputs, scalars and kernels.
- [ ] No device copy API, no synchronization, no `const_cast` writes through `hostData()`, no `DeviceType` branch around memory.
- [ ] Existing type and arithmetic helpers reused.
