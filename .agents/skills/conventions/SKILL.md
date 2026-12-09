---
name: conventions
description: >-
  House style for all C++ in CyberEther (include/, src/, tests/), and the rules every task follows.
  Covers precedence between skills and existing code, file and type naming, the nested Config + Impl
  class shape, include guards and order, Result and JST_CHECK, log tags, fmt, named constants,
  project types, locals, braces, comments, meson lists, and what never to run or commit. Load before
  writing or changing any C++ file; every other skill assumes it.
---

# Conventions

The repository is consistent, and consistency matters more than local taste. Before you write a file, open the closest sibling that already does the same job and copy its shape, names, and spacing.

**Precedence.** An explicit rule or Mistakes row in a skill beats existing code. Some existing files break a rule (Fold's `validate()` has no blank line before its final return); do not copy those. Where a skill says nothing, the closest sibling on `origin/main` wins. Report any disagreement you notice.

Skills describe the code, so they go stale when the code changes. If a skill rule no longer matches the code, or your change makes a rule wrong, finish the task and then tell the user which skill file and rule need updating. Do not silently work around the rule.

**Every task, whatever the skill:**
- **Never launch the application** to verify. The user checks the UI and the rendering.
- **Never run the wasm build** unless asked.
- **Never commit** unless asked. Propose a Conventional Commits message instead, such as `style(visualization): align eye diagram with house conventions`.

## Where it lives

| What | Path |
|---|---|
| Public headers | `include/jetstream/...` |
| Private code | `src/...`, mirroring the public path |
| Project types (`F32`, `U64`, `CF32`, `Extent2D`, `Result`, `DeviceType`) | `include/jetstream/types.hh`, `include/jetstream/memory/types.hh` |
| Logging (`JST_ERROR`, `JST_WARN`, `JST_INFO`, `JST_DEBUG`, `JST_TRACE`) | `include/jetstream/logger.hh` |
| `JST_CHECK` and friends | `include/jetstream/macros.hh` |
| Long-form contracts | `docs/module-contract.md`, `docs/tensors.md`, `docs/architecture.md`, `docs/contributing.md` |

## Shape

Every type that has settings uses one shape: a public class with a nested `Config` struct. If it has state, the state sits behind a nested `Impl`. Free-standing helper structs and loose setter functions are not used.

```cpp
#ifndef JETSTREAM_RENDER_BASE_BUFFER_HH
#define JETSTREAM_RENDER_BASE_BUFFER_HH

#include <memory>

#include "jetstream/types.hh"
#include "jetstream/render/base/implementations.hh"

namespace Jetstream::Render {

class JETSTREAM_API Buffer : public WindowAttachment {
 public:
    static constexpr U64 UploadAlignment = 4;

    enum class Target : U16 {
        VERTEX  = 1 << 0,
        STORAGE = 1 << 2,
    };

    struct Config {
        U64 size;
        Target target;
        U64 elementByteSize;
        void* buffer = nullptr;
        bool enableZeroCopy = false;
    };

    explicit Buffer(const Config& config);
    virtual ~Buffer() = default;

    const Config& getConfig() const {
        return config;
    }

    template<DeviceType D>
    static std::shared_ptr<Buffer> Factory(const Config& config) {
        return std::make_shared<BufferImp<D>>(config);
    }

 protected:
    Config config;
};

}  // namespace Jetstream::Render

#endif  // JETSTREAM_RENDER_BASE_BUFFER_HH
```

The same shape repeats across the codebase:
- modules: `struct Fold : public Module::Config` plus `FoldImpl`;
- blocks: `struct Fold : public Block::Config` plus `FoldImpl`;
- Sakura: `struct Button : public Component { struct Config; struct Impl; }`;
- compositor views: `struct DocsView { struct Config; void update(Config); }`;
- viewports: `Viewport::Config` plus `Adapter<D>`.

Access labels are indented by one space (` public:`, ` protected:`, ` private:`). Members go in this order:
1. public API;
2. `protected` fields that subclasses read;
3. `private` state.

## Names

| Thing | Form | Example |
|---|---|---|
| Files | `snake_case.hh` / `.cc` | `module_impl_native_cuda.cc`, `scroll_area.hh` |
| Types, enums, nested structs | PascalCase | `FoldImpl`, `Buffer::Config`, `Residency::Shared` |
| Enum values | follow the enum's siblings: UPPER for flags and states, PascalCase elsewhere | `Taint::STATELESS`, `DeviceType::CUDA`, `PopupPlacement::Below` |
| Methods, fields, locals | camelCase | `computeSubmit`, `validatedOutputSizeBytes`, `inputTensor` |
| Free and public static functions | PascalCase | `Registry::BuildModule`, `ResolveSignalAxes`, `DataTypeSize`, `ExecuteOnce` |
| Private static helpers | camelCase where the sibling does it | `NativeCudaRuntime::getRuntimeContext` |
| File-local constants | `k` prefix, in an anonymous namespace | `kThreadsPerBlock`, `kMultiplyKernelName` |
| Private class constants | `k` prefix, `static constexpr` | `Headless<DeviceType::Vulkan>::kImageCount` |
| Public class constants | PascalCase `static constexpr` | `Buffer::UploadAlignment`, `DocsView::PaneId` |
| Namespaces | PascalCase | `Jetstream::Modules`, `Jetstream::Blocks`, `Jetstream::Render`, `Jetstream::Sakura` |
| Macros | `JST_` prefix | `JST_CHECK`, `JST_REGISTER_MODULE` |
| Members | plain camelCase, no `m_`, no trailing `_` | `config`, `stream`, `eventMap` |
| Member that backs an accessor of the same name | leading `_` | `_isAvailable`, `_currentDrawableIndex` |
| Private implementation | `struct Impl;` plus `std::unique_ptr<Impl> impl;` (`pimpl` in runtime contexts and `Samurai`, copy the sibling) | |

A class name never repeats its namespace. Write `Ptx::Context`, not `Ptx::PtxContext`.

Locals and members use the words the siblings use, written out in full:
- `name`, `module`, `result`, `config`, `input`, `output`, `inputTensor`, `filterBuffer`;
- never `modName`, `res`, `sig`, `tmp`, `kN`, `kLen`, `filtBuf`, `outBuf`.

`cfg` is banned in domain module and block code and in tests. Elsewhere it is common (render code uses `window->build(member, cfg)`), so match the file.

### Include guards

`JETSTREAM_` + the path under `include/jetstream/` or `src/`, uppercased, with `_HH` at the end. Never add `SRC_`. A few folders shorten the path, so copy the guard form of a sibling in the same folder:

| Folder | Guard |
|---|---|
| `include/jetstream/domains/dsp/fold/module.hh` | `JETSTREAM_DOMAINS_DSP_FOLD_MODULE_HH` |
| `src/domains/dsp/fold/module_impl.hh` | `JETSTREAM_DOMAINS_DSP_FOLD_MODULE_IMPL_HH` |
| `include/jetstream/render/devices/vulkan/buffer.hh` | `JETSTREAM_RENDER_VULKAN_BUFFER_HH` |
| `include/jetstream/render/sakura/components/button.hh` | `JETSTREAM_RENDER_SAKURA_BUTTON_HH` |
| `src/compositor/default/actions/maps.hh` | `JETSTREAM_COMPOSITOR_IMPL_DEFAULT_ACTIONS_MAPS_HH` |

In new files, the `#endif` carries the guard as a comment: `#endif  // JETSTREAM_..._HH`. Some older headers (render base classes, viewport platforms) have a bare `#endif`; leave those as they are.

### Includes

Use groups separated by one blank line, in the order of the closest sibling in the same folder. Main has several orders, so never assume one:
- a `.cc` with its own header starts with that header (`#include "module_impl.hh"` in `module_impl.cc`);
- backend files end with the local `"module_impl.hh"`, and order the standard library and `<jetstream/...>` groups either way, like their siblings;
- compositor files put local `"..."` first, then `"jetstream/..."`, then the standard library.

Do not reorder an existing file.

### Log tags

Every `JST_ERROR`/`JST_WARN` starts with an uppercase bracketed tag naming the subsystem, followed by one sentence that ends with a period. Quote names with `'{}'`.

| Where | Tag |
|---|---|
| Shared module code (`module_impl.cc`) | `[MODULE_<TYPE>]` |
| Module backend file | `[MODULE_<TYPE>_<FILE SUFFIX>]`: `module_impl_native_cpu.cc` gives `[MODULE_FOLD_NATIVE_CPU]`, and `module_impl_samurai.cc` gives `[MODULE_FOLD_SAMURAI]` |
| Block | `[BLOCK_<TYPE>]` |
| Runtime and runtime context | `[RUNTIME_IMPL_NATIVE_<DEVICE>]`, `[RUNTIME_CONTEXT_NATIVE_<DEVICE>]`, `[RUNTIME_CONTEXT_SAMURAI]` |
| Backend and render device code | `[VULKAN]`, `[CUDA]`, `[METAL]` |
| Core | `[FLOWGRAPH]`, `[REGISTRY]`, `[MODULE]`, `[BLOCK]`, `[SAMURAI]` |

`<TYPE>` is the registered type uppercased: `fold` becomes `FOLD`, and `phase_correction` becomes `PHASE_CORRECTION`.

## Rules

- **Errors are `Result`.** Return `Result::ERROR`, propagate with `JST_CHECK(...)`, and log once at the place that knows why. Never `throw` for control flow. Precedent: `src/domains/dsp/fold/module_impl.cc`.
- **Name a cause only when the code proved it.** A message that states a cause (unsupported, in use, not connected, out of range) must be reachable only from that cause.
  - Check every return value and output handle of an external call. Treat a success code with a null handle as a failure.
  - Keep a failed query apart from an empty or negative answer. A query that errored is "Failed to query X: {library text}", never "X is not supported".
  - When the failing check can also be reached through an earlier failure, or the library hides the reason, give a generic message with the library's own error text or code, such as `"Failed to open device '{}': {}"`.
  - Unknown quantities stay unknown. A gap of unknown length is one gap with unknown length, never an invented count.
- **Blank line before the final `return Result::...;`.** A function with more than one statement ends with an empty line, then its final `return Result::SUCCESS;` (or other `Result`). This holds even where a sibling lacks it. Value-returning helpers in Sakura and the compositor follow their siblings.

  ```cpp
  Result FoldImpl::define() {
      JST_CHECK(defineTaint(Module::Taint::STATELESS));

      JST_CHECK(defineInterfaceInput("buffer"));
      JST_CHECK(defineInterfaceOutput("buffer"));

      return Result::SUCCESS;
  }
  ```
- **fmt, never `snprintf`.** Build strings with `jst::fmt::format` and `jst::fmt::join`. Precedent: `MakeU64ArrayLiteral` in `src/domains/core/multiply/module_impl_native_cuda.cc`.
- **Named constants.** Every number with a meaning gets a name: a `k` constant in an anonymous namespace, or a `static constexpr` member when callers need it. This covers spec values, protocol opcodes and limits such as a roll-off, a SPIR-V opcode, or a grid limit. `0`, `1`, `2` for indexing and halving are fine.
- **Braces always.** Every `if`, `for` and `while` body has braces, even a single statement.
- **One argument per line once a call wraps.** Align continuation lines under the first argument.
- **Project types.** Use `F32`, `F64`, `U64`, `I32`, `CF32`, `Extent2D<T>`, `Shape` in host code, never `float`, `double`, `int`, `unsigned`, `uint64_t` or `std::complex<float>`. Counts and indices are `U64`. `std::size_t` appears only where an STL or C API demands it. Kernel source strings are the exception.
- **Do not add comments.** New domain, block, module, compositor and Sakura code gets no explanatory comments. Some existing files have them (Fold's `// Build output shape.`); that is not a licence to add more. The exceptions are:
  - the closing comments for namespaces and include guards;
  - runtimes, which use short section comments (`// Create stream.`);
  - very low-level code such as the Samurai compiler, which may explain itself.
- **Reuse before writing.** Grep for an existing helper before adding one, for example:
  - data types: `DataTypeSize`, `IsDataTypeComplex`, `NameToDataType`;
  - arithmetic: `detail::CheckedAdd`, `detail::CheckedMultiply` (`tools/numeric.hh`), `detail::CheckedPageAlignedSize` (`memory/macros.hh`);
  - signal metadata: `ResolveSignalAxes`, `ReadAttribute`;
  - Vulkan queue operations: the helpers in `backend/devices/vulkan/helpers.hh` (`ExecuteOnce`, `SubmitOnce`);
  - text: `Jetstream::Text::*`.

  A copy of an existing helper is a defect even if it is correct.
- **One way to do a thing.** When the codebase already has a way to upload a buffer, read an input, assemble kernel source, or reach a backend resource, use it. Do not add a second accessor, a second upload path or a second naming scheme next to the first.
- **Line length is not enforced.** Wrap where the sibling wraps.

### meson

Sources are listed in `files([...])`. A single conditional source stays on one line, like its siblings:

```meson
src_lst += files([
    'block_impl.cc',
    'module_impl.cc',
    'module_impl_native_cpu.cc',
    'module_benchmarks.cc',
])

if cfg_lst.get('JETSTREAM_BACKEND_CUDA_AVAILABLE', false)
    src_lst += files(['module_impl_native_cuda.cc'])
endif

module_test_lst += files(['module_tests.cc', 'block_tests.cc'])
```

An optional feature sets an availability flag in `cfg_lst` (`JETSTREAM_<FEATURE>_AVAILABLE`), as Superluminal and every backend do. Code checks that flag. It never checks for a header, a compiler define, or the OS directly.

- Samurai sets `JETSTREAM_SAMURAI_AVAILABLE` in `src/samurai/meson.build`.
- A module with an optional dependency sets `JETSTREAM_MODULE_<NAME>_AVAILABLE` behind its loader flag (see `src/domains/io/audio/meson.build` and the `module` skill).

## Mistakes already made

| Done | Do instead |
|---|---|
| Samurai compiler threw `std::runtime_error` at 85 sites | Return `Result`, log with `[SAMURAI]` |
| 79 of 110 Samurai-port functions had no blank line before the final return | Blank line before `return Result::SUCCESS;` |
| `snprintf` in the PTX context | `jst::fmt::format` |
| SPIR-V parsed with raw opcode numbers while `spirv/backend.cc` names them | One shared `src/samurai/spirv/constants.hh`, used by both |
| `rollOff = 0.35f` and a five-line comment about the sample rate in a block | `constexpr F32 kRollOff = 0.35f;`, no comment |
| `types.hh` re-implemented `DataTypeSize`, `IsDataTypeComplex`, `NameToDataType` | Call the existing functions |
| `modName`, `res` in a runtime where the sibling says `name`, `result` | Sibling names |
| `cfg`, `res`, `sig`, `kN`, `kLen`, `kOff` in tests, and members `filtBuf`, `outBuf`, `hdrMeta` | `config`, `output`, `signal`, `kTapCount`, `kFrameSize`, `kFrameOffset`, and full-word members |
| Hundreds of `std::size_t` and many `int`/`double` in new modules | `U64`, `I32`, `F64` |
| `numTaps`, `numChannels` config fields | `tapCount`, `channelCount` (as `inputCount`), no `num` prefix exists |
| `Ptx::PtxContext`, `Ptx::PtxBackend`, `Spirv::SpirvEmitter` | `Ptx::Context`, `Ptx::Backend`, `Spirv::Emitter` |
| Guards starting with `JETSTREAM_SRC_` | `JETSTREAM_SAMURAI_PTX_CONTEXT_HH` |
| A one-line `.cc` entry split across three meson lines | `src_lst += files(['module_impl_samurai.cc'])` |
| Samurai had no availability flag, and blocks with an optional dependency gated on `jst_is_linux or jst_is_macos` | `JETSTREAM_SAMURAI_AVAILABLE`, `JETSTREAM_MODULE_<NAME>_AVAILABLE` |
| `for (...) sig.at(i) = hostSig[i];` with no braces | Braces |

## Checklist

- [ ] Opened the closest sibling and copied its shape, include order and spacing, except where a skill rule says otherwise.
- [ ] Names follow the table, with no namespace repeated in a class name and no abbreviated locals.
- [ ] Include guard follows the path, with no `SRC_`.
- [ ] Every error path logs with the right tag and returns `Result`.
- [ ] Blank line before every final `return Result::...;` in multi-statement functions.
- [ ] No `snprintf`, no magic numbers, no brace-less bodies, no `size_t`/`int`/`double` outside STL or C boundaries.
- [ ] No re-implemented helper and no second way of doing something that already has one.
- [ ] meson entries match the sibling form.
