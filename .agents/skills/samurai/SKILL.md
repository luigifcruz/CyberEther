---
name: samurai
description: >-
  Change the Samurai kernel compiler itself (src/samurai, include/jetstream/samurai.hh), the
  S-expression to IR to PTX/SPIR-V/MSL pipeline. Covers the stages and their files, adding a language form
  or intrinsic to all backends, error handling as Result, naming inside detail::samurai, shared SPIR-V
  constants, helper reuse, the availability flag, and compiler tests. Load when the compiler, not a
  module port, changes; ports use the module skill.
---

# Samurai (compiler)

Samurai compiles one small S-expression kernel language to PTX (CUDA), SPIR-V (Vulkan), and MSL (Metal). Modules hand it source plus specs, and get back an `Artifact` that the runtime context loads. This is low-level code. Comments that explain the lowering are welcome here.

## Where it lives

| Stage | File | Entry point |
|---|---|---|
| Public API and cache | `include/jetstream/samurai.hh`, `src/samurai/samurai.cc` | `Samurai::Compile(source, specs, options, artifact)` |
| Reader | `src/samurai/sexpr.{hh,cc}` | `ParseSExprs(source, forms, diagnostic)` |
| Frontend (forms to IR, specs applied) | `src/samurai/frontend.{hh,cc}`, `ir.hh`, `types.hh` | `CompileToIR(source, specs, optimize, ir, diagnostic)` |
| Optimizer | `src/samurai/optimizer.{hh,cc}` | `OptimizeIR(ir)`, `ContractMulAdds(ir)`, `ScheduleReads(ir)` |
| Dispatch fusion | `src/samurai/fusion.{hh,cc}` | `PrepareFusion(ir, options)`, `CompileFusion(fusion, artifact)` |
| Legalizer | `src/samurai/legalize.{hh,cc}` | `LegalizeIR(ir, caps, changed)` |
| Backend interface | `src/samurai/backend.{hh,cc}` | `LowerIR(ir, options, artifact)`, `Backend::caps(options)`, `Backend::lower(ir, options, artifact)` |
| PTX backend | `src/samurai/ptx/`: `backend`, `context`, `analysis`, `lower_arith`, `lower_control`, `lower_memory`, `lower_intrinsics`, `lower_warp` | |
| SPIR-V backend | `src/samurai/spirv/backend.{hh,cc}`, named constants in `src/samurai/spirv/constants.hh` | |
| MSL backend | `src/samurai/msl/backend.{hh,cc}` | |
| Runtime loading | `src/runtime/samurai/context.cc` | `SamuraiRuntimeContext<D>` (see the `runtime` skill) |
| meson | `src/samurai/meson.build` sets `JETSTREAM_SAMURAI_AVAILABLE` when CUDA, Vulkan, or Metal is available | |
| Tests | `tests/core/samurai/compiler.cc`, `tests/core/samurai/fusion.cc`, `src/domains/core/samurai/module_tests.cc` | |

Everything private is in `namespace Jetstream::detail::samurai`, with `::Ptx`, `::Spirv`, and `::Msl` for the backends. The lowercase `samurai` namespace stays as it is.

## Shape

A backend is one `final` class per target behind the shared interface:

```cpp
#ifndef JETSTREAM_SAMURAI_BACKEND_HH
#define JETSTREAM_SAMURAI_BACKEND_HH

#include "jetstream/samurai.hh"
#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

struct TargetCaps {
    bool nativeDp4a = false;
    bool nativePrmt = false;
    bool nativeHypot = false;
    bool nativeFrexp = false;
    bool nativeMulAdd = false;
    bool scheduleReads = false;
};

class Backend {
 public:
    virtual ~Backend() = default;

    virtual TargetCaps caps(const Samurai::Options&) const {
        return {};
    }

    virtual Result lower(const KernelIR& ir,
                         const Samurai::Options& options,
                         Samurai::Artifact& artifact) = 0;
};

Result LowerIR(KernelIR& ir, const Samurai::Options& options, Samurai::Artifact& artifact);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_BACKEND_HH
```

```cpp
namespace Jetstream::detail::samurai::Ptx {

class Backend final : public samurai::Backend {
 public:
    TargetCaps caps(const Samurai::Options& options) const override;
    Result lower(const KernelIR& ir,
                 const Samurai::Options& options,
                 Samurai::Artifact& artifact) override;
};

}  // namespace Jetstream::detail::samurai::Ptx
```

Compilation stages return `Result` and write their outputs through references. The frontend takes the caller's `optimize` setting.

```cpp
Result ParseSExprs(const std::string& source, std::vector<SExpr>& forms, Samurai::Diagnostic& diagnostic);
Result CompileToIR(const std::string& source,
                   const Samurai::SpecMap& specs,
                   bool optimize,
                   KernelIR& ir,
                   Samurai::Diagnostic& diagnostic);
Result OptimizeIR(KernelIR& ir);
Result ContractMulAdds(KernelIR& ir);
Result ScheduleReads(KernelIR& ir);
```

### Half arithmetic

Loads from `F16` buffers, pointers, and arrays and the form `(cast F16 x)` produce half values. Two half operands give a half result. A mixed operation with `F32` or `F64` uses the wider type, and a mixed integer and half operation uses `F32`. Cast an operand to `F32` before an operation to retain single precision. Local values, local arrays, and helper signatures support `F16`. Keep kernel scalar parameters in the existing ABI. Complex `CF16` loads still widen to `CF32`.

The shared optimizer pairs independent scalar half additions, subtractions, and multiplications into `F16x2` when their inputs are available before either result is used. Keep pairs within straight-line code, preserve memory order, and keep half rounding between operations. The legalizer computes division, square root, rounding, minimum, and maximum in `F32` and narrows the result. The SPIR-V backend decorates narrowing conversions with `NoContraction` to preserve rounding when a later use widens the result. Test this on both Mesa and NVIDIA Vulkan.

### Packed half arithmetic

Use `(pack-f16x2 lo hi)` to round two numbers to half precision and put the first in the low 16 bits of a `U32`. The form `(unpack-f16x2 word)` returns a tuple of two `F32` values in the same order. The forms `f16x2-add`, `f16x2-sub`, `f16x2-mul`, and `f16x2-mul-add` take only packed `U32` words. The two lanes are independent.

Keep the bitcasts and lane conversions in the frontend. All three targets share `IRType::F16x2` and the existing `Add`, `Sub`, `Mul`, and `MulAdd` operations. Only an explicit packed multiply-add emits `MulAdd` for a pair. The PTX backend uses one 32-bit register per pair and requires SM 53 or newer for arithmetic. The Metal backend uses `half2`.

The Vulkan runtime selects `preserveFloat16Denorms` from the cached device property. When enabled, the SPIR-V backend requests denormal preservation for both half arithmetic and conversions that narrow to half. Half arithmetic requires `shaderFloat16` and round-to-nearest-even support. It needs no 16-bit buffer access for packed words. Keep denormal handling in the cache key and fusion compatibility check. Drivers without preservation can flush subnormals to zero, and Vulkan multiply-add can round twice. Run the core and module `[f16]` and `[f16x2]` tests, the core `[cf16]` tests, and the Samurai block examples.

### Subgroup arithmetic

The unary forms `subgroup-add`, `subgroup-min`, `subgroup-max`, `subgroup-inclusive-add`, and `subgroup-exclusive-add` preserve the scalar type (I32, U32, I64, U64, F32, or F64). Reductions broadcast to all active lanes. Prefix sums follow subgroup lane order and skip inactive lanes. The exclusive sum starts at zero.

Keep these operations inside their original control flow. Their results depend on which lanes participate, so they must stay out of speculative optimization and dispatch fusion. On SM 80 and newer, PTX uses the current warp mask with `redux.sync` for I32 and U32 reductions. The shuffle fallback and scans must keep every participating lane at each shuffle. The SPIR-V backend emits subgroup arithmetic instructions. Include new extended-type opcodes in the Vulkan runtime check.

Metal uses native SIMD-group arithmetic for I32 and U32. For F32, use native arithmetic only when all 32 lanes participate. In partial or sparse groups, use `simd_ballot(true)` to identify active lanes and `simd_shuffle` to read their values in lane order. Metal shuffles 64-bit values as pairs of words.

Run the core `[subgroup]` cases for lowering and GPU parity on full, partial, and sparse groups. Keep the Samurai block reference and syntax highlighter in sync with the supported forms.

### Multiply-add contraction

Standalone and fused kernels share `LowerIR`. Keep `ContractMulAdds` after legalization and the last optimization pass so it counts uses in the final kernel. It runs only when `options.optimize` and `caps.nativeMulAdd` are both true. The PTX and SPIR-V backends enable this capability. The MSL backend leaves it disabled.

The pass replaces a scalar F32 or F64 product and its sole use in an addition with the internal `OpCode::MulAdd`. The product may appear on either side of the addition. Keep reused products and subtractions separate. Never contract across a branch, loop, or barrier.

The PTX backend emits `fma.rn` and the SPIR-V backend emits `GLSL.std.450 Fma`. For the remaining floating-point additions, subtractions, and multiplications, keep explicit `.rn` rounding in PTX and `NoContraction` in SPIR-V. Vulkan drivers can still round `Fma` twice.

### Read scheduling

Run `ScheduleReads` in `LowerIR` after `ContractMulAdds` when `options.optimize` and `caps.scheduleReads` are both true. Only the PTX backend enables this capability.

The pass exposes independent global buffer reads (and ready constant or `U64` address additions) ahead of straight-line `Sqrt`, `Hypot`, and floating-point `Div` operations within a 32-word read budget and a 512-instruction lookahead. It preserves global load order and stops at any store, atomic, barrier, control-flow edge, warp or subgroup operation, pointer or shared memory access, streaming load, local store, or dependent read.

## Names

| Thing | Form | Example |
|---|---|---|
| Backend classes | Name inside its namespace, never repeated | `Ptx::Backend`, `Ptx::Context`, `Spirv::Backend`, `Spirv::Emitter`, `Msl::Backend` |
| Stage functions | PascalCase verbs | `ParseSExprs`, `CompileToIR`, `OptimizeIR`, `LegalizeIR` |
| PTX lowering files | `lower_<category>.cc` | `lower_warp.cc` |
| Include guards | `JETSTREAM_SAMURAI_<PATH>_HH`, no `SRC_` | `JETSTREAM_SAMURAI_PTX_CONTEXT_HH` |
| Log tag | `[SAMURAI]` | `JST_ERROR("[SAMURAI] Unclosed '(' at {}.", location);` |
| SPIR-V opcodes, decorations, capabilities | Named constants in `src/samurai/spirv/constants.hh`, never raw numbers | `OpEntryPoint`, `MagicNumber` |

## Rules

- **Errors are `Result`, never exceptions.** A malformed kernel logs one `[SAMURAI]` line with the source location and returns `Result::ERROR` up through `Samurai::Compile`. `throw std::runtime_error` is not used anywhere.
- **Every language feature is accounted for on all targets.** A new form or intrinsic lands in:
  1. the frontend;
  2. the IR;
  3. the optimizer, when it folds;
  4. the legalizer (`src/samurai/legalize.{hh,cc}`), when a target lacks it natively;
  5. PTX lowering, in the matching `lower_*.cc` (when native on PTX);
  6. SPIR-V lowering (when native on SPIR-V);
  7. MSL lowering (when native on MSL);
  8. a test covering all targets (compiling cleanly where supported, or asserting `Result::ERROR` where a target rejects it).

  An unsupported language form is rejected in the frontend with a clear `[SAMURAI]` error; target-specific IR or instruction limitations (such as 64-bit `atomic-add` on MSL) are rejected with a clear `[SAMURAI]` error during lowering, while runtime-unsupported features and device limits (such as pointer-memory kernels or workgroup limits on Metal) are checked when loading or scheduling in the runtime context.
- **Format with fmt.** Use `jst::fmt::format`, never `snprintf`. Streams are fine where the sibling file already builds text with them (`Ptx::Context`).
- **No device API in the compiler.** It produces text or words. Loading, linking and launching belong to `SamuraiRuntimeContext<D>`.
- **One home for SPIR-V constants.** `src/samurai/spirv/constants.hh` holds the opcodes and magic numbers. Both the SPIR-V backend and the runtime code that reads SPIR-V include it.
- **Reuse the memory helpers.** `types.hh` calls `IsDataTypeComplex` and `NameToDataType` from `jetstream/memory/types.hh` (and `ir.hh` provides `IRTypeSize`/`IRTypeAlign`). Never re-implement them.
- **Availability.** Everything Samurai, from the compiler to the context and the ports, compiles only under `JETSTREAM_SAMURAI_AVAILABLE`.
- **Cache keys** include the source, every spec and every option that changes the output.
- **Line length and comments** are not reviewed here.

## Tests

Compiler tests live in `tests/core/samurai/compiler.cc`, tagged `[core][samurai][<topic>]`. Kernels used by tests are `k`-named raw strings (`kScaleKernel`). Cover every new form for PTX, SPIR-V, and MSL. When a device is available and the runtime supports the kernel, run it and compare against a CPU reference (or assert `Result::ERROR` where a runtime rejects it). When a device is not available, skip at run time (see the `testing` skill).

For contraction changes, run `[mul-add]` in both the Samurai core and module test binaries. The compiler tests check generated instructions with optimization on and off. The module test checks rounding on supported devices. Its `gid.x` index requires `shaderInt64` on Vulkan.

## Mistakes already made

| Done | Do instead |
|---|---|
| 85 `throw std::runtime_error` sites (61 in `frontend.cc`) | Return `Result`, log `[SAMURAI]` |
| `snprintf` in `ptx/context.cc` | `jst::fmt::format` |
| `Ptx::PtxContext`, `Ptx::PtxBackend`, `Spirv::SpirvBackend`, `Spirv::SpirvEmitter` | `Ptx::Context`, `Ptx::Backend`, `Spirv::Backend`, `Spirv::Emitter` |
| Guards `JETSTREAM_SRC_SAMURAI_*` | `JETSTREAM_SAMURAI_*` |
| The runtime parsed SPIR-V with raw opcode numbers, while `spirv/backend.cc` names them in its own anonymous namespace | `src/samurai/spirv/constants.hh`, shared by both |
| `types.hh` re-implemented `DataTypeSize`, `IsDataTypeComplex`, `NameToDataType` | Call the `jetstream/memory/types.hh` functions |
| No availability flag for Samurai | `JETSTREAM_SAMURAI_AVAILABLE` |
| Tests tagged `[samurai][compiler]` | `[core][samurai][compiler]` |

## Checklist

- [ ] Every stage returns `Result`, with no `throw`.
- [ ] The new form works on PTX, SPIR-V, and MSL, or is rejected with a clear `[SAMURAI]` error.
- [ ] No namespace repeated in class names, and guards have no `SRC_`.
- [ ] No raw SPIR-V numbers, no `snprintf`, no re-implemented type helpers.
- [ ] Built only under `JETSTREAM_SAMURAI_AVAILABLE`.
- [ ] Compiler tests for all targets, tagged `[core][samurai]`.
