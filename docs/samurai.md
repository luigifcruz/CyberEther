---
title: Samurai JIT Matrix
description: Feature, optimization, and backend lowering tracking matrix for CyberEther's Samurai DSP kernel compiler.
order: 360
category: Development
---

Samurai is CyberEther's zero-dependency, S-expression DSP kernel JIT compiler (`include/jetstream/samurai.hh`, `src/samurai/`). Kernels are specialized at runtime for concrete tensor shapes, strides, and `Jetstream::DataType` values, lowered to a target-agnostic SSA `KernelIR`, optimized, and emitted directly to GPU backends without external compiler libraries (`nvrtc`, `glslang`, `shaderc`, `LLVM`).

**Legend:** `✓` Ready · `◐` Partial · `★` Planned (high-impact) · `—` Not implemented

## 1. Types & Memory Model

| Feature / Lowering | IR | PTX (CUDA) | SPIR-V (Vulkan) | MSL (Metal) | WGSL (WebGPU) | Notes / Impact |
|---|---|---|---|---|---|---|
| `I8..I64` / `U8..U64` / `F32` / `F64` / `Bool` | ✓ | ✓ | ✓ | — | — | Full scalar integer & float coverage including SPIR-V 8-bit/16-bit storage |
| Complex (`CI8..CF64`) & `CF32x2` | ✓ | ✓ | ✓ | — | — | Scalarized in IR; `CF32` → `v2.f32` (64-bit), `CF32x2` → `v4.f32` (128-bit) |
| Packed SIMD (`U32x2`, `U32x4`, `F32x2`, `F32x4`) | ✓ | ✓ | ✓ | — | — | Vectorized global loads/stores + `.x`/`.y`/`.z`/`.w` lane extraction |
| `Buf` / `MutBuf` + Push Constants | ✓ | ✓ | ✓ | — | — | Read-only mutability enforced on `store` and `atomic-add` |
| `Ptr` / `MutPtr` (64-bit BDA) | ✓ | ✓ | ✓ | — | — | PTX `.u64` / SPIR-V `PhysicalStorageBuffer64` (RDMA scatter/gather) |
| `F16` / `BF16` / `CF16` / `F16x2` | ★ | — | — | — | — | 2× DRAM bandwidth & packed FP16x2 ALU for SDR / beamforming |
| Dynamic Shared Memory (`extern`) | ★ | — | — | — | — | Needed for >48 KB smem FFTs (`N >= 4096`) & runtime-sized tiles |

## 2. Language & Comptime Frontend

| Feature / Lowering | IR | PTX (CUDA) | SPIR-V (Vulkan) | MSL (Metal) | WGSL (WebGPU) | Notes / Impact |
|---|---|---|---|---|---|---|
| `(spec ...)` typed specialization | ✓ | ✓ | ✓ | ✓ | ✓ | Supports `bool`, `I64`, `U64`, `F64`, `DataType`, `std::vector<U64>` |
| `(unroll ...)` & `(when-const ...)` | ✓ | ✓ | ✓ | ✓ | ✓ | Full comptime loop unrolling & dead-branch elimination |
| Inline `(fn ...)` helpers | ✓ | ✓ | ✓ | ✓ | ✓ | Zero-overhead polymorphic inlining with direct SSA binding |
| `(local ...)` scalarized register arrays | ✓ | ✓ | ✓ | ✓ | ✓ | Comptime-indexed arrays lowered directly to registers (zero spill) |
| `(shared ...)` workgroup arrays | ✓ | ✓ | ✓ | ✓ | ✓ | Multi-D flattened 32-bit shared-memory indexing |
| `(for ...)` / `(if ...)` / `(when ...)` | ✓ | ✓ | ✓ | ✓ | ✓ | Structured control flow; `U32` counter narrowing when bounds fit |
| `(defmacro ...)` Lisp macros | ★ | — | — | — | — | Reusable butterfly / strided-index / tiled-GEMM code generators |

## 3. Mid-End IR Optimizer (`src/samurai/optimizer.cc`)

| Pass / Optimization | Status | Notes / Impact |
|---|---|---|
| Constant folding + width-aware `TruncateInt` | ✓ | Preserves intermediate integer widths & signedness |
| Strength reduction (`Mul`/`Div`/`Mod` by $2^k \to$ `Shl`/`Shr`/`BitAnd`) | ✓ | Eliminates integer multiplies & divisions in stride/index arithmetic |
| Div/Mod fusion (`x % d` $\to$ `x - (x / d) * d`) | ✓ | Cuts `div`+`rem` coordinate decodes from 2 hardware divisions to 1 |
| Range-guided `U64` $\to$ `U32` `Div`/`Mod` narrowing | ✓ | Path-sensitive `< bound` tracking lowers proven 32-bit `div.u64` $\to$ `div.u32` |
| `Select(cmp)` $\to$ `Min`/`Max` peephole | ✓ | Fast-math Viterbi ACS speedup (~10% on GB10) |
| Scoped CSE (commutative canonicalization) | ✓ | Deduplicates shared address and twiddle subexpressions |
| Loop-Invariant Code Motion (LICM) | ✓ | Hoists pure ops out of `While`; skips `Bool` to preserve `.pred` regs |
| Auto 8× leaf-`for` loop unrolling | ✓ | Unrolls small barrier-free `(for ...)` loops (+ remainder tail) for MLP |
| Dead Code Elimination (DCE) | ✓ | Fixed-point pruning of unused pure SSA values |
| Comptime `Div`/`Mod` $\to$ Magic Multiply | ★ | High impact for non-power-of-2 strided indexing (20–40 cycles $\to$ 3) |
| Mem2Reg / SSA Promotion for `for` loops | ★ | Eliminates `LocalVar` load/store traffic inside hot loops |
| FMA Fusion (`a * b + c` $\to$ `fma`) | ★ | Explicit `fma.rn.f32` for FFT butterflies, FIR, and beamformer |
| Flowgraph Kernel Fusion | ★ | Fuse adjacent Samurai blocks (`Window -> FFT -> Amplitude`) to cut DRAM 2–3× |

## 4. Math & DSP Intrinsics

| Feature / Lowering | IR | PTX (CUDA) | SPIR-V (Vulkan) | MSL (Metal) | WGSL (WebGPU) | Notes / Impact |
|---|---|---|---|---|---|---|
| `abs` / `hypot` / `sqrt` / `min` / `max` | ✓ | ✓ | ✓ | — | — | Supports `F32`, `F64`, `CF32`, `CF64`, integer `min`/`max` |
| `sin` / `cos` / `tanh` / `frexp` / `isfinite` / `rint` | ✓ | ✓ | ✓ | — | — | PTX `.approx.f32`, `testp.finite`, `cvt.rni`; SPIR-V `GLSL.std.450` |
| `popcount` / `prmt` / `dp4a` | ✓ | ✓ | ◐ | — | — | PTX native; SPIR-V portable fallback (add `OpSDot` next) |
| `fma` / `rsqrt` / `exp2` / `log2` / `log10` | ★ | — | — | — | — | Hardware `lg2.approx` / `ex2.approx` / `rsqrt.approx` for DSP |
| `atan2` / `floor` / `ceil` / `clamp` | ★ | — | — | — | — | Needed for FM demod, phase, resampling, and quantization |
| `brev` / `clz` (bit-reverse / count leading zeros) | ★ | — | — | — | — | Single-cycle PTX `brev.b32` for in-place Cooley-Tukey FFT |
| `sincos` paired intrinsic | ★ | — | — | — | — | Shared range reduction for FFT twiddles & NCOs |

## 5. Warp / Subgroup & Hardware Lowerings

| Feature / Lowering | IR | PTX (CUDA) | SPIR-V (Vulkan) | MSL (Metal) | WGSL (WebGPU) | Notes / Impact |
|---|---|---|---|---|---|---|
| `barrier` / `shfl` (idx) / `ballot` | ✓ | ✓ | ✓ | — | — | Full-warp collectives (Viterbi K=7 at 6.1 Gbps on GB10) |
| `load-streaming` (`.cs`) & `[base+imm]` folding | ✓ | ✓ | ◐ | — | — | PTX `ld.global.cs` + immediate offset folding; SPIR-V standard load |
| `atomic-add` (`I32`/`U32`/`I64`/`U64`/`F32`) | ✓ | ✓ | ◐ | — | — | PTX 32/64-bit int + `F32`; SPIR-V 32-bit int (add `SPV_EXT_shader_atomic_float_add`) |
| `shfl-xor` / `shfl-down` / `shfl-up` | ★ | — | — | — | — | Warp butterfly reductions & register-only small FFTs ($N \le 32$) |
| `SPV_KHR_integer_dot_product` (`OpSDot`) | ✓ | ✓ | ★ | — | — | Native Vulkan `dp4a` hardware speed (4–6× faster correlator) |
| `ld.global.nc` (read-only texture cache) | ★ | — | — | — | — | Auto-emit `.nc` for read-only `Buf` loads on NVIDIA GPUs |
| `cp.async` / Async Copy (`sm_80+`) | ★ | — | — | — | — | Double-buffered global $\to$ shared pipeline for large tiles / FFT |
| Tensor Cores (`mma.sync` / `cooperative_matrix`) | ★ | — | — | — | — | 10–20× throughput for Stelline beamformer & X-engine correlator |

## 6. Target Backends & Runtime Integration

| Target | Lowering Location | Runtime Integration | Status |
|---|---|---|---|
| **PTX (CUDA)** | `src/samurai/ptx/` (modular: `context`, `analysis`, `lower_{arith,memory,warp,intrinsics,control}`, `backend`) | `SamuraiRuntimeContext` → `NativeCudaRuntime` | ✓ Ready (`sm_80`..`sm_121`) |
| **SPIR-V (Vulkan)** | `src/samurai/spirv/backend.cc` | `SamuraiRuntimeContext` → `NativeVulkanRuntime` (direct `vkCreateShaderModule`, zero `glslang`) | ✓ Ready (Vulkan 1.2) |
| **MSL (Metal)** | Planned `src/samurai/msl/` | `[MTLDevice newLibraryWithSource:]` (OS-native JIT) | ★ Planned |
| **WGSL (WebGPU)** | Planned `src/samurai/wgsl/` | Browser / Dawn compute pipeline | ★ Planned |
| **CPU (SIMD JIT / AOT)** | Future `src/samurai/cpu/` (AsmJit UJIT, Cranelift, or AOT C++) | `NativeCpuRuntimeContext` | — Future |

## 7. Ported CyberEther Blocks (`CUDA` & `Vulkan` / `Native` / `samurai`)

Every ported block is a single backend-agnostic `module_impl_native_samurai.cc` inheriting `SamuraiRuntimeContext`, automatically compiled to PTX on CUDA and SPIR-V on Vulkan.

| Domain | Block | CUDA | Vulkan | Notes |
|---|---|---|---|---|
| **DSP** | `amplitude` | ✓ | ✓ | Contiguous & strided `F32`/`CF32`, subnormal & overflow-safe magnitude |
| **DSP** | `window` | ✓ | ✓ | Blackman window (~6.9× faster than NVRTC `generic` on GB10) |
| **DSP** | `invert` | ✓ | ✓ | `F32`/`CF32` sign-flip & exact modular odd-length phase shift |
| **DSP** | `fft` | ✓ | ✓ | 100% pure Samurai (zero `cuFFT` / `glslang`): single-pass mixed-radix 2/3/4/5 (`N <= 4096`), 2-pass Bailey 4-step (`N <= 4M`), Bluestein (primes), strided/arbitrary axis, `R2C`/`C2R`/FFTPACK |
| **Core** | `multiply` | ✓ | ✓ | Contiguous & broadcasted strided `F32`/`CF32` |
| **Core** | `multiply_constant` | ✓ | ✓ | `F32`/`CF32`/`F64`/`CF64` scalar & complex multiply |
| **Core** | `ones_tensor` | ✓ | ✓ | All dtypes |
| **Core** | `range` | ✓ | ✓ | Linear range scaling |
| **Core** | `cast` | ✓ | ✓ | All 20 dtypes, real/complex, `rint` round-to-even, saturation, contiguous & strided |
| **Core** | `duplicate` | ✓ | ✓ | Contiguous copy (`Tensor::copyFrom`) + word-widened strided gather |
| **Core** | `remove_indices` | ✓ | ✓ | Contiguous & unrolled strided word-copy gather |
| **Visualization** | `signal_view` | ✓ | ✓ | `lineplot_update`, `history_copy_update`, `waterfall_average_update` |
