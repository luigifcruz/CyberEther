#include <jetstream/memory/macros.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/numeric.hh>

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxSharedFftSize = 2048;
constexpr U64 kMaxMixedRadixSharedSize = 4096;
constexpr U64 kMaxFourStepFftSize = kMaxSharedFftSize * kMaxSharedFftSize;
constexpr U64 kMaxStridedSharedBytes = 32768;
constexpr U64 kMaxStridedTile = 16;
constexpr U64 kSingleBufferStridedTile = 4;
constexpr U64 kMinStridedBlockDim = 32;
constexpr U64 kMixedRadixSmallBlockDim = 32;
constexpr U64 kMixedRadixMediumBlockDim = 64;
constexpr U64 kMixedRadixLargeBlockDim = 128;
constexpr U64 kMixedRadixMaxBlockDim = 512;
constexpr U64 kMixedRadixMediumLength = 32;
constexpr U64 kMixedRadixLargeLength = 128;
constexpr U64 kMixedRadixWideLength = 512;
constexpr U64 kMaxFourStepThreads = 128;
constexpr U64 kMaxFourStepSharedBytes = 16384;

constexpr const char* kSharedFwdKernelName = "fft_mixed_shared_fwd";
constexpr const char* kSharedInvKernelName = "fft_mixed_shared_inv";
constexpr const char* kFourStep1FwdKernelName = "fft_fourstep1_fwd";
constexpr const char* kFourStep2FwdKernelName = "fft_fourstep2_fwd";
constexpr const char* kFourStep1InvKernelName = "fft_fourstep1_inv";
constexpr const char* kFourStep2InvKernelName = "fft_fourstep2_inv";
constexpr const char* kGlobalFwdKernelName = "fft_radix2_global_fwd";
constexpr const char* kGlobalInvKernelName = "fft_radix2_global_inv";
constexpr const char* kGatherKernelName = "fft_gather";
constexpr const char* kScatterKernelName = "fft_scatter";
constexpr const char* kBluesteinMulKernelName = "fft_bluestein_mul";
constexpr const char* kCopyOneKernelName = "fft_copy_one";

// Bailey 4-Step Pass 1: column FFTs of size N1 + fused twiddle multiply.
constexpr const char* kFourStepPass1KernelSource = R"samurai(
(kernel fft_fourstep_pass1
  (workgroup BLOCK_DIM 1 1)
  (spec (SRC_T Type) (IS_REAL_IN Bool) (N1 U64) (HALF1 U64) (LOG1 U64) (N2 U64) (M U64)
        (CPB U64) (COL_BLOCKS U64) (BLOCK_DIM U64) (SMEM_STRIDE U64) (SMEM_ELEMS U64)
        (SIGN F64) (TWO_PI_OVER_M F64))
  (params
    (src       (Buf SRC_T))
    (dst       (MutBuf CF32))
    (srcOffset U64))

  (shared buf0 (Array CF32 SMEM_ELEMS))
  (shared buf1 (Array CF32 SMEM_ELEMS))

  (let ((lx       (cast U32 lid.x))
        (cLocal   (% lx (cast U32 CPB)))
        (tid      (/ lx (cast U32 CPB)))
        (batch    (/ wid.x COL_BLOCKS))
        (colBlock (% wid.x COL_BLOCKS))
        (n2       (+ (* colBlock CPB) (cast U64 cLocal)))
        (base     (* batch M))
        (inBase   (+ srcOffset base))
        (sBase    (* cLocal (cast U32 SMEM_STRIDE))))
    (when-const (== IS_REAL_IN 0)
      (set! (at buf0 (+ sBase tid))
            (load src (+ inBase (* (cast U64 tid) N2) n2)))
      (set! (at buf0 (+ sBase tid (cast U32 HALF1)))
            (load src (+ inBase (* (+ (cast U64 tid) HALF1) N2) n2))))
    (when-const (== IS_REAL_IN 1)
      (set! (at buf0 (+ sBase tid))
            (cf32 (load src (+ inBase (* (cast U64 tid) N2) n2)) 0.0f))
      (set! (at buf0 (+ sBase tid (cast U32 HALF1)))
            (cf32 (load src (+ inBase (* (+ (cast U64 tid) HALF1) N2) n2)) 0.0f)))
    (barrier)

    (unroll (s 0 LOG1)
      (let ((m     (<< 1u32 (cast U32 s)))
            (k     (& tid (- m 1u32)))
            (j     (>> tid (cast U32 s)))
            (dst0  (+ (<< j (+ (cast U32 s) 1u32)) k))
            (dst1  (+ dst0 m)))
        (when-const (== s 0)
          (let ((a (at buf0 (+ sBase tid)))
                (b (at buf0 (+ sBase tid (cast U32 HALF1)))))
            (set! (at buf1 (+ sBase dst0)) (+ a b))
            (set! (at buf1 (+ sBase dst1)) (- a b))))
        (when-const (> s 0)
          (let ((angle (/ (* (cast F32 SIGN) 3.141592653589793f (cast F32 k))
                          (cast F32 m)))
                (w     (cf32 (cos angle) (sin angle))))
            (when-const (== (% s 2) 0)
              (let ((a (at buf0 (+ sBase tid)))
                    (b (* (at buf0 (+ sBase tid (cast U32 HALF1))) w)))
                (set! (at buf1 (+ sBase dst0)) (+ a b))
                (set! (at buf1 (+ sBase dst1)) (- a b))))
            (when-const (== (% s 2) 1)
              (let ((a (at buf1 (+ sBase tid)))
                    (b (* (at buf1 (+ sBase tid (cast U32 HALF1))) w)))
                (set! (at buf0 (+ sBase dst0)) (+ a b))
                (set! (at buf0 (+ sBase dst1)) (- a b))))))
        (barrier)))

    (let ((twStep (* (cast F32 TWO_PI_OVER_M) (cast F32 n2)))
          (ang0   (* twStep (cast F32 tid)))
          (ang1   (* twStep (cast F32 (+ tid (cast U32 HALF1)))))
          (tw0    (cf32 (cos ang0) (sin ang0)))
          (tw1    (cf32 (cos ang1) (sin ang1)))
          (off0   (+ base (* (cast U64 tid) N2) n2))
          (off1   (+ base (* (+ (cast U64 tid) HALF1) N2) n2)))
      (when-const (== (% LOG1 2) 0)
        (store dst off0 (* (at buf0 (+ sBase tid)) tw0))
        (store dst off1 (* (at buf0 (+ sBase tid (cast U32 HALF1))) tw1)))
      (when-const (== (% LOG1 2) 1)
        (store dst off0 (* (at buf1 (+ sBase tid)) tw0))
        (store dst off1 (* (at buf1 (+ sBase tid (cast U32 HALF1))) tw1))))))
)samurai";

// Bailey 4-Step Pass 1 (Radix-4): column FFTs of size N1 = 4^S + fused twiddle multiply.
constexpr const char* kFourStepPass1Radix4KernelSource = R"samurai(
(kernel fft_fourstep_pass1_r4
  (workgroup BLOCK_DIM 1 1)
  (spec (SRC_T Type) (IS_REAL_IN Bool) (N1 U64) (Q1 U64) (STAGES1 U64) (N2 U64) (M U64)
        (CPB U64) (COL_BLOCKS U64) (BLOCK_DIM U64) (SMEM_STRIDE U64) (SMEM_ELEMS U64)
        (SIGN F64) (IS_FWD Bool) (TWO_PI_OVER_M F64))
  (params
    (src       (Buf SRC_T))
    (dst       (MutBuf CF32))
    (srcOffset U64))

  (shared buf0 (Array CF32 SMEM_ELEMS))
  (shared buf1 (Array CF32 SMEM_ELEMS))

  (let ((lx       (cast U32 lid.x))
        (cLocal   (% lx (cast U32 CPB)))
        (tid      (/ lx (cast U32 CPB)))
        (batch    (/ wid.x COL_BLOCKS))
        (colBlock (% wid.x COL_BLOCKS))
        (n2       (+ (* colBlock CPB) (cast U64 cLocal)))
        (base     (* batch M))
        (inBase   (+ srcOffset base))
        (sBase    (* cLocal (cast U32 SMEM_STRIDE)))
        (q1u      (cast U32 Q1)))
    (when-const (== IS_REAL_IN 0)
      (set! (at buf0 (+ sBase tid))
            (load src (+ inBase (* (cast U64 tid) N2) n2)))
      (set! (at buf0 (+ sBase tid q1u))
            (load src (+ inBase (* (+ (cast U64 tid) Q1) N2) n2)))
      (set! (at buf0 (+ sBase tid (* 2u32 q1u)))
            (load src (+ inBase (* (+ (cast U64 tid) (* 2u64 Q1)) N2) n2)))
      (set! (at buf0 (+ sBase tid (* 3u32 q1u)))
            (load src (+ inBase (* (+ (cast U64 tid) (* 3u64 Q1)) N2) n2))))
    (when-const (== IS_REAL_IN 1)
      (set! (at buf0 (+ sBase tid))
            (cf32 (load src (+ inBase (* (cast U64 tid) N2) n2)) 0.0f))
      (set! (at buf0 (+ sBase tid q1u))
            (cf32 (load src (+ inBase (* (+ (cast U64 tid) Q1) N2) n2)) 0.0f))
      (set! (at buf0 (+ sBase tid (* 2u32 q1u)))
            (cf32 (load src (+ inBase (* (+ (cast U64 tid) (* 2u64 Q1)) N2) n2)) 0.0f))
      (set! (at buf0 (+ sBase tid (* 3u32 q1u)))
            (cf32 (load src (+ inBase (* (+ (cast U64 tid) (* 3u64 Q1)) N2) n2)) 0.0f)))
    (barrier)

    (unroll (s 0 STAGES1)
      (let ((sh    (* 2u32 (cast U32 s)))
            (m     (<< 1u32 sh))
            (k     (& tid (- m 1u32)))
            (j     (>> tid sh))
            (dst0  (+ (<< j (+ sh 2u32)) k))
            (x0    (cf32 0.0f 0.0f))
            (x1    (cf32 0.0f 0.0f))
            (x2    (cf32 0.0f 0.0f))
            (x3    (cf32 0.0f 0.0f)))
        (when-const (== (% s 2) 0)
          (set! x0 (at buf0 (+ sBase tid)))
          (set! x1 (at buf0 (+ sBase tid q1u)))
          (set! x2 (at buf0 (+ sBase tid (* 2u32 q1u))))
          (set! x3 (at buf0 (+ sBase tid (* 3u32 q1u)))))
        (when-const (== (% s 2) 1)
          (set! x0 (at buf1 (+ sBase tid)))
          (set! x1 (at buf1 (+ sBase tid q1u)))
          (set! x2 (at buf1 (+ sBase tid (* 2u32 q1u))))
          (set! x3 (at buf1 (+ sBase tid (* 3u32 q1u)))))
        (when-const (> s 0)
          (let ((ang (/ (* (cast F32 SIGN) 1.5707963267948966f (cast F32 k)) (cast F32 m)))
                (w1  (cf32 (cos ang) (sin ang)))
                (w2  (* w1 w1))
                (w3  (* w2 w1)))
            (set! x1 (* x1 w1))
            (set! x2 (* x2 w2))
            (set! x3 (* x3 w3))))
        (let ((t0 (+ x0 x2))
              (t1 (- x0 x2))
              (t2 (+ x1 x3))
              (t3 (- x1 x3))
              (y0 (+ t0 t2))
              (y2 (- t0 t2))
              (y1 (cf32 0.0f 0.0f))
              (y3 (cf32 0.0f 0.0f)))
          (when-const (== IS_FWD 1)
            (set! y1 (cf32 (+ t1.re t3.im) (- t1.im t3.re)))
            (set! y3 (cf32 (- t1.re t3.im) (+ t1.im t3.re))))
          (when-const (== IS_FWD 0)
            (set! y1 (cf32 (- t1.re t3.im) (+ t1.im t3.re)))
            (set! y3 (cf32 (+ t1.re t3.im) (- t1.im t3.re))))
          (when-const (== (% s 2) 0)
            (set! (at buf1 (+ sBase dst0)) y0)
            (set! (at buf1 (+ sBase dst0 m)) y1)
            (set! (at buf1 (+ sBase dst0 (* 2u32 m))) y2)
            (set! (at buf1 (+ sBase dst0 (* 3u32 m))) y3))
          (when-const (== (% s 2) 1)
            (set! (at buf0 (+ sBase dst0)) y0)
            (set! (at buf0 (+ sBase dst0 m)) y1)
            (set! (at buf0 (+ sBase dst0 (* 2u32 m))) y2)
            (set! (at buf0 (+ sBase dst0 (* 3u32 m))) y3)))
        (barrier)))

    (let ((twStep (* (cast F32 TWO_PI_OVER_M) (cast F32 n2)))
          (ang0   (* twStep (cast F32 tid)))
          (dAng   (* twStep (cast F32 Q1)))
          (tw0    (cf32 (cos ang0) (sin ang0)))
          (twS    (cf32 (cos dAng) (sin dAng)))
          (tw1    (* tw0 twS))
          (tw2    (* tw1 twS))
          (tw3    (* tw2 twS))
          (off0   (+ base (* (cast U64 tid) N2) n2))
          (off1   (+ base (* (+ (cast U64 tid) Q1) N2) n2))
          (off2   (+ base (* (+ (cast U64 tid) (* 2u64 Q1)) N2) n2))
          (off3   (+ base (* (+ (cast U64 tid) (* 3u64 Q1)) N2) n2)))
      (when-const (== (% STAGES1 2) 0)
        (store dst off0 (* (at buf0 (+ sBase tid)) tw0))
        (store dst off1 (* (at buf0 (+ sBase tid q1u)) tw1))
        (store dst off2 (* (at buf0 (+ sBase tid (* 2u32 q1u))) tw2))
        (store dst off3 (* (at buf0 (+ sBase tid (* 3u32 q1u))) tw3)))
      (when-const (== (% STAGES1 2) 1)
        (store dst off0 (* (at buf1 (+ sBase tid)) tw0))
        (store dst off1 (* (at buf1 (+ sBase tid q1u)) tw1))
        (store dst off2 (* (at buf1 (+ sBase tid (* 2u32 q1u))) tw2))
        (store dst off3 (* (at buf1 (+ sBase tid (* 3u32 q1u))) tw3))))))
)samurai";

// Bailey 4-Step Pass 2: row FFTs of size N2 + transposed store.
constexpr const char* kFourStepPass2KernelSource = R"samurai(
(kernel fft_fourstep_pass2
  (workgroup BLOCK_DIM 1 1)
  (spec (DST_T Type) (N1 U64) (N2 U64) (HALF2 U64) (LOG2 U64) (M U64) (OUT_AXIS_LEN U64) (OUT_MODE U64)
        (RPB U64) (ROW_BLOCKS U64) (BLOCK_DIM U64) (SMEM_STRIDE U64) (SMEM_ELEMS U64) (SIGN F64))
  (params
    (src (Buf CF32))
    (dst (MutBuf DST_T)))

  (shared buf0 (Array CF32 SMEM_ELEMS))
  (shared buf1 (Array CF32 SMEM_ELEMS))

  (let ((lx       (cast U32 lid.x))
        (tid      (% lx (cast U32 HALF2)))
        (rLocal   (/ lx (cast U32 HALF2)))
        (batch    (/ wid.x ROW_BLOCKS))
        (rowBlock (% wid.x ROW_BLOCKS))
        (k1       (+ (* rowBlock RPB) (cast U64 rLocal)))
        (base     (* batch M))
        (inRow    (+ base (* k1 N2)))
        (sBase    (* rLocal (cast U32 SMEM_STRIDE))))
    (set! (at buf0 (+ sBase tid))
          (load src (+ inRow (cast U64 tid))))
    (set! (at buf0 (+ sBase tid (cast U32 HALF2)))
          (load src (+ inRow (cast U64 tid) HALF2)))
    (barrier)

    (unroll (s 0 LOG2)
      (let ((m     (<< 1u32 (cast U32 s)))
            (k     (& tid (- m 1u32)))
            (j     (>> tid (cast U32 s)))
            (dst0  (+ (<< j (+ (cast U32 s) 1u32)) k))
            (dst1  (+ dst0 m)))
        (when-const (== s 0)
          (let ((a (at buf0 (+ sBase tid)))
                (b (at buf0 (+ sBase tid (cast U32 HALF2)))))
            (set! (at buf1 (+ sBase dst0)) (+ a b))
            (set! (at buf1 (+ sBase dst1)) (- a b))))
        (when-const (> s 0)
          (let ((angle (/ (* (cast F32 SIGN) 3.141592653589793f (cast F32 k))
                          (cast F32 m)))
                (w     (cf32 (cos angle) (sin angle))))
            (when-const (== (% s 2) 0)
              (let ((a (at buf0 (+ sBase tid)))
                    (b (* (at buf0 (+ sBase tid (cast U32 HALF2))) w)))
                (set! (at buf1 (+ sBase dst0)) (+ a b))
                (set! (at buf1 (+ sBase dst1)) (- a b))))
            (when-const (== (% s 2) 1)
              (let ((a (at buf1 (+ sBase tid)))
                    (b (* (at buf1 (+ sBase tid (cast U32 HALF2))) w)))
                (set! (at buf0 (+ sBase dst0)) (+ a b))
                (set! (at buf0 (+ sBase dst1)) (- a b))))))
        (barrier)))

    (let ((outBase (* batch OUT_AXIS_LEN))
          (outK0   (+ (* (cast U64 tid) N1) k1))
          (outK1   (+ (* (+ (cast U64 tid) HALF2) N1) k1))
          (halfM   (/ M 2u64))
          (v0      (cf32 0.0f 0.0f))
          (v1      (cf32 0.0f 0.0f)))
      (when-const (== (% LOG2 2) 0)
        (set! v0 (at buf0 (+ sBase tid)))
        (set! v1 (at buf0 (+ sBase tid (cast U32 HALF2)))))
      (when-const (== (% LOG2 2) 1)
        (set! v0 (at buf1 (+ sBase tid)))
        (set! v1 (at buf1 (+ sBase tid (cast U32 HALF2)))))
      (when-const (== OUT_MODE 0)
        (store dst (+ outBase outK0) v0)
        (store dst (+ outBase outK1) v1))
      (when-const (== OUT_MODE 1)
        (when (< outK0 OUT_AXIS_LEN)
          (store dst (+ outBase outK0) v0))
        (when (< outK1 OUT_AXIS_LEN)
          (store dst (+ outBase outK1) v1)))
      (when-const (== OUT_MODE 2)
        (when (== outK0 0u64)
          (store dst outBase v0.re))
        (when (and (> outK0 0u64) (< outK0 halfM))
          (store dst (+ outBase (- (* 2u64 outK0) 1u64)) v0.re)
          (store dst (+ outBase (* 2u64 outK0)) v0.im))
        (when (== outK0 halfM)
          (store dst (+ outBase (- M 1u64)) v0.re))
        (when (== outK1 0u64)
          (store dst outBase v1.re))
        (when (and (> outK1 0u64) (< outK1 halfM))
          (store dst (+ outBase (- (* 2u64 outK1) 1u64)) v1.re)
          (store dst (+ outBase (* 2u64 outK1)) v1.im))
        (when (== outK1 halfM)
          (store dst (+ outBase (- M 1u64)) v1.re))))))
)samurai";

// Bailey 4-Step Pass 2 (Radix-4): row FFTs of size N2 = 4^S + transposed store.
constexpr const char* kFourStepPass2Radix4KernelSource = R"samurai(
(kernel fft_fourstep_pass2_r4
  (workgroup BLOCK_DIM 1 1)
  (spec (DST_T Type) (N1 U64) (N2 U64) (Q2 U64) (STAGES2 U64) (M U64) (OUT_AXIS_LEN U64) (OUT_MODE U64)
        (RPB U64) (ROW_BLOCKS U64) (BLOCK_DIM U64) (SMEM_STRIDE U64) (SMEM_ELEMS U64)
        (SIGN F64) (IS_FWD Bool))
  (params
    (src (Buf CF32))
    (dst (MutBuf DST_T)))

  (shared buf0 (Array CF32 SMEM_ELEMS))
  (shared buf1 (Array CF32 SMEM_ELEMS))

  (let ((lx       (cast U32 lid.x))
        (tid      (% lx (cast U32 Q2)))
        (rLocal   (/ lx (cast U32 Q2)))
        (batch    (/ wid.x ROW_BLOCKS))
        (rowBlock (% wid.x ROW_BLOCKS))
        (k1       (+ (* rowBlock RPB) (cast U64 rLocal)))
        (base     (* batch M))
        (inRow    (+ base (* k1 N2)))
        (sBase    (* rLocal (cast U32 SMEM_STRIDE)))
        (q2u      (cast U32 Q2)))
    (set! (at buf0 (+ sBase tid))
          (load src (+ inRow (cast U64 tid))))
    (set! (at buf0 (+ sBase tid q2u))
          (load src (+ inRow (cast U64 tid) Q2)))
    (set! (at buf0 (+ sBase tid (* 2u32 q2u)))
          (load src (+ inRow (cast U64 tid) (* 2u64 Q2))))
    (set! (at buf0 (+ sBase tid (* 3u32 q2u)))
          (load src (+ inRow (cast U64 tid) (* 3u64 Q2))))
    (barrier)

    (unroll (s 0 STAGES2)
      (let ((sh    (* 2u32 (cast U32 s)))
            (m     (<< 1u32 sh))
            (k     (& tid (- m 1u32)))
            (j     (>> tid sh))
            (dst0  (+ (<< j (+ sh 2u32)) k))
            (x0    (cf32 0.0f 0.0f))
            (x1    (cf32 0.0f 0.0f))
            (x2    (cf32 0.0f 0.0f))
            (x3    (cf32 0.0f 0.0f)))
        (when-const (== (% s 2) 0)
          (set! x0 (at buf0 (+ sBase tid)))
          (set! x1 (at buf0 (+ sBase tid q2u)))
          (set! x2 (at buf0 (+ sBase tid (* 2u32 q2u))))
          (set! x3 (at buf0 (+ sBase tid (* 3u32 q2u)))))
        (when-const (== (% s 2) 1)
          (set! x0 (at buf1 (+ sBase tid)))
          (set! x1 (at buf1 (+ sBase tid q2u)))
          (set! x2 (at buf1 (+ sBase tid (* 2u32 q2u))))
          (set! x3 (at buf1 (+ sBase tid (* 3u32 q2u)))))
        (when-const (> s 0)
          (let ((ang (/ (* (cast F32 SIGN) 1.5707963267948966f (cast F32 k)) (cast F32 m)))
                (w1  (cf32 (cos ang) (sin ang)))
                (w2  (* w1 w1))
                (w3  (* w2 w1)))
            (set! x1 (* x1 w1))
            (set! x2 (* x2 w2))
            (set! x3 (* x3 w3))))
        (let ((t0 (+ x0 x2))
              (t1 (- x0 x2))
              (t2 (+ x1 x3))
              (t3 (- x1 x3))
              (y0 (+ t0 t2))
              (y2 (- t0 t2))
              (y1 (cf32 0.0f 0.0f))
              (y3 (cf32 0.0f 0.0f)))
          (when-const (== IS_FWD 1)
            (set! y1 (cf32 (+ t1.re t3.im) (- t1.im t3.re)))
            (set! y3 (cf32 (- t1.re t3.im) (+ t1.im t3.re))))
          (when-const (== IS_FWD 0)
            (set! y1 (cf32 (- t1.re t3.im) (+ t1.im t3.re)))
            (set! y3 (cf32 (+ t1.re t3.im) (- t1.im t3.re))))
          (when-const (== (% s 2) 0)
            (set! (at buf1 (+ sBase dst0)) y0)
            (set! (at buf1 (+ sBase dst0 m)) y1)
            (set! (at buf1 (+ sBase dst0 (* 2u32 m))) y2)
            (set! (at buf1 (+ sBase dst0 (* 3u32 m))) y3))
          (when-const (== (% s 2) 1)
            (set! (at buf0 (+ sBase dst0)) y0)
            (set! (at buf0 (+ sBase dst0 m)) y1)
            (set! (at buf0 (+ sBase dst0 (* 2u32 m))) y2)
            (set! (at buf0 (+ sBase dst0 (* 3u32 m))) y3)))
        (barrier)))

    (let ((outBase (* batch OUT_AXIS_LEN))
          (halfM   (/ M 2u64)))
      (unroll (p 0 4)
        (let ((outK (+ (* (+ (cast U64 tid) (* (cast U64 p) Q2)) N1) k1))
              (v    (cf32 0.0f 0.0f)))
          (when-const (== (% STAGES2 2) 0)
            (set! v (at buf0 (+ sBase tid (* (cast U32 p) q2u)))))
          (when-const (== (% STAGES2 2) 1)
            (set! v (at buf1 (+ sBase tid (* (cast U32 p) q2u)))))
          (when-const (== OUT_MODE 0)
            (store dst (+ outBase outK) v))
          (when-const (== OUT_MODE 1)
            (when (< outK OUT_AXIS_LEN)
              (store dst (+ outBase outK) v)))
          (when-const (== OUT_MODE 2)
            (when (== outK 0u64)
              (store dst outBase v.re))
            (when (and (> outK 0u64) (< outK halfM))
              (store dst (+ outBase (- (* 2u64 outK) 1u64)) v.re)
              (store dst (+ outBase (* 2u64 outK)) v.im))
            (when (== outK halfM)
              (store dst (+ outBase (- M 1u64)) v.re))))))))
)samurai";

constexpr const char* kGlobalFftStageKernelSource = R"samurai(
(kernel fft_radix2_global
  (workgroup BLOCK_DIM 1 1)
  (spec (BLOCK_DIM U64) (M U64) (HALF U64) (SIGN F64) (T Type) (TABLE Bool) (INVERSE Bool))
  (params
    (src       (Buf T))
    (dst       (MutBuf T))
    (twiddles  (Buf T))
    (batchSize U64)
    (stage     U32))
  (let ((idx gid.x)
        (total (* batchSize HALF)))
    (when (< idx total)
      (let ((batch (/ idx HALF))
            (tid   (% idx HALF))
            (m     (<< 1u64 (cast U64 stage)))
            (k     (& tid (- m 1u64)))
            (j     (>> tid (cast U64 stage)))
            (dst0  (+ (<< j (+ (cast U64 stage) 1u64)) k))
            (dst1  (+ dst0 m))
            (w     (cast T 0u64))
            (base  (* batch M))
            (a     (load src (+ base tid)))
            (v     (load src (+ base tid HALF))))
        (when-const TABLE
          (let ((index (* k (>> HALF (cast U64 stage)))))
            (when-const (== INVERSE 0)
              (set! w (load twiddles index)))
            (when-const INVERSE
              (set! w (load twiddles (& (- M index) (- M 1u64)))))))
        (when-const (== TABLE 0)
          (let ((angle (/ (* (cast F32 SIGN) 3.141592653589793f (cast F32 k))
                          (cast F32 m))))
            (set! w (cf32 (cos angle) (sin angle)))))
        (let ((b (* v w)))
          (store dst (+ base dst0) (+ a b))
          (store dst (+ base dst1) (- a b)))))))
)samurai";

// Gather + optional FFTPACK unpack + optional Bluestein chirp multiply & zero-pad.
constexpr const char* kGatherKernelSource = R"samurai(
(kernel fft_gather
  (workgroup BLOCK_DIM 1 1)
  (spec (BLOCK_DIM U64) (IN_T Type) (T Type) (N U64) (M U64) (BATCH U64) (RANK U64) (AXIS U64)
        (FIRST_BATCH_AXIS U64) (MODE U64) (USE_BLUESTEIN Bool) (DOUBLE_PRECISION Bool)
        (SHAPE (Array U64)) (STRIDE (Array U64)))
  (params
    (input       (Buf IN_T))
    (dst         (MutBuf T))
    (chirp       (Buf T))
    (inputOffset U64))
  (let ((idx gid.x)
        (total (* BATCH M)))
    (when (< idx total)
      (let ((batch (/ idx M))
            (k     (% idx M)))
        (if (>= k N)
          (store dst idx (cast T 0u64))
          (let ((rem batch)
                (baseOff 0u64))
            (unroll (ax (- RANK 1) FIRST_BATCH_AXIS -1)
              (when-const (!= ax AXIS)
                (let ((dim (at SHAPE ax))
                      (coord (% rem dim)))
                  (set! rem (/ rem dim))
                  (+= baseOff (* coord (at STRIDE ax))))))
            (when-const (> RANK 1)
              (+= baseOff (* rem (at STRIDE FIRST_BATCH_AXIS))))
            (let ((axStride (at STRIDE AXIS))
                  (inBase (+ inputOffset baseOff))
                  (val (cast T 0u64)))
              (when-const (< MODE 2)
                (set! val (cast T (load input (+ inBase (* k axStride))))))
              (when-const (== MODE 2)
                (let ((twoK (* k 2u64)))
                  (if (== k 0u64)
                    (set! val (cast T (load input inBase)))
                    (if (== twoK N)
                      (set! val (cast T (load input (+ inBase (* (- N 1u64) axStride)))))
                      (let ((iIdx (select (< twoK N) twoK (* (- N k) 2u64)))
                            (rIdx (- iIdx 1u64))
                            (re (load input (+ inBase (* rIdx axStride))))
                            (im (load input (+ inBase (* iIdx axStride))))
                            (signedIm (select (< twoK N) im (- im))))
                        (when-const DOUBLE_PRECISION
                          (set! val (cf64 re signedIm)))
                        (when-const (== DOUBLE_PRECISION 0)
                          (set! val (cf32 re signedIm))))))))
              (when-const (== MODE 3)
                (let ((twoK (* k 2u64)))
                  (if (or (== k 0u64) (== twoK N))
                    (let ((v (load input (+ inBase (* k axStride)))))
                      (when-const DOUBLE_PRECISION
                        (set! val (cf64 v.re 0.0)))
                      (when-const (== DOUBLE_PRECISION 0)
                        (set! val (cf32 v.re 0.0f))))
                    (if (< twoK N)
                      (set! val (load input (+ inBase (* k axStride))))
                      (let ((v (load input (+ inBase (* (- N k) axStride)))))
                        (when-const DOUBLE_PRECISION
                          (set! val (cf64 v.re (- v.im))))
                        (when-const (== DOUBLE_PRECISION 0)
                          (set! val (cf32 v.re (- v.im)))))))))
              (when-const (== USE_BLUESTEIN 1)
                (set! val (* val (load chirp k))))
              (store dst idx val))))))))
)samurai";

// Bluestein frequency-domain pointwise multiply: dst[b*M + k] = src[b*M + k] * chirpFft[k].
constexpr const char* kBluesteinMulKernelSource = R"samurai(
(kernel fft_bluestein_mul
  (workgroup BLOCK_DIM 1 1)
  (spec (BLOCK_DIM U64) (M U64) (BATCH U64) (T Type))
  (params
    (src      (Buf T))
    (chirpFft (Buf T))
    (dst      (MutBuf T)))
  (let ((idx gid.x)
        (total (* BATCH M)))
    (when (< idx total)
      (let ((k (% idx M)))
        (store dst idx (* (load src idx) (load chirpFft k)))))))
)samurai";

// Scatter + optional Bluestein post-chirp + optional FFTPACK pack or real extraction.
constexpr const char* kScatterKernelSource = R"samurai(
(kernel fft_scatter
  (workgroup BLOCK_DIM 1 1)
  (spec (BLOCK_DIM U64) (OUT_T Type) (T Type) (M U64) (OUT_AXIS_LEN U64) (OUT_TOTAL U64)
        (INNER U64) (MODE U64) (USE_BLUESTEIN Bool))
  (params
    (src    (Buf T))
    (output (MutBuf OUT_T))
    (chirp  (Buf T)))
  (let ((idx gid.x))
    (when (< idx OUT_TOTAL)
      (let ((line (/ idx INNER))
            (j (% line OUT_AXIS_LEN))
            (batch (+ (* (/ line OUT_AXIS_LEN) INNER) (% idx INNER))))
        (let ((base (* batch M)))
          (when-const (== MODE 0)
            (let ((v (load src (+ base j))))
              (when-const (== USE_BLUESTEIN 1)
                (set! v (* v (load chirp j))))
              (store output idx v)))
          (when-const (== MODE 1)
            (let ((v (load src (+ base j))))
              (when-const (== USE_BLUESTEIN 1)
                (set! v (* v (load chirp j))))
              (store output idx v)))
          (when-const (== MODE 2)
            (let ((k (select (== j 0u64) 0u64
                       (select (!= (& j 1u64) 0u64) (/ (+ j 1u64) 2u64) (/ j 2u64))))
                  (v (load src (+ base k))))
              (when-const (== USE_BLUESTEIN 1)
                (set! v (* v (load chirp k))))
              (let ((outVal (select (== j 0u64) v.re
                              (select (!= (& j 1u64) 0u64) v.re v.im))))
                (store output idx outVal))))
          (when-const (== MODE 3)
            (let ((v (load src (+ base j))))
              (when-const (== USE_BLUESTEIN 1)
                (set! v (* v (load chirp j))))
              (store output idx v.re))))))))
)samurai";

constexpr const char* kCopyOneKernelSource = R"samurai(
(kernel fft_copy_one
  (workgroup BLOCK_DIM 1 1)
  (spec (BLOCK_DIM U64) (IN_T Type) (OUT_T Type) (N_TOTAL U64) (RANK U64) (IS_R2C Bool) (IS_C2R Bool)
        (SHAPE (Array U64)) (STRIDE (Array U64)))
  (params
    (input       (Buf IN_T))
    (output      (MutBuf OUT_T))
    (inputOffset U64))
  (let ((idx gid.x))
    (when (< idx N_TOTAL)
      (let ((rem idx)
            (srcIdx inputOffset))
        (unroll (ax (- RANK 1) 0 -1)
          (let ((dim (at SHAPE ax))
                (coord (% rem dim)))
            (set! rem (/ rem dim))
            (+= srcIdx (* coord (at STRIDE ax)))))
        (let ((v (load input (+ srcIdx (* rem (at STRIDE 0))))))
          (when-const (== IS_R2C 1)
            (store output idx (cast OUT_T v)))
          (when-const (== IS_C2R 1)
            (store output idx v.re))
          (when-const (and (== IS_R2C 0) (== IS_C2R 0))
            (store output idx v)))))))
)samurai";

enum class TransformType {
    C2C,
    R2C,
    C2R,
    R2R,
};

enum class SharedFftMode {
    C2C,
    PackedR2C,
    PackedC2R,
};

enum class Pow2Strategy {
    MixedRadixShared,
    FourStep,
    Global,
};

struct StridedTiling {
    U64 columnTile = 1;
    U64 blockDim = kMinStridedBlockDim;
    bool useTwoBuffers = true;
};

struct DirectSharedPlan {
    bool enabled = false;
    SharedFftMode mode = SharedFftMode::C2C;
    U64 fftLength = 0;
    std::vector<U64> radices;
    U64 blockDim = kThreadsPerBlock;
    U64 inner = 1;
    U64 outer = 1;
    U64 columnTile = 1;
    U64 gridX = 0;
    bool useTwoBuffers = true;
};

struct SamuraiFftPlan {
    DataType complexType = DataType::CF32;
    TransformType transformType = TransformType::C2C;
    Pow2Strategy pow2Strategy = Pow2Strategy::MixedRadixShared;
    SharedFftMode sharedMode = SharedFftMode::C2C;
    bool useDirectPath = false;
    bool useBluestein = false;

    U64 transformLength = 0;
    U64 fftLength = 0;
    U64 batchSize = 0;

    std::vector<U64> mixedRadices;
    U64 mixedBlockDim = kThreadsPerBlock;
    U64 linearBlockDim = kThreadsPerBlock;
    U64 sharedInner = 1;
    U64 sharedOuter = 1;
    U64 sharedColumnTile = 1;
    U64 sharedGridX = 0;
    bool sharedUseTwoBuffers = true;

    U64 fourStepN1 = 0;
    U64 fourStepN2 = 0;
    U64 fourStepColumnsPerBlock = 1;
    U64 fourStepRowsPerBlock = 1;
};

U64 ChooseLinearBlockDim(const U64 maxWorkgroupSize) {
    return std::min(kThreadsPerBlock, std::bit_floor(std::max(U64{1}, maxWorkgroupSize)));
}

U64 BlocksFor(const U64 count, const U64 blockDim) {
    return count / blockDim + (count % blockDim != 0);
}

bool IsPowerOfTwo(const U64 n) {
    return n >= 2 && (n & (n - 1)) == 0;
}

bool Factor5Smooth(U64 n, std::vector<U64>& radices) {
    radices.clear();
    if (n < 2) {
        return false;
    }
    while (n % 4 == 0) { radices.push_back(4); n /= 4; }
    while (n % 2 == 0) { radices.push_back(2); n /= 2; }
    while (n % 3 == 0) { radices.push_back(3); n /= 3; }
    while (n % 5 == 0) { radices.push_back(5); n /= 5; }
    return n == 1;
}

U64 ChooseMixedRadixBlockDim(const U64 n, const U64 maxWorkgroupSize) {
    U64 desired = kMixedRadixSmallBlockDim;
    if (n > kMaxSharedFftSize) {
        desired = kMixedRadixMaxBlockDim;
    } else if (n >= kMixedRadixWideLength) {
        desired = kThreadsPerBlock;
    } else if (n >= kMixedRadixLargeLength) {
        desired = kMixedRadixLargeBlockDim;
    } else if (n >= kMixedRadixMediumLength) {
        desired = kMixedRadixMediumBlockDim;
    }
    const U64 limit = std::bit_floor(std::max(U64{1}, maxWorkgroupSize));
    return std::min(desired, limit);
}

std::string EmitRadixButterflyBindings(const std::string& pfx,
                                              const U64 r,
                                              const F64 sign) {
    if (r == 2) {
        return jst::fmt::format(
            "      ({0}_y0 (+ {0}_x0 {0}_x1))\n"
            "      ({0}_y1 (- {0}_x0 {0}_x1))\n",
            pfx
        );
    }
    if (r == 4) {
        const std::string t3Expr = (sign < 0.0)
            ? jst::fmt::format("(cf32 {0}_d13.im (- 0.0f {0}_d13.re))", pfx)
            : jst::fmt::format("(cf32 (- 0.0f {0}_d13.im) {0}_d13.re)", pfx);
        return jst::fmt::format(
            "      ({0}_t0 (+ {0}_x0 {0}_x2))\n"
            "      ({0}_t1 (- {0}_x0 {0}_x2))\n"
            "      ({0}_t2 (+ {0}_x1 {0}_x3))\n"
            "      ({0}_d13 (- {0}_x1 {0}_x3))\n"
            "      ({0}_t3 {1})\n"
            "      ({0}_y0 (+ {0}_t0 {0}_t2))\n"
            "      ({0}_y1 (+ {0}_t1 {0}_t3))\n"
            "      ({0}_y2 (- {0}_t0 {0}_t2))\n"
            "      ({0}_y3 (- {0}_t1 {0}_t3))\n",
            pfx, t3Expr
        );
    }
    if (r == 3) {
        const F64 s1 = sign * 0.86602540378443864676;
        return jst::fmt::format(
            "      ({0}_t1 (+ {0}_x1 {0}_x2))\n"
            "      ({0}_t2 (- {0}_x1 {0}_x2))\n"
            "      ({0}_y0 (+ {0}_x0 {0}_t1))\n"
            "      ({0}_m1 (+ {0}_x0 (* -0.5f {0}_t1)))\n"
            "      ({0}_m2 (cf32 (* {1:.9g}f {0}_t2.im) (* {2:.9g}f {0}_t2.re)))\n"
            "      ({0}_y1 (+ {0}_m1 {0}_m2))\n"
            "      ({0}_y2 (- {0}_m1 {0}_m2))\n",
            pfx, -s1, s1
        );
    }
    const F64 c1 = 0.30901699437494742410;
    const F64 c2 = -0.80901699437494742410;
    const F64 s1 = sign * 0.95105651629515357212;
    const F64 s2 = sign * 0.58778525229247312917;
    return jst::fmt::format(
        "      ({0}_t1 (+ {0}_x1 {0}_x4))\n"
        "      ({0}_t2 (+ {0}_x2 {0}_x3))\n"
        "      ({0}_t3 (- {0}_x1 {0}_x4))\n"
        "      ({0}_t4 (- {0}_x2 {0}_x3))\n"
        "      ({0}_y0 (+ {0}_x0 (+ {0}_t1 {0}_t2)))\n"
        "      ({0}_m1 (+ {0}_x0 (+ (* {1:.9g}f {0}_t1) (* {2:.9g}f {0}_t2))))\n"
        "      ({0}_m2 (+ {0}_x0 (+ (* {2:.9g}f {0}_t1) (* {1:.9g}f {0}_t2))))\n"
        "      ({0}_q1 (+ (* {3:.9g}f {0}_t3) (* {4:.9g}f {0}_t4)))\n"
        "      ({0}_q2 (- (* {4:.9g}f {0}_t3) (* {3:.9g}f {0}_t4)))\n"
        "      ({0}_n1 (cf32 (- 0.0f {0}_q1.im) {0}_q1.re))\n"
        "      ({0}_n2 (cf32 (- 0.0f {0}_q2.im) {0}_q2.re))\n"
        "      ({0}_y1 (+ {0}_m1 {0}_n1))\n"
        "      ({0}_y4 (- {0}_m1 {0}_n1))\n"
        "      ({0}_y2 (+ {0}_m2 {0}_n2))\n"
        "      ({0}_y3 (- {0}_m2 {0}_n2))\n",
        pfx, c1, c2, s1, s2
    );
}

std::string BuildMixedRadixSharedFftSource(const U64 n,
                                           const std::vector<U64>& radices,
                                           const F64 sign,
                                           const U64 blockDim,
                                           const SharedFftMode mode,
                                           const U64 inner,
                                           const U64 outer,
                                           const U64 columnTile,
                                           const bool useTwoBuffers) {
    const bool isStrided = (inner > 1);
    const bool hasTile = isStrided && (columnTile > 1);
    const bool needsColumnGuard = isStrided && ((inner % columnTile) != 0);
    const U64 threadRows = isStrided ? (blockDim / columnTile) : blockDim;
    const U64 sharedMemoryElements = n * columnTile;
    const U64 inputAxisLength = (mode == SharedFftMode::PackedR2C)
        ? (2 * n)
        : (mode == SharedFftMode::PackedC2R ? (n + 1) : n);
    const U64 outputAxisLength = (mode == SharedFftMode::PackedC2R)
        ? (2 * n)
        : (mode == SharedFftMode::PackedR2C ? (n + 1) : n);
    const U64 columnBlocks = isStrided ? ((inner + columnTile - 1) / columnTile) : 1;
    const U64 logTile = static_cast<U64>(std::countr_zero(columnTile));
    const char* inType = (mode == SharedFftMode::PackedR2C) ? "F32" : "CF32";
    const char* outType = (mode == SharedFftMode::PackedC2R) ? "F32" : "CF32";
    const char* rowVar = hasTile ? "tRow" : "lx";

    const auto smemAddr = [&](const std::string& idxExpr) -> std::string {
        if (!hasTile) {
            return idxExpr;
        }
        return jst::fmt::format("(+ (<< {0} {1}u32) cLocal)", idxExpr, logTile);
    };

    const auto inOffset = [&](const std::string& kExpr) -> std::string {
        if (!isStrided) {
            return jst::fmt::format("(+ inBase {0})", kExpr);
        }
        return jst::fmt::format("(+ inBase (* {0} {1}u64))", kExpr, inner);
    };

    const auto outOffset = [&](const std::string& kExpr) -> std::string {
        if (!isStrided) {
            return jst::fmt::format("(+ outBase {0})", kExpr);
        }
        return jst::fmt::format("(+ outBase (* {0} {1}u64))", kExpr, inner);
    };

    std::string src;
    src += jst::fmt::format(
        "(kernel fft_mixed_shared\n"
        "  (workgroup {0} 1 1)\n"
        "  (params\n"
        "    (input     (Buf {1}))\n"
        "    (output    (MutBuf {2}))\n"
        "    (srcOffset U64))\n"
        "  (shared buf0 (Array CF32 {3}))\n",
        blockDim,
        inType,
        outType,
        sharedMemoryElements
    );
    if (useTwoBuffers) {
        src += jst::fmt::format("  (shared buf1 (Array CF32 {0}))\n", sharedMemoryElements);
    }

    if (!isStrided) {
        src += jst::fmt::format(
            "  (let ((lx (cast U32 lid.x))\n"
            "        (outBase (* wid.x {0}u64))\n"
            "        (inBase (+ srcOffset (* wid.x {1}u64))))\n",
            outputAxisLength,
            inputAxisLength
        );
    } else {
        src += "  (let ((lx (cast U32 lid.x))\n";
        if (hasTile) {
            src += jst::fmt::format(
                "        (cLocal (& lx {0}u32))\n"
                "        (tRow (>> lx {1}u32))\n",
                columnTile - 1,
                logTile
            );
        }
        if (outer == 1) {
            if (hasTile) {
                src += jst::fmt::format(
                    "        (col (+ (* wid.x {0}u64) (cast U64 cLocal)))\n",
                    columnTile
                );
            } else {
                src += "        (col wid.x)\n";
            }
            if (needsColumnGuard) {
                src += jst::fmt::format("        (colValid (< col {0}u64))\n", inner);
            }
            src += "        (inBase (+ srcOffset col))\n"
                   "        (outBase col))\n";
        } else {
            src += jst::fmt::format(
                "        (outerIdx (/ wid.x {0}u64))\n"
                "        (colBlock (% wid.x {0}u64))\n",
                columnBlocks
            );
            if (hasTile) {
                src += jst::fmt::format(
                    "        (col (+ (* colBlock {0}u64) (cast U64 cLocal)))\n",
                    columnTile
                );
            } else {
                src += "        (col colBlock)\n";
            }
            if (needsColumnGuard) {
                src += jst::fmt::format("        (colValid (< col {0}u64))\n", inner);
            }
            src += jst::fmt::format(
                "        (inBase (+ srcOffset (* outerIdx {0}u64) col))\n"
                "        (outBase (+ (* outerIdx {1}u64) col)))\n",
                inputAxisLength * inner,
                outputAxisLength * inner
            );
        }
    }

    const U64 loadIters = (n + threadRows - 1) / threadRows;
    const F64 packStep = std::numbers::pi / static_cast<F64>(n);

    for (U64 it = 0; it < loadIters; ++it) {
        const U64 off = it * threadRows;
        const std::string idxExpr = (off == 0)
            ? std::string(rowVar)
            : jst::fmt::format("(+ {0} {1}u32)", rowVar, off);
        const bool needsRowGuard = ((it + 1) * threadRows > n);
        const std::string liSmem = smemAddr("li");

        std::string loadStmt;
        if (mode == SharedFftMode::C2C) {
            loadStmt = jst::fmt::format(
                "(set! (at buf0 {0}) (load input {1}))",
                liSmem,
                inOffset("(cast U64 li)")
            );
        } else if (mode == SharedFftMode::PackedR2C) {
            loadStmt = jst::fmt::format(
                "(let ((i2 (* (cast U64 li) 2u64)))\n"
                "            (set! (at buf0 {0}) (cf32 (load input {1}) (load input {2}))))",
                liSmem,
                inOffset("i2"),
                inOffset("(+ i2 1u64)")
            );
        } else {
            const std::string generalPack = jst::fmt::format(
                "(let ((a (load input {0}))\n"
                "                  (b0 (load input {1}))\n"
                "                  (sRe (+ a.re b0.re))\n"
                "                  (sIm (- a.im b0.im))\n"
                "                  (dRe (- a.re b0.re))\n"
                "                  (dIm (+ a.im b0.im))\n"
                "                  (ang (* {2:.9g}f (cast F32 li)))\n"
                "                  (wRe (- 0.0f (sin ang)))\n"
                "                  (wIm (cos ang)))\n"
                "              (set! (at buf0 {3})\n"
                "                    (cf32 (+ sRe (- (* wRe dRe) (* wIm dIm)))\n"
                "                          (+ sIm (+ (* wRe dIm) (* wIm dRe))))))",
                inOffset("(cast U64 li)"),
                inOffset(jst::fmt::format("(cast U64 (- {0}u32 li))", n)),
                packStep,
                liSmem
            );
            if (it == 0) {
                loadStmt = jst::fmt::format(
                    "(if (== li 0u32)\n"
                    "            (let ((a (load input inBase))\n"
                    "                  (b0 (load input {0})))\n"
                    "              (set! (at buf0 {1}) (cf32 (+ a.re b0.re) (- a.re b0.re))))\n"
                    "            {2})",
                    inOffset(jst::fmt::format("{0}u64", n)),
                    liSmem,
                    generalPack
                );
            } else {
                loadStmt = generalPack;
            }
        }

        src += jst::fmt::format("    (let ((li {0}))\n", idxExpr);
        if (needsRowGuard) {
            src += jst::fmt::format("      (when (< li {0}u32)\n", n);
        }
        if (needsColumnGuard) {
            src += jst::fmt::format(
                "        (if colValid\n"
                "          {0}\n"
                "          (set! (at buf0 {1}) (cf32 0.0f 0.0f)))\n",
                loadStmt,
                liSmem
            );
        } else {
            src += jst::fmt::format("        {0}\n", loadStmt);
        }
        src += needsRowGuard ? "      ))\n" : "    )\n";
    }
    src += "    (barrier)\n";

    U64 m = 1;
    for (std::size_t s = 0; s < radices.size(); ++s) {
        const U64 r = radices[s];
        const U64 bCount = n / r;
        const U64 rm = r * m;
        const U64 maxIters = (bCount + threadRows - 1) / threadRows;
        const F64 angScale = sign * 2.0 * std::numbers::pi / static_cast<F64>(rm);

        if (useTwoBuffers) {
            const char* srcBuf = (s % 2 == 0) ? "buf0" : "buf1";
            const char* dstBuf = (s % 2 == 0) ? "buf1" : "buf0";
            for (U64 it = 0; it < maxIters; ++it) {
                const U64 off = it * threadRows;
                const bool needsGuard = ((it + 1) * threadRows > bCount);
                const std::string pfx = jst::fmt::format("s{0}_i{1}", s, it);
                const std::string bExpr = (off == 0)
                    ? std::string(rowVar)
                    : jst::fmt::format("(+ {0} {1}u32)", rowVar, off);

                src += jst::fmt::format("    (let (({0}_b {1}))\n", pfx, bExpr);
                if (needsGuard) {
                    src += jst::fmt::format("      (when (< {0}_b {1}u32)\n", pfx, bCount);
                }
                src += "      (let (\n";
                if (m == 1) {
                    src += jst::fmt::format("        ({0}_j {0}_b)\n", pfx);
                    for (U64 p = 0; p < r; ++p) {
                        const std::string srcIdx = (p == 0)
                            ? jst::fmt::format("{0}_b", pfx)
                            : jst::fmt::format("(+ {0}_b {1}u32)", pfx, p * bCount);
                        src += jst::fmt::format("        ({0}_x{1} (at {2} {3}))\n", pfx, p, srcBuf, smemAddr(srcIdx));
                    }
                } else {
                    src += jst::fmt::format(
                        "        ({0}_k (% {0}_b {1}u32))\n"
                        "        ({0}_j (/ {0}_b {1}u32))\n"
                        "        ({0}_ang (* {2:.9g}f (cast F32 {0}_k)))\n"
                        "        ({0}_x0 (at {3} {4}))\n",
                        pfx,
                        m,
                        angScale,
                        srcBuf,
                        smemAddr(jst::fmt::format("{0}_b", pfx))
                    );
                    for (U64 p = 1; p < r; ++p) {
                        const std::string aExpr = (p == 1)
                            ? jst::fmt::format("{0}_ang", pfx)
                            : jst::fmt::format("(* {0}_ang {1}.0f)", pfx, p);
                        const std::string srcIdx = jst::fmt::format("(+ {0}_b {1}u32)", pfx, p * bCount);
                        src += jst::fmt::format(
                            "        ({0}_x{1} (* (at {2} {3}) (cf32 (cos {4}) (sin {4}))))\n",
                            pfx,
                            p,
                            srcBuf,
                            smemAddr(srcIdx),
                            aExpr
                        );
                    }
                }
                src += EmitRadixButterflyBindings(pfx, r, sign);
                if (m == 1) {
                    src += jst::fmt::format("        ({0}_d0 (* {0}_j {1}u32)))\n", pfx, rm);
                } else {
                    src += jst::fmt::format("        ({0}_d0 (+ (* {0}_j {1}u32) {0}_k)))\n", pfx, rm);
                }
                for (U64 p = 0; p < r; ++p) {
                    const std::string dstIdx = (p == 0)
                        ? jst::fmt::format("{0}_d0", pfx)
                        : jst::fmt::format("(+ {0}_d0 {1}u32)", pfx, p * m);
                    src += jst::fmt::format("        (set! (at {0} {1}) {2}_y{3})\n", dstBuf, smemAddr(dstIdx), pfx, p);
                }
                src += needsGuard ? "      )))\n" : "      ))\n";
            }
            src += "    (barrier)\n";
        } else {
            src += "    (let (\n";
            for (U64 it = 0; it < maxIters; ++it) {
                const U64 off = it * threadRows;
                const bool needsGuard = ((it + 1) * threadRows > bCount);
                const std::string pfx = jst::fmt::format("s{0}_i{1}", s, it);
                const std::string rawB = (off == 0)
                    ? std::string(rowVar)
                    : jst::fmt::format("(+ {0} {1}u32)", rowVar, off);
                if (needsGuard) {
                    src += jst::fmt::format(
                        "      ({0}_raw {1})\n"
                        "      ({0}_ok (< {0}_raw {2}u32))\n"
                        "      ({0}_b (select {0}_ok {0}_raw 0u32))\n",
                        pfx,
                        rawB,
                        bCount
                    );
                } else {
                    src += jst::fmt::format("      ({0}_b {1})\n", pfx, rawB);
                }
                if (m == 1) {
                    src += jst::fmt::format("      ({0}_j {0}_b)\n", pfx);
                    for (U64 p = 0; p < r; ++p) {
                        const std::string srcIdx = (p == 0)
                            ? jst::fmt::format("{0}_b", pfx)
                            : jst::fmt::format("(+ {0}_b {1}u32)", pfx, p * bCount);
                        src += jst::fmt::format("      ({0}_x{1} (at buf0 {2}))\n", pfx, p, smemAddr(srcIdx));
                    }
                } else {
                    src += jst::fmt::format(
                        "      ({0}_k (% {0}_b {1}u32))\n"
                        "      ({0}_j (/ {0}_b {1}u32))\n"
                        "      ({0}_ang (* {2:.9g}f (cast F32 {0}_k)))\n"
                        "      ({0}_x0 (at buf0 {3}))\n",
                        pfx,
                        m,
                        angScale,
                        smemAddr(jst::fmt::format("{0}_b", pfx))
                    );
                    for (U64 p = 1; p < r; ++p) {
                        const std::string aExpr = (p == 1)
                            ? jst::fmt::format("{0}_ang", pfx)
                            : jst::fmt::format("(* {0}_ang {1}.0f)", pfx, p);
                        const std::string srcIdx = jst::fmt::format("(+ {0}_b {1}u32)", pfx, p * bCount);
                        src += jst::fmt::format(
                            "      ({0}_x{1} (* (at buf0 {2}) (cf32 (cos {3}) (sin {3}))))\n",
                            pfx,
                            p,
                            smemAddr(srcIdx),
                            aExpr
                        );
                    }
                }
                src += EmitRadixButterflyBindings(pfx, r, sign);
                if (m == 1) {
                    src += jst::fmt::format("      ({0}_d0 (* {0}_j {1}u32))\n", pfx, rm);
                } else {
                    src += jst::fmt::format("      ({0}_d0 (+ (* {0}_j {1}u32) {0}_k))\n", pfx, rm);
                }
            }
            src += "    )\n";
            src += "      (barrier)\n";
            for (U64 it = 0; it < maxIters; ++it) {
                const bool needsGuard = ((it + 1) * threadRows > bCount);
                const std::string pfx = jst::fmt::format("s{0}_i{1}", s, it);
                if (needsGuard) {
                    src += jst::fmt::format("      (when {0}_ok\n", pfx);
                }
                for (U64 p = 0; p < r; ++p) {
                    const std::string dstIdx = (p == 0)
                        ? jst::fmt::format("{0}_d0", pfx)
                        : jst::fmt::format("(+ {0}_d0 {1}u32)", pfx, p * m);
                    src += jst::fmt::format("        (set! (at buf0 {0}) {1}_y{2})\n", smemAddr(dstIdx), pfx, p);
                }
                if (needsGuard) {
                    src += "      )\n";
                }
            }
            src += "      (barrier))\n";
        }
        m = rm;
    }

    const char* finalBuf = (useTwoBuffers && (radices.size() % 2 == 1)) ? "buf1" : "buf0";
    for (U64 it = 0; it < loadIters; ++it) {
        const U64 off = it * threadRows;
        const std::string idxExpr = (off == 0)
            ? std::string(rowVar)
            : jst::fmt::format("(+ {0} {1}u32)", rowVar, off);
        const bool needsRowGuard = ((it + 1) * threadRows > n);
        const std::string siSmem = smemAddr("si");

        std::string storeStmt;
        if (mode == SharedFftMode::C2C) {
            storeStmt = jst::fmt::format(
                "(store output {0} (at {1} {2}))",
                outOffset("(cast U64 si)"),
                finalBuf,
                siSmem
            );
        } else if (mode == SharedFftMode::PackedC2R) {
            storeStmt = jst::fmt::format(
                "(let ((v (at {0} {1}))\n"
                "              (o2 (* (cast U64 si) 2u64)))\n"
                "          (store output {2} v.re)\n"
                "          (store output {3} v.im))",
                finalBuf,
                siSmem,
                outOffset("o2"),
                outOffset("(+ o2 1u64)")
            );
        } else {
            const std::string generalUnpack = jst::fmt::format(
                "(let ((a (at {0} {1}))\n"
                "                  (b0 (at {0} {2}))\n"
                "                  (aHalfRe (* 0.5f a.re))\n"
                "                  (aHalfIm (* 0.5f a.im))\n"
                "                  (bHalfRe (* 0.5f b0.re))\n"
                "                  (bHalfIm (* 0.5f b0.im))\n"
                "                  (eRe (+ aHalfRe bHalfRe))\n"
                "                  (eIm (- aHalfIm bHalfIm))\n"
                "                  (oRe (+ aHalfIm bHalfIm))\n"
                "                  (oIm (- bHalfRe aHalfRe))\n"
                "                  (ang (* {3:.9g}f (cast F32 si)))\n"
                "                  (c (cos ang))\n"
                "                  (s (sin ang)))\n"
                "              (store output {4}\n"
                "                     (cf32 (+ eRe (- (* c oRe) (* s oIm)))\n"
                "                           (+ eIm (+ (* c oIm) (* s oRe))))))",
                finalBuf,
                siSmem,
                smemAddr(jst::fmt::format("(- {0}u32 si)", n)),
                -packStep,
                outOffset("(cast U64 si)")
            );
            if (it == 0) {
                storeStmt = jst::fmt::format(
                    "(if (== si 0u32)\n"
                    "            (let ((z0 (at {0} {1})))\n"
                    "              (store output outBase (cf32 (+ z0.re z0.im) 0.0f))\n"
                    "              (store output {2} (cf32 (- z0.re z0.im) 0.0f)))\n"
                    "            {3})",
                    finalBuf,
                    siSmem,
                    outOffset(jst::fmt::format("{0}u64", n)),
                    generalUnpack
                );
            } else {
                storeStmt = generalUnpack;
            }
        }

        src += jst::fmt::format("    (let ((si {0}))\n", idxExpr);
        if (needsRowGuard) {
            src += jst::fmt::format("      (when (< si {0}u32)\n", n);
        }
        if (needsColumnGuard) {
            src += jst::fmt::format(
                "        (when colValid\n"
                "          {0})\n",
                storeStmt
            );
        } else {
            src += jst::fmt::format("        {0}\n", storeStmt);
        }
        src += needsRowGuard ? "      ))\n" : "    )\n";
    }
    src += "  ))\n";
    return src;
}

U64 MulModU64(U64 a, U64 b, const U64 mod) {
    U64 res = 0;
    a %= mod;
    while (b > 0) {
        if (b & 1ULL) {
            res = (res >= mod - a) ? (res - (mod - a)) : (res + a);
        }
        a = (a >= mod - a) ? (a - (mod - a)) : (a + a);
        b >>= 1;
    }
    return res;
}

U64 NextPowerOfTwo(U64 n) {
    if (n <= 2) {
        return 2;
    }
    return std::bit_ceil(n);
}

U64 ChooseFourStepPacking(const U64 fftLength,
                          const U64 otherDim,
                          const bool radix4,
                          const U64 maxSharedBytes,
                          const U64 maxWorkgroupSize) {
    const U64 threadsPerFft = radix4 ? (fftLength / 4) : (fftLength / 2);
    const U64 maxThreads = std::min(kMaxFourStepThreads, maxWorkgroupSize);
    const U64 sharedLimit = std::min(kMaxFourStepSharedBytes, maxSharedBytes);
    U64 pack = 1;
    while ((pack * 2) <= otherDim &&
           (pack * 2) * threadsPerFft <= maxThreads &&
           (pack * 2) * (fftLength + 1) * (2 * sizeof(CF32)) <= sharedLimit) {
        pack *= 2;
    }
    return pack;
}

bool CanUseFourStep(const U64 fftLength,
                    const U64 batchCount,
                    const U64 maxSharedBytes,
                    const U64 maxWorkgroupSize,
                    const U64 maxGridSizeX,
                    U64& n1,
                    U64& n2,
                    U64& columnsPerBlock,
                    U64& rowsPerBlock) {
    if (fftLength < 4 || fftLength > kMaxFourStepFftSize) {
        return false;
    }

    const U64 logM = static_cast<U64>(std::countr_zero(fftLength));
    const U64 logN1 = (logM + 1) / 2;
    const U64 logN2 = logM - logN1;
    const U64 candidateN1 = U64{1} << logN1;
    const U64 candidateN2 = U64{1} << logN2;
    const bool radix4Pass1 = (logN1 >= 4) && (logN1 % 2 == 0);
    const bool radix4Pass2 = (logN2 >= 4) && (logN2 % 2 == 0);
    const U64 threads1 = radix4Pass1 ? (candidateN1 / 4) : (candidateN1 / 2);
    const U64 threads2 = radix4Pass2 ? (candidateN2 / 4) : (candidateN2 / 2);
    if (threads1 > maxWorkgroupSize || threads2 > maxWorkgroupSize) {
        return false;
    }
    if (2 * candidateN1 * sizeof(CF32) > maxSharedBytes ||
        2 * candidateN2 * sizeof(CF32) > maxSharedBytes) {
        return false;
    }

    const U64 candidateColumnsPerBlock = ChooseFourStepPacking(candidateN1,
                                                               candidateN2,
                                                               radix4Pass1,
                                                               maxSharedBytes,
                                                               maxWorkgroupSize);
    const U64 candidateRowsPerBlock = ChooseFourStepPacking(candidateN2,
                                                            candidateN1,
                                                            radix4Pass2,
                                                            maxSharedBytes,
                                                            maxWorkgroupSize);
    U64 gridPass1 = 0;
    U64 gridPass2 = 0;
    if (!detail::CheckedMultiply(batchCount, candidateN2 / candidateColumnsPerBlock, gridPass1) ||
        !detail::CheckedMultiply(batchCount, candidateN1 / candidateRowsPerBlock, gridPass2) ||
        gridPass1 > maxGridSizeX ||
        gridPass2 > maxGridSizeX) {
        return false;
    }

    n1 = candidateN1;
    n2 = candidateN2;
    columnsPerBlock = candidateColumnsPerBlock;
    rowsPerBlock = candidateRowsPerBlock;
    return true;
}

void HostRadix2Fft(std::vector<CF64>& data, const CF64* twiddles) {
    const std::size_t n = data.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const F64 angle = -2.0 * std::numbers::pi / static_cast<F64>(len);
        const CF64 wlen(std::cos(angle), std::sin(angle));
        for (std::size_t i = 0; i < n; i += len) {
            CF64 w(1.0, 0.0);
            for (std::size_t j = 0; j < len / 2; ++j) {
                const auto u = data[i + j];
                const auto v = data[i + j + len / 2] * (twiddles ? twiddles[j * (n / len)] : w);
                data[i + j] = u + v;
                data[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

template<typename T>
void BuildBluesteinTables(const U64 transformLength,
                          const U64 fftLength,
                          const bool forward,
                          T* chirpHost,
                          T* chirpFftHost,
                          const CF64* twiddles) {
    const F64 sign = forward ? -1.0 : 1.0;
    std::vector<CF64> bHost(fftLength, {0.0, 0.0});
    const U64 twoN = 2 * transformLength;
    for (U64 k = 0; k < transformLength; ++k) {
        const U64 rem = MulModU64(k, k, twoN);
        const F64 angle = sign * std::numbers::pi * static_cast<F64>(rem) /
                          static_cast<F64>(transformLength);
        const F64 c = std::cos(angle);
        const F64 s = std::sin(angle);
        chirpHost[k] = T(CF64(c, s));
        const CF64 bVal(c, -s);
        bHost[k] = bVal;
        if (k > 0) {
            bHost[fftLength - k] = bVal;
        }
    }
    HostRadix2Fft(bHost, twiddles);
    const F64 invM = 1.0 / static_cast<F64>(fftLength);
    for (U64 k = 0; k < fftLength; ++k) {
        chirpFftHost[k] = T(bHost[k] * invM);
    }
}

struct GlobalFftScalars {
    U64 batchSize;
    U32 stage;
};

StridedTiling ChooseStridedTiling(const U64 fftLength,
                                  const U64 inner,
                                  const U64 maxSharedBytes,
                                  const U64 maxWorkgroupSize) {
    StridedTiling tiling;
    const U64 sharedBudget = std::min(kMaxStridedSharedBytes, maxSharedBytes);
    const U64 workgroupLimit = std::bit_floor(std::max(U64{1}, maxWorkgroupSize));
    const U64 maxTile = std::min(kMaxStridedTile, workgroupLimit);
    U64 tile = 1;
    for (U64 candidate = maxTile; candidate >= 1; candidate >>= 1) {
        if (candidate > 1 && (candidate / 2) >= inner) {
            continue;
        }
        if (2 * fftLength * candidate * sizeof(CF32) <= sharedBudget) {
            tile = candidate;
            break;
        }
    }

    bool useTwoBuffers = (2 * fftLength * tile * sizeof(CF32) <= sharedBudget);
    if (tile < kSingleBufferStridedTile &&
        inner >= kSingleBufferStridedTile &&
        maxTile >= kSingleBufferStridedTile &&
        fftLength * kSingleBufferStridedTile * sizeof(CF32) <= sharedBudget) {
        tile = kSingleBufferStridedTile;
        useTwoBuffers = false;
    } else if (!useTwoBuffers) {
        tile = 1;
        for (U64 candidate = maxTile; candidate >= 1; candidate >>= 1) {
            if (candidate > 1 && (candidate / 2) >= inner) {
                continue;
            }
            if (fftLength * candidate * sizeof(CF32) <= sharedBudget) {
                tile = candidate;
                break;
            }
        }
    }

    const U64 maxThreads = std::min(kThreadsPerBlock, workgroupLimit);
    const U64 maxRows = std::max(U64{1}, maxThreads / tile);
    const U64 minRows = std::min(maxRows, std::max(U64{1}, kMinStridedBlockDim / tile));
    const U64 targetRows = NextPowerOfTwo(fftLength);
    const U64 threadRows = std::clamp(targetRows, minRows, maxRows);

    tiling.columnTile = tile;
    tiling.blockDim = threadRows * tile;
    tiling.useTwoBuffers = useTwoBuffers;
    return tiling;
}

TransformType ResolveTransformType(const DataType inputDtype,
                                   const DataType outputDtype) {
    if (IsDataTypeComplex(inputDtype) && !IsDataTypeComplex(outputDtype)) {
        return TransformType::C2R;
    }
    if (IsDataTypeComplex(inputDtype)) {
        return TransformType::C2C;
    }
    if (IsDataTypeComplex(outputDtype)) {
        return TransformType::R2C;
    }
    return TransformType::R2R;
}

DirectSharedPlan PlanSharedMixedRadix(const DataType inputDtype,
                                      const DataType outputDtype,
                                      const bool inputContiguous,
                                      const Shape& inputShape,
                                      const Shape& outputShape,
                                      const Index resolvedAxis,
                                      const U64 maxSharedBytes,
                                      const U64 maxWorkgroupSize) {
    DirectSharedPlan plan;
    if (!inputContiguous || (inputDtype != DataType::F32 && inputDtype != DataType::CF32)) {
        return plan;
    }

    const TransformType transformType = ResolveTransformType(inputDtype, outputDtype);
    const U64 transformLength = (transformType == TransformType::C2R)
        ? outputShape[resolvedAxis]
        : inputShape[resolvedAxis];
    if (transformLength <= 1) {
        return plan;
    }

    SharedFftMode mode = SharedFftMode::C2C;
    U64 fftLength = transformLength;
    if (transformType == TransformType::R2C || transformType == TransformType::C2R) {
        if ((transformLength % 2) != 0 || transformLength < 4) {
            return plan;
        }
        mode = (transformType == TransformType::R2C)
            ? SharedFftMode::PackedR2C
            : SharedFftMode::PackedC2R;
        fftLength = transformLength / 2;
    } else if (transformType != TransformType::C2C) {
        return plan;
    }

    std::vector<U64> radices;
    if (fftLength > kMaxMixedRadixSharedSize ||
        fftLength * sizeof(CF32) > maxSharedBytes ||
        !Factor5Smooth(fftLength, radices)) {
        return plan;
    }

    U64 outer = 1;
    for (Index axis = 0; axis < resolvedAxis; ++axis) {
        outer *= inputShape[axis];
    }
    U64 inner = 1;
    for (Index axis = resolvedAxis + 1; axis < inputShape.size(); ++axis) {
        inner *= inputShape[axis];
    }

    plan.enabled = true;
    plan.mode = mode;
    plan.fftLength = fftLength;
    plan.radices = std::move(radices);
    plan.outer = outer;
    plan.inner = inner;

    if (inner == 1) {
        plan.columnTile = 1;
        plan.blockDim = ChooseMixedRadixBlockDim(fftLength, maxWorkgroupSize);
        plan.useTwoBuffers = (fftLength <= kMaxSharedFftSize) &&
                             (2 * fftLength * sizeof(CF32) <= maxSharedBytes);
        plan.gridX = outer;
    } else {
        const auto tiling = ChooseStridedTiling(fftLength, inner, maxSharedBytes, maxWorkgroupSize);
        plan.columnTile = tiling.columnTile;
        plan.blockDim = tiling.blockDim;
        plan.useTwoBuffers = tiling.useTwoBuffers;
        const U64 columnBlocks = (inner + tiling.columnTile - 1) / tiling.columnTile;
        plan.gridX = outer * columnBlocks;
    }

    return plan;
}

}  // namespace

template<DeviceType D>
struct FftImplSamurai : public FftImpl,
                        public SamuraiRuntimeContext<D>,
                        public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result destroy() final;
    Result computeInitialize() override;
    void computePlan(Samurai::Plan& plan) const override;
    Result computeDeinitialize() override;

 private:
    Result createTables();

    SamuraiFftPlan validatedPlan;
    SamuraiFftPlan executionPlan;

    bool sharedFwdCreated = false;
    bool sharedInvCreated = false;
    bool fourStep1FwdCreated = false;
    bool fourStep2FwdCreated = false;
    bool fourStep1InvCreated = false;
    bool fourStep2InvCreated = false;
    bool globalFwdCreated = false;
    bool globalInvCreated = false;
    bool gatherCreated = false;
    bool scatterCreated = false;
    bool bluesteinMulCreated = false;
    bool copyOneCreated = false;

    Tensor bufA;
    Tensor bufB;
    Tensor bufTmp;
    Tensor chirpTensor;
    Tensor chirpFftTensor;
    Tensor twiddleTensor;
};

template<DeviceType D>
Result FftImplSamurai<D>::validate() {
    validatedPlan = {};

    JST_CHECK(FftImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    const bool doublePrecision = inputTensor.dtype() == DataType::F64 || inputTensor.dtype() == DataType::CF64;
    if (!doublePrecision && inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    if (doublePrecision && !this->supportsFloat64()) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Input data type '{}' requires FP64 support on '{}'.",
                  inputTensor.dtype(),
                  D);
        return Result::ERROR;
    }

    if (doublePrecision && !this->supportsInt64()) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Input data type '{}' requires 64-bit indexing on '{}'.",
                  inputTensor.dtype(),
                  D);
        return Result::ERROR;
    }

    if (inputTensor.rank() > std::numeric_limits<I32>::max()) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Transform rank exceeds limits.");
        return Result::ERROR;
    }

    U64 alignedOutputSize = 0;
    if (!detail::CheckedPageAlignedSize(validatedOutputSizeBytes, alignedOutputSize)) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Output allocation size is too large.");
        return Result::ERROR;
    }

    const U64 maxGridSizeX = this->maxGridSize().x;
    const U64 maxBufferRange = this->maxStorageBufferRange();
    const U64 maxSharedBytes = this->maxSharedMemoryBytes();
    const U64 maxWorkgroupSize = this->maxWorkgroupSize();

    if (inputTensor.sizeBytes() > maxBufferRange) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Input size ({} bytes) exceeds the storage buffer limit ({} bytes).",
                  inputTensor.sizeBytes(),
                  maxBufferRange);
        return Result::ERROR;
    }

    if (inputTensor.buffer().sizeBytes() > maxBufferRange) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Input backing buffer size ({} bytes) exceeds the storage buffer limit ({} bytes).",
                  inputTensor.buffer().sizeBytes(),
                  maxBufferRange);
        return Result::ERROR;
    }

    if (validatedOutputSizeBytes > maxBufferRange) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Output size ({} bytes) exceeds the storage buffer limit ({} bytes).",
                  validatedOutputSizeBytes,
                  maxBufferRange);
        return Result::ERROR;
    }

    SamuraiFftPlan plan;
    plan.complexType = doublePrecision ? DataType::CF64 : DataType::CF32;
    plan.transformType = ResolveTransformType(inputTensor.dtype(), validatedOutputDataType);
    plan.transformLength = (plan.transformType == TransformType::C2R)
        ? validatedOutputShape[validatedResolvedAxis]
        : inputTensor.shape(validatedResolvedAxis);
    plan.batchSize = validatedOutputElementCount / validatedOutputShape[validatedResolvedAxis];
    plan.linearBlockDim = ChooseLinearBlockDim(maxWorkgroupSize);

    if (plan.transformLength <= 1) {
        const U64 copyBlocks = BlocksFor(plan.batchSize, plan.linearBlockDim);
        if (copyBlocks > maxGridSizeX) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Copy grid ({} blocks) exceeds the device grid limit ({}).",
                      copyBlocks,
                      maxGridSizeX);
            return Result::ERROR;
        }
        plan.fftLength = 1;
        plan.pow2Strategy = Pow2Strategy::MixedRadixShared;
        validatedPlan = std::move(plan);

        return Result::SUCCESS;
    }

    const auto directPlan = PlanSharedMixedRadix(inputTensor.dtype(),
                                                 validatedOutputDataType,
                                                 inputTensor.contiguous(),
                                                 inputTensor.shape(),
                                                 validatedOutputShape,
                                                 validatedResolvedAxis,
                                                 maxSharedBytes,
                                                 maxWorkgroupSize);
    if (directPlan.enabled) {
        if (directPlan.gridX > maxGridSizeX) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Direct FFT grid ({} blocks) exceeds the device grid limit ({}).",
                      directPlan.gridX,
                      maxGridSizeX);
            return Result::ERROR;
        }
        plan.pow2Strategy = Pow2Strategy::MixedRadixShared;
        plan.useDirectPath = true;
        plan.sharedMode = directPlan.mode;
        plan.fftLength = directPlan.fftLength;
        plan.mixedRadices = directPlan.radices;
        plan.mixedBlockDim = directPlan.blockDim;
        plan.sharedInner = directPlan.inner;
        plan.sharedOuter = directPlan.outer;
        plan.sharedColumnTile = directPlan.columnTile;
        plan.sharedGridX = directPlan.gridX;
        plan.sharedUseTwoBuffers = directPlan.useTwoBuffers;
        validatedPlan = std::move(plan);

        return Result::SUCCESS;
    }

    std::vector<U64> smoothRadices;
    const bool isMixedRadix = !doublePrecision &&
                              plan.transformLength <= kMaxMixedRadixSharedSize &&
                              plan.transformLength * sizeof(CF32) <= maxSharedBytes &&
                              Factor5Smooth(plan.transformLength, smoothRadices);
    const bool isPow2 = IsPowerOfTwo(plan.transformLength);
    if (!isMixedRadix && !isPow2 && plan.transformLength > (std::numeric_limits<U64>::max() / 4)) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Transform length exceeds Bluestein range.");
        return Result::ERROR;
    }

    plan.useBluestein = (doublePrecision || !isMixedRadix) && !isPow2;
    plan.fftLength = plan.useBluestein ? NextPowerOfTwo(2 * plan.transformLength - 1) : plan.transformLength;

    U64 scratchElems = 0;
    U64 scratchBytes = 0;
    U64 alignedScratch = 0;
    if (!detail::CheckedMultiply(plan.batchSize, plan.fftLength, scratchElems) ||
        !detail::CheckedMultiply(scratchElems, doublePrecision ? sizeof(CF64) : sizeof(CF32), scratchBytes) ||
        !detail::CheckedPageAlignedSize(scratchBytes, alignedScratch)) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Scratch allocation size is too large.");
        return Result::ERROR;
    }

    if (scratchBytes > maxBufferRange) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Scratch size ({} bytes) exceeds the storage buffer limit ({} bytes).",
                  scratchBytes,
                  maxBufferRange);
        return Result::ERROR;
    }

    if (doublePrecision) {
        plan.pow2Strategy = Pow2Strategy::Global;
    } else if (isMixedRadix) {
        plan.mixedRadices = std::move(smoothRadices);
        plan.mixedBlockDim = ChooseMixedRadixBlockDim(plan.fftLength, maxWorkgroupSize);
        plan.sharedUseTwoBuffers = (plan.fftLength <= kMaxSharedFftSize) &&
                                   (2 * plan.fftLength * sizeof(CF32) <= maxSharedBytes);
        plan.pow2Strategy = Pow2Strategy::MixedRadixShared;
    } else if (plan.useBluestein &&
               plan.fftLength <= kMaxMixedRadixSharedSize &&
               plan.fftLength * sizeof(CF32) <= maxSharedBytes) {
        Factor5Smooth(plan.fftLength, plan.mixedRadices);
        plan.mixedBlockDim = ChooseMixedRadixBlockDim(plan.fftLength, maxWorkgroupSize);
        plan.sharedUseTwoBuffers = (plan.fftLength <= kMaxSharedFftSize) &&
                                   (2 * plan.fftLength * sizeof(CF32) <= maxSharedBytes);
        plan.pow2Strategy = Pow2Strategy::MixedRadixShared;
    } else if (CanUseFourStep(plan.fftLength,
                              plan.batchSize,
                              maxSharedBytes,
                              maxWorkgroupSize,
                              maxGridSizeX,
                              plan.fourStepN1,
                              plan.fourStepN2,
                              plan.fourStepColumnsPerBlock,
                              plan.fourStepRowsPerBlock)) {
        plan.pow2Strategy = Pow2Strategy::FourStep;
    } else {
        plan.pow2Strategy = Pow2Strategy::Global;
    }

    plan.useDirectPath = ((plan.transformType == TransformType::C2C) ||
                          ((plan.transformType == TransformType::R2C ||
                            (plan.transformType == TransformType::R2R && candidate()->forward)) &&
                           plan.pow2Strategy == Pow2Strategy::FourStep)) &&
                         !plan.useBluestein &&
                         (plan.pow2Strategy != Pow2Strategy::Global) &&
                         inputTensor.contiguous() &&
                         (validatedResolvedAxis == inputTensor.rank() - 1);

    if (!plan.useDirectPath) {
        const U64 scratchBlocks = BlocksFor(scratchElems, plan.linearBlockDim);
        if (scratchBlocks > maxGridSizeX) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Scratch layout grid ({} blocks) exceeds the device grid limit ({}).",
                      scratchBlocks,
                      maxGridSizeX);
            return Result::ERROR;
        }
        const U64 outputBlocks = BlocksFor(validatedOutputElementCount, plan.linearBlockDim);
        if (outputBlocks > maxGridSizeX) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Output layout grid ({} blocks) exceeds the device grid limit ({}).",
                      outputBlocks,
                      maxGridSizeX);
            return Result::ERROR;
        }
    }

    if (plan.pow2Strategy == Pow2Strategy::MixedRadixShared && plan.batchSize > maxGridSizeX) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Batch count ({}) exceeds the device grid limit ({}).",
                  plan.batchSize,
                  maxGridSizeX);
        return Result::ERROR;
    }

    if (plan.pow2Strategy == Pow2Strategy::Global) {
        const U64 globalBlocks = BlocksFor(plan.batchSize * (plan.fftLength / 2), plan.linearBlockDim);
        if (globalBlocks > maxGridSizeX) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Global FFT grid ({} blocks) exceeds the device grid limit ({}).",
                      globalBlocks,
                      maxGridSizeX);
            return Result::ERROR;
        }
    }

    validatedPlan = std::move(plan);

    return Result::SUCCESS;
}

template<DeviceType D>
Result FftImplSamurai<D>::create() {
    JST_CHECK(FftImpl::create());

    executionPlan = validatedPlan;

    if (executionPlan.transformLength <= 1 || executionPlan.useDirectPath) {
        return Result::SUCCESS;
    }

    JST_CHECK(createTables());

    return Result::SUCCESS;
}

template<DeviceType D>
Result FftImplSamurai<D>::createTables() {
    Buffer::Config tableConfig{};
    tableConfig.residency = Residency::Shared;
    Tensor twiddleCpu;
    if (executionPlan.complexType == DataType::CF64) {
        JST_CHECK(twiddleCpu.create(DeviceType::CPU, executionPlan.complexType, {executionPlan.fftLength}));
        auto* twiddles = twiddleCpu.data<CF64>();
        const F64 step = -2.0 * std::numbers::pi / static_cast<F64>(executionPlan.fftLength);
        for (U64 k = 0; k < executionPlan.fftLength; ++k) {
            twiddles[k] = std::polar(1.0, step * static_cast<F64>(k));
        }
        JST_CHECK(twiddleTensor.create(device(), executionPlan.complexType, {executionPlan.fftLength}, tableConfig));
        JST_CHECK(twiddleTensor.copyFrom(twiddleCpu));
    }

    if (executionPlan.useBluestein) {
        Tensor chirpCpu;
        Tensor chirpFftCpu;
        JST_CHECK(chirpCpu.create(DeviceType::CPU, executionPlan.complexType, {executionPlan.transformLength}));
        JST_CHECK(chirpFftCpu.create(DeviceType::CPU, executionPlan.complexType, {executionPlan.fftLength}));
        if (executionPlan.complexType == DataType::CF64) {
            BuildBluesteinTables(executionPlan.transformLength,
                                 executionPlan.fftLength,
                                 forward,
                                 chirpCpu.data<CF64>(),
                                 chirpFftCpu.data<CF64>(),
                                 twiddleCpu.data<CF64>());
        } else {
            BuildBluesteinTables(executionPlan.transformLength,
                                 executionPlan.fftLength,
                                 forward,
                                 chirpCpu.data<CF32>(),
                                 chirpFftCpu.data<CF32>(),
                                 nullptr);
        }

        JST_CHECK(chirpTensor.create(device(), executionPlan.complexType, {executionPlan.transformLength}, tableConfig));
        JST_CHECK(chirpFftTensor.create(device(), executionPlan.complexType, {executionPlan.fftLength}, tableConfig));
        JST_CHECK(chirpTensor.copyFrom(chirpCpu));
        JST_CHECK(chirpFftTensor.copyFrom(chirpFftCpu));
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result FftImplSamurai<D>::destroy() {
    chirpTensor = {};
    chirpFftTensor = {};
    twiddleTensor = {};

    return FftImpl::destroy();
}

template<DeviceType D>
Result FftImplSamurai<D>::computeInitialize() {
    if (output.size() == 0 || executionPlan.batchSize == 0) {
        return Result::SUCCESS;
    }

    if (executionPlan.transformLength == 1) {
        const Samurai::SpecMap copySpecs = {
            {"BLOCK_DIM", executionPlan.linearBlockDim},
            {"IN_T", input.dtype()},
            {"OUT_T", output.dtype()},
            {"N_TOTAL", output.size()},
            {"RANK", static_cast<U64>(input.rank())},
            {"IS_R2C", executionPlan.transformType == TransformType::R2C},
            {"IS_C2R", executionPlan.transformType == TransformType::C2R},
            {"SHAPE", std::vector<U64>(input.shape().begin(), input.shape().end())},
            {"STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
        };
        JST_CHECK(this->createKernel(kCopyOneKernelName, kCopyOneKernelSource, copySpecs));
        copyOneCreated = true;

        return Result::SUCCESS;
    }

    const auto compilePow2 = [&](const bool isForward) -> Result {
        const F64 sign = isForward ? -1.0 : 1.0;

        if (executionPlan.pow2Strategy == Pow2Strategy::MixedRadixShared) {
            const char* kname = isForward ? kSharedFwdKernelName : kSharedInvKernelName;
            const std::string src = executionPlan.useDirectPath
                ? BuildMixedRadixSharedFftSource(executionPlan.fftLength,
                                                 executionPlan.mixedRadices,
                                                 sign,
                                                 executionPlan.mixedBlockDim,
                                                 executionPlan.sharedMode,
                                                 executionPlan.sharedInner,
                                                 executionPlan.sharedOuter,
                                                 executionPlan.sharedColumnTile,
                                                 executionPlan.sharedUseTwoBuffers)
                : BuildMixedRadixSharedFftSource(executionPlan.fftLength,
                                                 executionPlan.mixedRadices,
                                                 sign,
                                                 executionPlan.mixedBlockDim,
                                                 SharedFftMode::C2C,
                                                 1,
                                                 executionPlan.batchSize,
                                                 1,
                                                 executionPlan.sharedUseTwoBuffers);
            JST_CHECK(this->createKernel(kname, src));
            if (isForward) { sharedFwdCreated = true; } else { sharedInvCreated = true; }

            return Result::SUCCESS;
        }

        if (executionPlan.pow2Strategy == Pow2Strategy::FourStep) {
            const char* k1 = isForward ? kFourStep1FwdKernelName : kFourStep1InvKernelName;
            const char* k2 = isForward ? kFourStep2FwdKernelName : kFourStep2InvKernelName;
            const U64 log1 = static_cast<U64>(std::countr_zero(executionPlan.fourStepN1));
            const U64 log2 = static_cast<U64>(std::countr_zero(executionPlan.fourStepN2));
            const bool directRealIn = executionPlan.useDirectPath &&
                (executionPlan.transformType == TransformType::R2C ||
                 (executionPlan.transformType == TransformType::R2R && forward));
            const U64 directOutMode = !executionPlan.useDirectPath ? 0 :
                (executionPlan.transformType == TransformType::R2C ? 1 :
                 (executionPlan.transformType == TransformType::R2R ? 2 : 0));
            const bool r4Pass1 = (log1 >= 4) && (log1 % 2 == 0);
            const bool r4Pass2 = (log2 >= 4) && (log2 % 2 == 0);
            const U64 smemStride1 = (executionPlan.fourStepColumnsPerBlock > 1)
                ? (executionPlan.fourStepN1 + 1)
                : executionPlan.fourStepN1;
            const U64 smemStride2 = (executionPlan.fourStepRowsPerBlock > 1)
                ? (executionPlan.fourStepN2 + 1)
                : executionPlan.fourStepN2;
            if (r4Pass1) {
                const Samurai::SpecMap s1 = {
                    {"SRC_T", directRealIn ? DataType::F32 : DataType::CF32},
                    {"IS_REAL_IN", directRealIn},
                    {"N1", executionPlan.fourStepN1},
                    {"Q1", executionPlan.fourStepN1 / 4},
                    {"STAGES1", log1 / 2},
                    {"N2", executionPlan.fourStepN2},
                    {"M", executionPlan.fftLength},
                    {"CPB", executionPlan.fourStepColumnsPerBlock},
                    {"COL_BLOCKS", executionPlan.fourStepN2 / executionPlan.fourStepColumnsPerBlock},
                    {"BLOCK_DIM", executionPlan.fourStepColumnsPerBlock * (executionPlan.fourStepN1 / 4)},
                    {"SMEM_STRIDE", smemStride1},
                    {"SMEM_ELEMS", executionPlan.fourStepColumnsPerBlock * smemStride1},
                    {"SIGN", sign},
                    {"IS_FWD", isForward},
                    {"TWO_PI_OVER_M", sign * 2.0 * std::numbers::pi / static_cast<F64>(executionPlan.fftLength)},
                };
                JST_CHECK(this->createKernel(k1, kFourStepPass1Radix4KernelSource, s1));
            } else {
                const Samurai::SpecMap s1 = {
                    {"SRC_T", directRealIn ? DataType::F32 : DataType::CF32},
                    {"IS_REAL_IN", directRealIn},
                    {"N1", executionPlan.fourStepN1},
                    {"HALF1", executionPlan.fourStepN1 / 2},
                    {"LOG1", log1},
                    {"N2", executionPlan.fourStepN2},
                    {"M", executionPlan.fftLength},
                    {"CPB", executionPlan.fourStepColumnsPerBlock},
                    {"COL_BLOCKS", executionPlan.fourStepN2 / executionPlan.fourStepColumnsPerBlock},
                    {"BLOCK_DIM", executionPlan.fourStepColumnsPerBlock * (executionPlan.fourStepN1 / 2)},
                    {"SMEM_STRIDE", smemStride1},
                    {"SMEM_ELEMS", executionPlan.fourStepColumnsPerBlock * smemStride1},
                    {"SIGN", sign},
                    {"TWO_PI_OVER_M", sign * 2.0 * std::numbers::pi / static_cast<F64>(executionPlan.fftLength)},
                };
                JST_CHECK(this->createKernel(k1, kFourStepPass1KernelSource, s1));
            }
            if (isForward) { fourStep1FwdCreated = true; } else { fourStep1InvCreated = true; }
            if (r4Pass2) {
                const Samurai::SpecMap s2 = {
                    {"DST_T", (directOutMode == 2) ? DataType::F32 : DataType::CF32},
                    {"N1", executionPlan.fourStepN1},
                    {"N2", executionPlan.fourStepN2},
                    {"Q2", executionPlan.fourStepN2 / 4},
                    {"STAGES2", log2 / 2},
                    {"M", executionPlan.fftLength},
                    {"OUT_AXIS_LEN", directRealIn ? output.shape(resolvedAxis) : executionPlan.fftLength},
                    {"OUT_MODE", directOutMode},
                    {"RPB", executionPlan.fourStepRowsPerBlock},
                    {"ROW_BLOCKS", executionPlan.fourStepN1 / executionPlan.fourStepRowsPerBlock},
                    {"BLOCK_DIM", executionPlan.fourStepRowsPerBlock * (executionPlan.fourStepN2 / 4)},
                    {"SMEM_STRIDE", smemStride2},
                    {"SMEM_ELEMS", executionPlan.fourStepRowsPerBlock * smemStride2},
                    {"SIGN", sign},
                    {"IS_FWD", isForward},
                };
                JST_CHECK(this->createKernel(k2, kFourStepPass2Radix4KernelSource, s2));
            } else {
                const Samurai::SpecMap s2 = {
                    {"DST_T", (directOutMode == 2) ? DataType::F32 : DataType::CF32},
                    {"N1", executionPlan.fourStepN1},
                    {"N2", executionPlan.fourStepN2},
                    {"HALF2", executionPlan.fourStepN2 / 2},
                    {"LOG2", log2},
                    {"M", executionPlan.fftLength},
                    {"OUT_AXIS_LEN", directRealIn ? output.shape(resolvedAxis) : executionPlan.fftLength},
                    {"OUT_MODE", directOutMode},
                    {"RPB", executionPlan.fourStepRowsPerBlock},
                    {"ROW_BLOCKS", executionPlan.fourStepN1 / executionPlan.fourStepRowsPerBlock},
                    {"BLOCK_DIM", executionPlan.fourStepRowsPerBlock * (executionPlan.fourStepN2 / 2)},
                    {"SMEM_STRIDE", smemStride2},
                    {"SMEM_ELEMS", executionPlan.fourStepRowsPerBlock * smemStride2},
                    {"SIGN", sign},
                };
                JST_CHECK(this->createKernel(k2, kFourStepPass2KernelSource, s2));
            }
            if (isForward) { fourStep2FwdCreated = true; } else { fourStep2InvCreated = true; }

            return Result::SUCCESS;
        }

        const char* kname = isForward ? kGlobalFwdKernelName : kGlobalInvKernelName;
        const Samurai::SpecMap specs = {
            {"BLOCK_DIM", executionPlan.linearBlockDim},
            {"T", executionPlan.complexType},
            {"TABLE", executionPlan.complexType == DataType::CF64},
            {"INVERSE", !isForward},
            {"M", executionPlan.fftLength},
            {"HALF", executionPlan.fftLength / 2},
            {"SIGN", sign},
        };
        JST_CHECK(this->createKernel(kname, kGlobalFftStageKernelSource, specs));
        if (isForward) { globalFwdCreated = true; } else { globalInvCreated = true; }

        return Result::SUCCESS;
    };

    if (executionPlan.useDirectPath) {
        if (executionPlan.pow2Strategy == Pow2Strategy::FourStep) {
            JST_CHECK(bufTmp.create(device(), DataType::CF32, {executionPlan.batchSize * executionPlan.fftLength}));
        }
        return compilePow2(forward);
    }

    JST_CHECK(bufA.create(device(), executionPlan.complexType, {executionPlan.batchSize * executionPlan.fftLength}));
    JST_CHECK(bufB.create(device(), executionPlan.complexType, {executionPlan.batchSize * executionPlan.fftLength}));
    if (executionPlan.pow2Strategy == Pow2Strategy::FourStep) {
        JST_CHECK(bufTmp.create(device(), DataType::CF32, {executionPlan.batchSize * executionPlan.fftLength}));
    }

    if (executionPlan.useBluestein) {
        JST_CHECK(compilePow2(true));
        JST_CHECK(compilePow2(false));
        const Samurai::SpecMap mulSpecs = {
            {"BLOCK_DIM", executionPlan.linearBlockDim},
            {"T", executionPlan.complexType},
            {"M", executionPlan.fftLength},
            {"BATCH", executionPlan.batchSize},
        };
        JST_CHECK(this->createKernel(kBluesteinMulKernelName, kBluesteinMulKernelSource, mulSpecs));
        bluesteinMulCreated = true;
    } else {
        JST_CHECK(chirpTensor.create(device(), executionPlan.complexType, {1}));
        JST_CHECK(compilePow2(forward));
    }

    const U64 gatherMode = (executionPlan.transformType == TransformType::C2C) ? 0 :
                           (executionPlan.transformType == TransformType::C2R) ? 3 :
                           (executionPlan.transformType == TransformType::R2C || forward) ? 1 : 2;
    const Samurai::SpecMap gatherSpecs = {
        {"BLOCK_DIM", executionPlan.linearBlockDim},
        {"T", executionPlan.complexType},
        {"IN_T", input.dtype()},
        {"N", executionPlan.transformLength},
        {"M", executionPlan.fftLength},
        {"BATCH", executionPlan.batchSize},
        {"RANK", static_cast<U64>(input.rank())},
        {"AXIS", static_cast<U64>(resolvedAxis)},
        {"FIRST_BATCH_AXIS", resolvedAxis == 0 ? U64{1} : U64{0}},
        {"DOUBLE_PRECISION", executionPlan.complexType == DataType::CF64},
        {"MODE", gatherMode},
        {"USE_BLUESTEIN", executionPlan.useBluestein},
        {"SHAPE", std::vector<U64>(input.shape().begin(), input.shape().end())},
        {"STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };
    JST_CHECK(this->createKernel(kGatherKernelName, kGatherKernelSource, gatherSpecs));
    gatherCreated = true;

    const U64 scatterMode = (executionPlan.transformType == TransformType::C2C) ? 0 :
                            (executionPlan.transformType == TransformType::R2C) ? 1 :
                            (executionPlan.transformType == TransformType::C2R) ? 3 :
                            (forward ? 2 : 3);
    const Samurai::SpecMap scatterSpecs = {
        {"BLOCK_DIM", executionPlan.linearBlockDim},
        {"T", executionPlan.complexType},
        {"OUT_T", output.dtype()},
        {"M", executionPlan.fftLength},
        {"OUT_AXIS_LEN", output.shape(resolvedAxis)},
        {"OUT_TOTAL", output.size()},
        {"INNER", output.stride(resolvedAxis)},
        {"MODE", scatterMode},
        {"USE_BLUESTEIN", executionPlan.useBluestein},
    };
    JST_CHECK(this->createKernel(kScatterKernelName, kScatterKernelSource, scatterSpecs));
    scatterCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
void FftImplSamurai<D>::computePlan(Samurai::Plan& plan) const {
    if (output.size() == 0 || executionPlan.batchSize == 0) {
        return;
    }

    const Extent3D<U64> outputGrid = {BlocksFor(output.size(), executionPlan.linearBlockDim), 1, 1};
    if (executionPlan.transformLength == 1) {
        plan.dispatch(kCopyOneKernelName, outputGrid, {&input, &output}, input.offset());
        return;
    }

    const Tensor* source = executionPlan.useDirectPath ? &input : &bufA;
    const Tensor* destination = executionPlan.useDirectPath ? &output : &bufB;
    const auto transform = [&](const bool isForward) {
        if (executionPlan.pow2Strategy == Pow2Strategy::Global) {
            const char* kernel = isForward ? kGlobalFwdKernelName : kGlobalInvKernelName;
            const U32 stages = static_cast<U32>(std::countr_zero(executionPlan.fftLength));
            const Extent3D<U64> grid = {
                BlocksFor(executionPlan.batchSize * (executionPlan.fftLength / 2), executionPlan.linearBlockDim),
                1,
                1,
            };
            for (U32 stage = 0; stage < stages; ++stage) {
                if (stage > 0) {
                    plan.barrier();
                }
                plan.dispatch(kernel,
                              grid,
                              {
                                  source,
                                  destination,
                                  executionPlan.complexType == DataType::CF64 ? &twiddleTensor : &chirpTensor,
                              },
                              GlobalFftScalars{executionPlan.batchSize, stage});
                std::swap(source, destination);
            }
            return;
        }

        if (executionPlan.pow2Strategy == Pow2Strategy::MixedRadixShared) {
            const U64 gridX = executionPlan.useDirectPath ? executionPlan.sharedGridX : executionPlan.batchSize;
            plan.dispatch(isForward ? kSharedFwdKernelName : kSharedInvKernelName,
                          {gridX, 1, 1},
                          {source, destination},
                          source->offset());
        } else {
            plan.dispatch(isForward ? kFourStep1FwdKernelName : kFourStep1InvKernelName,
                          {
                              executionPlan.batchSize * (executionPlan.fourStepN2 / executionPlan.fourStepColumnsPerBlock),
                              1,
                              1,
                          },
                          {source, &bufTmp},
                          source->offset());
            plan.barrier();
            plan.dispatch(isForward ? kFourStep2FwdKernelName : kFourStep2InvKernelName,
                          {
                              executionPlan.batchSize * (executionPlan.fourStepN1 / executionPlan.fourStepRowsPerBlock),
                              1,
                              1,
                          },
                          {&bufTmp, destination});
        }
        std::swap(source, destination);
    };

    if (executionPlan.useDirectPath) {
        transform(forward);
        return;
    }

    const Extent3D<U64> scratchGrid = {
        BlocksFor(executionPlan.batchSize * executionPlan.fftLength, executionPlan.linearBlockDim),
        1,
        1,
    };
    plan.dispatch(kGatherKernelName, scratchGrid, {&input, source, &chirpTensor}, input.offset());
    plan.barrier();

    if (executionPlan.useBluestein) {
        transform(true);
        plan.barrier();
        plan.dispatch(kBluesteinMulKernelName, scratchGrid, {source, &chirpFftTensor, destination});
        std::swap(source, destination);
        plan.barrier();
        transform(false);
    } else {
        transform(forward);
    }

    plan.barrier();
    plan.dispatch(kScatterKernelName, outputGrid, {source, &output, &chirpTensor});
}

template<DeviceType D>
Result FftImplSamurai<D>::computeDeinitialize() {
    Result result = Result::SUCCESS;
    const auto cleanup = [&](bool& flag, const char* name) {
        if (flag) {
            if (this->destroyKernel(name) != Result::SUCCESS) {
                result = Result::ERROR;
            }
            flag = false;
        }
    };

    cleanup(sharedFwdCreated, kSharedFwdKernelName);
    cleanup(sharedInvCreated, kSharedInvKernelName);
    cleanup(fourStep1FwdCreated, kFourStep1FwdKernelName);
    cleanup(fourStep2FwdCreated, kFourStep2FwdKernelName);
    cleanup(fourStep1InvCreated, kFourStep1InvKernelName);
    cleanup(fourStep2InvCreated, kFourStep2InvKernelName);
    cleanup(globalFwdCreated, kGlobalFwdKernelName);
    cleanup(globalInvCreated, kGlobalInvKernelName);
    cleanup(gatherCreated, kGatherKernelName);
    cleanup(scatterCreated, kScatterKernelName);
    cleanup(bluesteinMulCreated, kBluesteinMulKernelName);
    cleanup(copyOneCreated, kCopyOneKernelName);

    bufA = {};
    bufB = {};
    bufTmp = {};

    return result;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(FftImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(FftImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(FftImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
