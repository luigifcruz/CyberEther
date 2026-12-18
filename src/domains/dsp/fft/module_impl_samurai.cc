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
  (workgroup 256 1 1)
  (spec (M U64) (HALF U64) (SIGN F64) (T Type) (TABLE Bool) (INVERSE Bool))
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
  (workgroup 256 1 1)
  (spec (IN_T Type) (T Type) (N U64) (M U64) (BATCH U64) (RANK U64) (AXIS U64)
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
              (when-const (!= MODE 2)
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
              (when-const (== USE_BLUESTEIN 1)
                (set! val (* val (load chirp k))))
              (store dst idx val))))))))
)samurai";

// Bluestein frequency-domain pointwise multiply: dst[b*M + k] = src[b*M + k] * chirpFft[k].
constexpr const char* kBluesteinMulKernelSource = R"samurai(
(kernel fft_bluestein_mul
  (workgroup 256 1 1)
  (spec (M U64) (BATCH U64) (T Type))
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
  (workgroup 256 1 1)
  (spec (OUT_T Type) (T Type) (M U64) (OUT_AXIS_LEN U64) (OUT_TOTAL U64)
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
  (workgroup 256 1 1)
  (spec (IN_T Type) (OUT_T Type) (N_TOTAL U64) (RANK U64) (IS_R2C Bool)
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
          (when-const (== IS_R2C 0)
            (store output idx v)))))))
)samurai";

enum class TransformType {
    C2C,
    R2C,
    R2R,
};

enum class Pow2Strategy {
    MixedRadixShared,
    FourStep,
    Global,
};

U64 BlocksFor(const U64 count) {
    return count / kThreadsPerBlock + (count % kThreadsPerBlock != 0);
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

U64 ChooseMixedRadixBlockDim(const U64 n) {
    if (n > 2048) {
        return 512;
    }
    if (n >= 512) {
        return 256;
    }
    if (n >= 128) {
        return 128;
    }
    if (n >= 32) {
        return 64;
    }
    return 32;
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
                                                  const U64 blockDim) {
    const bool useTwoBufs = (n <= kMaxSharedFftSize);
    std::string src;
    src += jst::fmt::format(
        "(kernel fft_mixed_shared\n"
        "  (workgroup {0} 1 1)\n"
        "  (params\n"
        "    (input     (Buf CF32))\n"
        "    (output    (MutBuf CF32))\n"
        "    (srcOffset U64))\n"
        "  (shared buf0 (Array CF32 {1}))\n",
        blockDim, n
    );
    if (useTwoBufs) {
        src += jst::fmt::format("  (shared buf1 (Array CF32 {0}))\n", n);
    }

    src += jst::fmt::format(
        "  (let ((lx (cast U32 lid.x))\n"
        "        (base (* wid.x {0}u64))\n"
        "        (inBase (+ srcOffset (* wid.x {0}u64))))\n",
        n
    );

    const U64 loadIters = (n + blockDim - 1) / blockDim;
    for (U64 it = 0; it < loadIters; ++it) {
        const U64 off = it * blockDim;
        const std::string idxExpr = (off == 0) ? "lx" : jst::fmt::format("(+ lx {0}u32)", off);
        if ((it + 1) * blockDim <= n) {
            src += jst::fmt::format(
                "    (set! (at buf0 {0}) (load input (+ inBase (cast U64 {0}))))\n",
                idxExpr
            );
        } else {
            src += jst::fmt::format(
                "    (let ((li {0}))\n"
                "      (when (< li {1}u32)\n"
                "        (set! (at buf0 li) (load input (+ inBase (cast U64 li))))))\n",
                idxExpr, n
            );
        }
    }
    src += "    (barrier)\n";

    U64 m = 1;
    for (std::size_t s = 0; s < radices.size(); ++s) {
        const U64 r = radices[s];
        const U64 bCount = n / r;
        const U64 rm = r * m;
        const U64 maxIters = (bCount + blockDim - 1) / blockDim;
        const F64 angScale = sign * 2.0 * std::numbers::pi / static_cast<F64>(rm);

        if (useTwoBufs) {
            const char* srcBuf = (s % 2 == 0) ? "buf0" : "buf1";
            const char* dstBuf = (s % 2 == 0) ? "buf1" : "buf0";
            for (U64 it = 0; it < maxIters; ++it) {
                const U64 off = it * blockDim;
                const bool needsGuard = ((it + 1) * blockDim > bCount);
                const std::string pfx = jst::fmt::format("s{0}_i{1}", s, it);
                const std::string bExpr = (off == 0) ? "lx" : jst::fmt::format("(+ lx {0}u32)", off);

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
                        src += jst::fmt::format("        ({0}_x{1} (at {2} {3}))\n", pfx, p, srcBuf, srcIdx);
                    }
                } else {
                    src += jst::fmt::format(
                        "        ({0}_k (% {0}_b {1}u32))\n"
                        "        ({0}_j (/ {0}_b {1}u32))\n"
                        "        ({0}_ang (* {2:.9g}f (cast F32 {0}_k)))\n"
                        "        ({0}_x0 (at {3} {0}_b))\n",
                        pfx, m, angScale, srcBuf
                    );
                    for (U64 p = 1; p < r; ++p) {
                        const std::string aExpr = (p == 1)
                            ? jst::fmt::format("{0}_ang", pfx)
                            : jst::fmt::format("(* {0}_ang {1}.0f)", pfx, p);
                        src += jst::fmt::format(
                            "        ({0}_x{1} (* (at {2} (+ {0}_b {3}u32)) (cf32 (cos {4}) (sin {4}))))\n",
                            pfx, p, srcBuf, p * bCount, aExpr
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
                    src += jst::fmt::format("        (set! (at {0} {1}) {2}_y{3})\n", dstBuf, dstIdx, pfx, p);
                }
                src += needsGuard ? "      )))\n" : "      ))\n";
            }
            src += "    (barrier)\n";
        } else {
            src += "    (let (\n";
            for (U64 it = 0; it < maxIters; ++it) {
                const U64 off = it * blockDim;
                const bool needsGuard = ((it + 1) * blockDim > bCount);
                const std::string pfx = jst::fmt::format("s{0}_i{1}", s, it);
                const std::string rawB = (off == 0) ? "lx" : jst::fmt::format("(+ lx {0}u32)", off);
                if (needsGuard) {
                    src += jst::fmt::format(
                        "      ({0}_raw {1})\n"
                        "      ({0}_ok (< {0}_raw {2}u32))\n"
                        "      ({0}_b (select {0}_ok {0}_raw 0u32))\n",
                        pfx, rawB, bCount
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
                        src += jst::fmt::format("      ({0}_x{1} (at buf0 {2}))\n", pfx, p, srcIdx);
                    }
                } else {
                    src += jst::fmt::format(
                        "      ({0}_k (% {0}_b {1}u32))\n"
                        "      ({0}_j (/ {0}_b {1}u32))\n"
                        "      ({0}_ang (* {2:.9g}f (cast F32 {0}_k)))\n"
                        "      ({0}_x0 (at buf0 {0}_b))\n",
                        pfx, m, angScale
                    );
                    for (U64 p = 1; p < r; ++p) {
                        const std::string aExpr = (p == 1)
                            ? jst::fmt::format("{0}_ang", pfx)
                            : jst::fmt::format("(* {0}_ang {1}.0f)", pfx, p);
                        src += jst::fmt::format(
                            "      ({0}_x{1} (* (at buf0 (+ {0}_b {2}u32)) (cf32 (cos {3}) (sin {3}))))\n",
                            pfx, p, p * bCount, aExpr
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
                const bool needsGuard = ((it + 1) * blockDim > bCount);
                const std::string pfx = jst::fmt::format("s{0}_i{1}", s, it);
                if (needsGuard) {
                    src += jst::fmt::format("      (when {0}_ok\n", pfx);
                }
                for (U64 p = 0; p < r; ++p) {
                    const std::string dstIdx = (p == 0)
                        ? jst::fmt::format("{0}_d0", pfx)
                        : jst::fmt::format("(+ {0}_d0 {1}u32)", pfx, p * m);
                    src += jst::fmt::format("        (set! (at buf0 {0}) {1}_y{2})\n", dstIdx, pfx, p);
                }
                if (needsGuard) {
                    src += "      )\n";
                }
            }
            src += "      (barrier))\n";
        }
        m = rm;
    }

    const char* finalBuf = (useTwoBufs && (radices.size() % 2 == 1)) ? "buf1" : "buf0";
    for (U64 it = 0; it < loadIters; ++it) {
        const U64 off = it * blockDim;
        const std::string idxExpr = (off == 0) ? "lx" : jst::fmt::format("(+ lx {0}u32)", off);
        if ((it + 1) * blockDim <= n) {
            src += jst::fmt::format(
                "    (store output (+ base (cast U64 {0})) (at {1} {0}))\n",
                idxExpr, finalBuf
            );
        } else {
            src += jst::fmt::format(
                "    (let ((si {0}))\n"
                "      (when (< si {1}u32)\n"
                "        (store output (+ base (cast U64 si)) (at {2} si))))\n",
                idxExpr, n, finalBuf
            );
        }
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

U64 ChooseFourStepPacking(const U64 fftLen, const U64 otherDim, const bool radix4) {
    // Keep pack small enough to expose >= 64 workgroups across GB10's 20 SMs
    // and keep shared memory <= 8 KiB/WG for high SM occupancy.
    const U64 threadsPerFft = radix4 ? (fftLen / 4) : (fftLen / 2);
    const U64 maxThreads = radix4 ? 128 : 128;
    U64 pack = 1;
    while ((pack * 2) <= otherDim &&
           (pack * 2) * threadsPerFft <= maxThreads &&
           (pack * 2) * (fftLen + 1) * 16 <= 16384) {
        pack *= 2;
    }
    return pack;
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

    DataType complexType = DataType::CF32;
    TransformType transformType = TransformType::C2C;
    Pow2Strategy pow2Strategy = Pow2Strategy::MixedRadixShared;
    bool useDirectPath = false;
    bool useBluestein = false;

    U64 transformLength = 0;
    U64 fftLength = 0;
    U64 batchSize = 0;

    std::vector<U64> mixedRadices;
    U64 mixedBlockDim = 256;

    U64 fourStepN1 = 0;
    U64 fourStepN2 = 0;
    U64 fourStepCpb = 1;
    U64 fourStepRpb = 1;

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

    const U64 n = inputTensor.shape(validatedResolvedAxis);
    const U64 batches = inputTensor.size() / n;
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
    if (validatedOutputSizeBytes > maxBufferRange) {
        JST_ERROR("[MODULE_FFT_SAMURAI] Output size ({} bytes) exceeds the storage buffer limit ({} bytes).",
                  validatedOutputSizeBytes,
                  maxBufferRange);
        return Result::ERROR;
    }

    if (n == 1) {
        if (BlocksFor(batches) > maxGridSizeX) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Transform grid exceeds device limits.");
            return Result::ERROR;
        }
    } else if (n > 1) {
        std::vector<U64> smoothRadices;
        const bool isMixedRadix = !doublePrecision && n <= kMaxMixedRadixSharedSize && Factor5Smooth(n, smoothRadices);
        const bool isPow2 = IsPowerOfTwo(n);
        if (!isMixedRadix && !isPow2 && n > (std::numeric_limits<U64>::max() / 4)) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Transform length exceeds Bluestein range.");
            return Result::ERROR;
        }
        const U64 m = (isMixedRadix || isPow2) ? n : NextPowerOfTwo(2 * n - 1);
        U64 scratchElems = 0;
        U64 scratchBytes = 0;
        U64 alignedScratch = 0;
        if (!detail::CheckedMultiply(batches, m, scratchElems) ||
            !detail::CheckedMultiply(scratchElems, doublePrecision ? sizeof(CF64) : sizeof(CF32), scratchBytes) ||
            !detail::CheckedPageAlignedSize(scratchBytes, alignedScratch)) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Scratch allocation size is too large.");
            return Result::ERROR;
        }
        const bool isMixedRadixDirect = isMixedRadix &&
                                        inputTensor.dtype() == DataType::CF32 &&
                                        inputTensor.contiguous() &&
                                        validatedResolvedAxis == inputTensor.rank() - 1;
        if (!isMixedRadixDirect && scratchBytes > maxBufferRange) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Scratch size ({} bytes) exceeds the storage buffer limit ({} bytes).",
                      scratchBytes,
                      maxBufferRange);
            return Result::ERROR;
        }
        if (batches > maxGridSizeX || (!isMixedRadixDirect && BlocksFor(scratchElems) > maxGridSizeX)) {
            JST_ERROR("[MODULE_FFT_SAMURAI] Transform grid exceeds device limits.");
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result FftImplSamurai<D>::create() {
    JST_CHECK(FftImpl::create());

    complexType = (input.dtype() == DataType::F64 || input.dtype() == DataType::CF64)
        ? DataType::CF64 : DataType::CF32;
    if (IsDataTypeComplex(input.dtype())) {
        transformType = TransformType::C2C;
    } else if (forward && complexOutput) {
        transformType = TransformType::R2C;
    } else {
        transformType = TransformType::R2R;
    }

    transformLength = input.shape(resolvedAxis);
    batchSize = input.size() / transformLength;

    if (transformLength <= 1) {
        useBluestein = false;
        fftLength = 1;
        pow2Strategy = Pow2Strategy::MixedRadixShared;
        useDirectPath = false;
        return Result::SUCCESS;
    }

    std::vector<U64> smoothRadices;
    if (complexType == DataType::CF64) {
        useBluestein = !IsPowerOfTwo(transformLength);
        fftLength = useBluestein ? NextPowerOfTwo(2 * transformLength - 1) : transformLength;
        pow2Strategy = Pow2Strategy::Global;
    } else if (transformLength <= kMaxMixedRadixSharedSize &&
        Factor5Smooth(transformLength, smoothRadices)) {
        useBluestein = false;
        fftLength = transformLength;
        mixedRadices = std::move(smoothRadices);
        mixedBlockDim = ChooseMixedRadixBlockDim(fftLength);
        pow2Strategy = Pow2Strategy::MixedRadixShared;
    } else if (IsPowerOfTwo(transformLength)) {
        useBluestein = false;
        fftLength = transformLength;
        if (fftLength <= kMaxFourStepFftSize) {
            pow2Strategy = Pow2Strategy::FourStep;
            const U64 logM = static_cast<U64>(std::countr_zero(fftLength));
            const U64 logN1 = (logM + 1) / 2;
            const U64 logN2 = logM - logN1;
            fourStepN1 = U64{1} << logN1;
            fourStepN2 = U64{1} << logN2;
            const bool r4Pass1 = (logN1 >= 4) && (logN1 % 2 == 0);
            const bool r4Pass2 = (logN2 >= 4) && (logN2 % 2 == 0);
            fourStepCpb = ChooseFourStepPacking(fourStepN1, fourStepN2, r4Pass1);
            fourStepRpb = ChooseFourStepPacking(fourStepN2, fourStepN1, r4Pass2);
        } else {
            pow2Strategy = Pow2Strategy::Global;
        }
    } else {
        useBluestein = true;
        fftLength = NextPowerOfTwo(2 * transformLength - 1);
        if (fftLength <= kMaxMixedRadixSharedSize) {
            Factor5Smooth(fftLength, mixedRadices);
            mixedBlockDim = ChooseMixedRadixBlockDim(fftLength);
            pow2Strategy = Pow2Strategy::MixedRadixShared;
        } else if (fftLength <= kMaxFourStepFftSize) {
            pow2Strategy = Pow2Strategy::FourStep;
            const U64 logM = static_cast<U64>(std::countr_zero(fftLength));
            const U64 logN1 = (logM + 1) / 2;
            const U64 logN2 = logM - logN1;
            fourStepN1 = U64{1} << logN1;
            fourStepN2 = U64{1} << logN2;
            const bool r4Pass1 = (logN1 >= 4) && (logN1 % 2 == 0);
            const bool r4Pass2 = (logN2 >= 4) && (logN2 % 2 == 0);
            fourStepCpb = ChooseFourStepPacking(fourStepN1, fourStepN2, r4Pass1);
            fourStepRpb = ChooseFourStepPacking(fourStepN2, fourStepN1, r4Pass2);
        } else {
            pow2Strategy = Pow2Strategy::Global;
        }
    }

    useDirectPath = ((transformType == TransformType::C2C) ||
                     ((transformType == TransformType::R2C ||
                       (transformType == TransformType::R2R && forward)) &&
                      pow2Strategy == Pow2Strategy::FourStep)) &&
                    !useBluestein &&
                    (pow2Strategy != Pow2Strategy::Global) &&
                    input.contiguous() &&
                    (output.offsetBytes() == 0) &&
                    (resolvedAxis == input.rank() - 1);

    JST_CHECK(createTables());

    return Result::SUCCESS;
}

template<DeviceType D>
Result FftImplSamurai<D>::createTables() {
    Buffer::Config tableConfig{};
    tableConfig.residency = Residency::Shared;
    Tensor twiddleCpu;
    if (complexType == DataType::CF64) {
        JST_CHECK(twiddleCpu.create(DeviceType::CPU, complexType, {fftLength}));
        auto* twiddles = twiddleCpu.data<CF64>();
        const F64 step = -2.0 * std::numbers::pi / static_cast<F64>(fftLength);
        for (U64 k = 0; k < fftLength; ++k) {
            twiddles[k] = std::polar(1.0, step * static_cast<F64>(k));
        }
        JST_CHECK(twiddleTensor.create(device(), complexType, {fftLength}, tableConfig));
        JST_CHECK(twiddleTensor.copyFrom(twiddleCpu));
    }

    if (useBluestein) {
        Tensor chirpCpu;
        Tensor chirpFftCpu;
        JST_CHECK(chirpCpu.create(DeviceType::CPU, complexType, {transformLength}));
        JST_CHECK(chirpFftCpu.create(DeviceType::CPU, complexType, {fftLength}));
        if (complexType == DataType::CF64) {
            BuildBluesteinTables(transformLength,
                                 fftLength,
                                 forward,
                                 chirpCpu.data<CF64>(),
                                 chirpFftCpu.data<CF64>(),
                                 twiddleCpu.data<CF64>());
        } else {
            BuildBluesteinTables(transformLength,
                                 fftLength,
                                 forward,
                                 chirpCpu.data<CF32>(),
                                 chirpFftCpu.data<CF32>(),
                                 nullptr);
        }

        JST_CHECK(chirpTensor.create(device(), complexType, {transformLength}, tableConfig));
        JST_CHECK(chirpFftTensor.create(device(), complexType, {fftLength}, tableConfig));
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
    if (output.size() == 0 || batchSize == 0) {
        return Result::SUCCESS;
    }

    if (transformLength == 1) {
        const Samurai::SpecMap copySpecs = {
            {"IN_T", input.dtype()},
            {"OUT_T", output.dtype()},
            {"N_TOTAL", output.size()},
            {"RANK", static_cast<U64>(input.rank())},
            {"IS_R2C", transformType == TransformType::R2C},
            {"SHAPE", std::vector<U64>(input.shape().begin(), input.shape().end())},
            {"STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
        };
        JST_CHECK(this->createKernel(kCopyOneKernelName, kCopyOneKernelSource, copySpecs));
        copyOneCreated = true;
        return Result::SUCCESS;
    }

    const auto compilePow2 = [&](const bool isForward) -> Result {
        const F64 sign = isForward ? -1.0 : 1.0;

        if (pow2Strategy == Pow2Strategy::MixedRadixShared) {
            const char* kname = isForward ? kSharedFwdKernelName : kSharedInvKernelName;
            const std::string src = BuildMixedRadixSharedFftSource(
                fftLength, mixedRadices, sign, mixedBlockDim);
            JST_CHECK(this->createKernel(kname, src));
            if (isForward) { sharedFwdCreated = true; } else { sharedInvCreated = true; }
            return Result::SUCCESS;
        }

        if (pow2Strategy == Pow2Strategy::FourStep) {
            const char* k1 = isForward ? kFourStep1FwdKernelName : kFourStep1InvKernelName;
            const char* k2 = isForward ? kFourStep2FwdKernelName : kFourStep2InvKernelName;
            const U64 log1 = static_cast<U64>(std::countr_zero(fourStepN1));
            const U64 log2 = static_cast<U64>(std::countr_zero(fourStepN2));
            const bool directRealIn = useDirectPath &&
                (transformType == TransformType::R2C ||
                 (transformType == TransformType::R2R && forward));
            const U64 directOutMode = !useDirectPath ? 0 :
                (transformType == TransformType::R2C ? 1 :
                 (transformType == TransformType::R2R ? 2 : 0));
            const bool r4Pass1 = (log1 >= 4) && (log1 % 2 == 0);
            const bool r4Pass2 = (log2 >= 4) && (log2 % 2 == 0);
            const U64 smemStride1 = (fourStepCpb > 1) ? (fourStepN1 + 1) : fourStepN1;
            const U64 smemStride2 = (fourStepRpb > 1) ? (fourStepN2 + 1) : fourStepN2;
            if (r4Pass1) {
                const Samurai::SpecMap s1 = {
                    {"SRC_T", directRealIn ? DataType::F32 : DataType::CF32},
                    {"IS_REAL_IN", directRealIn},
                    {"N1", fourStepN1},
                    {"Q1", fourStepN1 / 4},
                    {"STAGES1", log1 / 2},
                    {"N2", fourStepN2},
                    {"M", fftLength},
                    {"CPB", fourStepCpb},
                    {"COL_BLOCKS", fourStepN2 / fourStepCpb},
                    {"BLOCK_DIM", fourStepCpb * (fourStepN1 / 4)},
                    {"SMEM_STRIDE", smemStride1},
                    {"SMEM_ELEMS", fourStepCpb * smemStride1},
                    {"SIGN", sign},
                    {"IS_FWD", isForward},
                    {"TWO_PI_OVER_M", sign * 2.0 * std::numbers::pi / static_cast<F64>(fftLength)},
                };
                JST_CHECK(this->createKernel(k1, kFourStepPass1Radix4KernelSource, s1));
            } else {
                const Samurai::SpecMap s1 = {
                    {"SRC_T", directRealIn ? DataType::F32 : DataType::CF32},
                    {"IS_REAL_IN", directRealIn},
                    {"N1", fourStepN1},
                    {"HALF1", fourStepN1 / 2},
                    {"LOG1", log1},
                    {"N2", fourStepN2},
                    {"M", fftLength},
                    {"CPB", fourStepCpb},
                    {"COL_BLOCKS", fourStepN2 / fourStepCpb},
                    {"BLOCK_DIM", fourStepCpb * (fourStepN1 / 2)},
                    {"SMEM_STRIDE", smemStride1},
                    {"SMEM_ELEMS", fourStepCpb * smemStride1},
                    {"SIGN", sign},
                    {"TWO_PI_OVER_M", sign * 2.0 * std::numbers::pi / static_cast<F64>(fftLength)},
                };
                JST_CHECK(this->createKernel(k1, kFourStepPass1KernelSource, s1));
            }
            if (isForward) { fourStep1FwdCreated = true; } else { fourStep1InvCreated = true; }
            if (r4Pass2) {
                const Samurai::SpecMap s2 = {
                    {"DST_T", (directOutMode == 2) ? DataType::F32 : DataType::CF32},
                    {"N1", fourStepN1},
                    {"N2", fourStepN2},
                    {"Q2", fourStepN2 / 4},
                    {"STAGES2", log2 / 2},
                    {"M", fftLength},
                    {"OUT_AXIS_LEN", directRealIn ? output.shape(resolvedAxis) : fftLength},
                    {"OUT_MODE", directOutMode},
                    {"RPB", fourStepRpb},
                    {"ROW_BLOCKS", fourStepN1 / fourStepRpb},
                    {"BLOCK_DIM", fourStepRpb * (fourStepN2 / 4)},
                    {"SMEM_STRIDE", smemStride2},
                    {"SMEM_ELEMS", fourStepRpb * smemStride2},
                    {"SIGN", sign},
                    {"IS_FWD", isForward},
                };
                JST_CHECK(this->createKernel(k2, kFourStepPass2Radix4KernelSource, s2));
            } else {
                const Samurai::SpecMap s2 = {
                    {"DST_T", (directOutMode == 2) ? DataType::F32 : DataType::CF32},
                    {"N1", fourStepN1},
                    {"N2", fourStepN2},
                    {"HALF2", fourStepN2 / 2},
                    {"LOG2", log2},
                    {"M", fftLength},
                    {"OUT_AXIS_LEN", directRealIn ? output.shape(resolvedAxis) : fftLength},
                    {"OUT_MODE", directOutMode},
                    {"RPB", fourStepRpb},
                    {"ROW_BLOCKS", fourStepN1 / fourStepRpb},
                    {"BLOCK_DIM", fourStepRpb * (fourStepN2 / 2)},
                    {"SMEM_STRIDE", smemStride2},
                    {"SMEM_ELEMS", fourStepRpb * smemStride2},
                    {"SIGN", sign},
                };
                JST_CHECK(this->createKernel(k2, kFourStepPass2KernelSource, s2));
            }
            if (isForward) { fourStep2FwdCreated = true; } else { fourStep2InvCreated = true; }
            return Result::SUCCESS;
        }

        const char* kname = isForward ? kGlobalFwdKernelName : kGlobalInvKernelName;
        const Samurai::SpecMap specs = {
            {"T", complexType},
            {"TABLE", complexType == DataType::CF64},
            {"INVERSE", !isForward},
            {"M", fftLength},
            {"HALF", fftLength / 2},
            {"SIGN", sign},
        };
        JST_CHECK(this->createKernel(kname, kGlobalFftStageKernelSource, specs));
        if (isForward) { globalFwdCreated = true; } else { globalInvCreated = true; }
        return Result::SUCCESS;
    };

    if (useDirectPath) {
        if (pow2Strategy == Pow2Strategy::FourStep) {
            JST_CHECK(bufTmp.create(device(), DataType::CF32, {batchSize * fftLength}));
        }
        return compilePow2(forward);
    }

    JST_CHECK(bufA.create(device(), complexType, {batchSize * fftLength}));
    JST_CHECK(bufB.create(device(), complexType, {batchSize * fftLength}));
    if (pow2Strategy == Pow2Strategy::FourStep) {
        JST_CHECK(bufTmp.create(device(), DataType::CF32, {batchSize * fftLength}));
    }

    if (useBluestein) {
        JST_CHECK(compilePow2(true));
        JST_CHECK(compilePow2(false));
        const Samurai::SpecMap mulSpecs = {
            {"T", complexType},
            {"M", fftLength},
            {"BATCH", batchSize},
        };
        JST_CHECK(this->createKernel(kBluesteinMulKernelName, kBluesteinMulKernelSource, mulSpecs));
        bluesteinMulCreated = true;
    } else {
        JST_CHECK(chirpTensor.create(device(), complexType, {1}));
        JST_CHECK(compilePow2(forward));
    }

    const U64 gatherMode = (transformType == TransformType::C2C) ? 0 :
                           (transformType == TransformType::R2C || forward) ? 1 : 2;
    const Samurai::SpecMap gatherSpecs = {
        {"T", complexType},
        {"IN_T", input.dtype()},
        {"N", transformLength},
        {"M", fftLength},
        {"BATCH", batchSize},
        {"RANK", static_cast<U64>(input.rank())},
        {"AXIS", static_cast<U64>(resolvedAxis)},
        {"FIRST_BATCH_AXIS", resolvedAxis == 0 ? U64{1} : U64{0}},
        {"DOUBLE_PRECISION", complexType == DataType::CF64},
        {"MODE", gatherMode},
        {"USE_BLUESTEIN", useBluestein},
        {"SHAPE", std::vector<U64>(input.shape().begin(), input.shape().end())},
        {"STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };
    JST_CHECK(this->createKernel(kGatherKernelName, kGatherKernelSource, gatherSpecs));
    gatherCreated = true;

    const U64 scatterMode = (transformType == TransformType::C2C) ? 0 :
                            (transformType == TransformType::R2C) ? 1 :
                            (forward ? 2 : 3);
    const Samurai::SpecMap scatterSpecs = {
        {"T", complexType},
        {"OUT_T", output.dtype()},
        {"M", fftLength},
        {"OUT_AXIS_LEN", output.shape(resolvedAxis)},
        {"OUT_TOTAL", output.size()},
        {"INNER", output.stride(resolvedAxis)},
        {"MODE", scatterMode},
        {"USE_BLUESTEIN", useBluestein},
    };
    JST_CHECK(this->createKernel(kScatterKernelName, kScatterKernelSource, scatterSpecs));
    scatterCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
void FftImplSamurai<D>::computePlan(Samurai::Plan& plan) const {
    if (output.size() == 0 || batchSize == 0) {
        return;
    }

    const Extent3D<U64> outputGrid = {BlocksFor(output.size()), 1, 1};
    if (transformLength == 1) {
        plan.dispatch(kCopyOneKernelName, outputGrid, {&input, &output}, input.offset());
        return;
    }

    const Tensor* source = useDirectPath ? &input : &bufA;
    const Tensor* destination = useDirectPath ? &output : &bufB;
    const auto transform = [&](const bool isForward) {
        if (pow2Strategy == Pow2Strategy::Global) {
            const char* kernel = isForward ? kGlobalFwdKernelName : kGlobalInvKernelName;
            const U32 stages = static_cast<U32>(std::countr_zero(fftLength));
            const Extent3D<U64> grid = {BlocksFor(batchSize * (fftLength / 2)), 1, 1};
            for (U32 stage = 0; stage < stages; ++stage) {
                if (stage > 0) {
                    plan.barrier();
                }
                plan.dispatch(kernel,
                              grid,
                              {source, destination, complexType == DataType::CF64 ? &twiddleTensor : &chirpTensor},
                              GlobalFftScalars{batchSize, stage});
                std::swap(source, destination);
            }
            return;
        }

        if (pow2Strategy == Pow2Strategy::MixedRadixShared) {
            plan.dispatch(isForward ? kSharedFwdKernelName : kSharedInvKernelName,
                          {batchSize, 1, 1},
                          {source, destination},
                          source->offset());
        } else {
            plan.dispatch(isForward ? kFourStep1FwdKernelName : kFourStep1InvKernelName,
                          {batchSize * (fourStepN2 / fourStepCpb), 1, 1},
                          {source, &bufTmp},
                          source->offset());
            plan.barrier();
            plan.dispatch(isForward ? kFourStep2FwdKernelName : kFourStep2InvKernelName,
                          {batchSize * (fourStepN1 / fourStepRpb), 1, 1},
                          {&bufTmp, destination});
        }
        std::swap(source, destination);
    };

    if (useDirectPath) {
        transform(forward);
        return;
    }

    const Extent3D<U64> scratchGrid = {BlocksFor(batchSize * fftLength), 1, 1};
    plan.dispatch(kGatherKernelName, scratchGrid, {&input, source, &chirpTensor}, input.offset());
    plan.barrier();

    if (useBluestein) {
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
