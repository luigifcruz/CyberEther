#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <limits>
#include <utility>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kResetThreadsPerBlock = 64;
constexpr U64 kMaxIndex = std::numeric_limits<U32>::max();
constexpr U64 kChunkCodewords = 64;
constexpr U64 kMinCheckWorkgroups = 16;
constexpr U64 kTargetCheckWorkgroups = 256;
constexpr U64 kMinVariableWorkgroups = 32;
constexpr U64 kTargetVariableWorkgroups = 512;
constexpr U64 kMaxPackedChecks = std::numeric_limits<U16>::max();
constexpr U64 kCompactCheckDegree = 14;
constexpr U64 kWideCheckDegree = 32;
constexpr U32 kCompactEdgeBits = 4;
constexpr U32 kWideEdgeBits = 5;
constexpr U32 kExtraWideEdgeBits = 7;
constexpr U64 kCompactMessageWords = 1;
constexpr U64 kWideMessageWords = 2;
constexpr U64 kExtraWideMessageWords = 4;
constexpr U64 kLiftingSize = 360;

constexpr U64 kPackModeCompact = 1;
constexpr U64 kPackModeWide = 2;
constexpr U64 kPackModeExtraWide = 3;

constexpr const char* kLoadKernelName = "ldpc_decoder_load_kernel";
constexpr const char* kCheckKernelName = "ldpc_decoder_check_kernel";
constexpr const char* kVariableKernelName = "ldpc_decoder_variable_kernel";
constexpr const char* kSyndromeKernelName = "ldpc_decoder_syndrome_kernel";
constexpr const char* kResetKernelName = "ldpc_decoder_reset_kernel";
constexpr const char* kPackKernelName = "ldpc_decoder_pack_kernel";
constexpr const char* kCodewordKernelName = "ldpc_decoder_codeword_kernel";
constexpr const char* kSignalingLoadKernelName = "ldpc_decoder_signaling_load_kernel";
constexpr const char* kSignalingPackKernelName = "ldpc_decoder_signaling_pack_kernel";
constexpr const char* kSignalingRejectKernelName = "ldpc_decoder_signaling_reject_kernel";

constexpr const char* kLoadKernelSource = R"samurai(
(kernel ldpc_decoder_load_kernel
  (workgroup 256 1 1)
  (params
    (llrs          (Buf F32))
    (channel       (MutBuf I16))
    (posterior     (MutBuf I16))
    (variableTotal U32)
    (llrsOffset    U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index variableTotal)
      (let ((value (load llrs (+ llrsOffset index)))
            (scaled (select (isfinite value) (min 16383.0f (max -16383.0f (* value 4.0f)))
                            (select (> value 0.0f) 16383.0f (select (< value 0.0f) -16383.0f 0.0f))))
            (rounded (rint scaled))
            (nudged (select (and (== rounded 0.0f) (> scaled 0.0f)) 1.0f
                            (select (and (== rounded 0.0f) (< scaled 0.0f)) -1.0f rounded)))
            (quantized (cast I16 (cast I32 nudged))))
        (store channel index quantized)
        (store posterior index quantized)))))
)samurai";

constexpr const char* kCheckKernelSource = R"samurai(
(fn scale-message ((magnitude I32) (scale F32)) I32
  (cast I32 (rint (min 127.0f (max -127.0f (* scale (cast F32 magnitude)))))))

(fn pack-compact ((signs U32) (totalSign I32) (degree U32) (edge U32) (small I32) (second I32)) U32
  ; From low to high: 14 outgoing signs, two 7-bit magnitudes, 4-bit minimum position.
  ; Canonicalize zero signs and tied magnitudes so word equality is message equality.
  (let ((allSigns (- (<< 1u32 degree) 1u32))
        (outputSigns (^ signs (select (< totalSign 0i32) allSigns 0u32)))
        (signMask (select (!= small 0i32) allSigns (select (!= second 0i32) (<< 1u32 edge) 0u32)))
        (position (select (== small second) 0u32 edge))
        (magnitudes (| (<< (cast U32 (abs small)) 14u32) (<< (cast U32 (abs second)) 21u32))))
    (| (| (& outputSigns signMask) magnitudes) (<< position 28u32))))

(fn pack-wide-signs ((signs U32) (totalSign I32) (degree U32) (edge U32) (small I32) (second I32)) U32
  (let ((allSigns (select (== degree 32u32) 4294967295u32 (- (<< 1u32 (& degree 31u32)) 1u32)))
        (outputSigns (^ signs (select (< totalSign 0i32) allSigns 0u32)))
        (signMask (select (!= small 0i32) allSigns (select (!= second 0i32) (<< 1u32 edge) 0u32))))
    (& outputSigns signMask)))

(fn pack-wide-meta ((edge U32) (small I32) (second I32)) U32
  (let ((position (select (== small second) 0u32 edge)))
    (| (| (cast U32 (abs small)) (<< (cast U32 (abs second)) 7u32)) (<< position 14u32))))

(fn pack-word-signs ((signs U32) (totalSign I32) (degree U32) (wordIndex U32) (edge U32) (small I32) (second I32)) U32
  (let ((wordOffset (* wordIndex 32u32))
        (remaining (select (> degree wordOffset) (- degree wordOffset) 0u32))
        (wordDegree (min remaining 32u32))
        (wordMask (select (== wordDegree 0u32) 0u32
                          (select (== wordDegree 32u32) 4294967295u32
                                  (- (<< 1u32 (& wordDegree 31u32)) 1u32))))
        (outputSigns (^ signs (select (< totalSign 0i32) wordMask 0u32)))
        (edgeBit (select (== (>> edge 5u32) wordIndex) (<< 1u32 (& edge 31u32)) 0u32))
        (signMask (select (!= small 0i32) wordMask (select (!= second 0i32) edgeBit 0u32))))
    (& outputSigns signMask)))

(kernel ldpc_decoder_check_kernel
  (workgroup 256 1 1)
  (spec (PACK_MODE U64))
  (params
    (checkOffsets   (Buf U32))
    (checkVariables (Buf U32))
    (posterior      (Buf I16))
    (checkMessages  (MutBuf U32))
    (checkState     (MutBuf U32))
    (checkCount     U32)
    (codewordBits   U32)
    (stride         U32)
    (batchCount     U32)
    (scaleFactor    F32)
    (iteration      U32))
  (shared wgCounts (Array U32 256))
  (let ((block (cast U32 wid.y))
        (tid (cast U32 lid.x))
        (tile (cast U32 wid.x))
        (status (+ (* iteration batchCount) block))
        (active true))
    ; Low 16 bits count failed checks. High 16 count checks with no message changes.
    ; If all messages are unchanged, the next posterior is identical even on failure.
    (when (!= iteration 0u32)
      (let ((state (load checkState (- status batchCount))))
        (set! active (and (!= (& state 65535u32) 0u32) (!= (>> state 16u32) checkCount)))
        (when (and (not active) (== tile 0u32) (== tid 0u32))
          (store checkState status state))))
    (when active
      (let ((postBase (* block codewordBits))
            (failures 0u32)
            (unchanged 0u32))
        (for (check (+ (* tile 256u32) tid) checkCount)
          (let ((first (load checkOffsets check))
                (last (load checkOffsets (+ check 1u32)))
                (smallest 1073741824i32)
                (secondSmallest 1073741824i32)
                (smallestEdge first)
                (totalSign 0i32)
                (signs 0u32)
                (signs1 0u32)
                (signs2 0u32)
                (packed 0u32)
                (packed1 0u32)
                (packed2 0u32)
                (packedMeta 0u32)
                (changed 0i32)
                (parity 0i32))
            (when-const (== PACK_MODE 1)
              (when (!= iteration 0u32)
                (set! packed (load checkMessages (+ (* block checkCount) check))))
              (let ((prevPos (>> packed 28u32))
                    (prevSmall (cast I32 (& (>> packed 14u32) 127u32)))
                    (prevSecond (cast I32 (& (>> packed 21u32) 127u32)))
                    (bitMask 1u32)
                    (local 0u32))
                (for (edge first last)
                  (let ((mag0 (select (== local prevPos) prevSecond prevSmall))
                        (previous (select (!= (& packed bitMask) 0u32) (- 0i32 mag0) mag0))
                        (value (cast I32 (load posterior (+ postBase (load checkVariables edge)))))
                        (message (- value previous))
                        (magnitude (abs message)))
                    (set! parity (^ parity value))
                    (set! totalSign (^ totalSign message))
                    (when (< message 0i32)
                      (set! signs (| signs bitMask)))
                    (set! secondSmallest (min secondSmallest (max smallest magnitude)))
                    (set! smallestEdge (select (< magnitude smallest) edge smallestEdge))
                    (set! smallest (min smallest magnitude))
                    (set! bitMask (<< bitMask 1u32))
                    (+= local 1u32)))))
            (when-const (== PACK_MODE 2)
              (let ((signsBase (* (* block checkCount) 2u32))
                    (metaBase (+ signsBase checkCount)))
                (when (!= iteration 0u32)
                  (set! packed (load checkMessages (+ signsBase check)))
                  (set! packedMeta (load checkMessages (+ metaBase check)))))
              (let ((prevSmall (cast I32 (& packedMeta 127u32)))
                    (prevSecond (cast I32 (& (>> packedMeta 7u32) 127u32)))
                    (prevPos (& (>> packedMeta 14u32) 63u32))
                    (bitMask 1u32)
                    (local 0u32))
                (for (edge first last)
                  (let ((mag0 (select (== local prevPos) prevSecond prevSmall))
                        (previous (select (!= (& packed bitMask) 0u32) (- 0i32 mag0) mag0))
                        (value (cast I32 (load posterior (+ postBase (load checkVariables edge)))))
                        (message (- value previous))
                        (magnitude (abs message)))
                    (set! parity (^ parity value))
                    (set! totalSign (^ totalSign message))
                    (when (< message 0i32)
                      (set! signs (| signs bitMask)))
                    (set! secondSmallest (min secondSmallest (max smallest magnitude)))
                    (set! smallestEdge (select (< magnitude smallest) edge smallestEdge))
                    (set! smallest (min smallest magnitude))
                    (set! bitMask (<< bitMask 1u32))
                    (+= local 1u32)))))
            (when-const (== PACK_MODE 3)
              (let ((signs0Base (* (* block checkCount) 4u32))
                    (signs1Base (+ signs0Base checkCount))
                    (signs2Base (+ signs1Base checkCount))
                    (metaBase (+ signs2Base checkCount)))
                (when (!= iteration 0u32)
                  (set! packed (load checkMessages (+ signs0Base check)))
                  (set! packed1 (load checkMessages (+ signs1Base check)))
                  (set! packed2 (load checkMessages (+ signs2Base check)))
                  (set! packedMeta (load checkMessages (+ metaBase check)))))
              (let ((prevSmall (cast I32 (& packedMeta 127u32)))
                    (prevSecond (cast I32 (& (>> packedMeta 7u32) 127u32)))
                    (prevPos (& (>> packedMeta 14u32) 127u32))
                    (local 0u32))
                (for (edge first last)
                  (let ((wordSign (select (< local 32u32) packed (select (< local 64u32) packed1 packed2)))
                        (bitMask (<< 1u32 (& local 31u32)))
                        (mag0 (select (== local prevPos) prevSecond prevSmall))
                        (previous (select (!= (& wordSign bitMask) 0u32) (- 0i32 mag0) mag0))
                        (value (cast I32 (load posterior (+ postBase (load checkVariables edge)))))
                        (message (- value previous))
                        (magnitude (abs message)))
                    (set! parity (^ parity value))
                    (set! totalSign (^ totalSign message))
                    (when (< message 0i32)
                      (if (< local 32u32)
                        (set! signs (| signs bitMask))
                        (if (< local 64u32)
                          (set! signs1 (| signs1 bitMask))
                          (set! signs2 (| signs2 bitMask)))))
                    (set! secondSmallest (min secondSmallest (max smallest magnitude)))
                    (set! smallestEdge (select (< magnitude smallest) edge smallestEdge))
                    (set! smallest (min smallest magnitude))
                    (+= local 1u32)))))
            (let ((scale (select (< totalSign 0i32) (- 0.0f scaleFactor) scaleFactor))
                  (scaledSmallest (scale-message smallest scale))
                  (scaledSecond (scale-message secondSmallest scale)))
              (when-const (== PACK_MODE 1)
                (let ((outgoing (pack-compact signs totalSign (- last first) (- smallestEdge first)
                                              scaledSmallest scaledSecond)))
                  (set! changed (select (== packed outgoing) 0i32 1i32))
                  (store checkMessages (+ (* block checkCount) check) outgoing)))
              (when-const (== PACK_MODE 2)
                (let ((signsBase (* (* block checkCount) 2u32))
                      (metaBase (+ signsBase checkCount))
                      (outSigns (pack-wide-signs signs totalSign (- last first) (- smallestEdge first)
                                                 scaledSmallest scaledSecond))
                      (outMeta (pack-wide-meta (- smallestEdge first) scaledSmallest scaledSecond)))
                  (set! changed (select (and (== packed outSigns) (== packedMeta outMeta)) 0i32 1i32))
                  (store checkMessages (+ signsBase check) outSigns)
                  (store checkMessages (+ metaBase check) outMeta)))
              (when-const (== PACK_MODE 3)
                (let ((degree (- last first))
                      (minLocal (- smallestEdge first))
                      (signs0Base (* (* block checkCount) 4u32))
                      (signs1Base (+ signs0Base checkCount))
                      (signs2Base (+ signs1Base checkCount))
                      (metaBase (+ signs2Base checkCount))
                      (outSigns0 (pack-word-signs signs totalSign degree 0u32 minLocal scaledSmallest scaledSecond))
                      (outSigns1 (pack-word-signs signs1 totalSign degree 1u32 minLocal scaledSmallest scaledSecond))
                      (outSigns2 (pack-word-signs signs2 totalSign degree 2u32 minLocal scaledSmallest scaledSecond))
                      (outMeta (pack-wide-meta minLocal scaledSmallest scaledSecond)))
                  (set! changed (select (and (and (== packed outSigns0) (== packed1 outSigns1))
                                             (and (== packed2 outSigns2) (== packedMeta outMeta)))
                                        0i32 1i32))
                  (store checkMessages (+ signs0Base check) outSigns0)
                  (store checkMessages (+ signs1Base check) outSigns1)
                  (store checkMessages (+ signs2Base check) outSigns2)
                  (store checkMessages (+ metaBase check) outMeta))))
            (+= failures (select (< parity 0i32) 1u32 0u32))
            (+= unchanged (select (== changed 0i32) 1u32 0u32)))
          (+= check (- stride 1u32)))
        (set! (at wgCounts tid) (| failures (<< unchanged 16u32)))
        (barrier)
        (when (< tid 128u32)
          (set! (at wgCounts tid) (+ (at wgCounts tid) (at wgCounts (+ tid 128u32)))))
        (barrier)
        (when (< tid 64u32)
          (set! (at wgCounts tid) (+ (at wgCounts tid) (at wgCounts (+ tid 64u32)))))
        (barrier)
        (when (< tid 32u32)
          (set! (at wgCounts tid) (+ (at wgCounts tid) (at wgCounts (+ tid 32u32)))))
        (barrier)
        (when (< tid 16u32)
          (set! (at wgCounts tid) (+ (at wgCounts tid) (at wgCounts (+ tid 16u32)))))
        (barrier)
        (when (< tid 8u32)
          (set! (at wgCounts tid) (+ (at wgCounts tid) (at wgCounts (+ tid 8u32)))))
        (barrier)
        (when (< tid 4u32)
          (set! (at wgCounts tid) (+ (at wgCounts tid) (at wgCounts (+ tid 4u32)))))
        (barrier)
        (when (< tid 2u32)
          (set! (at wgCounts tid) (+ (at wgCounts tid) (at wgCounts (+ tid 2u32)))))
        (barrier)
        (when (== tid 0u32)
          (let ((total (+ (at wgCounts 0u32) (at wgCounts 1u32))))
            (when (!= total 0u32)
              (atomic-add checkState status total))))))))
)samurai";

constexpr const char* kVariableKernelSource = R"samurai(
(kernel ldpc_decoder_variable_kernel
  (workgroup 256 1 1)
  (spec (PACK_MODE U64))
  (params
    (variableOffsets (Buf U32))
    (variableEdges   (Buf U32))
    (channel         (Buf I16))
    (checkMessages   (Buf U32))
    (posterior       (MutBuf I16))
    (checkState      (Buf U32))
    (variableCount   U32)
    (checkCount      U32)
    (stride          U32)
    (batchCount      U32)
    (iteration       U32))
  (let ((block (cast U32 wid.y))
        (state (load checkState (+ (* iteration batchCount) block))))
    (when (and (!= (& state 65535u32) 0u32) (!= (>> state 16u32) checkCount))
      (let ((varBase (* block variableCount)))
        (for (variable (+ (* (cast U32 wid.x) 256u32) (cast U32 lid.x)) variableCount)
          (let ((target (+ varBase variable))
                (first (load variableOffsets variable))
                (last (load variableOffsets (+ variable 1u32)))
                (sum (cast I32 (load channel target))))
            (when-const (== PACK_MODE 1)
              (let ((msgBase (* block checkCount)))
                (for (position first last)
                  (let ((edge (load variableEdges position))
                        (local (& edge 15u32))
                        (packed (load checkMessages (+ msgBase (>> edge 4u32))))
                        (shift (select (== local (>> packed 28u32)) 21u32 14u32))
                        (magnitude (cast I32 (& (>> packed shift) 127u32)))
                        (negative (!= (& packed (<< 1u32 local)) 0u32)))
                    (+= sum (select negative (- 0i32 magnitude) magnitude))))))
            (when-const (== PACK_MODE 2)
              (let ((signsBase (* (* block checkCount) 2u32))
                    (metaBase (+ signsBase checkCount)))
                (for (position first last)
                  (let ((edge (load variableEdges position))
                        (local (& edge 31u32))
                        (check (>> edge 5u32))
                        (outSigns (load checkMessages (+ signsBase check)))
                        (outMeta (load checkMessages (+ metaBase check)))
                        (shift (select (== local (& (>> outMeta 14u32) 63u32)) 7u32 0u32))
                        (magnitude (cast I32 (& (>> outMeta shift) 127u32)))
                        (negative (!= (& outSigns (<< 1u32 local)) 0u32)))
                    (+= sum (select negative (- 0i32 magnitude) magnitude))))))
            (when-const (== PACK_MODE 3)
              (let ((signs0Base (* (* block checkCount) 4u32))
                    (metaBase (+ signs0Base (* checkCount 3u32))))
                (for (position first last)
                  (let ((edge (load variableEdges position))
                        (local (& edge 127u32))
                        (check (>> edge 7u32))
                        (wordIndex (>> local 5u32))
                        (outSigns (load checkMessages (+ (+ signs0Base (* wordIndex checkCount)) check)))
                        (outMeta (load checkMessages (+ metaBase check)))
                        (shift (select (== local (& (>> outMeta 14u32) 127u32)) 7u32 0u32))
                        (magnitude (cast I32 (& (>> outMeta shift) 127u32)))
                        (negative (!= (& outSigns (<< 1u32 (& local 31u32))) 0u32)))
                    (+= sum (select negative (- 0i32 magnitude) magnitude))))))
            (store posterior target (cast I16 (min 32767i32 (max -32767i32 sum)))))
          (+= variable (- stride 1u32)))))))
)samurai";

constexpr const char* kResetKernelSource = R"samurai(
(kernel ldpc_decoder_reset_kernel
  (workgroup 64 1 1)
  (params
    (checkState   (MutBuf U32))
    (failedChecks (MutBuf U32))
    (stateCount   U32)
    (batchCount   U32)
    (firstBlock   U32))
  (let ((index (cast U32 gid.x)))
    (when (< index stateCount)
      (store checkState index 0u32))
    (when (< index batchCount)
      (store failedChecks (+ firstBlock index) 0u32))))
)samurai";

constexpr const char* kSyndromeKernelSource = R"samurai(
(kernel ldpc_decoder_syndrome_kernel
  (workgroup 256 1 1)
  (params
    (checkOffsets   (Buf U32))
    (checkVariables (Buf U32))
    (posterior      (Buf I16))
    (checkState     (Buf U32))
    (failedChecks   (MutBuf U32))
    (checkCount     U32)
    (codewordBits   U32)
    (stride         U32)
    (firstBlock     U32)
    (lastState      U32))
  (shared wgFailed (Array U32 256))
  (let ((block (cast U32 wid.y))
        (tid (cast U32 lid.x))
        (tile (cast U32 wid.x))
        (target (+ firstBlock block))
        (state (load checkState (+ lastState block)))
        (failed (& state 65535u32)))
    ; Only words updated by the last variable pass need a new syndrome.
    (if (and (!= failed 0u32) (!= (>> state 16u32) checkCount))
      (let ((postBase (* block codewordBits))
            (sum 0u32))
        (for (check (+ (* tile 256u32) tid) checkCount)
          (let ((parity 0i32))
            (for (edge (load checkOffsets check) (load checkOffsets (+ check 1u32)))
              (let ((value (cast I32 (load posterior (+ postBase (load checkVariables edge))))))
                (set! parity (^ parity value))))
            (+= sum (select (< parity 0i32) 1u32 0u32)))
          (+= check (- stride 1u32)))
        (set! (at wgFailed tid) sum)
        (barrier)
        (when (< tid 128u32)
          (set! (at wgFailed tid) (+ (at wgFailed tid) (at wgFailed (+ tid 128u32)))))
        (barrier)
        (when (< tid 64u32)
          (set! (at wgFailed tid) (+ (at wgFailed tid) (at wgFailed (+ tid 64u32)))))
        (barrier)
        (when (< tid 32u32)
          (set! (at wgFailed tid) (+ (at wgFailed tid) (at wgFailed (+ tid 32u32)))))
        (barrier)
        (when (< tid 16u32)
          (set! (at wgFailed tid) (+ (at wgFailed tid) (at wgFailed (+ tid 16u32)))))
        (barrier)
        (when (< tid 8u32)
          (set! (at wgFailed tid) (+ (at wgFailed tid) (at wgFailed (+ tid 8u32)))))
        (barrier)
        (when (< tid 4u32)
          (set! (at wgFailed tid) (+ (at wgFailed tid) (at wgFailed (+ tid 4u32)))))
        (barrier)
        (when (< tid 2u32)
          (set! (at wgFailed tid) (+ (at wgFailed tid) (at wgFailed (+ tid 2u32)))))
        (barrier)
        (when (== tid 0u32)
          (let ((total (+ (at wgFailed 0u32) (at wgFailed 1u32))))
            (when (!= total 0u32)
              (atomic-add failedChecks target total)))))
      (when (and (== tile 0u32) (== tid 0u32))
        (store failedChecks target failed)))))
)samurai";

constexpr const char* kPackKernelSource = R"samurai(
(kernel ldpc_decoder_pack_kernel
  (workgroup 256 1 1)
  (params
    (posterior    (Buf I16))
    (bits         (MutBuf U8))
    (byteTotal    U32)
    (infoBytes    U32)
    (codewordBits U32)
    (bitsOffset   U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index byteTotal)
      (let ((block (/ index infoBytes))
            (byte (% index infoBytes))
            (firstVariable (+ (* block codewordBits) (* byte 8u32)))
            (value 0u32))
        (unroll (bit 0 8)
          (let ((one 0u32))
            (when (< (cast I32 (load posterior (+ firstVariable (cast U32 bit)))) 0i32)
              (set! one 1u32))
            (set! value (| (<< value 1u32) one))))
        (store bits (+ bitsOffset index) (cast U8 value))))))
)samurai";

constexpr const char* kCodewordKernelSource = R"samurai(
(kernel ldpc_decoder_codeword_kernel
  (workgroup 256 1 1)
  (params
    (posterior      (Buf I16))
    (codeword       (MutBuf U8))
    (variableTotal  U32)
    (codewordOffset U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index variableTotal)
      (let ((bit (select (< (cast I32 (load posterior index)) 0i32) 1u32 0u32)))
        (store codeword (+ codewordOffset index) (cast U8 bit))))))
)samurai";

constexpr const char* kSignalingLoadKernelSource = R"samurai(
(kernel ldpc_decoder_signaling_load_kernel
  (workgroup 256 1 1)
  (params
    (llrs           (Buf F32))
    (shorteningRank (Buf U32))
    (parityRank     (Buf U32))
    (channel        (MutBuf I16))
    (posterior      (MutBuf I16))
    (variableTotal  U32)
    (codewordBits   U32)
    (inputBits      U32)
    (llrsOffset     U32)
    (infoBits       U32)
    (parityBits     U32)
    (modulationBits U32)
    (rows           U32)
    (paddedGroups   U32)
    (partialBits    U32)
    (outerBits      U32)
    (repeatedBits   U32)
    (keptParity     U32)
    (paddingLlr     F32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index variableTotal)
      (let ((block (/ index codewordBits))
            (variable (% index codewordBits))
            (base (+ llrsOffset (* block inputBits)))
            (group (/ variable 360u32))
            (offset (% variable 360u32))
            (value 0.0f)
            (position 0u32)
            (count 0u32))
        (if (< variable infoBits)
          (let ((rank (load shorteningRank group))
                (padded (select (< rank paddedGroups) 360u32 (select (== rank paddedGroups) partialBits 0u32))))
            (if (or (== padded 360u32) (and (== rank paddedGroups) (< offset padded)))
              (set! value paddingLlr)
              (let ((before (select (== rank paddedGroups) padded 0u32)))
                (for (earlier 0u32 group)
                  (let ((earlierRank (load shorteningRank earlier)))
                    (+= before (select (< earlierRank paddedGroups) 360u32
                                       (select (== earlierRank paddedGroups) partialBits 0u32)))))
                (set! position (- variable before))
                (set! count 1u32))))
          (let ((parity (+ (* (load parityRank group) 360u32) offset)))
            (when (< parity keptParity)
              (set! position (+ outerBits (+ repeatedBits parity)))
              (set! count 1u32))
            (for (repeat 0u32 (/ (+ repeatedBits (- parityBits 1u32)) parityBits))
              (let ((copy (+ parity (* repeat parityBits))))
                (when (< copy repeatedBits)
                  (let ((stream (+ outerBits copy))
                        (column (/ stream rows))
                        (row (% stream rows))
                        (lane (select (== modulationBits 2u32) column
                                      (% (- (+ column modulationBits) (% row modulationBits)) modulationBits))))
                    (+= value (load llrs (+ base (+ (* row modulationBits) lane))))))))))
        (when (== count 1u32)
          (let ((column (/ position rows))
                (row (% position rows))
                (lane (select (== modulationBits 2u32) column
                              (% (- (+ column modulationBits) (% row modulationBits)) modulationBits))))
            (+= value (load llrs (+ base (+ (* row modulationBits) lane))))))
        (let ((scaled (select (isfinite value) (min 16383.0f (max -16383.0f (* value 4.0f)))
                              (select (> value 0.0f) 16383.0f (select (< value 0.0f) -16383.0f 0.0f))))
              (rounded (rint scaled))
              (nudged (select (and (== rounded 0.0f) (> scaled 0.0f)) 1.0f
                              (select (and (== rounded 0.0f) (< scaled 0.0f)) -1.0f rounded)))
              (quantized (cast I16 (cast I32 nudged))))
          (store channel index quantized)
          (store posterior index quantized))))))
)samurai";

constexpr const char* kSignalingPackKernelSource = R"samurai(
(kernel ldpc_decoder_signaling_pack_kernel
  (workgroup 256 1 1)
  (params
    (posterior      (Buf I16))
    (shorteningRank (Buf U32))
    (bits           (MutBuf U8))
    (byteTotal      U32)
    (outputBytes    U32)
    (codewordBits   U32)
    (paddedGroups   U32)
    (partialBits    U32)
    (outerBits      U32)
    (infoGroups     U32)
    (bitsOffset     U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index byteTotal)
      (let ((block (/ index outputBytes))
            (firstBit (* (% index outputBytes) 8u32))
            (postBase (* block codewordBits))
            (value 0u32))
        (unroll (bit 0 8)
          (let ((target (+ firstBit (cast U32 bit)))
                (one 0u32))
            (when (< target outerBits)
              (let ((remaining target)
                    (variable 0u32)
                    (found 0u32))
                (for (group 0u32 infoGroups)
                  (let ((rank (load shorteningRank group))
                        (padded (select (< rank paddedGroups) 360u32
                                        (select (== rank paddedGroups) partialBits 0u32)))
                        (available (- 360u32 padded)))
                    (when (== found 0u32)
                      (if (< remaining available)
                        (let ()
                          (set! variable (+ (* group 360u32) (+ padded remaining)))
                          (set! found 1u32))
                        (set! remaining (- remaining available))))))
                (when (< (cast I32 (load posterior (+ postBase variable))) 0i32)
                  (set! one 1u32))))
            (set! value (| (<< value 1u32) one))))
        (store bits (+ bitsOffset index) (cast U8 value))))))
)samurai";

constexpr const char* kSignalingRejectKernelSource = R"samurai(
(kernel ldpc_decoder_signaling_reject_kernel
  (workgroup 256 1 1)
  (params
    (bits         (MutBuf U8))
    (failedChecks (MutBuf U32))
    (byteTotal    U32)
    (batchCount   U32)
    (checkCount   U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index byteTotal)
      (store bits index (cast U8 0u32)))
    (when (< index batchCount)
      (store failedChecks index checkCount))))
)samurai";

constexpr std::array<std::pair<const char*, const char*>, 10> kKernels = {{
    {kLoadKernelName, kLoadKernelSource},
    {kCheckKernelName, kCheckKernelSource},
    {kVariableKernelName, kVariableKernelSource},
    {kSyndromeKernelName, kSyndromeKernelSource},
    {kResetKernelName, kResetKernelSource},
    {kPackKernelName, kPackKernelSource},
    {kCodewordKernelName, kCodewordKernelSource},
    {kSignalingLoadKernelName, kSignalingLoadKernelSource},
    {kSignalingPackKernelName, kSignalingPackKernelSource},
    {kSignalingRejectKernelName, kSignalingRejectKernelSource},
}};

struct LdpcDecoderLoadScalars {
    U32 variableTotal;
    U32 llrsOffset;
};

struct LdpcDecoderCheckScalars {
    U32 checkCount;
    U32 codewordBits;
    U32 stride;
    U32 batchCount;
    F32 scaleFactor;
    U32 iteration;
};

struct LdpcDecoderVariableScalars {
    U32 variableCount;
    U32 checkCount;
    U32 stride;
    U32 batchCount;
    U32 iteration;
};

struct LdpcDecoderResetScalars {
    U32 stateCount;
    U32 batchCount;
    U32 firstBlock;
};

struct LdpcDecoderSyndromeScalars {
    U32 checkCount;
    U32 codewordBits;
    U32 stride;
    U32 firstBlock;
    U32 lastState;
};

struct LdpcDecoderPackScalars {
    U32 byteTotal;
    U32 infoBytes;
    U32 codewordBits;
    U32 bitsOffset;
};

struct LdpcDecoderCodewordScalars {
    U32 variableTotal;
    U32 codewordOffset;
};

struct LdpcDecoderSignalingLoadScalars {
    U32 variableTotal;
    U32 codewordBits;
    U32 inputBits;
    U32 llrsOffset;
    U32 infoBits;
    U32 parityBits;
    U32 modulationBits;
    U32 rows;
    U32 paddedGroups;
    U32 partialBits;
    U32 outerBits;
    U32 repeatedBits;
    U32 keptParity;
    F32 paddingLlr;
};

struct LdpcDecoderSignalingPackScalars {
    U32 byteTotal;
    U32 outputBytes;
    U32 codewordBits;
    U32 paddedGroups;
    U32 partialBits;
    U32 outerBits;
    U32 infoGroups;
    U32 bitsOffset;
};

struct LdpcDecoderSignalingRejectScalars {
    U32 byteTotal;
    U32 batchCount;
    U32 checkCount;
};

U64 BlocksFor(const U64 count) {
    return (count + kThreadsPerBlock - 1) / kThreadsPerBlock;
}

U64 RenumberedCheck(const U64 check, const U64 checkCount, const U64 firstParityChecks) {
    if (checkCount % kLiftingSize != 0) {
        return check;
    }
    if (firstParityChecks > 0 && firstParityChecks < checkCount && firstParityChecks % kLiftingSize == 0) {
        if (check < firstParityChecks) {
            const U64 step = firstParityChecks / kLiftingSize;
            return (check % step) * kLiftingSize + (check / step);
        }
        const U64 secondChecks = checkCount - firstParityChecks;
        const U64 step = secondChecks / kLiftingSize;
        const U64 relative = check - firstParityChecks;
        return firstParityChecks + (relative % step) * kLiftingSize + (relative / step);
    }

    const U64 step = checkCount / kLiftingSize;
    return (check % step) * kLiftingSize + (check / step);
}

Result CreateSharedTable(Tensor& table, const Tensor& source, const DeviceType device) {
    Buffer::Config tableConfig{};
    tableConfig.residency = Residency::Shared;
    JST_CHECK(table.create(device, source.dtype(), source.shape(), tableConfig));

    return table.copyFrom(source);
}

}  // namespace

template<DeviceType D>
struct LdpcDecoderImplSamurai : public LdpcDecoderImpl,
                                public SamuraiRuntimeContext<D>,
                                public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    std::array<bool, kKernels.size()> kernelCreated = {};
    std::array<Samurai::SpecMap, kKernels.size()> specs;
    Tensor checkOffsetsTensor;
    Tensor checkVariablesTensor;
    Tensor variableOffsetsTensor;
    Tensor variableEdgesTensor;
    Tensor channelTensor;
    Tensor posteriorTensor;
    Tensor checkMessagesTensor;
    Tensor checkStateTensor;
    Tensor shorteningRankTensor;
    Tensor parityRankTensor;
    U64 chunkCodewords = 0;
};

template<DeviceType D>
Result LdpcDecoderImplSamurai<D>::validate() {
    JST_CHECK(LdpcDecoderImpl::validate());

    if (!inputs().contains("llrs")) {
        return Result::SUCCESS;
    }

    const Tensor& llrsTensor = inputs().at("llrs").tensor;
    if (!llrsTensor.validShape() || llrsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (llrsTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Unsupported 'llrs' data type: {}.", llrsTensor.dtype());
        return Result::ERROR;
    }

    const U64 checks = validatedCodewordBits - validatedInfoBits;
    if (checks > kMaxPackedChecks) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Check count ({}) exceeds the packed counter limit ({}).",
                  checks, kMaxPackedChecks);
        return Result::ERROR;
    }

    if (llrsTensor.size() > kMaxIndex || llrsTensor.offset() > kMaxIndex - llrsTensor.size()) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Input 'llrs' exceeds the 32-bit index range.");
        return Result::ERROR;
    }

    const U64 batches = llrsTensor.size() / llrsTensor.shape(llrsTensor.rank() - 1);
    const U64 chunk = std::min(batches, kChunkCodewords);
    if (validatedEdgeCount * chunk > kMaxIndex || checks * kExtraWideMessageWords * chunk > kMaxIndex) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Batch count ({}) exceeds the 32-bit edge index range.",
                  batches);
        return Result::ERROR;
    }

    if (candidate()->outputCodeword && validatedCodewordBits * batches > kMaxIndex) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Output codeword size exceeds the 32-bit index range.");
        return Result::ERROR;
    }

    const U64 rowBytes = validatedSignaling.enabled
        ? (validatedSignaling.maximumSignalingBits + kSignalingCheckBits) / 8
        : validatedInfoBits / 8;
    if (rowBytes * batches > kMaxIndex) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Output size ({}) exceeds the 32-bit index range.", rowBytes * batches);
        return Result::ERROR;
    }

    const U64 largestDispatch = std::max({validatedCodewordBits * chunk, rowBytes * batches, batches});
    if (BlocksFor(largestDispatch) > this->maxGridSize().x || chunk > this->maxGridSize().y) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Input size ({}) exceeds the device grid limit.",
                  llrsTensor.size());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result LdpcDecoderImplSamurai<D>::create() {
    JST_CHECK(LdpcDecoderImpl::create());

    const U32* sourceCheckOffsets = checkOffsetsCpu.data<U32>();
    const U32* sourceCheckVariables = checkVariablesCpu.data<U32>();

    std::vector<U32> oldCheckForNew(checkCount);
    for (U64 check = 0; check < checkCount; ++check) {
        oldCheckForNew[RenumberedCheck(check, checkCount, firstParityChecks)] = static_cast<U32>(check);
    }

    Tensor reorderedOffsetsCpu;
    JST_CHECK(reorderedOffsetsCpu.create(DeviceType::CPU, DataType::U32, {checkCount + 1}));
    U32* checkOffsets = reorderedOffsetsCpu.data<U32>();
    checkOffsets[0] = 0;
    U64 maxDegree = 0;
    for (U64 check = 0; check < checkCount; ++check) {
        const U32 sourceCheck = oldCheckForNew[check];
        const U32 degree = sourceCheckOffsets[sourceCheck + 1] - sourceCheckOffsets[sourceCheck];
        maxDegree = std::max<U64>(maxDegree, degree);
        checkOffsets[check + 1] = checkOffsets[check] + degree;
    }

    Tensor reorderedVariablesCpu;
    JST_CHECK(reorderedVariablesCpu.create(DeviceType::CPU, DataType::U32, {edgeCount}));
    U32* checkVariables = reorderedVariablesCpu.data<U32>();
    for (U64 check = 0; check < checkCount; ++check) {
        const U32 sourceCheck = oldCheckForNew[check];
        const U32 sourceFirst = sourceCheckOffsets[sourceCheck];
        const U32 sourceLast = sourceCheckOffsets[sourceCheck + 1];
        std::copy(sourceCheckVariables + sourceFirst, sourceCheckVariables + sourceLast,
                  checkVariables + checkOffsets[check]);
    }

    U64 packMode = kPackModeExtraWide;
    U32 edgeBits = kExtraWideEdgeBits;
    U64 messageWords = kExtraWideMessageWords;
    if (maxDegree <= kCompactCheckDegree) {
        packMode = kPackModeCompact;
        edgeBits = kCompactEdgeBits;
        messageWords = kCompactMessageWords;
    } else if (maxDegree <= kWideCheckDegree) {
        packMode = kPackModeWide;
        edgeBits = kWideEdgeBits;
        messageWords = kWideMessageWords;
    }

    specs[1] = {{"PACK_MODE", packMode}};
    specs[2] = {{"PACK_MODE", packMode}};

    Tensor reorderedVariableEdgesCpu;
    JST_CHECK(reorderedVariableEdgesCpu.create(DeviceType::CPU, DataType::U32, {edgeCount}));
    const U32* variableOffsets = variableOffsetsCpu.data<U32>();
    U32* variableEdges = reorderedVariableEdgesCpu.data<U32>();
    std::vector<U32> cursor(variableOffsets, variableOffsets + codewordBits);
    for (U64 check = 0; check < checkCount; ++check) {
        const U32 first = checkOffsets[check];
        for (U32 edge = first; edge < checkOffsets[check + 1]; ++edge) {
            variableEdges[cursor[checkVariables[edge]]++] = (static_cast<U32>(check) << edgeBits) | (edge - first);
        }
    }

    JST_CHECK(CreateSharedTable(checkOffsetsTensor, reorderedOffsetsCpu, device()));
    JST_CHECK(CreateSharedTable(checkVariablesTensor, reorderedVariablesCpu, device()));
    JST_CHECK(CreateSharedTable(variableOffsetsTensor, variableOffsetsCpu, device()));
    JST_CHECK(CreateSharedTable(variableEdgesTensor, reorderedVariableEdgesCpu, device()));

    chunkCodewords = std::min(batchCount, kChunkCodewords);
    JST_CHECK(channelTensor.create(device(), DataType::I16, {chunkCodewords, codewordBits}));
    JST_CHECK(posteriorTensor.create(device(), DataType::I16, {chunkCodewords, codewordBits}));

    JST_CHECK(checkMessagesTensor.create(device(), DataType::U32, {chunkCodewords, checkCount * messageWords}));
    JST_CHECK(checkStateTensor.create(device(), DataType::U32, {maxIterations, chunkCodewords}));

    Tensor shorteningRankCpu;
    JST_CHECK(shorteningRankCpu.create(DeviceType::CPU, DataType::U32, {kMaxSignalingInfoGroups}));
    std::copy(signaling.shorteningRank.begin(), signaling.shorteningRank.end(), shorteningRankCpu.data<U32>());
    JST_CHECK(CreateSharedTable(shorteningRankTensor, shorteningRankCpu, device()));

    Tensor parityRankCpu;
    JST_CHECK(parityRankCpu.create(DeviceType::CPU, DataType::U32, {kSignalingCodewordGroups}));
    std::copy(signaling.parityRank.begin(), signaling.parityRank.end(), parityRankCpu.data<U32>());
    JST_CHECK(CreateSharedTable(parityRankTensor, parityRankCpu, device()));

    return Result::SUCCESS;
}

template<DeviceType D>
Result LdpcDecoderImplSamurai<D>::computeInitialize() {
    for (U64 index = 0; index < kKernels.size(); ++index) {
        const Result result = this->createKernel(kKernels[index].first, kKernels[index].second, specs[index]);
        if (result != Result::SUCCESS) {
            JST_CHECK(computeDeinitialize());
            return result;
        }
        kernelCreated[index] = true;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result LdpcDecoderImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U32 rowBytes = static_cast<U32>(outputBytes);

    SignalingFrame frame;
    if (signaling.enabled) {
        JST_CHECK(readSignalingFrame(frame));
        if (!frame.valid) {
            const U32 byteTotal = rowBytes * static_cast<U32>(batchCount);
            const LdpcDecoderSignalingRejectScalars rejectScalars{byteTotal, static_cast<U32>(batchCount),
                                                                  static_cast<U32>(checkCount)};
            return this->scheduleKernel(kSignalingRejectKernelName, handle,
                                        {BlocksFor(std::max<U64>(byteTotal, batchCount)), 1, 1},
                                        {&bits, &failedChecks},
                                        &rejectScalars, sizeof(rejectScalars));
        }
    }

    for (U64 firstBlock = 0; firstBlock < batchCount; firstBlock += chunkCodewords) {
        const U32 batches = static_cast<U32>(std::min(chunkCodewords, batchCount - firstBlock));
        const U32 variableTotal = static_cast<U32>(codewordBits) * batches;
        const U32 byteTotal = rowBytes * batches;
        const U32 bitsOffset = static_cast<U32>(firstBlock) * rowBytes;

        if (signaling.enabled) {
            const LdpcDecoderSignalingLoadScalars loadScalars{
                variableTotal,
                static_cast<U32>(codewordBits),
                static_cast<U32>(inputBits),
                static_cast<U32>(llrs.offset() + firstBlock * inputBits),
                static_cast<U32>(signaling.infoBits),
                static_cast<U32>(signaling.parityBits),
                static_cast<U32>(signaling.modulationBits),
                static_cast<U32>(frame.transmittedBits / signaling.modulationBits),
                static_cast<U32>(frame.paddedGroups),
                static_cast<U32>(frame.partialBits),
                static_cast<U32>(frame.outerBits),
                static_cast<U32>(frame.repeatedBits),
                static_cast<U32>(frame.keptParityBits),
                kPaddingLlr,
            };
            JST_CHECK(this->scheduleKernel(kSignalingLoadKernelName, handle, {BlocksFor(variableTotal), 1, 1},
                                           {&llrs, &shorteningRankTensor, &parityRankTensor, &channelTensor,
                                            &posteriorTensor},
                                           &loadScalars, sizeof(loadScalars)));
        } else {
            const LdpcDecoderLoadScalars loadScalars{
                variableTotal,
                static_cast<U32>(llrs.offset() + firstBlock * codewordBits),
            };
            JST_CHECK(this->scheduleKernel(kLoadKernelName, handle, {BlocksFor(variableTotal), 1, 1},
                                           {&llrs, &channelTensor, &posteriorTensor},
                                           &loadScalars, sizeof(loadScalars)));
        }

        const U32 stateCount = static_cast<U32>(maxIterations * batches);
        const U64 resetBlocks = (stateCount + kResetThreadsPerBlock - 1) / kResetThreadsPerBlock;
        const LdpcDecoderResetScalars resetScalars{stateCount, batches, static_cast<U32>(firstBlock)};
        JST_CHECK(this->scheduleKernel(kResetKernelName, handle, {resetBlocks, 1, 1},
                                       {&checkStateTensor, &failedChecks}, &resetScalars, sizeof(resetScalars)));

        const U64 checkBlocks = std::min(BlocksFor(checkCount),
                                         std::max<U64>(kMinCheckWorkgroups, kTargetCheckWorkgroups / batches));
        const U64 variableBlocks = std::min(BlocksFor(codewordBits),
                                            std::max<U64>(kMinVariableWorkgroups, kTargetVariableWorkgroups / batches));
        const Extent3D<U64> checkGrid{checkBlocks, batches, 1};
        const Extent3D<U64> variableGrid{variableBlocks, batches, 1};
        const U32 checkStride = static_cast<U32>(checkBlocks * kThreadsPerBlock);
        const U32 variableStride = static_cast<U32>(variableBlocks * kThreadsPerBlock);

        for (U64 iteration = 0; iteration < maxIterations; ++iteration) {
            const LdpcDecoderCheckScalars checkScalars{
                static_cast<U32>(checkCount),
                static_cast<U32>(codewordBits),
                checkStride,
                batches,
                scaleFactor,
                static_cast<U32>(iteration),
            };
            JST_CHECK(this->scheduleKernel(kCheckKernelName, handle, checkGrid,
                                           {&checkOffsetsTensor, &checkVariablesTensor, &posteriorTensor,
                                            &checkMessagesTensor, &checkStateTensor},
                                           &checkScalars, sizeof(checkScalars)));
            const LdpcDecoderVariableScalars variableScalars{
                static_cast<U32>(codewordBits),
                static_cast<U32>(checkCount),
                variableStride,
                batches,
                static_cast<U32>(iteration),
            };
            JST_CHECK(this->scheduleKernel(kVariableKernelName, handle, variableGrid,
                                           {&variableOffsetsTensor, &variableEdgesTensor, &channelTensor,
                                            &checkMessagesTensor, &posteriorTensor, &checkStateTensor},
                                           &variableScalars, sizeof(variableScalars)));
        }

        const LdpcDecoderSyndromeScalars syndromeScalars{
            static_cast<U32>(checkCount),
            static_cast<U32>(codewordBits),
            checkStride,
            static_cast<U32>(firstBlock),
            stateCount - batches,
        };
        JST_CHECK(this->scheduleKernel(kSyndromeKernelName, handle, checkGrid,
                                       {&checkOffsetsTensor, &checkVariablesTensor, &posteriorTensor,
                                        &checkStateTensor, &failedChecks},
                                       &syndromeScalars, sizeof(syndromeScalars)));

        if (signaling.enabled) {
            const LdpcDecoderSignalingPackScalars packScalars{
                byteTotal,
                rowBytes,
                static_cast<U32>(codewordBits),
                static_cast<U32>(frame.paddedGroups),
                static_cast<U32>(frame.partialBits),
                static_cast<U32>(frame.outerBits),
                static_cast<U32>(signaling.infoGroups),
                bitsOffset,
            };
            JST_CHECK(this->scheduleKernel(kSignalingPackKernelName, handle, {BlocksFor(byteTotal), 1, 1},
                                           {&posteriorTensor, &shorteningRankTensor, &bits},
                                           &packScalars, sizeof(packScalars)));
        } else {
            const LdpcDecoderPackScalars packScalars{
                byteTotal,
                rowBytes,
                static_cast<U32>(codewordBits),
                bitsOffset,
            };
            JST_CHECK(this->scheduleKernel(kPackKernelName, handle, {BlocksFor(byteTotal), 1, 1},
                                           {&posteriorTensor, &bits},
                                           &packScalars, sizeof(packScalars)));
            if (outputCodeword) {
                const LdpcDecoderCodewordScalars codewordScalars{
                    variableTotal,
                    static_cast<U32>(firstBlock * codewordBits),
                };
                JST_CHECK(this->scheduleKernel(kCodewordKernelName, handle, {BlocksFor(variableTotal), 1, 1},
                                               {&posteriorTensor, &codeword},
                                               &codewordScalars, sizeof(codewordScalars)));
            }
        }
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result LdpcDecoderImplSamurai<D>::computeDeinitialize() {
    for (U64 index = 0; index < kKernels.size(); ++index) {
        if (kernelCreated[index]) {
            JST_CHECK(this->destroyKernel(kKernels[index].first));
        }
        kernelCreated[index] = false;
    }

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(LdpcDecoderImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(LdpcDecoderImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(LdpcDecoderImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
