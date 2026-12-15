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
constexpr U64 kChunkCodewords = 32;
constexpr U64 kMaxIterationWorkgroups = 256;
constexpr U64 kMaxPackedChecks = std::numeric_limits<U16>::max();
constexpr U64 kSignMaskBits = std::numeric_limits<U32>::digits;
constexpr U64 kPackedCheckDegree = 14;
constexpr U32 kLocalEdgeBits = 4;

constexpr const char* kLoadKernelName = "ldpc_decoder_load_kernel";
constexpr const char* kCheckKernelName = "ldpc_decoder_check_kernel";
constexpr const char* kVariableKernelName = "ldpc_decoder_variable_kernel";
constexpr const char* kSyndromeKernelName = "ldpc_decoder_syndrome_kernel";
constexpr const char* kResetKernelName = "ldpc_decoder_reset_kernel";
constexpr const char* kPackKernelName = "ldpc_decoder_pack_kernel";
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
    (codewordBits  U32)
    (batchCount    U32)
    (llrsOffset    U32))
  (shared tile (Array I16 1056))
  (let ((tid (cast U32 lid.x))
        (column (% tid 32u32))
        (row (/ tid 32u32))
        (firstVariable (* (cast U32 wid.x) 32u32)))
    (unroll (step 0 4)
      (let ((block (+ row (* 8u32 (cast U32 step))))
            (variable (+ firstVariable column)))
        (when (and (< block batchCount) (< variable codewordBits))
          (let ((value (load llrs (+ llrsOffset (+ (* block codewordBits) variable))))
                (scaled (select (isfinite value) (min 16383.0f (max -16383.0f (* value 4.0f)))
                                (select (> value 0.0f) 16383.0f (select (< value 0.0f) -16383.0f 0.0f))))
                (rounded (rint scaled))
                (nudged (select (and (== rounded 0.0f) (> scaled 0.0f)) 1.0f
                                (select (and (== rounded 0.0f) (< scaled 0.0f)) -1.0f rounded))))
            (set! (at tile (+ (* block 33u32) column))
                  (cast I16 (cast I32 nudged)))))))
    (barrier)
    (unroll (step 0 4)
      (let ((local (+ row (* 8u32 (cast U32 step))))
            (variable (+ firstVariable local)))
        (when (and (< column batchCount) (< variable codewordBits))
          (let ((target (+ (* variable batchCount) column))
                (quantized (at tile (+ (* column 33u32) local))))
            (store channel target quantized)
            (store posterior target quantized)))))))
)samurai";

constexpr const char* kCheckKernelSource = R"samurai(
(fn scale-message ((magnitude I32) (scale F32)) I32
  (cast I32 (rint (min 127.0f (max -127.0f (* scale (cast F32 magnitude)))))))

(fn pack-messages ((signs U32) (totalSign I32) (degree U32) (edge U32) (small I32) (second I32)) U32
  ; From low to high: 14 outgoing signs, two 7-bit magnitudes, 4-bit minimum position.
  ; Canonicalize zero signs and tied magnitudes so word equality is message equality.
  (let ((allSigns (- (<< 1u32 degree) 1u32))
        (outputSigns (^ signs (select (< totalSign 0i32) allSigns 0u32)))
        (signMask (select (!= small 0i32) allSigns (select (!= second 0i32) (<< 1u32 edge) 0u32)))
        (position (select (== small second) 0u32 edge))
        (magnitudes (| (<< (cast U32 (abs small)) 14u32) (<< (cast U32 (abs second)) 21u32))))
    (| (| (& outputSigns signMask) magnitudes) (<< position 28u32))))

(kernel ldpc_decoder_check_kernel
  (workgroup 256 1 1)
  (spec (HAS_WIDE_CHECKS Bool) (PACKED Bool) (MESSAGE_TYPE Type))
  (params
    (checkOffsets   (Buf U32))
    (checkVariables (Buf U32))
    (posterior      (Buf I16))
    (checkMessages  (MutBuf MESSAGE_TYPE))
    (checkState     (MutBuf U32))
    (checkCount     U32)
    (stride         U32)
    (batchCount     U32)
    (scaleFactor    F32)
    (iteration      U32))
  (let ((index (cast U32 gid.x))
        (block (% index batchCount))
        (status (+ (* iteration batchCount) block))
        (active true)
        (failures 0u32)
        (unchanged 0u32))
    ; Low 16 bits count failed checks. High 16 count checks with no message changes.
    ; If all messages are unchanged, the next posterior is identical even on failure.
    (when (!= iteration 0u32)
      (let ((state (load checkState (- status batchCount))))
        (set! active (and (!= (& state 65535u32) 0u32) (!= (>> state 16u32) checkCount)))
        (when (and (< index batchCount) (not active))
          (store checkState status state))))
    (when active
      (for (check (/ index batchCount) checkCount)
        (let ((first (load checkOffsets check))
              (last (load checkOffsets (+ check 1u32)))
              (smallest 1073741824i32)
              (secondSmallest 1073741824i32)
              (smallestEdge first)
              (totalSign 0i32)
              (signs 0u32)
              (packed 0u32)
              (changed 0i32)
              (parity 0i32))
          (when-const PACKED
            (when (!= iteration 0u32)
              (set! packed (load checkMessages (+ (* check batchCount) block)))))
          (for (edge first last)
            (let ((local (- edge first))
                  (previous 0i32))
              (when-const PACKED
                (let ((shift (select (== local (>> packed 28u32)) 21u32 14u32))
                      (magnitude (cast I32 (& (>> packed shift) 127u32)))
                      (negative (!= (& packed (<< 1u32 local)) 0u32)))
                  (set! previous (select negative (- 0i32 magnitude) magnitude))))
              (when-const (== PACKED 0)
                (when (!= iteration 0u32)
                  (set! previous (cast I32 (load checkMessages (+ (* edge batchCount) block))))))
              (let ((value (cast I32 (load posterior (+ (* (load checkVariables edge) batchCount) block))))
                    (message (- value previous))
                    (magnitude (abs message)))
                (set! parity (^ parity value))
                (set! totalSign (^ totalSign message))
                (when (< local 32u32)
                  (set! signs (| signs (select (< message 0i32) (<< 1u32 local) 0u32))))
                (set! secondSmallest (min secondSmallest (max smallest magnitude)))
                (set! smallestEdge (select (< magnitude smallest) edge smallestEdge))
                (set! smallest (min smallest magnitude)))))
          (let ((scale (select (< totalSign 0i32) (- 0.0f scaleFactor) scaleFactor))
                (scaledSmallest (scale-message smallest scale))
                (scaledSecond (scale-message secondSmallest scale)))
            (when-const PACKED
              (let ((outgoing (pack-messages signs totalSign (- last first) (- smallestEdge first)
                                              scaledSmallest scaledSecond)))
                (set! changed (select (== packed outgoing) 0i32 1i32))
                (store checkMessages (+ (* check batchCount) block) outgoing)))
            (when-const (== PACKED 0)
              (for (edge first last)
                (let ((target (+ (* edge batchCount) block))
                      (magnitude (select (== edge smallestEdge) scaledSecond scaledSmallest))
                      (local (- edge first))
                      (previous 0i32)
                      (negative (!= (& signs (<< 1u32 (& local 31u32))) 0u32)))
                  (when (!= iteration 0u32)
                    (set! previous (cast I32 (load checkMessages target))))
                  (when-const HAS_WIDE_CHECKS
                    (when (>= local 32u32)
                      (let ((value (cast I32 (load posterior (+ (* (load checkVariables edge) batchCount) block)))))
                        (set! negative (< (- value previous) 0i32)))))
                  (let ((quantized (select negative (- 0i32 magnitude) magnitude)))
                    (set! changed (| changed (^ previous quantized)))
                    (store checkMessages target (cast I8 quantized)))))))
          (+= failures (select (< parity 0i32) 1u32 0u32))
          (+= unchanged (select (== changed 0i32) 1u32 0u32)))
        (+= check (- stride 1u32)))
      (let ((counts (| failures (<< unchanged 16u32))))
        (when (!= counts 0u32)
          (atomic-add checkState status counts))))))
)samurai";

constexpr const char* kVariableKernelSource = R"samurai(
(kernel ldpc_decoder_variable_kernel
  (workgroup 256 1 1)
  (spec (PACKED Bool) (MESSAGE_TYPE Type))
  (params
    (variableOffsets (Buf U32))
    (variableEdges   (Buf U32))
    (channel         (Buf I16))
    (checkMessages   (Buf MESSAGE_TYPE))
    (posterior       (MutBuf I16))
    (checkState      (Buf U32))
    (variableCount   U32)
    (checkCount      U32)
    (stride          U32)
    (batchCount      U32)
    (iteration       U32))
  (let ((index (cast U32 gid.x))
        (block (% index batchCount))
        (state (load checkState (+ (* iteration batchCount) block))))
    (when (and (!= (& state 65535u32) 0u32) (!= (>> state 16u32) checkCount))
      (for (variable (/ index batchCount) variableCount)
        (let ((target (+ (* variable batchCount) block))
              (first (load variableOffsets variable))
              (last (load variableOffsets (+ variable 1u32)))
              (sum (cast I32 (load channel target))))
          (when-const PACKED
            (for (position first last)
              (let ((edge (load variableEdges position))
                    (local (& edge 15u32))
                    (packed (load checkMessages (+ (* (>> edge 4u32) batchCount) block)))
                    (shift (select (== local (>> packed 28u32)) 21u32 14u32))
                    (magnitude (cast I32 (& (>> packed shift) 127u32)))
                    (negative (!= (& packed (<< 1u32 local)) 0u32)))
                (+= sum (select negative (- 0i32 magnitude) magnitude)))))
          (when-const (== PACKED 0)
            (for (position first last)
              (+= sum (cast I32 (load checkMessages (+ (* (load variableEdges position) batchCount) block))))))
          (store posterior target (cast I16 (min 32767i32 (max -32767i32 sum)))))
        (+= variable (- stride 1u32))))))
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
    (stride         U32)
    (batchCount     U32)
    (firstBlock     U32)
    (lastState      U32))
  (let ((index (cast U32 gid.x))
        (block (% index batchCount))
        (target (+ firstBlock block))
        (state (load checkState (+ lastState block)))
        (failed (& state 65535u32)))
    ; Only words updated by the last variable pass need a new syndrome.
    (if (and (!= failed 0u32) (!= (>> state 16u32) checkCount))
      (let ((sum 0u32))
        (for (check (/ index batchCount) checkCount)
          (let ((parity 0i32))
            (for (edge (load checkOffsets check) (load checkOffsets (+ check 1u32)))
              (let ((value (cast I32 (load posterior (+ (* (load checkVariables edge) batchCount) block)))))
                (set! parity (^ parity value))))
            (+= sum (select (< parity 0i32) 1u32 0u32)))
          (+= check (- stride 1u32)))
        (when (!= sum 0u32)
          (atomic-add failedChecks target sum)))
      (when (< index batchCount)
        (store failedChecks target failed)))))
)samurai";

constexpr const char* kPackKernelSource = R"samurai(
(kernel ldpc_decoder_pack_kernel
  (workgroup 256 1 1)
  (params
    (posterior  (Buf I16))
    (bits       (MutBuf U8))
    (byteTotal  U32)
    (infoBytes  U32)
    (batchCount U32)
    (bitsOffset U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index byteTotal)
      (let ((block (% index batchCount))
            (byte (/ index batchCount))
            (firstVariable (* byte 8u32))
            (value 0u32))
        (unroll (bit 0 8)
          (let ((one 0u32))
            (when (< (cast I32 (load posterior (+ (* (+ firstVariable (cast U32 bit)) batchCount) block))) 0i32)
              (set! one 1u32))
            (set! value (| (<< value 1u32) one))))
        (store bits (+ bitsOffset (+ (* block infoBytes) byte)) (cast U8 value))))))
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
    (batchCount     U32)
    (inputBits      U32)
    (llrsOffset     U32)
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
      (let ((variable (/ index batchCount))
            (block (% index batchCount))
            (base (+ llrsOffset (* block inputBits)))
            (group (/ variable 360u32))
            (offset (% variable 360u32))
            (value 0.0f)
            (position 0u32)
            (count 0u32))
        (if (< variable 3240u32)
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
            (for (repeat 0u32 (/ (+ repeatedBits 12959u32) 12960u32))
              (let ((copy (+ parity (* repeat 12960u32))))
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
    (batchCount     U32)
    (paddedGroups   U32)
    (partialBits    U32)
    (outerBits      U32)
    (bitsOffset     U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< index byteTotal)
      (let ((block (/ index outputBytes))
            (firstBit (* (% index outputBytes) 8u32))
            (value 0u32))
        (unroll (bit 0 8)
          (let ((target (+ firstBit (cast U32 bit)))
                (one 0u32))
            (when (< target outerBits)
              (let ((remaining target)
                    (variable 0u32)
                    (found 0u32))
                (for (group 0u32 9u32)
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
                (when (< (cast I32 (load posterior (+ (* variable batchCount) block))) 0i32)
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

constexpr std::array<std::pair<const char*, const char*>, 9> kKernels = {{
    {kLoadKernelName, kLoadKernelSource},
    {kCheckKernelName, kCheckKernelSource},
    {kVariableKernelName, kVariableKernelSource},
    {kSyndromeKernelName, kSyndromeKernelSource},
    {kResetKernelName, kResetKernelSource},
    {kPackKernelName, kPackKernelSource},
    {kSignalingLoadKernelName, kSignalingLoadKernelSource},
    {kSignalingPackKernelName, kSignalingPackKernelSource},
    {kSignalingRejectKernelName, kSignalingRejectKernelSource},
}};

struct LdpcDecoderLoadScalars {
    U32 variableTotal;
    U32 codewordBits;
    U32 batchCount;
    U32 llrsOffset;
};

struct LdpcDecoderCheckScalars {
    U32 checkCount;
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
    U32 stride;
    U32 batchCount;
    U32 firstBlock;
    U32 lastState;
};

struct LdpcDecoderPackScalars {
    U32 byteTotal;
    U32 infoBytes;
    U32 batchCount;
    U32 bitsOffset;
};

struct LdpcDecoderSignalingLoadScalars {
    U32 variableTotal;
    U32 batchCount;
    U32 inputBits;
    U32 llrsOffset;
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
    U32 batchCount;
    U32 paddedGroups;
    U32 partialBits;
    U32 outerBits;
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

    if (llrsTensor.offset() > kMaxIndex - llrsTensor.size()) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Input 'llrs' exceeds the 32-bit index range.");
        return Result::ERROR;
    }

    const U64 batches = llrsTensor.size() / llrsTensor.shape(llrsTensor.rank() - 1);
    if (validatedEdgeCount * batches > kMaxIndex) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Batch count ({}) exceeds the 32-bit edge index range.",
                  batches);
        return Result::ERROR;
    }

    const U64 chunk = std::min(batches, kChunkCodewords);
    const U64 rowBytes = validatedSignaling.enabled
        ? (validatedSignaling.maximumSignalingBits + kSignalingCheckBits) / 8
        : validatedInfoBits / 8;
    const U64 largestDispatch = std::max(validatedCodewordBits * chunk, rowBytes * batches);
    if (BlocksFor(largestDispatch) > this->maxGridSize().x) {
        JST_ERROR("[MODULE_LDPC_DECODER_SAMURAI] Input size ({}) exceeds the device grid limit.",
                  llrsTensor.size());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result LdpcDecoderImplSamurai<D>::create() {
    JST_CHECK(LdpcDecoderImpl::create());

    const U32* checkOffsets = checkOffsetsCpu.data<U32>();
    U64 maxDegree = 0;
    for (U64 check = 0; check < checkCount; ++check) {
        maxDegree = std::max<U64>(maxDegree, checkOffsets[check + 1] - checkOffsets[check]);
    }
    const bool packed = maxDegree <= kPackedCheckDegree;
    const DataType messageType = packed ? DataType::U32 : DataType::I8;
    specs[1] = {
        {"HAS_WIDE_CHECKS", maxDegree > kSignMaskBits},
        {"PACKED", packed},
        {"MESSAGE_TYPE", messageType},
    };
    specs[2] = {
        {"PACKED", packed},
        {"MESSAGE_TYPE", messageType},
    };

    JST_CHECK(CreateSharedTable(checkOffsetsTensor, checkOffsetsCpu, device()));
    JST_CHECK(CreateSharedTable(checkVariablesTensor, checkVariablesCpu, device()));
    JST_CHECK(CreateSharedTable(variableOffsetsTensor, variableOffsetsCpu, device()));
    if (packed) {
        std::vector<U32> packedEdgeIndices(edgeCount);
        for (U64 check = 0; check < checkCount; ++check) {
            const U32 first = checkOffsets[check];
            for (U32 edge = first; edge < checkOffsets[check + 1]; ++edge) {
                packedEdgeIndices[edge] = (static_cast<U32>(check) << kLocalEdgeBits) | (edge - first);
            }
        }

        Tensor packedEdgesCpu;
        JST_CHECK(packedEdgesCpu.create(DeviceType::CPU, DataType::U32, {edgeCount}));
        const U32* variableEdges = variableEdgesCpu.data<U32>();
        U32* packedEdges = packedEdgesCpu.data<U32>();
        for (U64 position = 0; position < edgeCount; ++position) {
            packedEdges[position] = packedEdgeIndices[variableEdges[position]];
        }
        JST_CHECK(CreateSharedTable(variableEdgesTensor, packedEdgesCpu, device()));
    } else {
        JST_CHECK(CreateSharedTable(variableEdgesTensor, variableEdgesCpu, device()));
    }

    chunkCodewords = std::min(batchCount, kChunkCodewords);
    JST_CHECK(channelTensor.create(device(), DataType::I16, {codewordBits, chunkCodewords}));
    JST_CHECK(posteriorTensor.create(device(), DataType::I16, {codewordBits, chunkCodewords}));
    JST_CHECK(checkMessagesTensor.create(device(), messageType, {packed ? checkCount : edgeCount, chunkCodewords}));
    JST_CHECK(checkStateTensor.create(device(), DataType::U32, {maxIterations, chunkCodewords}));

    Tensor shorteningRankCpu;
    JST_CHECK(shorteningRankCpu.create(DeviceType::CPU, DataType::U32, {kSignalingInfoGroups}));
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
                batches,
                static_cast<U32>(inputBits),
                static_cast<U32>(llrs.offset() + firstBlock * inputBits),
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
                static_cast<U32>(codewordBits),
                batches,
                static_cast<U32>(llrs.offset() + firstBlock * codewordBits),
            };
            JST_CHECK(this->scheduleKernel(kLoadKernelName, handle, {(codewordBits + 31) / 32, 1, 1},
                                           {&llrs, &channelTensor, &posteriorTensor},
                                           &loadScalars, sizeof(loadScalars)));
        }

        const U32 stateCount = static_cast<U32>(maxIterations * batches);
        const U64 resetBlocks = (stateCount + kResetThreadsPerBlock - 1) / kResetThreadsPerBlock;
        const LdpcDecoderResetScalars resetScalars{stateCount, batches, static_cast<U32>(firstBlock)};
        JST_CHECK(this->scheduleKernel(kResetKernelName, handle, {resetBlocks, 1, 1},
                                       {&checkStateTensor, &failedChecks}, &resetScalars, sizeof(resetScalars)));

        const U64 workersPerWord = (batches == 1) ? checkCount : (checkCount + 1) / 2;
        const U64 blocksPerWord = std::min(kMaxIterationWorkgroups / batches, BlocksFor(workersPerWord));
        const Extent3D<U64> iterationGrid{blocksPerWord * batches, 1, 1};
        const U32 stride = static_cast<U32>(blocksPerWord * kThreadsPerBlock);

        for (U64 iteration = 0; iteration < maxIterations; ++iteration) {
            const LdpcDecoderCheckScalars checkScalars{
                static_cast<U32>(checkCount),
                stride,
                batches,
                scaleFactor,
                static_cast<U32>(iteration),
            };
            JST_CHECK(this->scheduleKernel(kCheckKernelName, handle, iterationGrid,
                                           {&checkOffsetsTensor, &checkVariablesTensor, &posteriorTensor,
                                            &checkMessagesTensor, &checkStateTensor},
                                           &checkScalars, sizeof(checkScalars)));
            const LdpcDecoderVariableScalars variableScalars{
                static_cast<U32>(codewordBits),
                static_cast<U32>(checkCount),
                stride,
                batches,
                static_cast<U32>(iteration),
            };
            JST_CHECK(this->scheduleKernel(kVariableKernelName, handle, iterationGrid,
                                           {&variableOffsetsTensor, &variableEdgesTensor, &channelTensor,
                                            &checkMessagesTensor, &posteriorTensor, &checkStateTensor},
                                           &variableScalars, sizeof(variableScalars)));
        }

        const LdpcDecoderSyndromeScalars syndromeScalars{
            static_cast<U32>(checkCount),
            stride,
            batches,
            static_cast<U32>(firstBlock),
            stateCount - batches,
        };
        JST_CHECK(this->scheduleKernel(kSyndromeKernelName, handle, iterationGrid,
                                       {&checkOffsetsTensor, &checkVariablesTensor, &posteriorTensor,
                                        &checkStateTensor, &failedChecks},
                                       &syndromeScalars, sizeof(syndromeScalars)));

        if (signaling.enabled) {
            const LdpcDecoderSignalingPackScalars packScalars{
                byteTotal,
                rowBytes,
                batches,
                static_cast<U32>(frame.paddedGroups),
                static_cast<U32>(frame.partialBits),
                static_cast<U32>(frame.outerBits),
                bitsOffset,
            };
            JST_CHECK(this->scheduleKernel(kSignalingPackKernelName, handle, {BlocksFor(byteTotal), 1, 1},
                                           {&posteriorTensor, &shorteningRankTensor, &bits},
                                           &packScalars, sizeof(packScalars)));
        } else {
            const LdpcDecoderPackScalars packScalars{byteTotal, rowBytes, batches, bitsOffset};
            JST_CHECK(this->scheduleKernel(kPackKernelName, handle, {BlocksFor(byteTotal), 1, 1},
                                           {&posteriorTensor, &bits},
                                           &packScalars, sizeof(packScalars)));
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
