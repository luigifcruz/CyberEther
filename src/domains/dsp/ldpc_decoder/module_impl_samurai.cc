#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxIndex = std::numeric_limits<U32>::max();
constexpr U64 kChunkCodewords = 32;
constexpr U64 kSyndromeGroups = 128;

constexpr const char* kLoadKernelName = "ldpc_decoder_load_kernel";
constexpr const char* kCheckKernelName = "ldpc_decoder_check_kernel";
constexpr const char* kVariableKernelName = "ldpc_decoder_variable_kernel";
constexpr const char* kSyndromeKernelName = "ldpc_decoder_syndrome_kernel";
constexpr const char* kResetKernelName = "ldpc_decoder_reset_kernel";
constexpr const char* kSyndromeSumKernelName = "ldpc_decoder_syndrome_sum_kernel";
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
(kernel ldpc_decoder_check_kernel
  (workgroup 256 1 1)
  (params
    (checkOffsets   (Buf U32))
    (checkVariables (Buf U32))
    (posterior      (Buf I16))
    (checkMessages  (MutBuf I8))
    (failing        (MutBuf U32))
    (checkTotal     U32)
    (batchCount     U32)
    (scaleFactor    F32)
    (iteration      U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x)))
        (firstIteration (select (== iteration 0u32) 1u32 0u32))
        (active (< index checkTotal)))
    (when (and active (!= iteration 0u32))
      (when (== (load failing (+ (* (- iteration 1u32) batchCount) (% index batchCount))) 0u32)
        (set! active false)))
    (when active
      (let ((check (/ index batchCount))
            (block (% index batchCount))
            (first (load checkOffsets check))
            (last (load checkOffsets (+ check 1u32)))
            (smallest 1073741824i32)
            (secondSmallest 1073741824i32)
            (smallestEdge first)
            (totalSign 1.0f)
            (signs 0u32)
            (parity 0u32))
        (for (edge first last)
          (let ((previous 0i32))
            (when (== firstIteration 0u32)
              (set! previous (cast I32 (load checkMessages (+ (* edge batchCount) block)))))
            (let ((value (cast I32 (load posterior (+ (* (load checkVariables edge) batchCount) block))))
                  (message (- value previous))
                  (magnitude (abs message)))
              (when (< value 0i32)
                (set! parity (^ parity 1u32)))
              (when (< message 0i32)
                (set! totalSign (- 0.0f totalSign))
                (when (< (- edge first) 32u32)
                  (set! signs (| signs (<< 1u32 (- edge first))))))
              (set! secondSmallest (min secondSmallest (max smallest magnitude)))
              (when (< magnitude smallest)
                (set! smallest magnitude)
                (set! smallestEdge edge)))))
        (let ((scaledSmallest (* scaleFactor (cast F32 smallest)))
              (scaledSecond (* scaleFactor (cast F32 secondSmallest))))
          (for (edge first last)
            (let ((magnitude scaledSmallest)
                  (sign totalSign)
                  (local (- edge first))
                  (negative false))
              (when (== edge smallestEdge)
                (set! magnitude scaledSecond))
              (if (< local 32u32)
                (set! negative (!= (& signs (<< 1u32 local)) 0u32))
                (let ((previous 0i32))
                  (when (== firstIteration 0u32)
                    (set! previous (cast I32 (load checkMessages (+ (* edge batchCount) block)))))
                  (let ((value (cast I32 (load posterior (+ (* (load checkVariables edge) batchCount) block)))))
                    (set! negative (< (- value previous) 0i32)))))
              (when negative
                (set! sign (- 0.0f totalSign)))
              (let ((quantized (rint (min 127.0f (max -127.0f (* sign magnitude))))))
                (store checkMessages (+ (* edge batchCount) block) (cast I8 (cast I32 quantized))))))
          (when (!= parity 0u32)
            (atomic-add failing (+ (* iteration batchCount) block) 1u32)))))))
)samurai";

constexpr const char* kVariableKernelSource = R"samurai(
(kernel ldpc_decoder_variable_kernel
  (workgroup 256 1 1)
  (params
    (variableOffsets (Buf U32))
    (variableEdges   (Buf U32))
    (channel         (Buf I16))
    (checkMessages   (Buf I8))
    (posterior       (MutBuf I16))
    (failing         (Buf U32))
    (variableTotal   U32)
    (batchCount      U32)
    (iteration       U32))
  (let ((index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (and (< index variableTotal)
               (!= (load failing (+ (* iteration batchCount) (% index batchCount))) 0u32))
      (let ((variable (/ index batchCount))
            (block (% index batchCount))
            (first (load variableOffsets variable))
            (last (load variableOffsets (+ variable 1u32)))
            (sum (cast I32 (load channel index))))
        (for (position first last)
          (+= sum (cast I32 (load checkMessages (+ (* (load variableEdges position) batchCount) block)))))
        (store posterior index (cast I16 (min 32767i32 (max -32767i32 sum))))))))
)samurai";

constexpr const char* kResetKernelSource = R"samurai(
(kernel ldpc_decoder_reset_kernel
  (workgroup 64 1 1)
  (params
    (failing      (MutBuf U32))
    (failingCount U32))
  (let ((index (cast U32 (+ (* wid.x 64) lid.x))))
    (when (< index failingCount)
      (store failing index 0u32))))
)samurai";

constexpr const char* kSyndromeKernelSource = R"samurai(
(kernel ldpc_decoder_syndrome_kernel
  (workgroup 256 1 1)
  (params
    (checkOffsets   (Buf U32))
    (checkVariables (Buf U32))
    (posterior      (Buf I16))
    (partialChecks  (MutBuf U32))
    (checkCount     U32)
    (batchCount     U32)
    (groupCount     U32))
  (shared sharedCounts (Array U32 256))
  (let ((tid (cast U32 lid.x))
        (group (cast U32 wid.x))
        (lane (/ tid 32u32))
        (block (% tid 32u32))
        (failed 0u32))
    (when (< block batchCount)
      (let ((stride (* groupCount 8u32))
            (rounds (/ (+ checkCount (- stride 1u32)) stride)))
        (for (round 0u32 rounds)
          (let ((check (+ (+ (* group 8u32) lane) (* round stride))))
            (when (< check checkCount)
              (let ((parity 0u32))
                (for (edge (load checkOffsets check) (load checkOffsets (+ check 1u32)))
                  (when (< (cast I32 (load posterior (+ (* (load checkVariables edge) batchCount) block))) 0i32)
                    (set! parity (^ parity 1u32))))
                (+= failed parity)))))))
    (set! (at sharedCounts tid) failed)
    (barrier)
    (when (< tid 32u32)
      (let ((sum 0u32))
        (unroll (step 0 8)
          (+= sum (at sharedCounts (+ tid (* 32u32 (cast U32 step))))))
        (store partialChecks (+ (* group 32u32) tid) sum)))))
)samurai";

constexpr const char* kSyndromeSumKernelSource = R"samurai(
(kernel ldpc_decoder_syndrome_sum_kernel
  (workgroup 32 1 1)
  (params
    (partialChecks (Buf U32))
    (failedChecks  (MutBuf U32))
    (batchCount    U32)
    (groupCount    U32)
    (firstBlock    U32))
  (let ((block (cast U32 lid.x)))
    (when (< block batchCount)
      (let ((sum 0u32))
        (for (group 0u32 groupCount)
          (+= sum (load partialChecks (+ (* group 32u32) block))))
        (store failedChecks (+ firstBlock block) sum)))))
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

constexpr std::array<std::pair<const char*, const char*>, 10> kKernels = {{
    {kLoadKernelName, kLoadKernelSource},
    {kCheckKernelName, kCheckKernelSource},
    {kVariableKernelName, kVariableKernelSource},
    {kSyndromeKernelName, kSyndromeKernelSource},
    {kResetKernelName, kResetKernelSource},
    {kSyndromeSumKernelName, kSyndromeSumKernelSource},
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
    U32 checkTotal;
    U32 batchCount;
    F32 scaleFactor;
    U32 iteration;
};

struct LdpcDecoderVariableScalars {
    U32 variableTotal;
    U32 batchCount;
    U32 iteration;
};

struct LdpcDecoderResetScalars {
    U32 failingCount;
};

struct LdpcDecoderSyndromeScalars {
    U32 checkCount;
    U32 batchCount;
    U32 groupCount;
};

struct LdpcDecoderSyndromeSumScalars {
    U32 batchCount;
    U32 groupCount;
    U32 firstBlock;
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
    Tensor checkOffsetsTensor;
    Tensor checkVariablesTensor;
    Tensor variableOffsetsTensor;
    Tensor variableEdgesTensor;
    Tensor channelTensor;
    Tensor posteriorTensor;
    Tensor checkMessagesTensor;
    Tensor partialChecksTensor;
    Tensor failingTensor;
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

    JST_CHECK(CreateSharedTable(checkOffsetsTensor, checkOffsetsCpu, device()));
    JST_CHECK(CreateSharedTable(checkVariablesTensor, checkVariablesCpu, device()));
    JST_CHECK(CreateSharedTable(variableOffsetsTensor, variableOffsetsCpu, device()));
    JST_CHECK(CreateSharedTable(variableEdgesTensor, variableEdgesCpu, device()));

    chunkCodewords = std::min(batchCount, kChunkCodewords);
    JST_CHECK(channelTensor.create(device(), DataType::I16, {codewordBits, chunkCodewords}));
    JST_CHECK(posteriorTensor.create(device(), DataType::I16, {codewordBits, chunkCodewords}));
    JST_CHECK(checkMessagesTensor.create(device(), DataType::I8, {edgeCount, chunkCodewords}));
    JST_CHECK(partialChecksTensor.create(device(), DataType::U32, {kSyndromeGroups, kChunkCodewords}));
    JST_CHECK(failingTensor.create(device(), DataType::U32, {maxIterations, chunkCodewords}));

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
        const Result result = this->createKernel(kKernels[index].first, kKernels[index].second);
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
        const U32 checkTotal = static_cast<U32>(checkCount) * batches;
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

        const U64 failingCount = maxIterations * batches;
        const LdpcDecoderResetScalars resetScalars{static_cast<U32>(failingCount)};
        JST_CHECK(this->scheduleKernel(kResetKernelName, handle, {(failingCount + 63) / 64, 1, 1},
                                       {&failingTensor}, &resetScalars, sizeof(resetScalars)));

        for (U64 iteration = 0; iteration < maxIterations; ++iteration) {
            const LdpcDecoderCheckScalars checkScalars{
                checkTotal,
                batches,
                scaleFactor,
                static_cast<U32>(iteration),
            };
            JST_CHECK(this->scheduleKernel(kCheckKernelName, handle, {BlocksFor(checkTotal), 1, 1},
                                           {&checkOffsetsTensor, &checkVariablesTensor, &posteriorTensor,
                                            &checkMessagesTensor, &failingTensor},
                                           &checkScalars, sizeof(checkScalars)));
            const LdpcDecoderVariableScalars variableScalars{variableTotal, batches, static_cast<U32>(iteration)};
            JST_CHECK(this->scheduleKernel(kVariableKernelName, handle, {BlocksFor(variableTotal), 1, 1},
                                           {&variableOffsetsTensor, &variableEdgesTensor, &channelTensor,
                                            &checkMessagesTensor, &posteriorTensor, &failingTensor},
                                           &variableScalars, sizeof(variableScalars)));
        }

        const LdpcDecoderSyndromeScalars syndromeScalars{static_cast<U32>(checkCount), batches,
                                                         static_cast<U32>(kSyndromeGroups)};
        JST_CHECK(this->scheduleKernel(kSyndromeKernelName, handle, {kSyndromeGroups, 1, 1},
                                       {&checkOffsetsTensor, &checkVariablesTensor, &posteriorTensor,
                                        &partialChecksTensor},
                                       &syndromeScalars, sizeof(syndromeScalars)));
        const LdpcDecoderSyndromeSumScalars sumScalars{batches, static_cast<U32>(kSyndromeGroups),
                                                       static_cast<U32>(firstBlock)};
        JST_CHECK(this->scheduleKernel(kSyndromeSumKernelName, handle, {1, 1, 1},
                                       {&partialChecksTensor, &failedChecks},
                                       &sumScalars, sizeof(sumScalars)));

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
