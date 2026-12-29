#include <jetstream/memory/macros.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/numeric.hh>

#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kFilterKernelName = "rrc_filter_kernel";
constexpr const char* kHistoryKernelName = "rrc_filter_history_kernel";

constexpr const char* kFilterKernelSource = R"samurai(
(kernel rrc_filter_kernel
  (workgroup 256 1 1)
  (spec (TOTAL_N U64) (SAMPLE_COUNT U64) (BATCH_COUNT U64) (HAS_BATCH Bool)
        (TAPS U64) (HIST_LEN U64) (LANE_RANK U64)
        (IN_SAMPLE_STRIDE U64) (IN_BATCH_STRIDE U64)
        (OUT_SAMPLE_STRIDE U64) (OUT_BATCH_STRIDE U64)
        (IS_COMPLEX Bool) (T Type)
        (LANE_SHAPE (Array U64)) (IN_LANE_STRIDES (Array U64)) (OUT_LANE_STRIDES (Array U64)))
  (params
    (in       (Buf T))
    (histIn   (Buf T))
    (coeffs   (Buf F32))
    (out      (MutBuf T))
    (offsetIn U64)
    (firstRun U32))
  (let ((idx gid.x))
    (when (< idx TOTAL_N)
      (let ((sample (% idx SAMPLE_COUNT))
            (tmp (/ idx SAMPLE_COUNT))
            (batch 0)
            (lane tmp))
        (when-const (== HAS_BATCH 1)
          (set! batch (% tmp BATCH_COUNT))
          (set! lane (/ tmp BATCH_COUNT)))
        (let ((inLaneOff offsetIn)
              (outLaneOff 0)
              (streamPos (+ (* batch SAMPLE_COUNT) sample)))
          (when-const (> LANE_RANK 0)
            (let ((rem lane))
              (unroll (d (- LANE_RANK 1) -1 -1)
                (let ((dim (at LANE_SHAPE d))
                      (coord (% rem dim)))
                  (set! rem (/ rem dim))
                  (+= inLaneOff (* coord (at IN_LANE_STRIDES d)))
                  (+= outLaneOff (* coord (at OUT_LANE_STRIDES d)))))))
          (let ((outIdx (+ outLaneOff (* batch OUT_BATCH_STRIDE) (* sample OUT_SAMPLE_STRIDE))))
            (let ((streamPos32 (cast U32 streamPos))
                  (sampleCount32 (cast U32 SAMPLE_COUNT))
                  (histLen32 (cast U32 HIST_LEN))
                  (histBase32 (cast U32 (* lane HIST_LEN)))
                  (inLaneOff32 (cast U32 inLaneOff))
                  (inSampleStride32 (cast U32 IN_SAMPLE_STRIDE))
                  (inBatchStride32 (cast U32 IN_BATCH_STRIDE)))
              (when-const (== IS_COMPLEX 0)
                (let ((sum 0.0f)
                      (sVal 0.0f))
                  (when-const (== HAS_BATCH 0)
                    (for (tap 0 TAPS)
                      (let ((c (load coeffs tap)))
                        (set! sVal 0.0f)
                        (if (>= streamPos32 tap)
                          (set! sVal (load in (+ inLaneOff32 (* (- streamPos32 tap) inSampleStride32))))
                          (when (== firstRun 0u32)
                            (set! sVal (load histIn (+ histBase32 (- (+ histLen32 streamPos32) tap))))))
                        (+= sum (* sVal c)))))
                  (when-const (== HAS_BATCH 1)
                    (let ((curBatch (cast U32 batch))
                          (curSample (cast U32 sample)))
                      (for (tap 0 TAPS)
                        (let ((c (load coeffs tap)))
                          (set! sVal 0.0f)
                          (if (>= streamPos32 tap)
                            (let ((inIdx (+ inLaneOff32
                                            (* curSample inSampleStride32)
                                            (* curBatch inBatchStride32)))
                                  (hasPrevSample (> curSample 0u32))
                                  (hasPrevBatch (> curBatch 0u32)))
                              (set! sVal (load in inIdx))
                              (set! curSample (select hasPrevSample (- curSample 1u32)
                                                      (select hasPrevBatch (- sampleCount32 1u32) 0u32)))
                              (set! curBatch (select hasPrevSample curBatch
                                                     (select hasPrevBatch (- curBatch 1u32) 0u32))))
                            (when (== firstRun 0u32)
                              (let ((hIdx (+ histBase32 (- (+ histLen32 streamPos32) tap))))
                                (set! sVal (load histIn hIdx)))))
                          (+= sum (* sVal c))))))
                  (store out outIdx sum)))
              (when-const (== IS_COMPLEX 1)
                (let ((sumRe 0.0f)
                      (sumIm 0.0f)
                      (sRe 0.0f)
                      (sIm 0.0f))
                  (when-const (== HAS_BATCH 0)
                    (for (tap 0 TAPS)
                      (let ((c (load coeffs tap)))
                        (set! sRe 0.0f)
                        (set! sIm 0.0f)
                        (if (>= streamPos32 tap)
                          (let ((v (load in (+ inLaneOff32 (* (- streamPos32 tap) inSampleStride32)))))
                            (set! sRe v.re)
                            (set! sIm v.im))
                          (when (== firstRun 0u32)
                            (let ((v (load histIn (+ histBase32 (- (+ histLen32 streamPos32) tap)))))
                              (set! sRe v.re)
                              (set! sIm v.im))))
                        (+= sumRe (* sRe c))
                        (+= sumIm (* sIm c)))))
                  (when-const (== HAS_BATCH 1)
                    (let ((curBatch (cast U32 batch))
                          (curSample (cast U32 sample)))
                      (for (tap 0 TAPS)
                        (let ((c (load coeffs tap)))
                          (set! sRe 0.0f)
                          (set! sIm 0.0f)
                          (if (>= streamPos32 tap)
                            (let ((inIdx (+ inLaneOff32
                                            (* curSample inSampleStride32)
                                            (* curBatch inBatchStride32)))
                                  (v (load in inIdx))
                                  (hasPrevSample (> curSample 0u32))
                                  (hasPrevBatch (> curBatch 0u32)))
                              (set! sRe v.re)
                              (set! sIm v.im)
                              (set! curSample (select hasPrevSample (- curSample 1u32)
                                                      (select hasPrevBatch (- sampleCount32 1u32) 0u32)))
                              (set! curBatch (select hasPrevSample curBatch
                                                     (select hasPrevBatch (- curBatch 1u32) 0u32))))
                            (when (== firstRun 0u32)
                              (let ((hIdx (+ histBase32 (- (+ histLen32 streamPos32) tap)))
                                    (v (load histIn hIdx)))
                                (set! sRe v.re)
                                (set! sIm v.im))))
                          (+= sumRe (* sRe c))
                          (+= sumIm (* sIm c))))))
                  (store out outIdx (cf32 sumRe sumIm)))))))))))
)samurai";

constexpr const char* kHistoryKernelSource = R"samurai(
(kernel rrc_filter_history_kernel
  (workgroup 256 1 1)
  (spec (TOTAL_HIST U64) (HIST_LEN U64) (STREAM_LEN U64) (SAMPLE_COUNT U64)
        (HAS_BATCH Bool) (LANE_RANK U64)
        (IN_SAMPLE_STRIDE U64) (IN_BATCH_STRIDE U64)
        (IS_COMPLEX Bool) (T Type)
        (LANE_SHAPE (Array U64)) (IN_LANE_STRIDES (Array U64)))
  (params
    (in       (Buf T))
    (histIn   (Buf T))
    (histOut  (MutBuf T))
    (offsetIn U64)
    (firstRun U32))
  (let ((idx gid.x))
    (when (< idx TOTAL_HIST)
      (let ((lane (/ idx HIST_LEN))
            (hPos (% idx HIST_LEN))
            (inLaneOff offsetIn))
        (when-const (> LANE_RANK 0)
          (let ((rem lane))
            (unroll (d (- LANE_RANK 1) -1 -1)
              (let ((dim (at LANE_SHAPE d))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= inLaneOff (* coord (at IN_LANE_STRIDES d)))))))
        (let ((fromEnd (- HIST_LEN hPos)))
          (if (<= fromEnd STREAM_LEN)
            (let ((srcPos (- STREAM_LEN fromEnd)))
              (when-const (== HAS_BATCH 0)
                (store histOut idx (load in (+ inLaneOff (* srcPos IN_SAMPLE_STRIDE)))))
              (when-const (== HAS_BATCH 1)
                (let ((sb (/ srcPos SAMPLE_COUNT))
                      (ss (% srcPos SAMPLE_COUNT)))
                  (store histOut idx (load in (+ inLaneOff (* sb IN_BATCH_STRIDE) (* ss IN_SAMPLE_STRIDE)))))))
            (if (== firstRun 0u32)
              (let ((oldPos (+ hPos STREAM_LEN)))
                (store histOut idx (load histIn (+ (* lane HIST_LEN) oldPos))))
              (let ()
                (when-const (== IS_COMPLEX 0) (store histOut idx 0.0f))
                (when-const (== IS_COMPLEX 1) (store histOut idx (cf32 0.0f 0.0f)))))))))))
)samurai";

struct RrcScalars {
    U64 offsetIn;
    U32 firstRun;
    U32 pad;
};

}  // namespace

template<DeviceType D>
struct RrcFilterImplSamurai : public RrcFilterImpl,
                              public SamuraiRuntimeContext<D>,
                              public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    void computePlan(Samurai::Plan& plan) const override;
    Result computeSubmit(const Handle& handle) override;
    void computeCommit() override;
    Result computeDeinitialize() override;

 private:
    bool kernelsCreated = false;
    bool firstRun = true;
    bool historyParity = false;
    U64 maxInSpan = 0;
    Tensor historyAlt;
    Samurai::SpecMap filterSpecs;
    Samurai::SpecMap historySpecs;
};

template<DeviceType D>
Result RrcFilterImplSamurai<D>::validate() {
    JST_CHECK(RrcFilterImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_RRC_FILTER_SAMURAI] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    U64 coeffBytes = 0;
    U64 histElems = 0;
    U64 histBytes = 0;
    U64 alignedBytes = 0;
    if (!detail::CheckedMultiply(candidate()->taps, static_cast<U64>(sizeof(F32)), coeffBytes) ||
        !detail::CheckedPageAlignedSize(coeffBytes, alignedBytes) ||
        alignedBytes > std::numeric_limits<std::size_t>::max() ||
        !detail::CheckedMultiply(candidate()->taps - 1, validatedLaneCount, histElems) ||
        !detail::CheckedMultiply(histElems, static_cast<U64>(DataTypeSize(inputTensor.dtype())), histBytes) ||
        !detail::CheckedPageAlignedSize(histBytes, alignedBytes) ||
        alignedBytes > std::numeric_limits<std::size_t>::max() ||
        candidate()->taps > std::numeric_limits<U32>::max() ||
        histElems > std::numeric_limits<U32>::max() ||
        inputTensor.size() > std::numeric_limits<U32>::max()) {
        JST_ERROR("[MODULE_RRC_FILTER_SAMURAI] Filter buffers exceed the supported allocation range.");
        return Result::ERROR;
    }

    U64 maxInSpan = 0;
    for (Index axis = 0; axis < inputTensor.rank(); ++axis) {
        U64 term = 0;
        if (!detail::CheckedMultiply(inputTensor.shape(axis) - 1, inputTensor.stride(axis), term) ||
            term > std::numeric_limits<U32>::max() - maxInSpan) {
            JST_ERROR("[MODULE_RRC_FILTER_SAMURAI] Input tensor span exceeds 32-bit element index range.");
            return Result::ERROR;
        }
        maxInSpan += term;
    }
    if (inputTensor.offset() > std::numeric_limits<U32>::max() - maxInSpan) {
        JST_ERROR("[MODULE_RRC_FILTER_SAMURAI] Input tensor offset exceeds 32-bit element index range.");
        return Result::ERROR;
    }

    const U64 blockCount = inputTensor.size() / kThreadsPerBlock +
                           (inputTensor.size() % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_RRC_FILTER_SAMURAI] Input size exceeds device grid limit.");
        return Result::ERROR;
    }

    const U64 historyBlockCount = histElems / kThreadsPerBlock +
                                  (histElems % kThreadsPerBlock != 0);
    if (historyBlockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_RRC_FILTER_SAMURAI] History size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result RrcFilterImplSamurai<D>::create() {
    JST_CHECK(RrcFilterImpl::create());

    const U64 histLen = taps - 1;
    JST_CHECK(historyAlt.create(input.device(), input.dtype(), {laneCount, histLen}));

    const Index sampleAxis = *signalAxes.sample;
    const U64 sampleCount = input.shape(sampleAxis);
    const bool hasBatch = signalAxes.batch.has_value();
    const U64 batchCount = hasBatch ? input.shape(*signalAxes.batch) : 1;
    const U64 inBatchStride = hasBatch ? input.stride(*signalAxes.batch) : 0;
    const U64 outBatchStride = hasBatch ? output.stride(*signalAxes.batch) : 0;

    std::vector<U64> laneShape;
    std::vector<U64> inLaneStrides;
    std::vector<U64> outLaneStrides;
    for (Index axis = 0; axis < input.rank(); ++axis) {
        if (axis == sampleAxis || (hasBatch && axis == *signalAxes.batch)) {
            continue;
        }
        laneShape.push_back(input.shape(axis));
        inLaneStrides.push_back(input.stride(axis));
        outLaneStrides.push_back(output.stride(axis));
    }
    const U64 laneRank = laneShape.size();
    if (laneShape.empty()) {
        laneShape.push_back(1);
        inLaneStrides.push_back(0);
        outLaneStrides.push_back(0);
    }

    firstRun = true;
    historyParity = false;
    maxInSpan = 0;
    for (Index axis = 0; axis < input.rank(); ++axis) {
        maxInSpan += (input.shape(axis) - 1) * input.stride(axis);
    }

    filterSpecs = {
        {"TOTAL_N", output.size()},
        {"SAMPLE_COUNT", sampleCount},
        {"BATCH_COUNT", batchCount},
        {"HAS_BATCH", hasBatch},
        {"TAPS", taps},
        {"HIST_LEN", histLen},
        {"LANE_RANK", laneRank},
        {"IN_SAMPLE_STRIDE", input.stride(sampleAxis)},
        {"IN_BATCH_STRIDE", inBatchStride},
        {"OUT_SAMPLE_STRIDE", output.stride(sampleAxis)},
        {"OUT_BATCH_STRIDE", outBatchStride},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"LANE_SHAPE", laneShape},
        {"IN_LANE_STRIDES", inLaneStrides},
        {"OUT_LANE_STRIDES", std::move(outLaneStrides)},
    };

    historySpecs = {
        {"TOTAL_HIST", laneCount * histLen},
        {"HIST_LEN", histLen},
        {"STREAM_LEN", batchCount * sampleCount},
        {"SAMPLE_COUNT", sampleCount},
        {"HAS_BATCH", hasBatch},
        {"LANE_RANK", laneRank},
        {"IN_SAMPLE_STRIDE", input.stride(sampleAxis)},
        {"IN_BATCH_STRIDE", inBatchStride},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"LANE_SHAPE", std::move(laneShape)},
        {"IN_LANE_STRIDES", std::move(inLaneStrides)},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result RrcFilterImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kFilterKernelName, kFilterKernelSource, filterSpecs));
    const Result histRes = this->createKernel(kHistoryKernelName, kHistoryKernelSource, historySpecs);
    if (histRes != Result::SUCCESS) {
        this->destroyKernel(kFilterKernelName);
        return histRes;
    }
    kernelsCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
void RrcFilterImplSamurai<D>::computePlan(Samurai::Plan& plan) const {
    const U64 totalN = output.size();
    if (totalN == 0 || input.offset() > std::numeric_limits<U32>::max() - maxInSpan) {
        return;
    }

    const Tensor& historyIn = historyParity ? historyAlt : history;
    const Tensor& historyOut = historyParity ? history : historyAlt;
    const RrcScalars scalars{
        input.offset(),
        firstRun ? 1u : 0u,
        0u,
    };
    const Extent3D<U64> filterGrid = {
        (totalN + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    plan.dispatch(kFilterKernelName, filterGrid, {&input, &historyIn, &coeffs, &output}, scalars);

    const Extent3D<U64> historyGrid = {
        (historyOut.size() + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    plan.dispatch(kHistoryKernelName, historyGrid, {&input, &historyIn, &historyOut}, scalars);
}

template<DeviceType D>
Result RrcFilterImplSamurai<D>::computeSubmit(const Handle&) {
    if (output.size() == 0) {
        return Result::SUCCESS;
    }

    JST_ERROR("[MODULE_RRC_FILTER_SAMURAI] Input tensor offset exceeds 32-bit element index range.");

    return Result::ERROR;
}

template<DeviceType D>
void RrcFilterImplSamurai<D>::computeCommit() {
    firstRun = false;
    historyParity = !historyParity;
}

template<DeviceType D>
Result RrcFilterImplSamurai<D>::computeDeinitialize() {
    if (kernelsCreated) {
        JST_CHECK(this->destroyKernel(kFilterKernelName));
        JST_CHECK(this->destroyKernel(kHistoryKernelName));
    }
    kernelsCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(RrcFilterImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(RrcFilterImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(RrcFilterImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
