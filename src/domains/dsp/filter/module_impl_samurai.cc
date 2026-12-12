#include <jetstream/constants.hh>
#include <jetstream/memory/tensor.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <limits>
#include <tuple>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kProduceKernelName = "filter_produce_kernel";
constexpr const char* kHistoryKernelName = "filter_history_kernel";
constexpr const char* kEmitKernelName = "filter_emit_kernel";
constexpr const char* kShiftKernelName = "filter_shift_kernel";

constexpr const char* kProduceKernelSource = R"samurai(
(kernel filter_produce_kernel
  (workgroup 256 1 1)
  (spec (OUT_LANE_COUNT U64) (HEAD_COUNT U64) (TAP_SPAN U64) (HIST_LEN U64)
        (STREAM_LEN U64) (INPUT_SAMPLES U64) (HAS_BATCH Bool) (PENDING_CAP U64)
        (PHASE_COUNT U64) (PHASE_CHUNK_SHIFT U64) (PHASE_CHUNK_MASK U64)
        (STEP F64) (LANE_RANK U64)
        (IN_SAMPLE_STRIDE U64) (IN_BATCH_STRIDE U64)
        (IS_COMPLEX Bool) (T Type)
        (LANE_SHAPE (Array U64)) (IN_LANE_STRIDES (Array U64)))
  (params
    (in           (Buf T))
    (historyIn    (Buf CF32))
    (proto        (Buf F32))
    (shift        (Buf CF32))
    (phaseTable   (Buf F64))
    (pending      (MutBuf CF32))
    (nextTime     F64)
    (offsetIn     U64)
    (sampleOffset U64)
    (produced     U64)
    (pendingCount U64)
    (firstRun     U32))
  (let ((idx gid.x)
        (totalOut (* OUT_LANE_COUNT produced)))
    (when (< idx totalOut)
      (let ((outLane (/ idx produced))
            (stepIndex (% idx produced))
            (inLane (/ outLane HEAD_COUNT))
            (head (% outLane HEAD_COUNT))
            (sampleTime (+ nextTime (* (cast F64 stepIndex) STEP)))
            (sampleIndex (min (cast U64 sampleTime) (- STREAM_LEN 1u64)))
            (fraction (max 0.0 (min 1.0 (- sampleTime (cast F64 sampleIndex)))))
            (phaseScaled (* fraction (cast F64 PHASE_COUNT)))
            (phaseIndex (min (cast U64 phaseScaled) (- PHASE_COUNT 1u64)))
            (alpha (cast F32 (- phaseScaled (cast F64 phaseIndex))))
            (beta (- 1.0f alpha))
            (protoBase0 (* phaseIndex TAP_SPAN))
            (protoBase1 (* (+ phaseIndex 1u64) TAP_SPAN))
            (shiftBase (* head TAP_SPAN))
            (inLaneOff offsetIn))
        (when-const (> LANE_RANK 0)
          (let ((rem inLane))
            (unroll (d (- LANE_RANK 1) -1 -1)
              (let ((dim (at LANE_SHAPE d))
                    (coord (min (% rem dim) (- dim 1u64))))
                (set! rem (/ rem dim))
                (+= inLaneOff (* coord (at IN_LANE_STRIDES d)))))))
        (let ((histSumRe 0.0f)
              (histSumIm 0.0f)
              (inSumRe 0.0f)
              (inSumIm 0.0f))
          (when-const (== IS_COMPLEX 0)
            (for (tap 0 TAP_SPAN)
              (let ((streamPos (+ sampleIndex tap))
                    (weight (+ (* beta (load proto (+ protoBase0 tap)))
                               (* alpha (load proto (+ protoBase1 tap))))))
                (if (< streamPos HIST_LEN)
                  (when (== firstRun 0u32)
                    (let ((h (load historyIn (+ (* outLane HIST_LEN) streamPos))))
                      (+= histSumRe (* weight h.re))
                      (+= histSumIm (* weight h.im))))
                  (let ((rel (- streamPos HIST_LEN))
                        (shiftedTap (load shift (+ shiftBase tap)))
                        (sampleVal 0.0f))
                    (when-const (== HAS_BATCH 0)
                      (set! sampleVal (load in (+ inLaneOff (* rel IN_SAMPLE_STRIDE)))))
                    (when-const (== HAS_BATCH 1)
                      (let ((sb (/ rel INPUT_SAMPLES))
                            (ss (% rel INPUT_SAMPLES)))
                        (set! sampleVal (load in (+ inLaneOff (* sb IN_BATCH_STRIDE) (* ss IN_SAMPLE_STRIDE))))))
                    (let ((scaled (* weight sampleVal)))
                      (+= inSumRe (* scaled shiftedTap.re))
                      (+= inSumIm (* scaled shiftedTap.im))))))))
          (when-const (== IS_COMPLEX 1)
            (for (tap 0 TAP_SPAN)
              (let ((streamPos (+ sampleIndex tap))
                    (weight (+ (* beta (load proto (+ protoBase0 tap)))
                               (* alpha (load proto (+ protoBase1 tap))))))
                (if (< streamPos HIST_LEN)
                  (when (== firstRun 0u32)
                    (let ((h (load historyIn (+ (* outLane HIST_LEN) streamPos))))
                      (+= histSumRe (* weight h.re))
                      (+= histSumIm (* weight h.im))))
                  (let ((rel (- streamPos HIST_LEN))
                        (shiftedTap (load shift (+ shiftBase tap)))
                        (tapRe (* weight shiftedTap.re))
                        (tapIm (* weight shiftedTap.im))
                        (v (cf32 0.0f 0.0f)))
                    (when-const (== HAS_BATCH 0)
                      (set! v (load in (+ inLaneOff (* rel IN_SAMPLE_STRIDE)))))
                    (when-const (== HAS_BATCH 1)
                      (let ((sb (/ rel INPUT_SAMPLES))
                            (ss (% rel INPUT_SAMPLES)))
                        (set! v (load in (+ inLaneOff (* sb IN_BATCH_STRIDE) (* ss IN_SAMPLE_STRIDE))))))
                    (+= inSumRe (- (* v.re tapRe) (* v.im tapIm)))
                    (+= inSumIm (+ (* v.re tapIm) (* v.im tapRe))))))))
          (let ((globalSample (+ sampleOffset sampleIndex))
                (highCount (cast F64 (>> globalSample PHASE_CHUNK_SHIFT)))
                (lowCount (cast F64 (& globalSample PHASE_CHUNK_MASK)))
                (phaseBase (* head 3u64))
                (baseCyc (load phaseTable phaseBase))
                (freqCyc (load phaseTable (+ phaseBase 1u64)))
                (freqHigh (load phaseTable (+ phaseBase 2u64)))
                (cycles (+ (+ baseCyc (* freqHigh highCount)) (* freqCyc lowCount)))
                (wrapped (- cycles (rint cycles)))
                (angle (cast F32 (* 6.283185307179586 wrapped)))
                (rotRe (cos angle))
                (rotIm (sin angle))
                (dstIdx (+ (* outLane PENDING_CAP) pendingCount stepIndex)))
            (store pending dstIdx (cf32 (+ histSumRe (- (* inSumRe rotRe) (* inSumIm rotIm)))
                                        (+ histSumIm (+ (* inSumRe rotIm) (* inSumIm rotRe)))))))))))
)samurai";

constexpr const char* kHistoryKernelSource = R"samurai(
(kernel filter_history_kernel
  (workgroup 256 1 1)
  (spec (TOTAL_HIST U64) (HEAD_COUNT U64) (HIST_LEN U64) (STREAM_LEN U64)
        (INPUT_SAMPLES U64) (HAS_BATCH Bool) (LANE_RANK U64)
        (PHASE_CHUNK_SHIFT U64) (PHASE_CHUNK_MASK U64)
        (IN_SAMPLE_STRIDE U64) (IN_BATCH_STRIDE U64)
        (IS_COMPLEX Bool) (T Type)
        (LANE_SHAPE (Array U64)) (IN_LANE_STRIDES (Array U64)))
  (params
    (in           (Buf T))
    (historyIn    (Buf CF32))
    (phaseTable   (Buf F64))
    (historyOut   (MutBuf CF32))
    (offsetIn     U64)
    (sampleOffset U64)
    (firstRun     U32))
  (let ((idx gid.x))
    (when (< idx TOTAL_HIST)
      (let ((outLane (/ idx HIST_LEN))
            (hPos (% idx HIST_LEN))
            (inLane (/ outLane HEAD_COUNT))
            (head (% outLane HEAD_COUNT))
            (inLaneOff offsetIn))
        (when-const (> LANE_RANK 0)
          (let ((rem inLane))
            (unroll (d (- LANE_RANK 1) -1 -1)
              (let ((dim (at LANE_SHAPE d))
                    (coord (min (% rem dim) (- dim 1u64))))
                (set! rem (/ rem dim))
                (+= inLaneOff (* coord (at IN_LANE_STRIDES d)))))))
        (let ((fromEnd (- HIST_LEN hPos)))
          (if (<= fromEnd STREAM_LEN)
            (let ((srcPos (- STREAM_LEN fromEnd))
                  (globalSample (+ sampleOffset srcPos))
                  (highCount (cast F64 (>> globalSample PHASE_CHUNK_SHIFT)))
                  (lowCount (cast F64 (& globalSample PHASE_CHUNK_MASK)))
                  (phaseBase (* head 3u64))
                  (baseCyc (load phaseTable phaseBase))
                  (freqCyc (load phaseTable (+ phaseBase 1u64)))
                  (freqHigh (load phaseTable (+ phaseBase 2u64)))
                  (cycles (+ (+ baseCyc (* freqHigh highCount)) (* freqCyc lowCount)))
                  (wrapped (- cycles (rint cycles)))
                  (angle (cast F32 (* 6.283185307179586 wrapped)))
                  (rotRe (cos angle))
                  (rotIm (sin angle)))
              (when-const (== IS_COMPLEX 0)
                (let ((sampleVal 0.0f))
                  (when-const (== HAS_BATCH 0)
                    (set! sampleVal (load in (+ inLaneOff (* srcPos IN_SAMPLE_STRIDE)))))
                  (when-const (== HAS_BATCH 1)
                    (let ((sb (/ srcPos INPUT_SAMPLES))
                          (ss (% srcPos INPUT_SAMPLES)))
                      (set! sampleVal (load in (+ inLaneOff (* sb IN_BATCH_STRIDE) (* ss IN_SAMPLE_STRIDE))))))
                  (store historyOut idx (cf32 (* sampleVal rotRe) (* sampleVal rotIm)))))
              (when-const (== IS_COMPLEX 1)
                (let ((v (cf32 0.0f 0.0f)))
                  (when-const (== HAS_BATCH 0)
                    (set! v (load in (+ inLaneOff (* srcPos IN_SAMPLE_STRIDE)))))
                  (when-const (== HAS_BATCH 1)
                    (let ((sb (/ srcPos INPUT_SAMPLES))
                          (ss (% srcPos INPUT_SAMPLES)))
                      (set! v (load in (+ inLaneOff (* sb IN_BATCH_STRIDE) (* ss IN_SAMPLE_STRIDE))))))
                  (store historyOut idx (cf32 (- (* v.re rotRe) (* v.im rotIm))
                                              (+ (* v.re rotIm) (* v.im rotRe)))))))
            (if (== firstRun 0u32)
              (let ((oldPos (+ hPos STREAM_LEN)))
                (store historyOut idx (load historyIn (+ (* outLane HIST_LEN) oldPos))))
              (store historyOut idx (cf32 0.0f 0.0f)))))))))
)samurai";

constexpr const char* kEmitKernelSource = R"samurai(
(kernel filter_emit_kernel
  (workgroup 256 1 1)
  (spec (TOTAL_OUT U64) (HEAD_COUNT U64) (OUTPUT_SAMPLES U64) (BATCH_COUNT U64)
        (HAS_BATCH Bool) (PENDING_CAP U64) (LANE_RANK U64)
        (OUT_CHANNEL_STRIDE U64) (OUT_SAMPLE_STRIDE U64) (OUT_BATCH_STRIDE U64)
        (LANE_SHAPE (Array U64)) (OUT_LANE_STRIDES (Array U64)))
  (params
    (pending (Buf CF32))
    (out     (MutBuf CF32)))
  (let ((idx gid.x))
    (when (< idx TOTAL_OUT)
      (let ((sample (% idx OUTPUT_SAMPLES))
            (quotient (/ idx OUTPUT_SAMPLES))
            (batch 0)
            (head 0)
            (inLane 0))
        (when-const (== HAS_BATCH 1)
          (set! batch (% quotient BATCH_COUNT))
          (set! quotient (/ quotient BATCH_COUNT)))
        (set! head (% quotient HEAD_COUNT))
        (set! inLane (/ quotient HEAD_COUNT))
        (let ((outLane (+ (* inLane HEAD_COUNT) head))
              (outLaneOff 0))
          (when-const (> LANE_RANK 0)
            (let ((rem inLane))
              (unroll (d (- LANE_RANK 1) -1 -1)
                (let ((dim (at LANE_SHAPE d))
                      (coord (min (% rem dim) (- dim 1u64))))
                  (set! rem (/ rem dim))
                  (+= outLaneOff (* coord (at OUT_LANE_STRIDES d)))))))
          (let ((srcIdx (+ (* outLane PENDING_CAP) (* batch OUTPUT_SAMPLES) sample))
                (dstIdx (+ outLaneOff
                           (* head OUT_CHANNEL_STRIDE)
                           (* batch OUT_BATCH_STRIDE)
                           (* sample OUT_SAMPLE_STRIDE))))
            (store out dstIdx (load pending srcIdx))))))))
)samurai";

constexpr const char* kShiftKernelSource = R"samurai(
(kernel filter_shift_kernel
  (workgroup 256 1 1)
  (spec (OUT_LANE_COUNT U64) (OUTPUT_PER_LANE U64) (PENDING_CAP U64))
  (params
    (pendingIn  (Buf CF32))
    (pendingOut (MutBuf CF32))
    (remaining  U64))
  (let ((idx gid.x)
        (totalRem (* OUT_LANE_COUNT remaining)))
    (when (< idx totalRem)
      (let ((outLane (/ idx remaining))
            (stepIndex (% idx remaining))
            (base (* outLane PENDING_CAP)))
        (store pendingOut (+ base stepIndex)
               (load pendingIn (+ base OUTPUT_PER_LANE stepIndex)))))))
)samurai";

struct FilterProduceScalars {
    F64 nextTime;
    U64 offsetIn;
    U64 sampleOffset;
    U64 produced;
    U64 pendingCount;
    U32 firstRun;
    U32 pad;
};

struct FilterHistoryScalars {
    U64 offsetIn;
    U64 sampleOffset;
    U32 firstRun;
    U32 pad;
};

struct FilterFrame {
    FilterProduceScalars produce;
    FilterHistoryScalars history;
    const Tensor* historyIn;
    const Tensor* historyOut;
    const Tensor* pending;
    F64 nextTime;
    U64 pendingCount;
    bool emit;
};

U64 BlocksFor(const U64 count) {
    return count / kThreadsPerBlock + (count % kThreadsPerBlock != 0);
}

}  // namespace

template<DeviceType D>
struct FilterImplSamurai : public FilterImpl,
                           public SamuraiRuntimeContext<D>,
                           public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result reconfigure() final;
    Result computeInitialize() override;
    void computePlan(Samurai::Plan& commands) const override;
    Result computeSubmit(const Handle& handle) override;
    void computeCommit() override;
    Result computeDeinitialize() override;

 private:
    bool kernelsCreated = false;
    bool firstRun = true;
    bool historyParity = false;
    bool pendingParity = false;
    F64 nextTime = 0.0;
    U64 pendingCount = 0;

    Tensor prototypeTensor;
    Tensor shiftTensor;
    Tensor phaseTableTensor;
    Tensor historyA;
    Tensor historyB;
    Tensor pendingA;
    Tensor pendingB;

    Samurai::SpecMap produceSpecs;
    Samurai::SpecMap historySpecs;
    Samurai::SpecMap emitSpecs;
    Samurai::SpecMap shiftSpecs;

    Result uploadCenterTables();
    FilterFrame nextFrame() const;
    void advance(const FilterFrame& frame);
};

template<DeviceType D>
Result FilterImplSamurai<D>::validate() {
    JST_CHECK(FilterImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_FILTER_SAMURAI] Input must be F32 or CF32.");
        return Result::ERROR;
    }

    const auto& candidatePlan = validatedPlan;
    const U64 maxElements = std::max({
        candidatePlan.outputLaneCount * candidatePlan.outputPerLane,
        candidatePlan.outputLaneCount * candidatePlan.historyLength,
    });
    if (BlocksFor(maxElements) > this->maxGridSize().x) {
        JST_ERROR("[MODULE_FILTER_SAMURAI] Geometry exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result FilterImplSamurai<D>::create() {
    JST_CHECK(FilterImpl::create());

    Tensor prototypeCpu;
    JST_CHECK(prototypeCpu.create(DeviceType::CPU, DataType::F32,
                                  {kPhaseCount + 1, plan.tapSpan}));
    buildPrototypeTable(prototypeCpu.data<F32>());

    Buffer::Config tableConfig{};
    tableConfig.residency = Residency::Shared;
    JST_CHECK(prototypeTensor.create(input.device(), DataType::F32,
                                     {kPhaseCount + 1, plan.tapSpan},
                                     tableConfig));
    JST_CHECK(prototypeTensor.copyFrom(prototypeCpu));

    JST_CHECK(shiftTensor.create(input.device(), DataType::CF32,
                                 {plan.headCount, plan.tapSpan},
                                 tableConfig));
    JST_CHECK(phaseTableTensor.create(input.device(), DataType::F64,
                                      {plan.headCount, 3},
                                      tableConfig));
    JST_CHECK(uploadCenterTables());

    JST_CHECK(historyA.create(input.device(), DataType::CF32,
                              {plan.outputLaneCount, plan.historyLength}));
    JST_CHECK(historyB.create(input.device(), DataType::CF32,
                              {plan.outputLaneCount, plan.historyLength}));
    JST_CHECK(pendingA.create(input.device(), DataType::CF32,
                              {plan.outputLaneCount, plan.pendingCapacity}));
    JST_CHECK(pendingB.create(input.device(), DataType::CF32,
                              {plan.outputLaneCount, plan.pendingCapacity}));

    firstRun = true;
    historyParity = false;
    pendingParity = false;
    nextTime = 0.0;
    pendingCount = 0;

    const Index inputSampleAxis = *plan.inputAxes.sample;
    const Index outputChannelAxis = *plan.outputAxes.channel;
    const Index outputSampleAxis = *plan.outputAxes.sample;
    const bool hasBatch = plan.inputAxes.batch.has_value();
    const U64 inBatchStride = hasBatch ? input.stride(*plan.inputAxes.batch) : 0;
    const U64 outBatchStride = hasBatch ? output.stride(*plan.outputAxes.batch) : 0;

    std::vector<U64> laneShape;
    std::vector<U64> inLaneStrides;
    std::vector<U64> outLaneStrides;
    for (Index axis = 0; axis < input.rank(); ++axis) {
        if (axis == inputSampleAxis || (hasBatch && axis == *plan.inputAxes.batch)) {
            continue;
        }
        laneShape.push_back(input.shape(axis));
        inLaneStrides.push_back(input.stride(axis));
        const Index outputAxis = axis > inputSampleAxis ? (axis + 1) : axis;
        outLaneStrides.push_back(output.stride(outputAxis));
    }
    const U64 laneRank = laneShape.size();
    if (laneShape.empty()) {
        laneShape.push_back(1);
        inLaneStrides.push_back(0);
        outLaneStrides.push_back(0);
    }

    const U64 chunkMask = (U64{1} << kPhaseChunkShift) - 1;

    produceSpecs = {
        {"OUT_LANE_COUNT", plan.outputLaneCount},
        {"HEAD_COUNT", plan.headCount},
        {"TAP_SPAN", plan.tapSpan},
        {"HIST_LEN", plan.historyLength},
        {"STREAM_LEN", plan.streamLength},
        {"INPUT_SAMPLES", plan.inputSamples},
        {"HAS_BATCH", hasBatch},
        {"PENDING_CAP", plan.pendingCapacity},
        {"PHASE_COUNT", kPhaseCount},
        {"PHASE_CHUNK_SHIFT", kPhaseChunkShift},
        {"PHASE_CHUNK_MASK", chunkMask},
        {"STEP", plan.step},
        {"LANE_RANK", laneRank},
        {"IN_SAMPLE_STRIDE", input.stride(inputSampleAxis)},
        {"IN_BATCH_STRIDE", inBatchStride},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"LANE_SHAPE", laneShape},
        {"IN_LANE_STRIDES", inLaneStrides},
    };

    historySpecs = {
        {"TOTAL_HIST", plan.outputLaneCount * plan.historyLength},
        {"HEAD_COUNT", plan.headCount},
        {"HIST_LEN", plan.historyLength},
        {"STREAM_LEN", plan.streamLength},
        {"INPUT_SAMPLES", plan.inputSamples},
        {"HAS_BATCH", hasBatch},
        {"LANE_RANK", laneRank},
        {"PHASE_CHUNK_SHIFT", kPhaseChunkShift},
        {"PHASE_CHUNK_MASK", chunkMask},
        {"IN_SAMPLE_STRIDE", input.stride(inputSampleAxis)},
        {"IN_BATCH_STRIDE", inBatchStride},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"LANE_SHAPE", laneShape},
        {"IN_LANE_STRIDES", std::move(inLaneStrides)},
    };

    emitSpecs = {
        {"TOTAL_OUT", output.size()},
        {"HEAD_COUNT", plan.headCount},
        {"OUTPUT_SAMPLES", plan.outputSamples},
        {"BATCH_COUNT", plan.batchCount},
        {"HAS_BATCH", hasBatch},
        {"PENDING_CAP", plan.pendingCapacity},
        {"LANE_RANK", laneRank},
        {"OUT_CHANNEL_STRIDE", output.stride(outputChannelAxis)},
        {"OUT_SAMPLE_STRIDE", output.stride(outputSampleAxis)},
        {"OUT_BATCH_STRIDE", outBatchStride},
        {"LANE_SHAPE", std::move(laneShape)},
        {"OUT_LANE_STRIDES", std::move(outLaneStrides)},
    };

    shiftSpecs = {
        {"OUT_LANE_COUNT", plan.outputLaneCount},
        {"OUTPUT_PER_LANE", plan.outputPerLane},
        {"PENDING_CAP", plan.pendingCapacity},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result FilterImplSamurai<D>::reconfigure() {
    JST_CHECK(FilterImpl::reconfigure());

    return uploadCenterTables();
}

template<DeviceType D>
Result FilterImplSamurai<D>::uploadCenterTables() {
    Tensor shiftCpu;
    JST_CHECK(shiftCpu.create(DeviceType::CPU, DataType::CF32,
                              {plan.headCount, plan.tapSpan}));
    buildShiftTable(shiftCpu.data<CF32>());
    JST_CHECK(shiftTensor.copyFrom(shiftCpu));

    Tensor phaseTableCpu;
    JST_CHECK(phaseTableCpu.create(DeviceType::CPU, DataType::F64,
                                   {plan.headCount, 3}));
    F64* phaseData = phaseTableCpu.data<F64>();
    for (U64 head = 0; head < plan.headCount; ++head) {
        phaseData[head * 3] = basePhaseCycles[head];
        phaseData[head * 3 + 1] = freqCycles[head];
        phaseData[head * 3 + 2] = freqCyclesHigh[head];
    }
    JST_CHECK(phaseTableTensor.copyFrom(phaseTableCpu));

    return Result::SUCCESS;
}

template<DeviceType D>
Result FilterImplSamurai<D>::computeInitialize() {
    const std::array<std::tuple<const char*, const char*, const Samurai::SpecMap*>, 4> kernels = {{
        {kProduceKernelName, kProduceKernelSource, &produceSpecs},
        {kHistoryKernelName, kHistoryKernelSource, &historySpecs},
        {kEmitKernelName, kEmitKernelSource, &emitSpecs},
        {kShiftKernelName, kShiftKernelSource, &shiftSpecs},
    }};

    for (U64 index = 0; index < kernels.size(); ++index) {
        const auto& [kernelName, source, kernelSpecs] = kernels[index];
        if (this->createKernel(kernelName, source, *kernelSpecs) != Result::SUCCESS) {
            for (U64 created = 0; created < index; ++created) {
                JST_CHECK(this->destroyKernel(std::get<0>(kernels[created])));
            }
            return Result::ERROR;
        }
    }

    kernelsCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
FilterFrame FilterImplSamurai<D>::nextFrame() const {
    U64 produced = 0;
    F64 updatedTime = 0.0;
    computeStepRange(nextTime, produced, updatedTime);
    const U64 newCount = pendingCount + produced;
    const bool emit = newCount >= plan.outputPerLane;
    return {
        .produce = {nextTime, input.offset(), sampleOffset, produced, pendingCount, firstRun ? 1u : 0u, 0u},
        .history = {input.offset(), sampleOffset, firstRun ? 1u : 0u, 0u},
        .historyIn = historyParity ? &historyB : &historyA,
        .historyOut = historyParity ? &historyA : &historyB,
        .pending = pendingParity ? &pendingB : &pendingA,
        .nextTime = updatedTime,
        .pendingCount = emit ? newCount - plan.outputPerLane : newCount,
        .emit = emit,
    };
}

template<DeviceType D>
void FilterImplSamurai<D>::computePlan(Samurai::Plan& commands) const {
    const auto frame = nextFrame();
    if (!frame.emit) {
        return;
    }

    commands.dispatch(kProduceKernelName,
                      {BlocksFor(plan.outputLaneCount * frame.produce.produced), 1, 1},
                      {&input, frame.historyIn, &prototypeTensor, &shiftTensor, &phaseTableTensor, frame.pending},
                      frame.produce);
    commands.dispatch(kHistoryKernelName,
                      {BlocksFor(frame.historyOut->size()), 1, 1},
                      {&input, frame.historyIn, &phaseTableTensor, frame.historyOut},
                      frame.history);
    commands.barrier();
    commands.dispatch(kEmitKernelName, {BlocksFor(output.size()), 1, 1}, {frame.pending, &output});
    if (frame.pendingCount > 0) {
        commands.dispatch(kShiftKernelName,
                          {BlocksFor(plan.outputLaneCount * frame.pendingCount), 1, 1},
                          {frame.pending, pendingParity ? &pendingA : &pendingB},
                          frame.pendingCount);
    }
}

template<DeviceType D>
Result FilterImplSamurai<D>::computeSubmit(const Handle& handle) {
    const auto frame = nextFrame();
    if (frame.produce.produced > 0) {
        JST_CHECK(this->scheduleKernel(kProduceKernelName,
                                       handle,
                                       {BlocksFor(plan.outputLaneCount * frame.produce.produced), 1, 1},
                                       {&input, frame.historyIn, &prototypeTensor, &shiftTensor, &phaseTableTensor, frame.pending},
                                       &frame.produce,
                                       sizeof(frame.produce)));
    }
    JST_CHECK(this->scheduleKernel(kHistoryKernelName,
                                   handle,
                                   {BlocksFor(frame.historyOut->size()), 1, 1},
                                   {&input, frame.historyIn, &phaseTableTensor, frame.historyOut},
                                   &frame.history,
                                   sizeof(frame.history)));
    advance(frame);

    return Result::SKIP;
}

template<DeviceType D>
void FilterImplSamurai<D>::advance(const FilterFrame& frame) {
    firstRun = false;
    historyParity = !historyParity;
    nextTime = frame.nextTime;
    sampleOffset += plan.streamLength;
    pendingCount = frame.pendingCount;
    if (frame.emit && pendingCount > 0) {
        pendingParity = !pendingParity;
    }
}

template<DeviceType D>
void FilterImplSamurai<D>::computeCommit() {
    advance(nextFrame());
}

template<DeviceType D>
Result FilterImplSamurai<D>::computeDeinitialize() {
    if (kernelsCreated) {
        JST_CHECK(this->destroyKernel(kProduceKernelName));
        JST_CHECK(this->destroyKernel(kHistoryKernelName));
        JST_CHECK(this->destroyKernel(kEmitKernelName));
        JST_CHECK(this->destroyKernel(kShiftKernelName));
    }
    kernelsCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(FilterImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(FilterImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(FilterImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
