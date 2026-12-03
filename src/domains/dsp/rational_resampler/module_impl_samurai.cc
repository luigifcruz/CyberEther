#include <jetstream/constants.hh>
#include <jetstream/memory/tensor.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
#include <cuda_runtime.h>
#endif

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kProduceKernelName = "resampler_produce_samurai";
constexpr const char* kHistoryKernelName = "resampler_history_samurai";
constexpr const char* kEmitKernelName = "resampler_emit_samurai";
constexpr const char* kShiftKernelName = "resampler_shift_samurai";

constexpr const char* kProduceKernelSource = R"samurai(
(kernel resampler_produce_samurai
  (workgroup 256 1 1)
  (spec (LANE_COUNT U64) (INTERP U64) (DECIM U64) (PHASE_LEN U64) (HIST_LEN U64)
        (INPUT_SAMPLES U64) (HAS_BATCH Bool) (PENDING_CAP U64) (LANE_RANK U64)
        (IN_SAMPLE_STRIDE U64) (IN_BATCH_STRIDE U64)
        (IS_COMPLEX Bool) (T Type)
        (LANE_SHAPE (Array U64)) (IN_LANE_STRIDES (Array U64)))
  (params
    (in           (Buf T))
    (histIn       (Buf T))
    (coeffs       (Buf F32))
    (pending      (MutBuf T))
    (offsetIn     U64)
    (nextTime     U64)
    (produced     U64)
    (pendingCount U64)
    (firstRun     U32))
  (let ((idx gid.x)
        (totalOut (* LANE_COUNT produced)))
    (when (< idx totalOut)
      (let ((lane (/ idx produced))
            (k (% idx produced))
            (tick (+ nextTime (* k DECIM)))
            (phase (% tick INTERP))
            (baseIn (/ tick INTERP))
            (coeffBase (* phase PHASE_LEN))
            (inLaneOff offsetIn))
        (when-const (> LANE_RANK 0)
          (let ((rem lane))
            (unroll (d (- LANE_RANK 1) -1 -1)
              (let ((dim (at LANE_SHAPE d))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= inLaneOff (* coord (at IN_LANE_STRIDES d)))))))
        (let ((dstIdx (+ (* lane PENDING_CAP) pendingCount k)))
          (when-const (== IS_COMPLEX 0)
            (let ((sum 0.0f))
              (for (tap 0 PHASE_LEN)
                (let ((streamPos (+ baseIn tap))
                      (c (load coeffs (+ coeffBase tap)))
                      (sVal 0.0f))
                  (if (< streamPos HIST_LEN)
                    (when (== firstRun 0u32)
                      (set! sVal (load histIn (+ (* lane HIST_LEN) streamPos))))
                    (let ((rel (- streamPos HIST_LEN)))
                      (when-const (== HAS_BATCH 0)
                        (set! sVal (load in (+ inLaneOff (* rel IN_SAMPLE_STRIDE)))))
                      (when-const (== HAS_BATCH 1)
                        (let ((sb (/ rel INPUT_SAMPLES))
                              (ss (% rel INPUT_SAMPLES)))
                          (set! sVal (load in (+ inLaneOff (* sb IN_BATCH_STRIDE) (* ss IN_SAMPLE_STRIDE))))))))
                  (+= sum (* sVal c))))
              (store pending dstIdx sum)))
          (when-const (== IS_COMPLEX 1)
            (let ((sumRe 0.0f)
                  (sumIm 0.0f))
              (for (tap 0 PHASE_LEN)
                (let ((streamPos (+ baseIn tap))
                      (c (load coeffs (+ coeffBase tap)))
                      (sRe 0.0f)
                      (sIm 0.0f))
                  (if (< streamPos HIST_LEN)
                    (when (== firstRun 0u32)
                      (let ((v (load histIn (+ (* lane HIST_LEN) streamPos))))
                        (set! sRe v.re)
                        (set! sIm v.im)))
                    (let ((rel (- streamPos HIST_LEN))
                          (v (cf32 0.0f 0.0f)))
                      (when-const (== HAS_BATCH 0)
                        (set! v (load in (+ inLaneOff (* rel IN_SAMPLE_STRIDE)))))
                      (when-const (== HAS_BATCH 1)
                        (let ((sb (/ rel INPUT_SAMPLES))
                              (ss (% rel INPUT_SAMPLES)))
                          (set! v (load in (+ inLaneOff (* sb IN_BATCH_STRIDE) (* ss IN_SAMPLE_STRIDE))))))
                      (set! sRe v.re)
                      (set! sIm v.im)))
                  (+= sumRe (* sRe c))
                  (+= sumIm (* sIm c))))
              (store pending dstIdx (cf32 sumRe sumIm)))))))))
)samurai";

constexpr const char* kHistoryKernelSource = R"samurai(
(kernel resampler_history_samurai
  (workgroup 256 1 1)
  (spec (TOTAL_HIST U64) (HIST_LEN U64) (STREAM_LEN U64) (INPUT_SAMPLES U64)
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
                (let ((sb (/ srcPos INPUT_SAMPLES))
                      (ss (% srcPos INPUT_SAMPLES)))
                  (store histOut idx (load in (+ inLaneOff (* sb IN_BATCH_STRIDE) (* ss IN_SAMPLE_STRIDE)))))))
            (if (== firstRun 0u32)
              (let ((oldPos (+ hPos STREAM_LEN)))
                (store histOut idx (load histIn (+ (* lane HIST_LEN) oldPos))))
              (begin-zero))))))))
)samurai";

constexpr const char* kEmitKernelSource = R"samurai(
(kernel resampler_emit_samurai
  (workgroup 256 1 1)
  (spec (TOTAL_OUT U64) (OUTPUT_SAMPLES U64) (BATCH_COUNT U64) (HAS_BATCH Bool)
        (OUTPUT_PER_LANE U64) (PENDING_CAP U64) (LANE_RANK U64)
        (OUT_SAMPLE_STRIDE U64) (OUT_BATCH_STRIDE U64) (T Type)
        (LANE_SHAPE (Array U64)) (OUT_LANE_STRIDES (Array U64)))
  (params
    (pending (Buf T))
    (out     (MutBuf T)))
  (let ((idx gid.x))
    (when (< idx TOTAL_OUT)
      (let ((sample (% idx OUTPUT_SAMPLES))
            (tmp (/ idx OUTPUT_SAMPLES))
            (batch 0)
            (lane tmp))
        (when-const (== HAS_BATCH 1)
          (set! batch (% tmp BATCH_COUNT))
          (set! lane (/ tmp BATCH_COUNT)))
        (let ((outLaneOff 0))
          (when-const (> LANE_RANK 0)
            (let ((rem lane))
              (unroll (d (- LANE_RANK 1) -1 -1)
                (let ((dim (at LANE_SHAPE d))
                      (coord (% rem dim)))
                  (set! rem (/ rem dim))
                  (+= outLaneOff (* coord (at OUT_LANE_STRIDES d)))))))
          (let ((srcIdx (+ (* lane PENDING_CAP) (* batch OUTPUT_SAMPLES) sample))
                (dstIdx (+ outLaneOff (* batch OUT_BATCH_STRIDE) (* sample OUT_SAMPLE_STRIDE))))
            (store out dstIdx (load pending srcIdx))))))))
)samurai";

constexpr const char* kShiftKernelSource = R"samurai(
(kernel resampler_shift_samurai
  (workgroup 256 1 1)
  (spec (LANE_COUNT U64) (OUTPUT_PER_LANE U64) (PENDING_CAP U64) (T Type))
  (params
    (pendingIn  (Buf T))
    (pendingOut (MutBuf T))
    (remaining  U64))
  (let ((idx gid.x)
        (totalRem (* LANE_COUNT remaining)))
    (when (< idx totalRem)
      (let ((lane (/ idx remaining))
            (k (% idx remaining))
            (base (* lane PENDING_CAP)))
        (store pendingOut (+ base k)
               (load pendingIn (+ base OUTPUT_PER_LANE k)))))))
)samurai";

struct ProduceScalars {
    U64 offsetIn;
    U64 nextTime;
    U64 produced;
    U64 pendingCount;
    U32 firstRun;
    U32 pad;
};

struct HistoryScalars {
    U64 offsetIn;
    U32 firstRun;
    U32 pad;
};

struct ShiftScalars {
    U64 remaining;
};

}  // namespace

template<DeviceType D>
struct RationalResamplerImplSamurai : public RationalResamplerImpl,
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
    bool kernelsCreated = false;
    bool firstRun = true;
    bool historyParity = false;
    bool pendingParity = false;
    U64 nextTime = 0;
    U64 pendingCount = 0;

    Tensor coefficients;
    Tensor historyA;
    Tensor historyB;
    Tensor pendingA;
    Tensor pendingB;

    Samurai::SpecMap produceSpecs;
    Samurai::SpecMap historySpecs;
    Samurai::SpecMap emitSpecs;
    Samurai::SpecMap shiftSpecs;
};

template<DeviceType D>
Result RationalResamplerImplSamurai<D>::validate() {
    JST_CHECK(RationalResamplerImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }
    const Tensor& tensor = inputs().at("buffer").tensor;
    if (!tensor.validShape() || tensor.size() == 0) {
        return Result::SUCCESS;
    }
    if (tensor.dtype() != DataType::F32 && tensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_RATIONAL_RESAMPLER_SAMURAI] Input must be F32 or CF32.");
        return Result::ERROR;
    }

    const auto& p = validatedPlan;
    const U64 maxElem = std::max({
        p.laneCount * p.outputPerLane,
        p.laneCount * (p.phaseLength - 1),
    });
    const U64 blockCount = maxElem / kThreadsPerBlock + (maxElem % kThreadsPerBlock != 0);
    if (blockCount > kMaxGridSizeX) {
        JST_ERROR("[MODULE_RATIONAL_RESAMPLER_SAMURAI] Geometry exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result RationalResamplerImplSamurai<D>::create() {
    JST_CHECK(RationalResamplerImpl::create());

    // Build polyphase coefficients on host in F64 and upload without retaining a host copy.
    std::vector<F32> coeffData(plan.interpolation * plan.phaseLength, 0.0f);

    const F64 frequency = 0.5 * cutoff /
                          std::max(plan.interpolation, plan.decimation);
    const F64 center = static_cast<F64>(plan.tapCount - 1) / 2.0;
    F64 sum = 0.0;
    for (U64 tap = 0; tap < plan.tapCount; ++tap) {
        const F64 time = static_cast<F64>(tap) - center;
        const F64 argument = 2.0 * JST_PI * frequency * time;
        const F64 sinc = argument == 0.0 ? 1.0 : std::sin(argument) / argument;
        const F64 angle = 2.0 * JST_PI * static_cast<F64>(tap) /
                          static_cast<F64>(plan.tapCount - 1);
        const F64 window = 0.42 - 0.5 * std::cos(angle) + 0.08 * std::cos(2.0 * angle);
        const F64 value = sinc * window;
        const U64 phase = tap % plan.interpolation;
        const U64 index = plan.phaseLength - 1 - tap / plan.interpolation;
        coeffData[phase * plan.phaseLength + index] = static_cast<F32>(value);
        sum += value;
    }
    const F64 gain = static_cast<F64>(plan.interpolation) / sum;
    for (F32& c : coeffData) {
        c = static_cast<F32>(c * gain);
    }

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
    if (input.device() == DeviceType::CUDA) {
        JST_CHECK(coefficients.create(DeviceType::CUDA, DataType::F32,
                                      {plan.interpolation, plan.phaseLength}));
        const auto err = cudaMemcpy(coefficients.data(),
                                    coeffData.data(),
                                    coeffData.size() * sizeof(F32),
                                    cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            JST_ERROR("[MODULE_RATIONAL_RESAMPLER_SAMURAI] Failed to upload coefficients: {}.",
                      cudaGetErrorString(err));
            return Result::ERROR;
        }
    } else
#endif
    {
        JST_CHECK(coefficients.create(input.device(), DataType::F32,
                                      {plan.interpolation, plan.phaseLength},
                                      {.residency = Residency::Shared}));
        auto* dst = static_cast<F32*>(const_cast<void*>(coefficients.buffer().hostData()));
        if (!dst) {
            JST_ERROR("[MODULE_RATIONAL_RESAMPLER_SAMURAI] Coefficient buffer is not host-accessible.");
            return Result::ERROR;
        }
        std::memcpy(dst, coeffData.data(), coeffData.size() * sizeof(F32));
    }

    const U64 histLen = plan.phaseLength - 1;
    JST_CHECK(historyA.create(input.device(), input.dtype(), {plan.laneCount, histLen}));
    JST_CHECK(historyB.create(input.device(), input.dtype(), {plan.laneCount, histLen}));
    JST_CHECK(pendingA.create(input.device(), input.dtype(), {plan.laneCount, plan.pendingCapacity}));
    JST_CHECK(pendingB.create(input.device(), input.dtype(), {plan.laneCount, plan.pendingCapacity}));

    firstRun = true;
    historyParity = false;
    pendingParity = false;
    nextTime = 0;
    pendingCount = 0;

    const Index sampleAxis = *plan.axes.sample;
    const bool hasBatch = plan.axes.batch.has_value();
    const U64 inBatchStride = hasBatch ? input.stride(*plan.axes.batch) : 0;
    const U64 outBatchStride = hasBatch ? output.stride(*plan.axes.batch) : 0;

    std::vector<U64> laneShape;
    std::vector<U64> inLaneStrides;
    std::vector<U64> outLaneStrides;
    for (Index axis = 0; axis < input.rank(); ++axis) {
        if (axis == sampleAxis || (hasBatch && axis == *plan.axes.batch)) {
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

    produceSpecs = {
        {"LANE_COUNT", plan.laneCount},
        {"INTERP", plan.interpolation},
        {"DECIM", plan.decimation},
        {"PHASE_LEN", plan.phaseLength},
        {"HIST_LEN", histLen},
        {"INPUT_SAMPLES", plan.inputSamples},
        {"HAS_BATCH", hasBatch},
        {"PENDING_CAP", plan.pendingCapacity},
        {"LANE_RANK", laneRank},
        {"IN_SAMPLE_STRIDE", input.stride(sampleAxis)},
        {"IN_BATCH_STRIDE", inBatchStride},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"LANE_SHAPE", laneShape},
        {"IN_LANE_STRIDES", inLaneStrides},
    };

    historySpecs = {
        {"TOTAL_HIST", plan.laneCount * histLen},
        {"HIST_LEN", histLen},
        {"STREAM_LEN", plan.batchCount * plan.inputSamples},
        {"INPUT_SAMPLES", plan.inputSamples},
        {"HAS_BATCH", hasBatch},
        {"LANE_RANK", laneRank},
        {"IN_SAMPLE_STRIDE", input.stride(sampleAxis)},
        {"IN_BATCH_STRIDE", inBatchStride},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"LANE_SHAPE", laneShape},
        {"IN_LANE_STRIDES", std::move(inLaneStrides)},
    };

    emitSpecs = {
        {"TOTAL_OUT", output.size()},
        {"OUTPUT_SAMPLES", plan.outputSamples},
        {"BATCH_COUNT", plan.batchCount},
        {"HAS_BATCH", hasBatch},
        {"OUTPUT_PER_LANE", plan.outputPerLane},
        {"PENDING_CAP", plan.pendingCapacity},
        {"LANE_RANK", laneRank},
        {"OUT_SAMPLE_STRIDE", output.stride(sampleAxis)},
        {"OUT_BATCH_STRIDE", outBatchStride},
        {"T", input.dtype()},
        {"LANE_SHAPE", std::move(laneShape)},
        {"OUT_LANE_STRIDES", std::move(outLaneStrides)},
    };

    shiftSpecs = {
        {"LANE_COUNT", plan.laneCount},
        {"OUTPUT_PER_LANE", plan.outputPerLane},
        {"PENDING_CAP", plan.pendingCapacity},
        {"T", input.dtype()},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result RationalResamplerImplSamurai<D>::computeInitialize() {
    auto cleanup = [&]() {
        this->destroyKernel(kProduceKernelName);
        this->destroyKernel(kHistoryKernelName);
        this->destroyKernel(kEmitKernelName);
        this->destroyKernel(kShiftKernelName);
    };

    std::string histSrc = kHistoryKernelSource;
    const std::string zeroStmt =
        "(when-const (== IS_COMPLEX 0) (store histOut idx 0.0f))"
        "(when-const (== IS_COMPLEX 1) (store histOut idx (cf32 0.0f 0.0f)))";
    const auto pos = histSrc.find("(begin-zero)");
    histSrc.replace(pos, 12, zeroStmt);

    JST_CHECK(this->createKernel(kProduceKernelName, kProduceKernelSource, produceSpecs));
    if (this->createKernel(kHistoryKernelName, histSrc, historySpecs) != Result::SUCCESS ||
                           this->createKernel(kEmitKernelName, kEmitKernelSource, emitSpecs) != Result::SUCCESS ||
                           this->createKernel(kShiftKernelName, kShiftKernelSource, shiftSpecs) != Result::SUCCESS) {
        cleanup();
        return Result::ERROR;
    }

    kernelsCreated = true;
    return Result::SUCCESS;
}

template<DeviceType D>
Result RationalResamplerImplSamurai<D>::computeSubmit(const Handle& handle) {
    JST_CHECK(updateSampleRate());

    const U64 totalDuration = plan.batchCount * plan.duration;
    const U64 produced = nextTime < totalDuration
        ? ((totalDuration - 1 - nextTime) / plan.decimation + 1)
        : 0;
    const U64 newNextTime = nextTime + produced * plan.decimation - totalDuration;
    const U64 newCount = pendingCount + produced;

    const Tensor& liveInput = inputs().at("buffer").tensor;
    Tensor& histIn = historyParity ? historyB : historyA;
    Tensor& histOut = historyParity ? historyA : historyB;
    Tensor& pendCur = pendingParity ? pendingB : pendingA;
    Tensor& pendAlt = pendingParity ? pendingA : pendingB;

    if (produced > 0) {
        const U64 totalProd = plan.laneCount * produced;
        const ProduceScalars scalars{
            liveInput.offset(),
            nextTime,
            produced,
            pendingCount,
            firstRun ? 1u : 0u,
            0u,
        };
        const Extent3D<U64> prodGrid = {
            (totalProd + kThreadsPerBlock - 1) / kThreadsPerBlock,
            1,
            1,
        };
        JST_CHECK(this->scheduleKernel(kProduceKernelName, handle, prodGrid,
                                       {&liveInput, &histIn, &coefficients, &pendCur},
                                       &scalars, sizeof(scalars)));
    }

    const U64 totalHist = plan.laneCount * (plan.phaseLength - 1);
    if (totalHist > 0) {
        const HistoryScalars histScalars{
            liveInput.offset(),
            firstRun ? 1u : 0u,
            0u,
        };
        const Extent3D<U64> histGrid = {
            (totalHist + kThreadsPerBlock - 1) / kThreadsPerBlock,
            1,
            1,
        };
        JST_CHECK(this->scheduleKernel(kHistoryKernelName, handle, histGrid,
                                       {&liveInput, &histIn, &histOut},
                                       &histScalars, sizeof(histScalars)));
    }

    firstRun = false;
    historyParity = !historyParity;
    nextTime = newNextTime;

    if (newCount < plan.outputPerLane) {
        pendingCount = newCount;
        return Result::SKIP;
    }

    const U64 totalOut = output.size();
    if (totalOut > 0) {
        const Extent3D<U64> emitGrid = {
            (totalOut + kThreadsPerBlock - 1) / kThreadsPerBlock,
            1,
            1,
        };
        JST_CHECK(this->scheduleKernel(kEmitKernelName, handle, emitGrid,
                                       {&pendCur, &output}));
    }

    const U64 remaining = newCount - plan.outputPerLane;
    if (remaining > 0) {
        const U64 totalRem = plan.laneCount * remaining;
        const ShiftScalars shiftScalars{remaining};
        const Extent3D<U64> shiftGrid = {
            (totalRem + kThreadsPerBlock - 1) / kThreadsPerBlock,
            1,
            1,
        };
        JST_CHECK(this->scheduleKernel(kShiftKernelName, handle, shiftGrid,
                                       {&pendCur, &pendAlt},
                                       &shiftScalars, sizeof(shiftScalars)));
        pendingParity = !pendingParity;
    }

    pendingCount = remaining;
    return Result::SUCCESS;
}

template<DeviceType D>
Result RationalResamplerImplSamurai<D>::computeDeinitialize() {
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
JST_REGISTER_MODULE(RationalResamplerImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(RationalResamplerImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
