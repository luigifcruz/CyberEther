#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/numeric.hh>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kLineplotKernelName = "lineplot_update";
constexpr const char* kHistoryCopyKernelName = "history_copy_update";
constexpr const char* kWaterfallAverageKernelName = "waterfall_average_update";

constexpr const char* kLineplotKernelSource = R"samurai(
(kernel lineplot_update
  (workgroup 256 1 1)
  (params
    (input                   (Buf F32))
    (signalPoints            (MutBuf F32))
    (lineplotAveragingBuffer (MutBuf F32))
    (maxHoldPoints           (MutBuf F32))
    (inputOffset             U64)
    (numberOfElements        U64)
    (numberOfBatches         U64)
    (inputBatchStride        U64)
    (inputElementStride      U64)
    (normalizationFactor     F32)
    (lineplotAveraging       U64)
    (maxHoldEnabled          U32)
    (averagingInitialized    U32)
    (linearAmplitude         U32))
  (let ((idx gid.x))
    (when (< idx numberOfElements)
      (let ((sum 0.0f))
        (for (batch 0u64 numberOfBatches)
          (let ((val (load input (+ inputOffset (* batch inputBatchStride) (* idx inputElementStride))))
                (clean (select (isfinite val) val (select (> val 0.0f) 1.0f 0.0f))))
            (+= sum clean)))
        (let ((amp (- (* sum normalizationFactor) 1.0f)))
          (when (not (isfinite amp))
            (set! amp (min (max amp -1.0f) 1.0f)))
          (let ((avg amp)
                (prev (load lineplotAveragingBuffer idx)))
            (when (and (!= averagingInitialized 0u32) (isfinite prev))
              (let ((avgDenom (cast F32 lineplotAveraging)))
                (set! avg prev)
                (set! avg (- avg (/ avg avgDenom)))
                (set! avg (+ avg (/ amp avgDenom)))))
            (store lineplotAveragingBuffer idx avg)
            (let ((displayed (select (!= linearAmplitude 0u32)
                               (min (max avg -1.0f) 1.0f)
                               (tanh (* 2.0f avg))))
                  (ptIdx (+ (* idx 2u64) 1u64)))
              (store signalPoints ptIdx displayed)
              (when (!= maxHoldEnabled 0u32)
                (let ((curMax (load maxHoldPoints ptIdx)))
                  (when (> displayed curMax)
                    (store maxHoldPoints ptIdx displayed)))))))))))
)samurai";

constexpr const char* kHistoryCopyKernelSource = R"samurai(
(kernel history_copy_update
  (workgroup 256 1 1)
  (params
    (input              (Buf F32))
    (history            (MutBuf F32))
    (inputOffset        U64)
    (elementCount       U64)
    (inputElementStride U64)
    (inputBatchStride   U64)
    (retainedBatches    U64)
    (height             U64)
    (sourceRow          U64)
    (destinationRow     U64))
  (let ((idx gid.x)
        (workItemCount (* retainedBatches elementCount)))
    (when (< idx workItemCount)
      (let ((retainedBatch (/ idx elementCount))
            (element (% idx elementCount))
            (sourceBatch (+ sourceRow retainedBatch))
            (destinationBatch (% (+ destinationRow retainedBatch) height))
            (val (load input (+ inputOffset
                                (* sourceBatch inputBatchStride)
                                (* element inputElementStride))))
            (clean (select (isfinite val) val (select (> val 0.0f) 1.0f 0.0f))))
        (store history (+ (* destinationBatch elementCount) element) clean)))))
)samurai";

constexpr const char* kWaterfallAverageKernelSource = R"samurai(
(kernel waterfall_average_update
  (workgroup 256 1 1)
  (params
    (input                    (Buf F32))
    (waterfallBins            (MutBuf F32))
    (waterfallAveragingBuffer (MutBuf F32))
    (inputOffset              U64)
    (elementCount             U64)
    (numberOfBatches          U64)
    (inputElementStride       U64)
    (inputBatchStride         U64)
    (height                   U64)
    (sourceRow                U64)
    (writeIndex               U64)
    (waterfallAveraging       U64)
    (pendingRowsIn            U64))
  (let ((element gid.x))
    (when (< element elementCount)
      (let ((pendingRows pendingRowsIn)
            (mean (select (!= pendingRowsIn 0u64)
                    (load waterfallAveragingBuffer element)
                    0.0f))
            (outputRow 0u64))
        (for (batch 0u64 numberOfBatches)
          (let ((val (load input (+ inputOffset
                                    (* batch inputBatchStride)
                                    (* element inputElementStride))))
                (clean (select (isfinite val) val (select (> val 0.0f) 1.0f 0.0f)))
                (prevCount (cast F32 pendingRows)))
            (+= pendingRows 1u64)
            (let ((countF (cast F32 pendingRows))
                  (sameSign (or (and (>= mean 0.0f) (>= clean 0.0f))
                                (and (< mean 0.0f) (< clean 0.0f)))))
              (set! mean (select sameSign
                           (+ mean (/ (- clean mean) countF))
                           (+ (* mean (/ prevCount countF))
                              (* clean (/ 1.0f countF))))))
            (when (== pendingRows waterfallAveraging)
              (when (>= outputRow sourceRow)
                (let ((destinationRow (% (+ writeIndex (% outputRow height)) height)))
                  (store waterfallBins (+ (* destinationRow elementCount) element) mean)))
              (set! pendingRows 0u64)
              (set! mean 0.0f)
              (+= outputRow 1u64))))
        (store waterfallAveragingBuffer element mean)))))
)samurai";

struct LineplotScalars {
    U64 inputOffset;
    U64 numberOfElements;
    U64 numberOfBatches;
    U64 inputBatchStride;
    U64 inputElementStride;
    F32 normalizationFactor;
    U64 lineplotAveraging;
    U32 maxHoldEnabled;
    U32 averagingInitialized;
    U32 linearAmplitude;
};

struct HistoryCopyScalars {
    U64 inputOffset;
    U64 elementCount;
    U64 inputElementStride;
    U64 inputBatchStride;
    U64 retainedBatches;
    U64 height;
    U64 sourceRow;
    U64 destinationRow;
};

struct WaterfallAverageScalars {
    U64 inputOffset;
    U64 elementCount;
    U64 numberOfBatches;
    U64 inputElementStride;
    U64 inputBatchStride;
    U64 height;
    U64 sourceRow;
    U64 writeIndex;
    U64 waterfallAveraging;
    U64 pendingRowsIn;
};

}  // namespace

template<DeviceType D>
struct SignalViewImplSamurai : public SignalViewImpl,
                               public SamuraiRuntimeContext<D>,
                               public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;

    Result presentInitialize() override;
    Result presentCapture() override;
    Result presentSubmit() override;
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

    Buffer::Config renderStateBufferConfig() const override;

 private:
    Tensor lineplotAveragingBuffer;
    Tensor waterfallAveragingBuffer;
    U64 lineplotGridSize = 0;
    U64 waterfallGridSize = 0;
    U64 validatedLineplotGridSize = 0;
    U64 validatedWaterfallGridSize = 0;
    U64 densityGridSize = 0;
    U64 validatedDensityGridSize = 0;
    bool lineplotKernelCreated = false;
    bool historyKernelCreated = false;
    bool waterfallAverageKernelCreated = false;
};

template<DeviceType D>
Result SignalViewImplSamurai<D>::validate() {
    validatedLineplotGridSize = 0;
    validatedWaterfallGridSize = 0;
    validatedDensityGridSize = 0;
    JST_CHECK(SignalViewImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_SIGNAL_VIEW_SAMURAI] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    if (validatedLineplotEnabled) {
        validatedLineplotGridSize =
            validatedNumberOfElements / kThreadsPerBlock +
            (validatedNumberOfElements % kThreadsPerBlock != 0);
        if (validatedLineplotGridSize > this->maxGridSize().x) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_SAMURAI] Lineplot size exceeds device grid limit.");
            return Result::ERROR;
        }
    }

    if (validatedWaterfallEnabled) {
        U64 workItems = 0;
        const U64 retainedBatches = std::min(validatedNumberOfBatches,
                                             candidate()->waterfallHeight);
        if (!Jetstream::detail::CheckedMultiply(retainedBatches,
                                                validatedNumberOfElements,
                                                workItems)) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_SAMURAI] Waterfall work size exceeds range.");
            return Result::ERROR;
        }
        validatedWaterfallGridSize =
            workItems / kThreadsPerBlock +
            (workItems % kThreadsPerBlock != 0);
        const U64 averageGridSize = validatedNumberOfElements / kThreadsPerBlock +
                                    (validatedNumberOfElements % kThreadsPerBlock != 0);
        const U64 selectedGridSize = candidate()->waterfallAveraging > 1 ? averageGridSize :
                                                                           validatedWaterfallGridSize;
        if (selectedGridSize > this->maxGridSize().x) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_SAMURAI] Waterfall size exceeds device grid limit.");
            return Result::ERROR;
        }
    }

    if (validatedDensityEnabled) {
        const U64 workItems = std::min(validatedNumberOfBatches, detail::kDensityHistoryRows) *
                              validatedNumberOfElements;
        validatedDensityGridSize = workItems / kThreadsPerBlock +
                                   (workItems % kThreadsPerBlock != 0);
        if (validatedDensityGridSize > this->maxGridSize().x) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_SAMURAI] Density size exceeds device grid limit.");
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result SignalViewImplSamurai<D>::create() {
    JST_CHECK(SignalViewImpl::create());

    lineplotGridSize = validatedLineplotGridSize;
    waterfallGridSize = validatedWaterfallGridSize;
    densityGridSize = validatedDensityGridSize;

    if (lineplotEnabled) {
        JST_CHECK(lineplotAveragingBuffer.create(device(), DataType::F32, {numberOfElements}));

        Tensor initSignalCpu;
        Tensor initMaxHoldCpu;
        JST_CHECK(initSignalCpu.create(DeviceType::CPU, DataType::F32, signalPoints.shape()));
        JST_CHECK(initMaxHoldCpu.create(DeviceType::CPU, DataType::F32, maxHoldPoints.shape()));
        std::memset(initSignalCpu.data(), 0, initSignalCpu.sizeBytes());
        std::memset(initMaxHoldCpu.data(), 0, initMaxHoldCpu.sizeBytes());
        detail::InitializeLineplotPoints(initSignalCpu.data<F32>(),
                                         initMaxHoldCpu.data<F32>(),
                                         numberOfElements);

        JST_CHECK(signalPoints.copyFrom(initSignalCpu));
        JST_CHECK(maxHoldPoints.copyFrom(initMaxHoldCpu));
    }

    if (waterfallEnabled) {
        JST_CHECK(waterfallAveragingBuffer.create(device(), DataType::F32, {numberOfElements}));
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result SignalViewImplSamurai<D>::presentInitialize() {
    return createPresent();
}

template<DeviceType D>
Buffer::Config SignalViewImplSamurai<D>::renderStateBufferConfig() const {
    return {.residency = Residency::Shared};
}

template<DeviceType D>
Result SignalViewImplSamurai<D>::presentCapture() {
    return capture();
}

template<DeviceType D>
Result SignalViewImplSamurai<D>::presentSubmit() {
    return present();
}

template<DeviceType D>
Result SignalViewImplSamurai<D>::computeInitialize() {
    if (lineplotEnabled) {
        JST_CHECK(this->createKernel(kLineplotKernelName, kLineplotKernelSource));
        lineplotKernelCreated = true;
    }
    if (waterfallEnabled || densityEnabled) {
        JST_CHECK(this->createKernel(kHistoryCopyKernelName, kHistoryCopyKernelSource));
        historyKernelCreated = true;
    }
    if (waterfallEnabled) {
        JST_CHECK(this->createKernel(kWaterfallAverageKernelName, kWaterfallAverageKernelSource));
        waterfallAverageKernelCreated = true;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result SignalViewImplSamurai<D>::computeSubmit(const Handle& handle) {
    if (numberOfElements == 0 || numberOfBatches == 0) {
        return Result::SUCCESS;
    }

    const U64 inputOffset = input.offset();
    bool updateMaxHold = false;
    if (lineplotEnabled) {
        updateMaxHold =
            maxHold && detail::LineplotMaxHoldReady(maxHoldWarmupBlocks, lineplotAveraging);
        const LineplotScalars scalars{
            inputOffset,
            numberOfElements,
            numberOfBatches,
            inputBatchStride,
            inputElementStride,
            normalizationFactor,
            lineplotAveraging,
            updateMaxHold ? 1u : 0u,
            lineplotAveragingInitialized ? 1u : 0u,
            (densityEnabled || amplitudeScale == "log") ? 1u : 0u,
        };
        const Extent3D<U64> grid = {lineplotGridSize, 1, 1};
        JST_CHECK(this->scheduleKernel(kLineplotKernelName, handle, grid,
                                       {&input, &signalPoints, &lineplotAveragingBuffer, &maxHoldPoints},
                                       &scalars, offsetof(LineplotScalars, linearAmplitude) + sizeof(U32)));
        lineplotAveragingInitialized = true;
    }

    if (waterfallEnabled) {
        const auto averagePlan = PlanWaterfallAveraging(waterfallAveragingCount,
                                                        numberOfBatches, waterfallAveraging);
        const auto plan = PlanWaterfallWrite(waterfallHistory.writeIndex,
                                             averagePlan.rowCount,
                                             waterfallHeight);
        if (waterfallAveraging > 1) {
            const WaterfallAverageScalars scalars{
                inputOffset,
                numberOfElements,
                numberOfBatches,
                inputElementStride,
                inputBatchStride,
                waterfallHeight,
                plan.sourceRow,
                waterfallHistory.writeIndex,
                waterfallAveraging,
                waterfallAveragingCount,
            };
            const Extent3D<U64> waterfallGrid = {
                numberOfElements / kThreadsPerBlock +
                    (numberOfElements % kThreadsPerBlock != 0),
                1,
                1,
            };
            JST_CHECK(this->scheduleKernel(kWaterfallAverageKernelName, handle, waterfallGrid,
                                           {&input, &waterfallBins, &waterfallAveragingBuffer},
                                           &scalars, sizeof(scalars)));
        } else {
            const HistoryCopyScalars scalars{
                inputOffset,
                numberOfElements,
                inputElementStride,
                inputBatchStride,
                plan.rowCount,
                waterfallHeight,
                plan.sourceRow,
                plan.destinationRow,
            };
            const Extent3D<U64> waterfallGrid = {waterfallGridSize, 1, 1};
            JST_CHECK(this->scheduleKernel(kHistoryCopyKernelName, handle, waterfallGrid,
                                           {&input, &waterfallBins},
                                           &scalars, sizeof(scalars)));
        }
        waterfallAveragingCount = averagePlan.pendingRows;
        waterfallHistory.advance(averagePlan.rowCount, waterfallHeight);
    }

    if (densityEnabled) {
        const U64 height = detail::kDensityHistoryRows;
        const auto plan = PlanWaterfallWrite(densityHistory.writeIndex, numberOfBatches, height);
        const HistoryCopyScalars scalars{
            inputOffset,
            numberOfElements,
            inputElementStride,
            inputBatchStride,
            plan.rowCount,
            height,
            plan.sourceRow,
            plan.destinationRow,
        };
        const Extent3D<U64> densityGrid = {densityGridSize, 1, 1};
        JST_CHECK(this->scheduleKernel(kHistoryCopyKernelName, handle, densityGrid,
                                       {&input, &densityBins},
                                       &scalars, sizeof(scalars)));
        densityHistory.advance(numberOfBatches, height);
    }

    if (lineplotEnabled && maxHold && maxHoldWarmupBlocks < lineplotAveraging) {
        ++maxHoldWarmupBlocks;
    }

    if (lineplotEnabled) {
        updateSignalPointsFlag = true;
        if (updateMaxHold) { updateHoldPointsFlag = true; }
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result SignalViewImplSamurai<D>::computeDeinitialize() {
    Result result = Result::SUCCESS;
    if (lineplotKernelCreated &&
        this->destroyKernel(kLineplotKernelName) != Result::SUCCESS) {
        result = Result::ERROR;
    }
    if (historyKernelCreated &&
        this->destroyKernel(kHistoryCopyKernelName) != Result::SUCCESS) {
        result = Result::ERROR;
    }
    if (waterfallAverageKernelCreated &&
        this->destroyKernel(kWaterfallAverageKernelName) != Result::SUCCESS) {
        result = Result::ERROR;
    }

    lineplotKernelCreated = false;
    historyKernelCreated = false;
    waterfallAverageKernelCreated = false;
    return result;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(SignalViewImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(SignalViewImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(SignalViewImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
