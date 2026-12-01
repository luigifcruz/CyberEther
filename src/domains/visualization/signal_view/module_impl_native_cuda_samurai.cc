#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include <jetstream/backend/devices/cuda/helpers.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/numeric.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kLineplotKernelName = "lineplot_update";
constexpr const char* kHistoryCopyKernelName = "history_copy_update";
constexpr const char* kWaterfallAverageKernelName = "waterfall_average_update";

constexpr const char* kLineplotSamuraiSource = R"samurai(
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

constexpr const char* kHistoryCopySamuraiSource = R"samurai(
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

constexpr const char* kWaterfallAverageSamuraiSource = R"samurai(
(kernel waterfall_average_update
  (workgroup 256 1 1)
  (params
    (input                    (Buf F32))
    (waterfallBins            (MutBuf F32))
    (waterfallAveragingBuffer (MutBuf F64))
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
            (sum (select (!= pendingRowsIn 0u64)
                   (load waterfallAveragingBuffer element)
                   0.0))
            (outputRow 0u64))
        (for (batch 0u64 numberOfBatches)
          (let ((val (load input (+ inputOffset
                                    (* batch inputBatchStride)
                                    (* element inputElementStride))))
                (clean (select (isfinite val) val (select (> val 0.0f) 1.0f 0.0f))))
            (+= sum (cast F64 clean))
            (+= pendingRows 1u64)
            (when (== pendingRows waterfallAveraging)
              (when (>= outputRow sourceRow)
                (let ((destinationRow (% (+ writeIndex (% outputRow height)) height))
                      (averaged (cast F32 (/ sum (cast F64 waterfallAveraging)))))
                  (store waterfallBins (+ (* destinationRow elementCount) element) averaged)))
              (set! pendingRows 0u64)
              (set! sum 0.0)
              (+= outputRow 1u64))))
        (store waterfallAveragingBuffer element sum)))))
)samurai";

}  // namespace

struct SignalViewImplNativeCudaSamurai : public SignalViewImpl,
                                         public NativeCudaRuntimeContext,
                                         public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result presentInitialize() override;
    Result presentCapture() override;
    Result presentSubmit() override;
    Result computeInitialize() override;
    Result computeSubmit(const cudaStream_t& stream) override;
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

Result SignalViewImplNativeCudaSamurai::validate() {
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
        JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    if (validatedLineplotEnabled) {
        validatedLineplotGridSize =
            validatedNumberOfElements / kThreadsPerBlock +
            (validatedNumberOfElements % kThreadsPerBlock != 0);
        if (validatedLineplotGridSize > kMaxGridSizeX) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Lineplot size exceeds "
                      "the CUDA grid limit.");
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
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Waterfall work size "
                      "exceeds the supported range.");
            return Result::ERROR;
        }
        validatedWaterfallGridSize =
            workItems / kThreadsPerBlock +
            (workItems % kThreadsPerBlock != 0);
        if (validatedWaterfallGridSize > kMaxGridSizeX) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Waterfall size exceeds "
                      "the CUDA grid limit.");
            return Result::ERROR;
        }
    }

    if (validatedDensityEnabled) {
        const U64 workItems = std::min(validatedNumberOfBatches, detail::kDensityHistoryRows) *
                              validatedNumberOfElements;
        validatedDensityGridSize = workItems / kThreadsPerBlock +
                                   (workItems % kThreadsPerBlock != 0);
        if (validatedDensityGridSize > kMaxGridSizeX) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Density size exceeds "
                      "the CUDA grid limit.");
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result SignalViewImplNativeCudaSamurai::create() {
    JST_CHECK(SignalViewImpl::create());

    lineplotGridSize = validatedLineplotGridSize;
    waterfallGridSize = validatedWaterfallGridSize;
    densityGridSize = validatedDensityGridSize;

    if (lineplotEnabled) {
        JST_CHECK(lineplotAveragingBuffer.create(device(), DataType::F32, {numberOfElements}));

        std::vector<F32> initialPoints(signalPoints.size(), 0.0f);
        std::vector<F32> initialMaxHoldPoints(maxHoldPoints.size(), 0.0f);
        detail::InitializeLineplotPoints(initialPoints.data(),
                                         initialMaxHoldPoints.data(),
                                         numberOfElements);

        auto* signalBase = static_cast<std::uint8_t*>(signalPoints.buffer().data());
        auto* maxHoldBase = static_cast<std::uint8_t*>(maxHoldPoints.buffer().data());
        if (!signalBase || !maxHoldBase) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Missing lineplot "
                      "state buffer.");
            return Result::ERROR;
        }

        JST_CUDA_CHECK(cudaMemcpy(signalBase + signalPoints.offsetBytes(),
                                  initialPoints.data(),
                                  signalPoints.sizeBytes(),
                                  cudaMemcpyHostToDevice), [&] {
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Failed to "
                      "initialize signal points: {}.",
                      err);
        });

        JST_CUDA_CHECK(cudaMemcpy(maxHoldBase + maxHoldPoints.offsetBytes(),
                                  initialMaxHoldPoints.data(),
                                  maxHoldPoints.sizeBytes(),
                                  cudaMemcpyHostToDevice), [&] {
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Failed to "
                      "initialize max hold points: {}.",
                      err);
        });
    }

    if (waterfallEnabled) {
        JST_CHECK(waterfallAveragingBuffer.create(device(), DataType::F64,
                                                  {numberOfElements}));
    }

    return Result::SUCCESS;
}

Result SignalViewImplNativeCudaSamurai::presentInitialize() {
    return createPresent();
}

Buffer::Config SignalViewImplNativeCudaSamurai::renderStateBufferConfig() const {
    return {.residency = Residency::Host};
}

Result SignalViewImplNativeCudaSamurai::presentCapture() {
    return capture();
}

Result SignalViewImplNativeCudaSamurai::presentSubmit() {
    return present();
}

Result SignalViewImplNativeCudaSamurai::computeInitialize() {
    if (lineplotEnabled) {
        JST_CHECK(createKernelFromSamurai(kLineplotKernelName, kLineplotSamuraiSource));
        lineplotKernelCreated = true;
    }
    if (waterfallEnabled || densityEnabled) {
        JST_CHECK(createKernelFromSamurai(kHistoryCopyKernelName,
                                          kHistoryCopySamuraiSource));
        historyKernelCreated = true;
    }
    if (waterfallEnabled) {
        JST_CHECK(createKernelFromSamurai(kWaterfallAverageKernelName,
                                          kWaterfallAverageSamuraiSource));
        waterfallAverageKernelCreated = true;
    }
    return Result::SUCCESS;
}

Result SignalViewImplNativeCudaSamurai::computeSubmit(const cudaStream_t& stream) {
    if (numberOfElements == 0 || numberOfBatches == 0) {
        return Result::SUCCESS;
    }

    const auto* inputBase = static_cast<const std::uint8_t*>(input.buffer().data());
    if (!inputBase) {
        JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Missing input buffer.");
        return Result::ERROR;
    }

    const void* inputData = inputBase;
    void* inputArgument = const_cast<void*>(inputData);
    U64 inputOffset = input.offset();
    const Extent3D<U64> block = {kThreadsPerBlock, 1, 1};
    bool updateMaxHold = false;
    if (lineplotEnabled) {
        void* signalData = signalPoints.buffer().data();
        void* averageData = lineplotAveragingBuffer.buffer().data();
        void* maxHoldData = maxHoldPoints.buffer().data();
        if (!signalData || !averageData || !maxHoldData) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Missing lineplot "
                      "state buffer.");
            return Result::ERROR;
        }

        updateMaxHold =
            maxHold && detail::LineplotMaxHoldReady(maxHoldWarmupBlocks, lineplotAveraging);
        U32 maxHoldEnabled = updateMaxHold ? 1 : 0;
        U32 averagingInitialized = lineplotAveragingInitialized ? 1 : 0;
        U32 linearAmplitude = (densityEnabled || amplitudeScale == "log") ? 1 : 0;
        void* arguments[] = {
            &inputArgument,
            &signalData,
            &averageData,
            &maxHoldData,
            &inputOffset,
            &numberOfElements,
            &numberOfBatches,
            &inputBatchStride,
            &inputElementStride,
            &normalizationFactor,
            &lineplotAveraging,
            &maxHoldEnabled,
            &averagingInitialized,
            &linearAmplitude,
        };
        const Extent3D<U64> grid = {
            lineplotGridSize,
            1,
            1,
        };
        JST_CHECK(scheduleKernel(kLineplotKernelName, stream, grid, block, arguments));
        lineplotAveragingInitialized = true;
    }

    if (waterfallEnabled) {
        void* waterfallData = waterfallBins.buffer().data();
        if (!waterfallData) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Missing waterfall "
                      "state buffer.");
            return Result::ERROR;
        }

        const auto averagePlan = PlanWaterfallAveraging(waterfallAveragingCount,
                                                        numberOfBatches, waterfallAveraging);
        auto plan = PlanWaterfallWrite(waterfallHistory.writeIndex,
                                       averagePlan.rowCount,
                                       waterfallHeight);
        if (waterfallAveraging > 1) {
            void* averageData = waterfallAveragingBuffer.buffer().data();
            if (!averageData) {
                JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Missing waterfall averaging buffer.");
                return Result::ERROR;
            }
            void* waterfallArguments[] = {
                &inputArgument,
                &waterfallData,
                &averageData,
                &inputOffset,
                &numberOfElements,
                &numberOfBatches,
                &inputElementStride,
                &inputBatchStride,
                &waterfallHeight,
                &plan.sourceRow,
                &waterfallHistory.writeIndex,
                &waterfallAveraging,
                &waterfallAveragingCount,
            };
            const Extent3D<U64> waterfallGrid = {
                numberOfElements / kThreadsPerBlock +
                    (numberOfElements % kThreadsPerBlock != 0),
                1,
                1,
            };
            JST_CHECK(scheduleKernel(kWaterfallAverageKernelName, stream,
                                     waterfallGrid, block, waterfallArguments));
        } else {
            void* waterfallArguments[] = {
                &inputArgument,
                &waterfallData,
                &inputOffset,
                &numberOfElements,
                &inputElementStride,
                &inputBatchStride,
                &plan.rowCount,
                &waterfallHeight,
                &plan.sourceRow,
                &plan.destinationRow,
            };
            const Extent3D<U64> waterfallGrid = {
                waterfallGridSize,
                1,
                1,
            };
            JST_CHECK(scheduleKernel(kHistoryCopyKernelName,
                                     stream,
                                     waterfallGrid,
                                     block,
                                     waterfallArguments));
        }
        waterfallAveragingCount = averagePlan.pendingRows;
        waterfallHistory.advance(averagePlan.rowCount, waterfallHeight);
    }

    if (densityEnabled) {
        void* densityData = densityBins.buffer().data();
        if (!densityData) {
            JST_ERROR("[MODULE_SIGNAL_VIEW_NATIVE_CUDA_SAMURAI] Missing density "
                      "state buffer.");
            return Result::ERROR;
        }

        U64 height = detail::kDensityHistoryRows;
        auto plan = PlanWaterfallWrite(densityHistory.writeIndex, numberOfBatches, height);
        void* densityArguments[] = {
            &inputArgument,
            &densityData,
            &inputOffset,
            &numberOfElements,
            &inputElementStride,
            &inputBatchStride,
            &plan.rowCount,
            &height,
            &plan.sourceRow,
            &plan.destinationRow,
        };
        const Extent3D<U64> densityGrid = {
            densityGridSize,
            1,
            1,
        };
        JST_CHECK(scheduleKernel(kHistoryCopyKernelName,
                                 stream,
                                 densityGrid,
                                 block,
                                 densityArguments));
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

Result SignalViewImplNativeCudaSamurai::computeDeinitialize() {
    Result result = Result::SUCCESS;
    if (lineplotKernelCreated &&
        destroyKernel(kLineplotKernelName) != Result::SUCCESS) {
        result = Result::ERROR;
    }
    if (historyKernelCreated &&
        destroyKernel(kHistoryCopyKernelName) != Result::SUCCESS) {
        result = Result::ERROR;
    }
    if (waterfallAverageKernelCreated &&
        destroyKernel(kWaterfallAverageKernelName) != Result::SUCCESS) {
        result = Result::ERROR;
    }

    lineplotKernelCreated = false;
    historyKernelCreated = false;
    waterfallAverageKernelCreated = false;
    return result;
}

JST_REGISTER_MODULE(SignalViewImplNativeCudaSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");

}  // namespace Jetstream::Modules
