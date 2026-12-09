#include <jetstream/memory/axis.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kAddKernelName = "overlap_add_kernel";
constexpr const char* kSaveKernelName = "overlap_add_save_kernel";

constexpr const char* kAddKernelSource = R"samurai(
(kernel overlap_add_kernel
  (workgroup 256 1 1)
  (spec (TOTAL_BUF U64) (RANK U64) (SAMPLE_AXIS U64) (OVL_SAMPLE_SIZE U64)
        (HAS_BATCH Bool) (BATCH_AXIS U64) (OVL_BATCH_STRIDE U64) (T Type)
        (BUF_STRIDES (Array U64)) (OVL_STRIDES (Array U64)) (PREV_STRIDES (Array U64)))
  (params
    (buf       (Buf T))
    (ovl       (Buf T))
    (prevOvl   (Buf T))
    (out       (MutBuf T))
    (offsetBuf U64)
    (offsetOvl U64)
    (firstRun  U32))
  (let ((idx gid.x))
    (when (< idx TOTAL_BUF)
      (let ((rem idx)
            (sampleCoord 0)
            (batchCoord 0)
            (ovlIdx offsetOvl)
            (prevIdx 0))
        (unroll (d 0 RANK)
          (let ((stride (at BUF_STRIDES d))
                (coord (/ rem stride)))
            (set! rem (% rem stride))
            (when-const (== d SAMPLE_AXIS)
              (set! sampleCoord coord))
            (when-const (== HAS_BATCH 1)
              (when-const (== d BATCH_AXIS)
                (set! batchCoord coord)))
            (+= ovlIdx (* coord (at OVL_STRIDES d)))
            (when-const (== HAS_BATCH 0)
              (+= prevIdx (* coord (at PREV_STRIDES d))))
            (when-const (== HAS_BATCH 1)
              (when-const (!= d BATCH_AXIS)
                (+= prevIdx (* coord (at PREV_STRIDES d)))))))
        (let ((val (load buf (+ offsetBuf idx))))
          (when (< sampleCoord OVL_SAMPLE_SIZE)
            (when-const (== HAS_BATCH 0)
              (when (== firstRun 0u32)
                (set! val (+ val (load prevOvl prevIdx)))))
            (when-const (== HAS_BATCH 1)
              (if (== batchCoord 0)
                (when (== firstRun 0u32)
                  (set! val (+ val (load prevOvl prevIdx))))
                (set! val (+ val (load ovl (- ovlIdx OVL_BATCH_STRIDE)))))))
          (store out idx val))))))
)samurai";

constexpr const char* kSaveKernelSource = R"samurai(
(kernel overlap_add_save_kernel
  (workgroup 256 1 1)
  (spec (TOTAL_PREV U64) (RANK U64) (HAS_BATCH Bool) (BATCH_AXIS U64)
        (LAST_BATCH_OFFSET U64) (T Type)
        (OVL_STRIDES (Array U64)) (PREV_STRIDES (Array U64)))
  (params
    (ovl       (Buf T))
    (prevOvl   (MutBuf T))
    (offsetOvl U64))
  (let ((idx gid.x))
    (when (< idx TOTAL_PREV)
      (when-const (== HAS_BATCH 0)
        (store prevOvl idx (load ovl (+ offsetOvl idx))))
      (when-const (== HAS_BATCH 1)
        (let ((rem idx)
              (srcIdx (+ offsetOvl LAST_BATCH_OFFSET)))
          (unroll (d 0 RANK)
            (let ((stride (at PREV_STRIDES d))
                  (coord (/ rem stride)))
              (set! rem (% rem stride))
              (when-const (!= d BATCH_AXIS)
                (+= srcIdx (* coord (at OVL_STRIDES d))))))
          (store prevOvl idx (load ovl srcIdx)))))))
)samurai";

struct OverlapAddScalars {
    U64 offsetBuf;
    U64 offsetOvl;
    U32 firstRun;
    U32 pad;
};

struct OverlapSaveScalars {
    U64 offsetOvl;
};

}  // namespace

template<DeviceType D>
struct OverlapAddImplSamurai : public OverlapAddImpl,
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
    Samurai::SpecMap addSpecs;
    Samurai::SpecMap saveSpecs;
};

template<DeviceType D>
Result OverlapAddImplSamurai<D>::validate() {
    JST_CHECK(OverlapAddImpl::validate());

    if (!inputs().contains("buffer") || !inputs().contains("overlap")) {
        return Result::SUCCESS;
    }

    const Tensor& bufferTensor = inputs().at("buffer").tensor;
    const Tensor& overlapTensor = inputs().at("overlap").tensor;
    if (!bufferTensor.validShape() || !overlapTensor.validShape() ||
        bufferTensor.size() == 0 || overlapTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (bufferTensor.dtype() != overlapTensor.dtype()) {
        JST_ERROR("[MODULE_OVERLAP_ADD_SAMURAI] Input dtype mismatch: buffer is {}, overlap is {}.",
                  bufferTensor.dtype(), overlapTensor.dtype());
        return Result::ERROR;
    }

    if (bufferTensor.dtype() != DataType::F32 &&
        bufferTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_OVERLAP_ADD_SAMURAI] Unsupported input data type: {}.",
                  bufferTensor.dtype());
        return Result::ERROR;
    }

    const U64 blockCount = bufferTensor.size() / kThreadsPerBlock +
                           (bufferTensor.size() % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_OVERLAP_ADD_SAMURAI] Buffer size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result OverlapAddImplSamurai<D>::create() {
    JST_CHECK(OverlapAddImpl::create());

    SignalAxes axes;
    JST_CHECK(ResolveSignalAxes(inputBuffer, axes));
    const Index sampleAxis = *axes.sample;

    const U64 rank = inputBuffer.rank();
    std::vector<U64> bufStrides(rank, 1);
    std::vector<U64> ovlStrides(rank, 1);
    std::vector<U64> prevStrides(rank, 1);
    for (U64 d = rank - 1; d > 0; --d) {
        bufStrides[d - 1] = bufStrides[d] * inputBuffer.shape(d);
        ovlStrides[d - 1] = ovlStrides[d] * inputOverlap.shape(d);
        prevStrides[d - 1] = prevStrides[d] * previousOverlap.shape(d);
    }

    const bool hasBatch = batchAxis.has_value();
    const U64 batchIdx = static_cast<U64>(batchAxis.value_or(0));
    const U64 ovlBatchStride = hasBatch ? ovlStrides[batchIdx] : 0;
    const U64 lastBatchOffset = hasBatch
        ? (inputOverlap.shape(*batchAxis) - 1) * ovlBatchStride
        : 0;

    firstRun = true;

    addSpecs = {
        {"TOTAL_BUF", inputBuffer.size()},
        {"RANK", rank},
        {"SAMPLE_AXIS", static_cast<U64>(sampleAxis)},
        {"OVL_SAMPLE_SIZE", inputOverlap.shape(sampleAxis)},
        {"HAS_BATCH", hasBatch},
        {"BATCH_AXIS", batchIdx},
        {"OVL_BATCH_STRIDE", ovlBatchStride},
        {"T", inputBuffer.dtype()},
        {"BUF_STRIDES", bufStrides},
        {"OVL_STRIDES", ovlStrides},
        {"PREV_STRIDES", prevStrides},
    };

    saveSpecs = {
        {"TOTAL_PREV", previousOverlap.size()},
        {"RANK", rank},
        {"HAS_BATCH", hasBatch},
        {"BATCH_AXIS", batchIdx},
        {"LAST_BATCH_OFFSET", lastBatchOffset},
        {"T", inputBuffer.dtype()},
        {"OVL_STRIDES", std::move(ovlStrides)},
        {"PREV_STRIDES", std::move(prevStrides)},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result OverlapAddImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kAddKernelName, kAddKernelSource, addSpecs));
    const Result saveRes = this->createKernel(kSaveKernelName, kSaveKernelSource, saveSpecs);
    if (saveRes != Result::SUCCESS) {
        this->destroyKernel(kAddKernelName);
        return saveRes;
    }
    kernelsCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result OverlapAddImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 totalBuf = inputBuffer.size();
    const U64 totalPrev = previousOverlap.size();
    if (totalBuf == 0) {
        return Result::SUCCESS;
    }

    const OverlapAddScalars addScalars{
        inputBuffer.offset(),
        inputOverlap.offset(),
        firstRun ? 1u : 0u,
        0u,
    };
    const Extent3D<U64> addGrid = {
        (totalBuf + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    JST_CHECK(this->scheduleKernel(kAddKernelName, handle, addGrid,
                                   {&inputBuffer, &inputOverlap, &previousOverlap, &output},
                                   &addScalars, sizeof(addScalars)));

    if (totalPrev > 0) {
        const OverlapSaveScalars saveScalars{inputOverlap.offset()};
        const Extent3D<U64> saveGrid = {
            (totalPrev + kThreadsPerBlock - 1) / kThreadsPerBlock,
            1,
            1,
        };
        JST_CHECK(this->scheduleKernel(kSaveKernelName, handle, saveGrid,
                                       {&inputOverlap, &previousOverlap},
                                       &saveScalars, sizeof(saveScalars)));
    }

    firstRun = false;

    return Result::SUCCESS;
}

template<DeviceType D>
Result OverlapAddImplSamurai<D>::computeDeinitialize() {
    if (kernelsCreated) {
        JST_CHECK(this->destroyKernel(kAddKernelName));
        JST_CHECK(this->destroyKernel(kSaveKernelName));
    }
    kernelsCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(OverlapAddImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(OverlapAddImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(OverlapAddImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
