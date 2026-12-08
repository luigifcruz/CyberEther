#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kTileRmsKernelName = "agc_tile_rms_kernel";
constexpr const char* kSmoothKernelName = "agc_smooth_kernel";
constexpr const char* kApplyKernelName = "agc_apply_kernel";

constexpr const char* kTileRmsKernelSource = R"samurai(
(kernel agc_tile_rms_kernel
  (workgroup 256 1 1)
  (spec (LANE_COUNT U64) (SAMPLE_COUNT U64) (LANE_RANK U64)
        (IN_SAMPLE_STRIDE U64) (IS_COMPLEX Bool) (T Type)
        (LANE_SHAPE (Array U64)) (IN_LANE_STRIDES (Array U64)))
  (params
    (in        (Buf T))
    (rawGains  (MutBuf CF32))
    (offsetIn  U64)
    (tileSize  U64)
    (tileCount U64)
    (reference F32)
    (epsilon   F32)
    (minGain   F32)
    (maxGain   F32))
  (shared smem (Array F32 256))
  (let ((wg wid.x)
        (tid (cast U32 lid.x))
        (totalTiles (* LANE_COUNT tileCount)))
    (when (< wg totalTiles)
      (let ((lane (/ wg tileCount))
            (tile (% wg tileCount))
            (tileStart (* tile tileSize))
            (remSamples (- SAMPLE_COUNT tileStart))
            (tileLen (min tileSize remSamples))
            (inLaneOff offsetIn))
        (when-const (> LANE_RANK 0)
          (let ((rem lane))
            (unroll (d (- LANE_RANK 1) -1 -1)
              (let ((dim (at LANE_SHAPE d))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= inLaneOff (* coord (at IN_LANE_STRIDES d)))))))
        (let ((fullChunks (/ tileLen 256))
              (tail (% tileLen 256))
              (localMax 0.0f))
          (for (c 0 fullChunks)
            (let ((sIdx (+ tileStart (* c 256) lid.x))
                  (inIdx (+ inLaneOff (* sIdx IN_SAMPLE_STRIDE))))
              (when-const (== IS_COMPLEX 0)
                (set! localMax (max localMax (abs (load in inIdx)))))
              (when-const (== IS_COMPLEX 1)
                (let ((v (load in inIdx)))
                  (set! localMax (max localMax (max (abs v.re) (abs v.im))))))))
          (when (< lid.x tail)
            (let ((sIdx (+ tileStart (* fullChunks 256) lid.x))
                  (inIdx (+ inLaneOff (* sIdx IN_SAMPLE_STRIDE))))
              (when-const (== IS_COMPLEX 0)
                (set! localMax (max localMax (abs (load in inIdx)))))
              (when-const (== IS_COMPLEX 1)
                (let ((v (load in inIdx)))
                  (set! localMax (max localMax (max (abs v.re) (abs v.im))))))))
          (set! (at smem tid) localMax)
          (barrier)
          (unroll (s 7 -1 -1)
            (let ((stride (<< 1u32 (cast U32 s))))
              (when (< tid stride)
                (set! (at smem tid) (max (at smem tid) (at smem (+ tid stride)))))
              (barrier)))
          (let ((tileMax (at smem 0u32)))
            (barrier)
            (if (== tileMax 0.0f)
              (when (== tid 0u32)
                (let ((g (select (> epsilon 0.0f)
                                 (min maxGain (max minGain (/ reference (sqrt epsilon))))
                                 maxGain)))
                  (store rawGains wg (cf32 g 1.0f))))
              (let ((preScale (select (> tileMax 1.0e18f) 1.0e-20f 1.0f))
                    (scaledMax (max (* tileMax preScale) (* (sqrt epsilon) preScale)))
                    (localPwr 0.0f))
                (for (c 0 fullChunks)
                  (let ((sIdx (+ tileStart (* c 256) lid.x))
                        (inIdx (+ inLaneOff (* sIdx IN_SAMPLE_STRIDE))))
                    (when-const (== IS_COMPLEX 0)
                      (let ((sv (/ (* (load in inIdx) preScale) scaledMax)))
                        (+= localPwr (* sv sv))))
                    (when-const (== IS_COMPLEX 1)
                      (let ((v (load in inIdx))
                            (sr (/ (* v.re preScale) scaledMax))
                            (si (/ (* v.im preScale) scaledMax)))
                        (+= localPwr (+ (* sr sr) (* si si)))))))
                (when (< lid.x tail)
                  (let ((sIdx (+ tileStart (* fullChunks 256) lid.x))
                        (inIdx (+ inLaneOff (* sIdx IN_SAMPLE_STRIDE))))
                    (when-const (== IS_COMPLEX 0)
                      (let ((sv (/ (* (load in inIdx) preScale) scaledMax)))
                        (+= localPwr (* sv sv))))
                    (when-const (== IS_COMPLEX 1)
                      (let ((v (load in inIdx))
                            (sr (/ (* v.re preScale) scaledMax))
                            (si (/ (* v.im preScale) scaledMax)))
                        (+= localPwr (+ (* sr sr) (* si si)))))))
                (set! (at smem tid) localPwr)
                (barrier)
                (unroll (s 7 -1 -1)
                  (let ((stride (<< 1u32 (cast U32 s))))
                    (when (< tid stride)
                      (set! (at smem tid) (+ (at smem tid) (at smem (+ tid stride)))))
                    (barrier)))
                (when (== tid 0u32)
                  (let ((scaledMean (/ (at smem 0u32) (cast F32 tileLen)))
                        (epsRatio (/ (* epsilon preScale) scaledMax))
                        (epsScaled (/ (* epsRatio preScale) scaledMax))
                        (rmsScaled (* scaledMax (sqrt (+ scaledMean epsScaled))))
                        (unscaledG (/ reference rmsScaled))
                        (rawG (* unscaledG preScale))
                        (g (min maxGain (max minGain rawG))))
                    (if (and (< preScale 1.0f) (and (== minGain 0.0f) (< unscaledG 1.0e-18f)))
                      (store rawGains wg (cf32 (/ rmsScaled reference) preScale))
                      (store rawGains wg (cf32 g 1.0f)))))))))))))
)samurai";

constexpr const char* kSmoothKernelSource = R"samurai(
(kernel agc_smooth_kernel
  (workgroup 256 1 1)
  (spec (LANE_COUNT U64))
  (params
    (rawGains      (Buf CF32))
    (smoothGains   (MutBuf CF32))
    (tileCount     U64)
    (minGain       F32)
    (maxGain       F32)
    (maxGainChange F32))
  (let ((lane gid.x))
    (when (< lane LANE_COUNT)
      (let ((base (* lane tileCount))
            (first (load rawGains base))
            (prev (select (< first.im 1.0f) (/ first.im first.re) first.re)))
        (store smoothGains base first)
        (for (t 1 tileCount)
          (let ((rawC (load rawGains (+ base t)))
                (raw (select (< rawC.im 1.0f) (/ rawC.im rawC.re) rawC.re))
                (minAllowed (max minGain (/ prev maxGainChange)))
                (maxAllowed (select (> prev (/ maxGain maxGainChange))
                                    maxGain
                                    (* prev maxGainChange)))
                (clamped (min maxAllowed (max minAllowed raw))))
            (if (and (< rawC.im 1.0f) (== clamped raw))
              (store smoothGains (+ base t) rawC)
              (store smoothGains (+ base t) (cf32 clamped 1.0f)))
            (set! prev clamped)))))))
)samurai";

constexpr const char* kApplyKernelSource = R"samurai(
(kernel agc_apply_kernel
  (workgroup 256 1 1)
  (spec (TOTAL_N U64) (SAMPLE_COUNT U64) (LANE_RANK U64)
        (IN_SAMPLE_STRIDE U64) (OUT_SAMPLE_STRIDE U64)
        (IS_COMPLEX Bool) (T Type)
        (LANE_SHAPE (Array U64)) (IN_LANE_STRIDES (Array U64)) (OUT_LANE_STRIDES (Array U64)))
  (params
    (in          (Buf T))
    (smoothGains (Buf CF32))
    (out         (MutBuf T))
    (offsetIn    U64)
    (tileSize    U64)
    (tileCount   U64))
  (let ((idx gid.x))
    (when (< idx TOTAL_N)
      (let ((lane (/ idx SAMPLE_COUNT))
            (sample (% idx SAMPLE_COUNT))
            (tile (/ sample tileSize))
            (pos (% sample tileSize))
            (tileStart (* tile tileSize))
            (tileLen (min tileSize (- SAMPLE_COUNT tileStart)))
            (gIdx (+ (* lane tileCount) tile))
            (startC (load smoothGains gIdx))
            (endC startC)
            (inLaneOff offsetIn)
            (outLaneOff 0))
        (when (< (+ tile 1) tileCount)
          (set! endC (load smoothGains (+ gIdx 1))))
        (when-const (> LANE_RANK 0)
          (let ((rem lane))
            (unroll (d (- LANE_RANK 1) -1 -1)
              (let ((dim (at LANE_SHAPE d))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= inLaneOff (* coord (at IN_LANE_STRIDES d)))
                (+= outLaneOff (* coord (at OUT_LANE_STRIDES d)))))))
        (let ((startSplit (< startC.im 1.0f))
              (endSplit (< endC.im 1.0f))
              (startGain (select startSplit (/ startC.im startC.re) startC.re))
              (endGain (select endSplit (/ endC.im endC.re) endC.re))
              (bothSplit (and startSplit endSplit))
              (useSplit (or bothSplit (and (== pos 0) startSplit)))
              (alpha (/ (cast F32 pos) (cast F32 tileLen)))
              (u0 (/ 1.0f (max startC.re 1.0e-38f)))
              (u1 (/ 1.0f (max endC.re 1.0e-38f)))
              (uInterp (+ u0 (* (- u1 u0) alpha)))
              (invG (select (or (== pos 0) (not bothSplit))
                            startC.re
                            (/ 1.0f (max uInterp 1.0e-38f))))
              (gain (select (== pos 0)
                            startGain
                            (+ startGain (* (- endGain startGain) alpha))))
              (inIdx (+ inLaneOff (* sample IN_SAMPLE_STRIDE)))
              (outIdx (+ outLaneOff (* sample OUT_SAMPLE_STRIDE)))
              (maxF 3.402823466e+38f))
          (when-const (== IS_COMPLEX 0)
            (let ((v (load in inIdx))
                  (res 0.0f))
              (if useSplit
                (set! res (/ (* v startC.im) invG))
                (let ((av (abs v))
                      (lim (/ maxF gain)))
                  (if (> av lim)
                    (set! res (select (< v 0.0f) (- maxF) maxF))
                    (set! res (min maxF (max (- maxF) (* v gain)))))))
              (store out outIdx res)))
          (when-const (== IS_COMPLEX 1)
            (let ((v (load in inIdx))
                  (rr 0.0f)
                  (ri 0.0f))
              (if useSplit
                (let ()
                  (set! rr (/ (* v.re startC.im) invG))
                  (set! ri (/ (* v.im startC.im) invG)))
                (let ((ax (abs v.re))
                      (ay (abs v.im))
                      (mx (max ax ay))
                      (mn (min ax ay))
                      (pre (select (> mx 1.0e18f) 1.0e-20f 1.0f))
                      (sMx (* mx pre))
                      (sMn (* mn pre))
                      (sMag 0.0f))
                  (when (> sMx 0.0f)
                    (let ((t (/ sMn sMx)))
                      (set! sMag (* sMx (sqrt (+ 1.0f (* t t)))))))
                  (let ((safeLim 3.40282326e+38f)
                        (sLim (* (/ safeLim gain) pre)))
                    (if (> sMag sLim)
                      (let ((scale (/ safeLim sMag)))
                        (set! rr (min maxF (max (- maxF) (* (* v.re pre) scale))))
                        (set! ri (min maxF (max (- maxF) (* (* v.im pre) scale)))))
                      (let ()
                        (set! rr (min maxF (max (- maxF) (* v.re gain))))
                        (set! ri (min maxF (max (- maxF) (* v.im gain)))))))))
              (store out outIdx (cf32 rr ri)))))))))
)samurai";

struct TileRmsScalars {
    U64 offsetIn;
    U64 tileSize;
    U64 tileCount;
    F32 reference;
    F32 epsilon;
    F32 minGain;
    F32 maxGain;
};

struct SmoothScalars {
    U64 tileCount;
    F32 minGain;
    F32 maxGain;
    F32 maxGainChange;
    U32 pad;
};

struct ApplyScalars {
    U64 offsetIn;
    U64 tileSize;
    U64 tileCount;
};

}  // namespace

template<DeviceType D>
struct AgcImplSamurai : public AgcImpl,
                        public SamuraiRuntimeContext<D>,
                        public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result reconfigure() final;
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    Result ensureGainBuffers(U64 neededTiles);

    bool kernelsCreated = false;
    U64 sampleCount = 0;
    U64 gainCapacity = 0;
    Tensor rawGains;
    Tensor smoothGains;
    Samurai::SpecMap tileRmsSpecs;
    Samurai::SpecMap smoothSpecs;
    Samurai::SpecMap applySpecs;
};

template<DeviceType D>
Result AgcImplSamurai<D>::validate() {
    JST_CHECK(AgcImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_AGC_SAMURAI] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const U64 blockCount = inputTensor.size() / kThreadsPerBlock +
                           (inputTensor.size() % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_AGC_SAMURAI] Signal size exceeds device grid limit.");
        return Result::ERROR;
    }

    if (validatedSignalAxes.sample) {
        const U64 samples = inputTensor.shape(*validatedSignalAxes.sample);
        const U64 tiles = (inputTensor.size() / samples) * (1 + (samples - 1) / candidate()->tileSize);
        if (tiles > this->maxGridSize().x) {
            JST_ERROR("[MODULE_AGC_SAMURAI] Tile count exceeds device grid limit.");
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result AgcImplSamurai<D>::ensureGainBuffers(const U64 neededTiles) {
    if (neededTiles <= gainCapacity) {
        return Result::SUCCESS;
    }
    JST_CHECK(rawGains.create(input.device(), DataType::CF32, {neededTiles}));
    JST_CHECK(smoothGains.create(input.device(), DataType::CF32, {neededTiles}));
    gainCapacity = neededTiles;

    return Result::SUCCESS;
}

template<DeviceType D>
Result AgcImplSamurai<D>::create() {
    JST_CHECK(AgcImpl::create());

    sampleCount = input.shape(sampleAxis);
    const U64 tileCount = 1 + (sampleCount - 1) / tileSize;
    gainCapacity = 0;
    JST_CHECK(ensureGainBuffers(laneCount * tileCount));

    std::vector<U64> laneShape;
    std::vector<U64> inLaneStrides;
    std::vector<U64> outLaneStrides;
    for (Index axis = 0; axis < input.rank(); ++axis) {
        if (axis == sampleAxis) {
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

    tileRmsSpecs = {
        {"LANE_COUNT", laneCount},
        {"SAMPLE_COUNT", sampleCount},
        {"LANE_RANK", laneRank},
        {"IN_SAMPLE_STRIDE", input.stride(sampleAxis)},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"LANE_SHAPE", laneShape},
        {"IN_LANE_STRIDES", inLaneStrides},
    };

    smoothSpecs = {
        {"LANE_COUNT", laneCount},
    };

    applySpecs = {
        {"TOTAL_N", output.size()},
        {"SAMPLE_COUNT", sampleCount},
        {"LANE_RANK", laneRank},
        {"IN_SAMPLE_STRIDE", input.stride(sampleAxis)},
        {"OUT_SAMPLE_STRIDE", output.stride(sampleAxis)},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"LANE_SHAPE", std::move(laneShape)},
        {"IN_LANE_STRIDES", std::move(inLaneStrides)},
        {"OUT_LANE_STRIDES", std::move(outLaneStrides)},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result AgcImplSamurai<D>::reconfigure() {
    JST_CHECK(AgcImpl::reconfigure());
    if (sampleCount > 0) {
        const U64 tileCount = 1 + (sampleCount - 1) / tileSize;
        JST_CHECK(ensureGainBuffers(laneCount * tileCount));
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result AgcImplSamurai<D>::computeInitialize() {
    auto cleanup = [&]() {
        this->destroyKernel(kTileRmsKernelName);
        this->destroyKernel(kSmoothKernelName);
        this->destroyKernel(kApplyKernelName);
    };

    JST_CHECK(this->createKernel(kTileRmsKernelName, kTileRmsKernelSource, tileRmsSpecs));
    if (this->createKernel(kSmoothKernelName, kSmoothKernelSource, smoothSpecs) != Result::SUCCESS ||
                           this->createKernel(kApplyKernelName, kApplyKernelSource, applySpecs) != Result::SUCCESS) {
        cleanup();
        return Result::ERROR;
    }

    kernelsCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result AgcImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 totalN = output.size();
    if (totalN == 0) {
        return Result::SUCCESS;
    }

    const U64 tileCount = 1 + (sampleCount - 1) / tileSize;
    const U64 totalTiles = laneCount * tileCount;

    constexpr F64 maxF32 = static_cast<F64>(std::numeric_limits<F32>::max());
    const F32 fRef = static_cast<F32>(std::min(reference, maxF32));
    const F32 fEps = static_cast<F32>(std::min(epsilon, maxF32));
    const F32 fMinGain = static_cast<F32>(std::min(minGain, maxF32));
    const F32 fMaxGain = static_cast<F32>(maxGain);
    const F32 fMaxChange = static_cast<F32>(std::min(maxGainChange, maxF32));

    const TileRmsScalars rmsScalars{
        input.offset(),
        tileSize,
        tileCount,
        fRef,
        fEps,
        fMinGain,
        fMaxGain,
    };
    const Extent3D<U64> rmsGrid = {totalTiles, 1, 1};
    JST_CHECK(this->scheduleKernel(kTileRmsKernelName, handle, rmsGrid,
                                   {&input, &rawGains},
                                   &rmsScalars, sizeof(rmsScalars)));

    const SmoothScalars smoothScalars{
        tileCount,
        fMinGain,
        fMaxGain,
        fMaxChange,
        0u,
    };
    const Extent3D<U64> smoothGrid = {
        (laneCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    JST_CHECK(this->scheduleKernel(kSmoothKernelName, handle, smoothGrid,
                                   {&rawGains, &smoothGains},
                                   &smoothScalars, sizeof(smoothScalars)));

    const ApplyScalars applyScalars{
        input.offset(),
        tileSize,
        tileCount,
    };
    const Extent3D<U64> applyGrid = {
        (totalN + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kApplyKernelName, handle, applyGrid,
                                {&input, &smoothGains, &output},
                                &applyScalars, sizeof(applyScalars));
}

template<DeviceType D>
Result AgcImplSamurai<D>::computeDeinitialize() {
    if (kernelsCreated) {
        JST_CHECK(this->destroyKernel(kTileRmsKernelName));
        JST_CHECK(this->destroyKernel(kSmoothKernelName));
        JST_CHECK(this->destroyKernel(kApplyKernelName));
    }
    kernelsCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(AgcImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(AgcImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(AgcImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
