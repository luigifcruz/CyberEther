#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <limits>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kStatisticsKernelName = "soft_demapper_statistics_kernel";
constexpr const char* kLlrKernelName = "soft_demapper_llr_kernel";

constexpr const char* kStatisticsKernelSource = R"samurai(
(kernel soft_demapper_statistics_kernel
  (workgroup 256 1 1)
  (spec (POINT_COUNT U64) (HAS_RELIABILITY Bool) (FIXED_NOISE Bool) (IS_NUC256 Bool))
  (params
    (cells               (Buf CF32))
    (reliability         (Buf F32))
    (points              (Buf CF32))
    (meanReliabilityOut  (MutBuf F32))
    (noiseOut            (MutBuf F32))
    (batchCount          U32)
    (cellsPerBlock       U32)
    (reliabilityExponent F32)
    (noiseFactor         F32)
    (fixedNoise          F32)
    (cellsOffset         U32)
    (reliabilityOffset   U32))
  (shared sharedPoints (Array CF32 256))
  (shared sharedSums (Array F32 256))
  (let ((block (cast U32 wid.x))
        (tid (cast U32 lid.x)))
    (when (< block batchCount)
      (when (< (cast U64 tid) POINT_COUNT)
        (set! (at sharedPoints tid) (load points tid)))
      (barrier)

      (let ((meanReliability 1.0f))
        (when-const HAS_RELIABILITY
          (let ((base (* block cellsPerBlock))
                (chunks (/ (+ cellsPerBlock 255u32) 256u32))
                (sum 0.0f))
            (for (chunk 0u32 chunks)
              (let ((cell (+ tid (* chunk 256u32))))
                (when (< cell cellsPerBlock)
                  (+= sum (load reliability (+ reliabilityOffset (+ base cell)))))))
            (set! (at sharedSums tid) sum)
            (barrier)
            (unroll (step 0 8)
              (let ((stride (>> 128u32 (cast U32 step))))
                (when (< tid stride)
                  (set! (at sharedSums tid) (+ (at sharedSums tid) (at sharedSums (+ tid stride)))))
                (barrier)))
            (set! meanReliability (max (/ (at sharedSums 0u32) (cast F32 cellsPerBlock)) 1e-12f))
            (barrier)))
        (when (== tid 0u32)
          (store meanReliabilityOut block meanReliability))

        (when-const FIXED_NOISE
          (when (== tid 0u32)
            (store noiseOut block fixedNoise)))
        (when-const (== FIXED_NOISE 0)
          (let ((base (* block cellsPerBlock))
                (chunks (/ (+ cellsPerBlock 255u32) 256u32))
                (inverseMean (/ 1.0f meanReliability))
                (errorSum 0.0f))
            (for (chunk 0u32 chunks)
              (let ((cell (+ tid (* chunk 256u32))))
                (when (< cell cellsPerBlock)
                  (let ((value (load cells (+ cellsOffset (+ base cell))))
                        (weight 1.0f)
                        (nearest 1e30f))
                    (when-const HAS_RELIABILITY
                      (let ((relative (max (* (load reliability (+ reliabilityOffset (+ base cell))) inverseMean) 0.0f)))
                        (if (== reliabilityExponent 0.0f)
                            (set! weight 1.0f)
                            (if (> relative 0.0f)
                                (set! weight (exp2 (* 1.44269504f (min 80.0f (max -80.0f (* reliabilityExponent (* 0.69314718f (log2 (max relative 1e-30f)))))))))
                                (set! weight 0.0f)))))
                    (when-const IS_NUC256
                      (let ((x (abs value.re))
                            (y (abs value.im)))
                        (for (point 0u32 64u32)
                          (let ((reference (at sharedPoints point))
                                (dx (- x reference.re))
                                (dy (- y reference.im)))
                            (set! nearest (min nearest (+ (* dx dx) (* dy dy))))))))
                    (when-const (== IS_NUC256 0)
                      (for (point 0u32 (cast U32 POINT_COUNT))
                        (let ((reference (at sharedPoints point))
                              (dx (- value.re reference.re))
                              (dy (- value.im reference.im)))
                          (set! nearest (min nearest (+ (* dx dx) (* dy dy)))))))
                    (when (isfinite value.re)
                      (when (isfinite value.im)
                        (+= errorSum (* nearest weight))))))))
            (set! (at sharedSums tid) errorSum)
            (barrier)
            (unroll (step 0 8)
              (let ((stride (>> 128u32 (cast U32 step))))
                (when (< tid stride)
                  (set! (at sharedSums tid) (+ (at sharedSums tid) (at sharedSums (+ tid stride)))))
                (barrier)))
            (when (== tid 0u32)
              (let ((estimate (* noiseFactor (/ (at sharedSums 0u32) (cast F32 cellsPerBlock)))))
                (store noiseOut block (max estimate 1e-5f))))))))))
)samurai";

constexpr const char* kLlrKernelSource = R"samurai(
(kernel soft_demapper_llr_kernel
  (workgroup 256 1 1)
  (spec (POINT_COUNT U64) (BITS_PER_SYMBOL U64) (HAS_RELIABILITY Bool) (EXACT_LOG_MAP Bool) (IS_NUC256 Bool)
        (GROUPED_BITS Bool))
  (params
    (cells               (Buf CF32))
    (reliability         (Buf F32))
    (points              (Buf CF32))
    (meanReliability     (Buf F32))
    (noise               (Buf F32))
    (llrs                (MutBuf F32))
    (cellCount           U32)
    (cellsPerBlock       U32)
    (reliabilityExponent F32)
    (llrClip             F32)
    (cellsOffset         U32)
    (reliabilityOffset   U32))
  (shared sharedPoints (Array CF32 256))
  (let ((tid (cast U32 lid.x))
        (index (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< (cast U64 tid) POINT_COUNT)
      (set! (at sharedPoints tid) (load points tid)))
    (barrier)
    (when (< index cellCount)
      (let ((block (/ index cellsPerBlock))
            (value (load cells (+ cellsOffset index)))
            (weight 1.0f))
        (when-const HAS_RELIABILITY
          (let ((relative (max (/ (load reliability (+ reliabilityOffset index)) (load meanReliability block)) 0.0f)))
            (if (== reliabilityExponent 0.0f)
                (set! weight 1.0f)
                (if (> relative 0.0f)
                    (set! weight (exp2 (* 1.44269504f (min 80.0f (max -80.0f (* reliabilityExponent (* 0.69314718f (log2 (max relative 1e-30f)))))))))
                    (set! weight 0.0f)))))
        (when (not (and (isfinite value.re) (isfinite value.im)))
          (set! value (cf32 0.0f 0.0f))
          (set! weight 0.0f))
        (let ((inverseNoise (/ weight (load noise block)))
              (outputBase (* index (cast U32 BITS_PER_SYMBOL)))
              (bitStride 1u32))
          (when-const GROUPED_BITS
            (set! outputBase (+ (* block (* cellsPerBlock (cast U32 BITS_PER_SYMBOL))) (- index (* block cellsPerBlock))))
            (set! bitStride cellsPerBlock))
          (when-const (== EXACT_LOG_MAP 0)
            (when-const IS_NUC256
              (let ((x (abs value.re))
                    (y (abs value.im))
                    (bestSame 1e30f)
                    (bestFlipX 1e30f)
                    (bestFlipY 1e30f)
                    (zero0 1e30f) (one0 1e30f)
                    (zero1 1e30f) (one1 1e30f)
                    (zero2 1e30f) (one2 1e30f)
                    (zero3 1e30f) (one3 1e30f)
                    (zero4 1e30f) (one4 1e30f)
                    (zero5 1e30f) (one5 1e30f))
                (for (point 0u32 64u32)
                  (let ((reference (at sharedPoints point))
                        (dxSame (- x reference.re))
                        (dySame (- y reference.im))
                        (dxFlip (+ x reference.re))
                        (dyFlip (+ y reference.im))
                        (distance (+ (* dxSame dxSame) (* dySame dySame)))
                        (distanceFlipX (+ (* dxFlip dxFlip) (* dySame dySame)))
                        (distanceFlipY (+ (* dxSame dxSame) (* dyFlip dyFlip))))
                    (set! bestSame (min bestSame distance))
                    (set! bestFlipX (min bestFlipX distanceFlipX))
                    (set! bestFlipY (min bestFlipY distanceFlipY))
                    (if (!= (& point 32u32) 0u32) (set! one0 (min one0 distance)) (set! zero0 (min zero0 distance)))
                    (if (!= (& point 16u32) 0u32) (set! one1 (min one1 distance)) (set! zero1 (min zero1 distance)))
                    (if (!= (& point  8u32) 0u32) (set! one2 (min one2 distance)) (set! zero2 (min zero2 distance)))
                    (if (!= (& point  4u32) 0u32) (set! one3 (min one3 distance)) (set! zero3 (min zero3 distance)))
                    (if (!= (& point  2u32) 0u32) (set! one4 (min one4 distance)) (set! zero4 (min zero4 distance)))
                    (if (!= (& point  1u32) 0u32) (set! one5 (min one5 distance)) (set! zero5 (min zero5 distance)))))
                (let ((imagBit (- bestFlipY bestSame))
                      (realBit (- bestFlipX bestSame)))
                  (when (< value.im 0.0f) (set! imagBit (- bestSame bestFlipY)))
                  (when (< value.re 0.0f) (set! realBit (- bestSame bestFlipX)))
                  (store llrs (+ outputBase (* 0u32 bitStride)) (min llrClip (max (- 0.0f llrClip) (* imagBit inverseNoise))))
                  (store llrs (+ outputBase (* 1u32 bitStride)) (min llrClip (max (- 0.0f llrClip) (* realBit inverseNoise))))
                  (store llrs (+ outputBase (* 2u32 bitStride)) (min llrClip (max (- 0.0f llrClip) (* (- one0 zero0) inverseNoise))))
                  (store llrs (+ outputBase (* 3u32 bitStride)) (min llrClip (max (- 0.0f llrClip) (* (- one1 zero1) inverseNoise))))
                  (store llrs (+ outputBase (* 4u32 bitStride)) (min llrClip (max (- 0.0f llrClip) (* (- one2 zero2) inverseNoise))))
                  (store llrs (+ outputBase (* 5u32 bitStride)) (min llrClip (max (- 0.0f llrClip) (* (- one3 zero3) inverseNoise))))
                  (store llrs (+ outputBase (* 6u32 bitStride)) (min llrClip (max (- 0.0f llrClip) (* (- one4 zero4) inverseNoise))))
                  (store llrs (+ outputBase (* 7u32 bitStride)) (min llrClip (max (- 0.0f llrClip) (* (- one5 zero5) inverseNoise)))))))
            (when-const (== IS_NUC256 0)
              (unroll (bit 0 BITS_PER_SYMBOL)
                (let ((mask (cast U32 (<< 1 (- (- BITS_PER_SYMBOL 1) bit))))
                      (nearestZero 1e30f)
                      (nearestOne 1e30f))
                  (for (point 0u32 (cast U32 POINT_COUNT))
                    (let ((reference (at sharedPoints point))
                          (dx (- value.re reference.re))
                          (dy (- value.im reference.im))
                          (distance (+ (* dx dx) (* dy dy))))
                      (if (!= (& point mask) 0u32)
                          (set! nearestOne (min nearestOne distance))
                          (set! nearestZero (min nearestZero distance)))))
                  (store llrs (+ outputBase (* (cast U32 bit) bitStride))
                         (min llrClip (max (- 0.0f llrClip) (* (- nearestOne nearestZero) inverseNoise))))))))
          (when-const EXACT_LOG_MAP
            (let ((maxMetric -1e30f))
              (for (point 0u32 (cast U32 POINT_COUNT))
                (let ((reference (at sharedPoints point))
                      (dx (- value.re reference.re))
                      (dy (- value.im reference.im)))
                  (set! maxMetric (max maxMetric (* (- 0.0f (+ (* dx dx) (* dy dy))) inverseNoise)))))
              (unroll (bit 0 BITS_PER_SYMBOL)
                (let ((mask (cast U32 (<< 1 (- (- BITS_PER_SYMBOL 1) bit))))
                      (sumZero 0.0f)
                      (sumOne 0.0f))
                  (for (point 0u32 (cast U32 POINT_COUNT))
                    (let ((reference (at sharedPoints point))
                          (dx (- value.re reference.re))
                          (dy (- value.im reference.im))
                          (delta (- (* (- 0.0f (+ (* dx dx) (* dy dy))) inverseNoise) maxMetric)))
                      (when (>= delta -60.0f)
                        (let ((probability (exp2 (* 1.44269504f (min 80.0f (max -80.0f delta))))))
                          (if (!= (& point mask) 0u32)
                              (+= sumOne probability)
                              (+= sumZero probability))))))
                  (let ((llr (- (* 0.69314718f (log2 (max sumZero 1e-30f)))
                                (* 0.69314718f (log2 (max sumOne 1e-30f))))))
                    (store llrs (+ outputBase (* (cast U32 bit) bitStride))
                           (min llrClip (max (- 0.0f llrClip) llr)))))))))))))
)samurai";

struct SoftDemapperStatisticsScalars {
    U32 batchCount;
    U32 cellsPerBlock;
    F32 reliabilityExponent;
    F32 noiseFactor;
    F32 fixedNoise;
    U32 cellsOffset;
    U32 reliabilityOffset;
};

struct SoftDemapperLlrScalars {
    U32 cellCount;
    U32 cellsPerBlock;
    F32 reliabilityExponent;
    F32 llrClip;
    U32 cellsOffset;
    U32 reliabilityOffset;
};

}  // namespace

template<DeviceType D>
struct SoftDemapperImplSamurai : public SoftDemapperImpl,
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
    bool statisticsKernelCreated = false;
    bool llrKernelCreated = false;
    Tensor constellationTensor;
    Tensor unusedReliability;
    Tensor meanReliabilityTensor;
    Tensor noiseTensor;
    Samurai::SpecMap statisticsSpecs;
    Samurai::SpecMap llrSpecs;
};

template<DeviceType D>
Result SoftDemapperImplSamurai<D>::validate() {
    JST_CHECK(SoftDemapperImpl::validate());

    if (!inputs().contains("cells")) {
        return Result::SUCCESS;
    }

    const Tensor& cellsTensor = inputs().at("cells").tensor;
    if (!cellsTensor.validShape() || cellsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (cellsTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER_SAMURAI] Unsupported 'cells' data type: {}.", cellsTensor.dtype());
        return Result::ERROR;
    }

    constexpr U64 kMaxIndex = std::numeric_limits<U32>::max();
    if (cellsTensor.offset() > kMaxIndex - cellsTensor.size()) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER_SAMURAI] Input 'cells' exceeds the 32-bit index range.");
        return Result::ERROR;
    }

    if (cellsTensor.size() * validatedBitsPerSymbol > kMaxIndex) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER_SAMURAI] Output exceeds the 32-bit index range.");
        return Result::ERROR;
    }

    if (inputs().contains("reliability")) {
        const Tensor& reliabilityTensor = inputs().at("reliability").tensor;
        if (reliabilityTensor.size() > 0 && reliabilityTensor.dtype() != DataType::F32) {
            JST_ERROR("[MODULE_SOFT_DEMAPPER_SAMURAI] Unsupported 'reliability' data type: {}.",
                      reliabilityTensor.dtype());
            return Result::ERROR;
        }
        if (reliabilityTensor.size() > 0 && reliabilityTensor.offset() > kMaxIndex - reliabilityTensor.size()) {
            JST_ERROR("[MODULE_SOFT_DEMAPPER_SAMURAI] Input 'reliability' exceeds the 32-bit index range.");
            return Result::ERROR;
        }
    }

    const U64 batches = cellsTensor.size() / cellsTensor.shape(cellsTensor.rank() - 1);
    const U64 llrBlocks = cellsTensor.size() / kThreadsPerBlock + (cellsTensor.size() % kThreadsPerBlock != 0);
    if (batches > this->maxGridSize().x || llrBlocks > this->maxGridSize().x) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER_SAMURAI] Input size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result SoftDemapperImplSamurai<D>::create() {
    JST_CHECK(SoftDemapperImpl::create());

    Buffer::Config constellationConfig{};
    constellationConfig.residency = Residency::Shared;
    JST_CHECK(constellationTensor.create(device(), DataType::CF32, constellationCpu.shape(), constellationConfig));
    JST_CHECK(constellationTensor.copyFrom(constellationCpu));

    if (!hasReliability) {
        JST_CHECK(unusedReliability.create(device(), DataType::F32, {1}));
    }
    JST_CHECK(meanReliabilityTensor.create(device(), DataType::F32, {batchCount}));
    JST_CHECK(noiseTensor.create(device(), DataType::F32, {batchCount}));

    statisticsSpecs = {
        {"POINT_COUNT", constellationCpu.size()},
        {"HAS_RELIABILITY", hasReliability},
        {"FIXED_NOISE", noiseVariance > 0.0f},
        {"IS_NUC256", nuc256},
    };
    llrSpecs = {
        {"POINT_COUNT", constellationCpu.size()},
        {"BITS_PER_SYMBOL", bitsPerSymbol},
        {"HAS_RELIABILITY", hasReliability},
        {"EXACT_LOG_MAP", exactLogMap},
        {"IS_NUC256", nuc256},
        {"GROUPED_BITS", groupedBits},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result SoftDemapperImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kStatisticsKernelName, kStatisticsKernelSource, statisticsSpecs));
    statisticsKernelCreated = true;

    const Result llrResult = this->createKernel(kLlrKernelName, kLlrKernelSource, llrSpecs);
    if (llrResult != Result::SUCCESS) {
        JST_CHECK(this->destroyKernel(kStatisticsKernelName));
        statisticsKernelCreated = false;
        return llrResult;
    }
    llrKernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result SoftDemapperImplSamurai<D>::computeSubmit(const Handle& handle) {
    const Tensor& reliabilityTensor = hasReliability ? reliability : unusedReliability;
    const U32 cellsOffset = static_cast<U32>(cells.offset());
    const U32 reliabilityOffset = hasReliability ? static_cast<U32>(reliability.offset()) : 0u;

    const SoftDemapperStatisticsScalars statisticsScalars{
        static_cast<U32>(batchCount),
        static_cast<U32>(cellsPerBlock),
        reliabilityExponent,
        noiseFactor,
        noiseVariance,
        cellsOffset,
        reliabilityOffset,
    };
    JST_CHECK(this->scheduleKernel(kStatisticsKernelName, handle, {batchCount, 1, 1},
                                   {&cells, &reliabilityTensor, &constellationTensor,
                                    &meanReliabilityTensor, &noiseTensor},
                                   &statisticsScalars, sizeof(statisticsScalars)));

    const SoftDemapperLlrScalars llrScalars{
        static_cast<U32>(cells.size()),
        static_cast<U32>(cellsPerBlock),
        reliabilityExponent,
        llrClip,
        cellsOffset,
        reliabilityOffset,
    };
    const Extent3D<U64> grid = {
        (cells.size() + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };

    return this->scheduleKernel(kLlrKernelName, handle, grid,
                                {&cells, &reliabilityTensor, &constellationTensor,
                                 &meanReliabilityTensor, &noiseTensor, &llrs},
                                &llrScalars, sizeof(llrScalars));
}

template<DeviceType D>
Result SoftDemapperImplSamurai<D>::computeDeinitialize() {
    if (llrKernelCreated) {
        JST_CHECK(this->destroyKernel(kLlrKernelName));
    }
    llrKernelCreated = false;

    if (statisticsKernelCreated) {
        JST_CHECK(this->destroyKernel(kStatisticsKernelName));
    }
    statisticsKernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(SoftDemapperImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(SoftDemapperImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(SoftDemapperImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
