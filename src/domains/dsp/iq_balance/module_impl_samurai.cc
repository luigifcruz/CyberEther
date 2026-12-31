#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kSamplesPerTile = 8 * kThreadsPerBlock;
constexpr U64 kMomentCount = 5;
constexpr U64 kGainCount = 3;
constexpr U64 kHistoryCount = 3;
constexpr const char* kReduceKernelName = "iq_balance_reduce_kernel";
constexpr const char* kApplyKernelName = "iq_balance_apply_kernel";

constexpr const char* kReduceKernelSource = R"samurai(
(kernel iq_balance_reduce_kernel
  (workgroup 256 1 1)
  (spec (SAMPLES U64) (TILES U64) (TILE_SIZE U64)
        (RANK U64) (LANE_SHAPE (Array U64)) (STRIDES (Array U64)) (SAMPLE_STRIDE U64)
        (THRESHOLD F64) (MAX_CIRCULARITY F64) (TINY_POWER F64) (HISTORY_LIMIT U64))
  (params
    (signal   (Buf CF32))
    (partials (MutBuf F64))
    (gains    (MutBuf F32))
    (history  (MutBuf F64))
    (offsetIn U64)
    (merge    U32)
    (firstRun U32))
  (shared sumsI (Array F64 256))
  (shared sumsQ (Array F64 256))
  (shared sumsII (Array F64 256))
  (shared sumsQQ (Array F64 256))
  (shared sumsIQ (Array F64 256))
  (let ((lane wid.y)
        (tid (cast U32 lid.x))
        (sumI 0.0) (sumQ 0.0) (ii 0.0) (qq 0.0) (iq 0.0))
    (if (== merge 0u32)
      (let ((base offsetIn)
            (remaining lane)
            (first (* wid.x TILE_SIZE)))
        (unroll (axis (- RANK 1) -1 -1)
          (let ((dim (at LANE_SHAPE axis)))
            (+= base (* (% remaining dim) (at STRIDES axis)))
            (set! remaining (/ remaining dim))))
        (let ((reference (load signal base)))
          (for (chunk 0 (/ TILE_SIZE 256))
            (let ((index (+ first (* chunk 256) lid.x)))
              (when (< index SAMPLES)
                (let ((value (load signal (+ base (* index SAMPLE_STRIDE))))
                      (i (- (cast F64 value.re) (cast F64 reference.re)))
                      (q (- (cast F64 value.im) (cast F64 reference.im))))
                  (+= sumI i)
                  (+= sumQ q)
                  (+= ii (* i i))
                  (+= qq (* q q))
                  (+= iq (* i q))))))))
      (for (chunk 0 (/ (+ TILES 255) 256))
        (let ((tile (+ (* chunk 256) lid.x)))
          (when (< tile TILES)
            (let ((base (* (+ (* lane TILES) tile) 5)))
              (+= sumI (load partials base))
              (+= sumQ (load partials (+ base 1)))
              (+= ii (load partials (+ base 2)))
              (+= qq (load partials (+ base 3)))
              (+= iq (load partials (+ base 4))))))))
    (set! (at sumsI tid) sumI)
    (set! (at sumsQ tid) sumQ)
    (set! (at sumsII tid) ii)
    (set! (at sumsQQ tid) qq)
    (set! (at sumsIQ tid) iq)
    (barrier)
    (unroll (step 0 8)
      (let ((stride (>> 128u32 (cast U32 step)))
            (other (+ tid stride)))
        (when (< tid stride)
          (set! (at sumsI tid) (+ (at sumsI tid) (at sumsI other)))
          (set! (at sumsQ tid) (+ (at sumsQ tid) (at sumsQ other)))
          (set! (at sumsII tid) (+ (at sumsII tid) (at sumsII other)))
          (set! (at sumsQQ tid) (+ (at sumsQQ tid) (at sumsQQ other)))
          (set! (at sumsIQ tid) (+ (at sumsIQ tid) (at sumsIQ other))))
        (barrier)))
    (when (== tid 0u32)
      (if (and (== merge 0u32) (> TILES 1))
        (let ((base (* (+ (* lane TILES) wid.x) 5)))
          (store partials base (at sumsI 0u32))
          (store partials (+ base 1) (at sumsQ 0u32))
          (store partials (+ base 2) (at sumsII 0u32))
          (store partials (+ base 3) (at sumsQQ 0u32))
          (store partials (+ base 4) (at sumsIQ 0u32)))
        (let ((n (cast F64 SAMPLES))
              (i (at sumsI 0u32))
              (q (at sumsQ 0u32))
              (centeredII (- (at sumsII 0u32) (/ (* i i) n)))
              (centeredQQ (- (at sumsQQ 0u32) (/ (* q q) n)))
              (centeredIQ (- (at sumsIQ 0u32) (/ (* i q) n)))
              (power (+ centeredII centeredQQ))
              (real (- centeredII centeredQQ))
              (imag (* 2.0 centeredIQ))
              (c (/ (sqrt (+ (* real real) (* imag imag))) (max power TINY_POWER)))
              (threshold THRESHOLD)
              (base (* lane 3))
              (iGain 0.0f) (qGain 0.0f) (crossGain 0.0f))
          (when-const (> HISTORY_LIMIT 1)
            (let ((meanReal 0.0) (meanImag 0.0) (weight 0.0))
              (when (and (> power TINY_POWER) (and (> c 0.0) (<= c THRESHOLD)))
                (let ((currentReal (/ real power)) (currentImag (/ imag power)))
                  (when (== firstRun 0u32)
                    (let ((previousReal (load history base))
                          (previousImag (load history (+ base 1))))
                      (when (> (+ (* currentReal previousReal) (* currentImag previousImag)) 0.0)
                        (set! meanReal previousReal)
                        (set! meanImag previousImag)
                        (set! weight (load history (+ base 2))))))
                  (set! weight (min (+ weight 1.0) (cast F64 HISTORY_LIMIT)))
                  (+= meanReal (/ (- currentReal meanReal) weight))
                  (+= meanImag (/ (- currentImag meanImag) weight))
                  (let ((dr (- currentReal meanReal)) (di (- currentImag meanImag))
                        (original (+ (* currentReal currentReal) (* currentImag currentImag))))
                    (when (and (> weight 1.0) (< (+ (* dr dr) (* di di)) original))
                      (set! real meanReal)
                      (set! imag meanImag)
                      (set! power 1.0)
                      (set! c (sqrt (+ (* meanReal meanReal) (* meanImag meanImag))))
                      (set! threshold (/ THRESHOLD (sqrt weight)))))))
              (store history base meanReal)
              (store history (+ base 1) meanImag)
              (store history (+ base 2) weight)))
          (when (and (> power TINY_POWER) (and (> c threshold) (< c MAX_CIRCULARITY)))
            (let ((denominator (* power (+ 1.0 (sqrt (- 1.0 (* c c))))))
                  (a (/ real denominator))
                  (b (/ imag denominator))
                  (scale (/ 1.0 (- 1.0 (+ (* a a) (* b b))))))
              (set! iGain (cast F32 (* (- 1.0 a) scale)))
              (set! qGain (cast F32 (* (+ 1.0 a) scale)))
              (set! crossGain (cast F32 (* (- b) scale)))))
          (store gains base iGain)
          (store gains (+ base 1) qGain)
          (store gains (+ base 2) crossGain))))))
)samurai";

constexpr const char* kApplyKernelSource = R"samurai(
(kernel iq_balance_apply_kernel
  (workgroup 256 1 1)
  (spec (SAMPLES U64) (RANK U64) (LANE_SHAPE (Array U64))
        (STRIDES (Array U64)) (SAMPLE_STRIDE U64)
        (OUT_STRIDES (Array U64)) (OUT_SAMPLE_STRIDE U64) (HAS_ESTIMATE Bool))
  (params
    (signal   (Buf CF32))
    (gains    (Buf F32))
    (output   (MutBuf CF32))
    (offsetIn U64))
  (let ((lane wid.y)
        (sample gid.x))
    (when (< sample SAMPLES)
      (let ((remaining lane)
            (source (+ offsetIn (* sample SAMPLE_STRIDE)))
            (destination (* sample OUT_SAMPLE_STRIDE)))
        (unroll (axis (- RANK 1) -1 -1)
          (let ((dim (at LANE_SHAPE axis))
                (coord (% remaining dim)))
            (+= source (* coord (at STRIDES axis)))
            (+= destination (* coord (at OUT_STRIDES axis)))
            (set! remaining (/ remaining dim))))
        (let ((value (load signal source))
              (result value))
          (when-const HAS_ESTIMATE
            (let ((base (* lane 3))
                  (iGain (load gains base)))
              (when (!= iGain 0.0f)
                (let ((qGain (load gains (+ base 1)))
                      (crossGain (load gains (+ base 2))))
                  (set! result (cf32 (+ (* iGain value.re) (* crossGain value.im))
                                     (+ (* qGain value.im) (* crossGain value.re))))))))
          (store output destination result))))))
)samurai";

struct ReduceScalars {
    U64 offsetIn;
    U32 merge;
    U32 firstRun;
};

}  // namespace

template<DeviceType D>
struct IqBalanceImplSamurai : public IqBalanceImpl,
                              public SamuraiRuntimeContext<D>,
                              public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    void computePlan(Samurai::Plan& plan) const override;
    void computeCommit() override;
    Result computeDeinitialize() override;

 private:
    bool kernelsCreated = false;
    bool firstRun = true;
    U64 tileCount = 0;
    Tensor partials;
    Tensor gains;
    Tensor history;
    Samurai::SpecMap reduceSpecs;
    Samurai::SpecMap applySpecs;
};

template<DeviceType D>
Result IqBalanceImplSamurai<D>::validate() {
    JST_CHECK(IqBalanceImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }
    if (inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Unsupported 'signal' data type: {}.", inputTensor.dtype());
        return Result::ERROR;
    }
    if (!this->supportsInt64()) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Signal indexing requires 64-bit integer support on '{}'.", D);
        return Result::ERROR;
    }
    if (!this->supportsFloat64()) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Moment estimation requires FP64 support on '{}'.", D);
        return Result::ERROR;
    }
    if (this->maxWorkgroupSize() < kThreadsPerBlock) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Reduction requires {} threads per workgroup.", kThreadsPerBlock);
        return Result::ERROR;
    }
    constexpr U64 kSharedBytes = kThreadsPerBlock * kMomentCount * sizeof(F64);
    if (this->maxSharedMemoryBytes() < kSharedBytes) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Reduction requires {} bytes of shared memory.", kSharedBytes);
        return Result::ERROR;
    }

    const U64 samples = inputTensor.shape(validatedSampleAxis);
    const U64 lanes = inputTensor.size() / samples;
    const auto grid = this->maxGridSize();
    const U64 blocks = 1 + (samples - 1) / kThreadsPerBlock;
    if (blocks > grid.x) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Workgroups per lane ({}) exceed the device grid width ({}).",
                  blocks,
                  grid.x);
        return Result::ERROR;
    }
    if (lanes > grid.y) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Lane count ({}) exceeds the device grid height ({}).",
                  lanes,
                  grid.y);
        return Result::ERROR;
    }

    const U64 range = this->maxStorageBufferRange();
    if (inputTensor.sizeBytes() > range) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Input size ({} bytes) exceeds the storage buffer limit ({} bytes).",
                  inputTensor.sizeBytes(),
                  range);
        return Result::ERROR;
    }
    if (inputTensor.buffer().sizeBytes() > range) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Input backing buffer size ({} bytes) exceeds the storage buffer limit ({} bytes).",
                  inputTensor.buffer().sizeBytes(),
                  range);
        return Result::ERROR;
    }

    const U64 tiles = 1 + (samples - 1) / kSamplesPerTile;
    if (lanes * tiles > range / (kMomentCount * sizeof(F64))) {
        JST_ERROR("[MODULE_IQ_BALANCE_SAMURAI] Partial moments exceed the storage buffer limit of {} bytes.", range);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result IqBalanceImplSamurai<D>::create() {
    JST_CHECK(IqBalanceImpl::create());

    firstRun = true;
    tileCount = 1 + (sampleCount - 1) / kSamplesPerTile;
    JST_CHECK(partials.create(input.device(), DataType::F64, {laneCount, tileCount, kMomentCount}));
    JST_CHECK(gains.create(input.device(), DataType::F32, {laneCount, kGainCount}));
    JST_CHECK(history.create(input.device(), DataType::F64, {laneCount, kHistoryCount}));

    std::vector<U64> laneShape(input.shape().begin(), input.shape().end());
    laneShape[sampleAxis] = 1;
    reduceSpecs = {
        {"SAMPLES", sampleCount},
        {"RANK", static_cast<U64>(input.rank())},
        {"LANE_SHAPE", laneShape},
        {"STRIDES", std::vector<U64>(input.stride().begin(), input.stride().end())},
        {"SAMPLE_STRIDE", input.stride(sampleAxis)},
    };
    applySpecs = reduceSpecs;
    applySpecs["OUT_STRIDES"] = std::vector<U64>(output.stride().begin(), output.stride().end());
    applySpecs["OUT_SAMPLE_STRIDE"] = output.stride(sampleAxis);
    applySpecs["HAS_ESTIMATE"] = detectionThreshold < kMaximumCircularity;
    reduceSpecs["TILES"] = tileCount;
    reduceSpecs["TILE_SIZE"] = kSamplesPerTile;
    reduceSpecs["THRESHOLD"] = detectionThreshold;
    reduceSpecs["MAX_CIRCULARITY"] = kMaximumCircularity;
    reduceSpecs["TINY_POWER"] = kTinyPower;
    reduceSpecs["HISTORY_LIMIT"] = historyLimit;

    return Result::SUCCESS;
}

template<DeviceType D>
Result IqBalanceImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kReduceKernelName, kReduceKernelSource, reduceSpecs));
    if (this->createKernel(kApplyKernelName, kApplyKernelSource, applySpecs) != Result::SUCCESS) {
        JST_CHECK(this->destroyKernel(kReduceKernelName));
        return Result::ERROR;
    }
    kernelsCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
void IqBalanceImplSamurai<D>::computePlan(Samurai::Plan& plan) const {
    if (detectionThreshold < kMaximumCircularity) {
        plan.dispatch(kReduceKernelName,
                      {tileCount, laneCount, 1},
                      {&input, &partials, &gains, &history},
                      ReduceScalars{input.offset(), 0u, firstRun ? 1u : 0u});
        plan.barrier();
        if (tileCount > 1) {
            plan.dispatch(kReduceKernelName,
                          {1, laneCount, 1},
                          {&input, &partials, &gains, &history},
                          ReduceScalars{input.offset(), 1u, firstRun ? 1u : 0u});
            plan.barrier();
        }
    }
    plan.dispatch(kApplyKernelName,
                  {1 + (sampleCount - 1) / kThreadsPerBlock, laneCount, 1},
                  {&input, &gains, &output},
                  input.offset());
}

template<DeviceType D>
void IqBalanceImplSamurai<D>::computeCommit() {
    firstRun = false;
}

template<DeviceType D>
Result IqBalanceImplSamurai<D>::computeDeinitialize() {
    if (kernelsCreated) {
        JST_CHECK(this->destroyKernel(kReduceKernelName));
        JST_CHECK(this->destroyKernel(kApplyKernelName));
    }
    kernelsCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(IqBalanceImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(IqBalanceImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(IqBalanceImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
