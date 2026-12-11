#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaximumFitPoints = 1024;
constexpr U64 kMaxIndex = std::numeric_limits<U32>::max();
constexpr U32 kNoCarrier = std::numeric_limits<U32>::max();

constexpr const char* kReferenceKernelName = "atsc3_channel_estimator_reference_kernel";
constexpr const char* kFitKernelName = "atsc3_channel_estimator_fit_kernel";
constexpr const char* kAverageKernelName = "atsc3_channel_estimator_average_kernel";
constexpr const char* kInterpolateKernelName = "atsc3_channel_estimator_interpolate_kernel";
constexpr const char* kDelayKernelName = "atsc3_channel_estimator_delay_kernel";
constexpr const char* kChannelKernelName = "atsc3_channel_estimator_channel_kernel";

constexpr const char* kReferenceKernelSource = R"samurai(
(kernel atsc3_channel_estimator_reference_kernel
  (workgroup 256 1 1)
  (params
    (spectra         (Buf CF32))
    (pilotCarriers   (Buf U32))
    (pilotRows       (Buf U32))
    (pilotValues     (Buf F32))
    (referenceTable  (Buf U32))
    (referenceAlpha  (Buf F32))
    (reference       (MutBuf CF32))
    (carrierCount    U32)
    (spectraOffset   U32)
    (fftSize         U32)
    (activeStart     U32))
  (let ((carrier (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< carrier carrierCount)
      (let ((left (load referenceTable (* carrier 2u32)))
            (right (load referenceTable (+ (* carrier 2u32) 1u32))))
        (if (== left 4294967295u32)
          (store reference carrier (cf32 0.0f 0.0f))
          (let ((leftBin (load spectra (+ spectraOffset (+ (* (load pilotRows left) fftSize)
                                                           (+ activeStart (load pilotCarriers left))))))
                (rightBin (load spectra (+ spectraOffset (+ (* (load pilotRows right) fftSize)
                                                            (+ activeStart (load pilotCarriers right))))))
                (leftValue (load pilotValues left))
                (rightValue (load pilotValues right))
                (alpha (load referenceAlpha carrier))
                (leftRe (/ leftBin.re leftValue))
                (leftIm (/ leftBin.im leftValue))
                (rightRe (/ rightBin.re rightValue))
                (rightIm (/ rightBin.im rightValue)))
            (store reference carrier (cf32 (+ leftRe (* alpha (- rightRe leftRe)))
                                           (+ leftIm (* alpha (- rightIm leftIm)))))))))))
)samurai";

constexpr const char* kFitKernelSource = R"samurai(
(fn phase-of ((y F32) (x F32)) F32
  (let ((ax (abs x))
        (ay (abs y))
        (big (max ax ay))
        (small (min ax ay))
        (ratio (select (> big 0.0f) (/ small big) 0.0f))
        (folded (> ratio 0.41421356f))
        (reduced (select folded (/ (- ratio 1.0f) (+ ratio 1.0f)) ratio))
        (z (* reduced reduced))
        (angle (+ (select folded 0.78539816f 0.0f)
                  (+ reduced (* (* reduced z)
                                (+ (* (+ (* (+ (* 0.0805374449538f z) -0.138776856032f) z) 0.199777106478f) z)
                                   -0.333329491539f)))))
        (octant (select (> ay ax) (- 1.5707963268f angle) angle))
        (half (select (< x 0.0f) (- 3.1415926536f octant) octant)))
    (select (< y 0.0f) (- 0.0f half) half)))

(kernel atsc3_channel_estimator_fit_kernel
  (workgroup 256 1 1)
  (params
    (spectra             (Buf CF32))
    (pilotCarriers       (Buf U32))
    (pilotValues         (Buf F32))
    (pilotAmplitudes     (Buf F32))
    (fitOffsets          (Buf U32))
    (fitPilots           (Buf U32))
    (reference           (Buf CF32))
    (corrections         (MutBuf F32))
    (spectraOffset       U32)
    (fftSize             U32)
    (activeStart         U32)
    (carrierCount        U32)
    (minimumPoints       U32)
    (minimumResponse     F32)
    (minimumWeight       F32)
    (minimumResidual     F32)
    (deviationScale      F32)
    (minimumDeviation    F32)
    (huberThreshold      F32))
  (shared phases (Array F32 1024))
  (shared positions (Array F32 1024))
  (shared weights (Array F32 1024))
  (shared magnitudes (Array F32 1024))
  (shared residuals (Array F32 1024))
  (shared deviations (Array F32 1024))
  (shared state (Array F32 4))
  (shared pointCount (Array U32 1))
  (let ((row (cast U32 wid.x))
        (tid (cast U32 lid.x))
        (center (cast F32 (/ (- carrierCount 1u32) 2u32)))
        (width (cast F32 carrierCount))
        (twoPi 6.2831853072f)
        (pi 3.1415926536f))
    (when (== tid 0u32)
      (let ((count 0u32))
        (for (entry (load fitOffsets row) (load fitOffsets (+ row 1u32)))
          (let ((pilot (load fitPilots entry))
                (carrier (load pilotCarriers pilot))
                (bin (load spectra (+ spectraOffset (+ (* row fftSize) (+ activeStart carrier)))))
                (value (load pilotValues pilot))
                (estimateRe (/ bin.re value))
                (estimateIm (/ bin.im value))
                (response (load reference carrier))
                (responsePower (+ (* response.re response.re) (* response.im response.im)))
                (responseMagnitude (sqrt responsePower)))
            (when (>= responseMagnitude minimumResponse)
              (let ((ratioRe (/ (+ (* estimateRe response.re) (* estimateIm response.im)) responsePower))
                    (ratioIm (/ (- (* estimateIm response.re) (* estimateRe response.im)) responsePower)))
                (set! (at phases count) (phase-of ratioIm ratioRe))
                (set! (at magnitudes count) (sqrt (+ (* ratioRe ratioRe) (* ratioIm ratioIm))))
                (set! (at weights count) (* (load pilotAmplitudes pilot) responseMagnitude))
                (set! (at positions count) (/ (- (cast F32 carrier) center) width))
                (+= count 1u32)))))
        (set! (at pointCount 0u32) count)))
    (barrier)
    (let ((count (at pointCount 0u32))
          (active (>= (at pointCount 0u32) minimumPoints))
          (chunks (/ (+ (at pointCount 0u32) 255u32) 256u32)))
      (when (and active (== tid 0u32))
        (let ((turns 0.0f))
          (set! (at residuals 0u32) (at phases 0u32))
          (for (index 1u32 count)
            (let ((step (- (at phases index) (at phases (- index 1u32)))))
              (if (> step pi)
                (set! turns (- turns twoPi))
                (when (< step (- 0.0f pi))
                  (set! turns (+ turns twoPi))))
              (set! (at residuals index) (+ (at phases index) turns)))))
        (let ((total 0.0f)
              (meanPosition 0.0f)
              (meanValue 0.0f)
              (variance 0.0f)
              (covariance 0.0f))
          (for (index 0u32 count)
            (let ((weight (* (at weights index) (at weights index))))
              (+= total weight)
              (+= meanPosition (* weight (at positions index)))
              (+= meanValue (* weight (at residuals index)))))
          (set! meanPosition (/ meanPosition (max total minimumWeight)))
          (set! meanValue (/ meanValue (max total minimumWeight)))
          (for (index 0u32 count)
            (let ((weight (* (at weights index) (at weights index)))
                  (offset (- (at positions index) meanPosition)))
              (+= variance (* weight (* offset offset)))
              (+= covariance (* weight (* offset (- (at residuals index) meanValue))))))
          (let ((slope (/ covariance (max variance minimumWeight))))
            (set! (at state 0u32) (- meanValue (* slope meanPosition)))
            (set! (at state 1u32) slope))))
      (barrier)
      (unroll (iteration 0 3)
        (when active
          (for (chunk 0u32 chunks)
            (let ((index (+ tid (* chunk 256u32))))
              (when (< index count)
                (let ((offset (- (at phases index) (+ (at state 0u32) (* (at state 1u32) (at positions index)))))
                      (residual (- offset (* twoPi (rint (/ offset twoPi))))))
                  (set! (at residuals index) residual)
                  (set! (at deviations index) (abs residual)))))))
        (barrier)
        (when active
          (for (chunk 0u32 chunks)
            (let ((index (+ tid (* chunk 256u32))))
              (when (< index count)
                (let ((value (at deviations index))
                      (below 0u32))
                  (for (other 0u32 count)
                    (let ((candidate (at deviations other)))
                      (when (or (< candidate value) (and (== candidate value) (< other index)))
                        (+= below 1u32))))
                  (when (== below (/ count 2u32))
                    (set! (at state 2u32) value)))))))
        (barrier)
        (when (and active (== tid 0u32))
          (let ((scale (max (* deviationScale (at state 2u32)) minimumDeviation))
                (total 0.0f)
                (meanPosition 0.0f)
                (meanValue 0.0f)
                (variance 0.0f)
                (covariance 0.0f))
            (for (index 0u32 count)
              (let ((huber (min 1.0f (/ (* huberThreshold scale) (max (abs (at residuals index)) minimumResidual))))
                    (weight (* (* (at weights index) (at weights index)) huber)))
                (set! (at deviations index) weight)
                (+= total weight)
                (+= meanPosition (* weight (at positions index)))
                (+= meanValue (* weight (at residuals index)))))
            (set! meanPosition (/ meanPosition (max total minimumWeight)))
            (set! meanValue (/ meanValue (max total minimumWeight)))
            (for (index 0u32 count)
              (let ((weight (at deviations index))
                    (offset (- (at positions index) meanPosition)))
                (+= variance (* weight (* offset offset)))
                (+= covariance (* weight (* offset (- (at residuals index) meanValue))))))
            (let ((slope (/ covariance (max variance minimumWeight))))
              (set! (at state 0u32) (+ (at state 0u32) (- meanValue (* slope meanPosition))))
              (set! (at state 1u32) (+ (at state 1u32) slope)))))
        (barrier))
      (when active
        (for (chunk 0u32 chunks)
          (let ((index (+ tid (* chunk 256u32))))
            (when (< index count)
              (let ((value (at magnitudes index))
                    (below 0u32))
                (for (other 0u32 count)
                  (let ((candidate (at magnitudes other)))
                    (when (or (< candidate value) (and (== candidate value) (< other index)))
                      (+= below 1u32))))
                (when (== below (/ count 2u32))
                  (set! (at state 3u32) value)))))))
      (barrier)
      (when (== tid 0u32)
        (let ((base (* row 4u32)))
          (if active
            (let ()
              (store corrections base (max (at state 3u32) minimumResponse))
              (store corrections (+ base 1u32) (at state 0u32))
              (store corrections (+ base 2u32) (at state 1u32)))
            (let ()
              (store corrections base 1.0f)
              (store corrections (+ base 1u32) 0.0f)
              (store corrections (+ base 2u32) 0.0f)))
          (store corrections (+ base 3u32) 1.0f))))))
)samurai";

constexpr const char* kAverageKernelSource = R"samurai(
(kernel atsc3_channel_estimator_average_kernel
  (workgroup 256 1 1)
  (params
    (spectra            (Buf CF32))
    (pilotCarriers      (Buf U32))
    (pilotRows          (Buf U32))
    (pilotValues        (Buf F32))
    (observationOffsets (Buf U32))
    (observationPilots  (Buf U32))
    (corrections        (Buf F32))
    (average            (MutBuf CF32))
    (carrierCount       U32)
    (spectraOffset      U32)
    (fftSize            U32)
    (activeStart        U32)
    (corrected          U32))
  (let ((carrier (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< carrier carrierCount)
      (let ((first (load observationOffsets carrier))
            (last (load observationOffsets (+ carrier 1u32)))
            (position (/ (- (cast F32 carrier) (cast F32 (/ (- carrierCount 1u32) 2u32))) (cast F32 carrierCount)))
            (sumRe 0.0f)
            (sumIm 0.0f))
        (for (entry first last)
          (let ((pilot (load observationPilots entry))
                (row (load pilotRows pilot))
                (bin (load spectra (+ spectraOffset (+ (* row fftSize) (+ activeStart carrier)))))
                (value (load pilotValues pilot))
                (estimateRe (/ bin.re value))
                (estimateIm (/ bin.im value)))
            (if (== corrected 1u32)
              (let ((amplitude (load corrections (* row 4u32)))
                    (phase (+ (load corrections (+ (* row 4u32) 1u32))
                              (* (load corrections (+ (* row 4u32) 2u32)) position)))
                    (cosine (cos phase))
                    (sine (sin phase)))
                (+= sumRe (/ (+ (* estimateRe cosine) (* estimateIm sine)) amplitude))
                (+= sumIm (/ (- (* estimateIm cosine) (* estimateRe sine)) amplitude)))
              (let ()
                (+= sumRe estimateRe)
                (+= sumIm estimateIm)))))
        (if (> last first)
          (store average carrier (cf32 (/ sumRe (cast F32 (- last first))) (/ sumIm (cast F32 (- last first)))))
          (store average carrier (cf32 0.0f 0.0f)))))))
)samurai";

constexpr const char* kInterpolateKernelSource = R"samurai(
(kernel atsc3_channel_estimator_interpolate_kernel
  (workgroup 256 1 1)
  (params
    (average            (Buf CF32))
    (interpolationTable (Buf U32))
    (interpolationAlpha (Buf F32))
    (linear             (MutBuf CF32))
    (carrierCount       U32))
  (let ((carrier (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< carrier carrierCount)
      (let ((left (load interpolationTable (* carrier 2u32)))
            (right (load interpolationTable (+ (* carrier 2u32) 1u32))))
        (if (== left 4294967295u32)
          (store linear carrier (cf32 0.0f 0.0f))
          (let ((leftValue (load average left))
                (rightValue (load average right))
                (alpha (load interpolationAlpha carrier)))
            (store linear carrier (cf32 (+ leftValue.re (* alpha (- rightValue.re leftValue.re)))
                                        (+ leftValue.im (* alpha (- rightValue.im leftValue.im)))))))))))
)samurai";

constexpr const char* kDelayKernelSource = R"samurai(
(kernel atsc3_channel_estimator_delay_kernel
  (workgroup 256 1 1)
  (params
    (linear        (Buf CF32))
    (twiddles      (Buf CF32))
    (impulse       (MutBuf CF32))
    (rangeStart    U32)
    (rangeEnd      U32)
    (center        I32)
    (windowStart   I32)
    (fftMask       U32)
    (inverseSize   F32))
  (shared sumsRe (Array F32 256))
  (shared sumsIm (Array F32 256))
  (let ((tap (cast U32 wid.x))
        (tid (cast U32 lid.x))
        (delay (+ windowStart (cast I32 tap)))
        (chunks (/ (+ (- rangeEnd rangeStart) 255u32) 256u32))
        (sumRe 0.0f)
        (sumIm 0.0f))
    (for (chunk 0u32 chunks)
      (let ((carrier (+ rangeStart (+ tid (* chunk 256u32)))))
        (when (< carrier rangeEnd)
          (let ((value (load linear carrier))
                (twiddle (load twiddles (& (cast U32 (* (- (cast I32 carrier) center) delay)) fftMask))))
            (+= sumRe (- (* value.re twiddle.re) (* value.im twiddle.im)))
            (+= sumIm (+ (* value.re twiddle.im) (* value.im twiddle.re)))))))
    (set! (at sumsRe tid) sumRe)
    (set! (at sumsIm tid) sumIm)
    (barrier)
    (unroll (step 0 8)
      (let ((stride (>> 128u32 (cast U32 step))))
        (when (< tid stride)
          (set! (at sumsRe tid) (+ (at sumsRe tid) (at sumsRe (+ tid stride))))
          (set! (at sumsIm tid) (+ (at sumsIm tid) (at sumsIm (+ tid stride)))))
        (barrier)))
    (when (== tid 0u32)
      (store impulse tap (cf32 (* (at sumsRe 0u32) inverseSize) (* (at sumsIm 0u32) inverseSize))))))
)samurai";

constexpr const char* kChannelKernelSource = R"samurai(
(kernel atsc3_channel_estimator_channel_kernel
  (workgroup 256 1 1)
  (params
    (impulse        (Buf CF32))
    (twiddles       (Buf CF32))
    (linear         (Buf CF32))
    (channel        (MutBuf CF32))
    (carrierCount   U32)
    (center         I32)
    (windowStart    I32)
    (windowLength   U32)
    (fftMask        U32)
    (smoothedWeight F32))
  (let ((carrier (cast U32 (+ (* wid.x 256) lid.x))))
    (when (< carrier carrierCount)
      (let ((offset (- (cast I32 carrier) center))
            (sumRe 0.0f)
            (sumIm 0.0f))
        (for (tap 0u32 windowLength)
          (let ((value (load impulse tap))
                (twiddle (load twiddles (& (cast U32 (* offset (+ windowStart (cast I32 tap)))) fftMask))))
            (+= sumRe (+ (* value.re twiddle.re) (* value.im twiddle.im)))
            (+= sumIm (- (* value.im twiddle.re) (* value.re twiddle.im)))))
        (let ((direct (load linear carrier))
              (linearWeight (- 1.0f smoothedWeight)))
          (store channel carrier (cf32 (+ (* smoothedWeight sumRe) (* linearWeight direct.re))
                                       (+ (* smoothedWeight sumIm) (* linearWeight direct.im)))))))))
)samurai";

constexpr std::array<std::pair<const char*, const char*>, 6> kKernels = {{
    {kReferenceKernelName, kReferenceKernelSource},
    {kFitKernelName, kFitKernelSource},
    {kAverageKernelName, kAverageKernelSource},
    {kInterpolateKernelName, kInterpolateKernelSource},
    {kDelayKernelName, kDelayKernelSource},
    {kChannelKernelName, kChannelKernelSource},
}};

struct Atsc3ChannelEstimatorReferenceScalars {
    U32 carrierCount;
    U32 spectraOffset;
    U32 fftSize;
    U32 activeStart;
};

struct Atsc3ChannelEstimatorFitScalars {
    U32 spectraOffset;
    U32 fftSize;
    U32 activeStart;
    U32 carrierCount;
    U32 minimumPoints;
    F32 minimumResponse;
    F32 minimumWeight;
    F32 minimumResidual;
    F32 deviationScale;
    F32 minimumDeviation;
    F32 huberThreshold;
};

struct Atsc3ChannelEstimatorAverageScalars {
    U32 carrierCount;
    U32 spectraOffset;
    U32 fftSize;
    U32 activeStart;
    U32 corrected;
};

struct Atsc3ChannelEstimatorInterpolateScalars {
    U32 carrierCount;
};

struct Atsc3ChannelEstimatorDelayScalars {
    U32 rangeStart;
    U32 rangeEnd;
    I32 center;
    I32 windowStart;
    U32 fftMask;
    F32 inverseSize;
};

struct Atsc3ChannelEstimatorChannelScalars {
    U32 carrierCount;
    I32 center;
    I32 windowStart;
    U32 windowLength;
    U32 fftMask;
    F32 smoothedWeight;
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

Result CreateU32Table(Tensor& table, const std::vector<U32>& values, const DeviceType device) {
    Tensor tableCpu;
    JST_CHECK(tableCpu.create(DeviceType::CPU, DataType::U32, {std::max<U64>(values.size(), 1)}));
    std::copy(values.begin(), values.end(), tableCpu.data<U32>());

    return CreateSharedTable(table, tableCpu, device);
}

Result CreateF32Table(Tensor& table, const std::vector<F32>& values, const DeviceType device) {
    Tensor tableCpu;
    JST_CHECK(tableCpu.create(DeviceType::CPU, DataType::F32, {std::max<U64>(values.size(), 1)}));
    std::copy(values.begin(), values.end(), tableCpu.data<F32>());

    return CreateSharedTable(table, tableCpu, device);
}

void BuildInterpolation(const std::vector<U32>& points,
                        const std::vector<U32>& carriers,
                        const U64 carrierCount,
                        const U64 rangeStart,
                        const U64 rangeEnd,
                        std::vector<U32>& table,
                        std::vector<F32>& alpha) {
    table.assign(carrierCount * 2, kNoCarrier);
    alpha.assign(carrierCount, 0.0f);
    if (carriers.empty()) {
        return;
    }

    U64 next = 0;
    for (U64 carrier = rangeStart; carrier < rangeEnd; ++carrier) {
        while (next < carriers.size() && carriers[next] < carrier) {
            ++next;
        }

        U64 left = 0;
        U64 right = 0;
        if (next == 0) {
            left = 0;
            right = 0;
        } else if (next == carriers.size()) {
            left = carriers.size() - 1;
            right = left;
        } else if (carriers[next] == carrier) {
            left = next;
            right = next;
        } else {
            left = next - 1;
            right = next;
        }

        table[carrier * 2] = points[left];
        table[carrier * 2 + 1] = points[right];
        if (right != left) {
            alpha[carrier] = static_cast<F32>(carrier - carriers[left]) /
                             static_cast<F32>(carriers[right] - carriers[left]);
        }
    }
}

}  // namespace

template<DeviceType D>
struct Atsc3ChannelEstimatorImplSamurai : public Atsc3ChannelEstimatorImpl,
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
    Result estimateChannel(const Handle& handle,
                           const Tensor& observationOffsetsTensor,
                           const Tensor& observationPilotsTensor,
                           const Tensor& interpolationTableTensor,
                           const Tensor& interpolationAlphaTensor,
                           U64 rangeStart,
                           U64 rangeEnd,
                           I64 windowStart,
                           U64 windowLength,
                           bool corrected,
                           F32 smoothedWeight,
                           Tensor& channel);

    std::array<bool, kKernels.size()> kernelCreated = {};
    Tensor pilotCarriersTensor;
    Tensor pilotRowsTensor;
    Tensor pilotValuesTensor;
    Tensor pilotAmplitudesTensor;
    Tensor referenceTableTensor;
    Tensor referenceAlphaTensor;
    Tensor fitOffsetsTensor;
    Tensor fitPilotsTensor;
    Tensor preambleObservationOffsetsTensor;
    Tensor preambleObservationPilotsTensor;
    Tensor payloadObservationOffsetsTensor;
    Tensor payloadObservationPilotsTensor;
    Tensor preambleInterpolationTableTensor;
    Tensor preambleInterpolationAlphaTensor;
    Tensor payloadInterpolationTableTensor;
    Tensor payloadInterpolationAlphaTensor;
    Tensor twiddlesTensor;
    Tensor referenceTensor;
    Tensor averageTensor;
    Tensor linearTensor;
    Tensor impulseTensor;
};

template<DeviceType D>
Result Atsc3ChannelEstimatorImplSamurai<D>::validate() {
    JST_CHECK(Atsc3ChannelEstimatorImpl::validate());

    for (const auto& plan : validatedPlans) {
        const U64 stride = std::max<U64>(1, plan.pilotCarriers.size() / kFitPoints);
        const U64 points = (plan.pilotCarriers.size() + stride - 1) / stride;
        if (points > kMaximumFitPoints) {
            JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR_SAMURAI] Fit points ({}) exceed {}.",
                      points, kMaximumFitPoints);
            return Result::ERROR;
        }
    }

    if (BlocksFor(validatedLayout.maximumCarriers) > this->maxGridSize().x) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR_SAMURAI] Carriers ({}) exceed the device grid limit.",
                  validatedLayout.maximumCarriers);
        return Result::ERROR;
    }

    if (validatedPlans.size() > this->maxGridSize().x) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR_SAMURAI] Symbols ({}) exceed the device grid limit.",
                  validatedPlans.size());
        return Result::ERROR;
    }

    if (validatedLayout.guardInterval > this->maxGridSize().x) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR_SAMURAI] Guard interval ({}) exceeds the device grid limit.",
                  validatedLayout.guardInterval);
        return Result::ERROR;
    }

    if (!inputs().contains("spectra")) {
        return Result::SUCCESS;
    }

    const Tensor& spectraTensor = inputs().at("spectra").tensor;
    if (!spectraTensor.validShape() || spectraTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (spectraTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR_SAMURAI] Unsupported 'spectra' data type: {}.",
                  spectraTensor.dtype());
        return Result::ERROR;
    }

    if (spectraTensor.offset() > kMaxIndex - spectraTensor.size()) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR_SAMURAI] Input 'spectra' exceeds the 32-bit index range.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result Atsc3ChannelEstimatorImplSamurai<D>::create() {
    JST_CHECK(Atsc3ChannelEstimatorImpl::create());

    std::vector<U32> pilotCarriers;
    std::vector<U32> pilotRows;
    std::vector<F32> pilotValues;
    std::vector<F32> pilotAmplitudes;
    std::vector<U32> rowPilotStarts;
    for (U64 row = 0; row < plans.size(); ++row) {
        rowPilotStarts.push_back(static_cast<U32>(pilotCarriers.size()));
        const SymbolPlan& plan = plans[row];
        for (U64 pilot = 0; pilot < plan.pilotCarriers.size(); ++pilot) {
            pilotCarriers.push_back(plan.pilotCarriers[pilot]);
            pilotRows.push_back(static_cast<U32>(row));
            pilotValues.push_back(static_cast<F32>(plan.pilotValues[pilot]));
            pilotAmplitudes.push_back(static_cast<F32>(plan.pilotAmplitudes[pilot]));
        }
    }

    std::vector<U32> fitOffsets = {0};
    std::vector<U32> fitPilots;
    for (U64 row = 0; row < plans.size(); ++row) {
        if (row > layout.preambleSymbols) {
            const U64 pilots = plans[row].pilotCarriers.size();
            const U64 stride = std::max<U64>(1, pilots / kFitPoints);
            for (U64 pilot = 0; pilot < pilots; pilot += stride) {
                fitPilots.push_back(rowPilotStarts[row] + static_cast<U32>(pilot));
            }
        }
        fitOffsets.push_back(static_cast<U32>(fitPilots.size()));
    }

    const U64 firstPayloadRow = layout.preambleSymbols;
    std::vector<U32> referencePoints;
    for (U64 pilot = 0; pilot < plans[firstPayloadRow].pilotCarriers.size(); ++pilot) {
        referencePoints.push_back(rowPilotStarts[firstPayloadRow] + static_cast<U32>(pilot));
    }
    std::vector<U32> referenceTable;
    std::vector<F32> referenceAlpha;
    BuildInterpolation(referencePoints, plans[firstPayloadRow].pilotCarriers, layout.maximumCarriers,
                       payloadStart, payloadEnd, referenceTable, referenceAlpha);

    const auto buildObservations = [&](const U64 firstRow,
                                       const U64 lastRow,
                                       const U64 rangeStart,
                                       const U64 rangeEnd,
                                       Tensor& offsetsTensor,
                                       Tensor& pilotsTensor,
                                       Tensor& tableTensor,
                                       Tensor& alphaTensor) -> Result {
        std::vector<std::vector<U32>> byCarrier(layout.maximumCarriers);
        for (U64 row = firstRow; row < lastRow; ++row) {
            for (U64 pilot = 0; pilot < plans[row].pilotCarriers.size(); ++pilot) {
                byCarrier[plans[row].pilotCarriers[pilot]].push_back(rowPilotStarts[row] + static_cast<U32>(pilot));
            }
        }

        std::vector<U32> offsets = {0};
        std::vector<U32> pilots;
        std::vector<U32> observed;
        for (U64 carrier = 0; carrier < layout.maximumCarriers; ++carrier) {
            pilots.insert(pilots.end(), byCarrier[carrier].begin(), byCarrier[carrier].end());
            offsets.push_back(static_cast<U32>(pilots.size()));
            if (!byCarrier[carrier].empty() && carrier >= rangeStart && carrier < rangeEnd) {
                observed.push_back(static_cast<U32>(carrier));
            }
        }

        std::vector<U32> table;
        std::vector<F32> alpha;
        BuildInterpolation(observed, observed, layout.maximumCarriers, rangeStart, rangeEnd, table, alpha);

        JST_CHECK(CreateU32Table(offsetsTensor, offsets, device()));
        JST_CHECK(CreateU32Table(pilotsTensor, pilots, device()));
        JST_CHECK(CreateU32Table(tableTensor, table, device()));
        JST_CHECK(CreateF32Table(alphaTensor, alpha, device()));

        return Result::SUCCESS;
    };

    JST_CHECK(buildObservations(0, layout.preambleSymbols, preambleStart, preambleEnd,
                                preambleObservationOffsetsTensor, preambleObservationPilotsTensor,
                                preambleInterpolationTableTensor, preambleInterpolationAlphaTensor));
    JST_CHECK(buildObservations(layout.preambleSymbols, plans.size(), payloadStart, payloadEnd,
                                payloadObservationOffsetsTensor, payloadObservationPilotsTensor,
                                payloadInterpolationTableTensor, payloadInterpolationAlphaTensor));

    JST_CHECK(CreateU32Table(pilotCarriersTensor, pilotCarriers, device()));
    JST_CHECK(CreateU32Table(pilotRowsTensor, pilotRows, device()));
    JST_CHECK(CreateF32Table(pilotValuesTensor, pilotValues, device()));
    JST_CHECK(CreateF32Table(pilotAmplitudesTensor, pilotAmplitudes, device()));
    JST_CHECK(CreateU32Table(fitOffsetsTensor, fitOffsets, device()));
    JST_CHECK(CreateU32Table(fitPilotsTensor, fitPilots, device()));
    JST_CHECK(CreateU32Table(referenceTableTensor, referenceTable, device()));
    JST_CHECK(CreateF32Table(referenceAlphaTensor, referenceAlpha, device()));

    Tensor twiddlesCpu;
    JST_CHECK(twiddlesCpu.create(DeviceType::CPU, DataType::CF32, {layout.fftSize}));
    for (U64 index = 0; index < layout.fftSize; ++index) {
        const F64 angle = 2.0 * std::numbers::pi * static_cast<F64>(index) / static_cast<F64>(layout.fftSize);
        twiddlesCpu.data<CF32>()[index] = {static_cast<F32>(std::cos(angle)), static_cast<F32>(std::sin(angle))};
    }
    JST_CHECK(CreateSharedTable(twiddlesTensor, twiddlesCpu, device()));

    Tensor preambleCellMapCpu;
    JST_CHECK(preambleCellMapCpu.create(DeviceType::CPU, DataType::U32, preambleCellMap.shape()));
    Tensor payloadCellMapCpu;
    JST_CHECK(payloadCellMapCpu.create(DeviceType::CPU, DataType::U32, payloadCellMap.shape()));
    writeCellMaps(preambleCellMapCpu.data<U32>(), payloadCellMapCpu.data<U32>());
    JST_CHECK(preambleCellMap.copyFrom(preambleCellMapCpu));
    JST_CHECK(payloadCellMap.copyFrom(payloadCellMapCpu));

    JST_CHECK(referenceTensor.create(device(), DataType::CF32, {layout.maximumCarriers}));
    JST_CHECK(averageTensor.create(device(), DataType::CF32, {layout.maximumCarriers}));
    JST_CHECK(linearTensor.create(device(), DataType::CF32, {layout.maximumCarriers}));
    JST_CHECK(impulseTensor.create(device(), DataType::CF32,
                                   {std::max(preambleWindowLength, payloadWindowLength)}));

    return Result::SUCCESS;
}

template<DeviceType D>
Result Atsc3ChannelEstimatorImplSamurai<D>::computeInitialize() {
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
Result Atsc3ChannelEstimatorImplSamurai<D>::estimateChannel(const Handle& handle,
                                                            const Tensor& observationOffsetsTensor,
                                                            const Tensor& observationPilotsTensor,
                                                            const Tensor& interpolationTableTensor,
                                                            const Tensor& interpolationAlphaTensor,
                                                            const U64 rangeStart,
                                                            const U64 rangeEnd,
                                                            const I64 windowStart,
                                                            const U64 windowLength,
                                                            const bool corrected,
                                                            const F32 smoothedWeight,
                                                            Tensor& channel) {
    const U32 carrierCount = static_cast<U32>(layout.maximumCarriers);
    const I32 center = static_cast<I32>((layout.maximumCarriers - 1) / 2);
    const U32 fftMask = static_cast<U32>(layout.fftSize - 1);

    const Atsc3ChannelEstimatorAverageScalars averageScalars{
        carrierCount,
        static_cast<U32>(spectra.offset()),
        static_cast<U32>(layout.fftSize),
        static_cast<U32>(activeStart),
        corrected ? 1u : 0u,
    };
    JST_CHECK(this->scheduleKernel(kAverageKernelName, handle, {BlocksFor(carrierCount), 1, 1},
                                   {&spectra, &pilotCarriersTensor, &pilotRowsTensor, &pilotValuesTensor,
                                    &observationOffsetsTensor, &observationPilotsTensor, &symbolCorrection,
                                    &averageTensor},
                                   &averageScalars, sizeof(averageScalars)));

    const Atsc3ChannelEstimatorInterpolateScalars interpolateScalars{carrierCount};
    JST_CHECK(this->scheduleKernel(kInterpolateKernelName, handle, {BlocksFor(carrierCount), 1, 1},
                                   {&averageTensor, &interpolationTableTensor, &interpolationAlphaTensor,
                                    &linearTensor},
                                   &interpolateScalars, sizeof(interpolateScalars)));

    const Atsc3ChannelEstimatorDelayScalars delayScalars{
        static_cast<U32>(rangeStart),
        static_cast<U32>(rangeEnd),
        center,
        static_cast<I32>(windowStart),
        fftMask,
        1.0f / static_cast<F32>(layout.fftSize),
    };
    JST_CHECK(this->scheduleKernel(kDelayKernelName, handle, {windowLength, 1, 1},
                                   {&linearTensor, &twiddlesTensor, &impulseTensor},
                                   &delayScalars, sizeof(delayScalars)));

    const Atsc3ChannelEstimatorChannelScalars channelScalars{
        carrierCount,
        center,
        static_cast<I32>(windowStart),
        static_cast<U32>(windowLength),
        fftMask,
        smoothedWeight,
    };
    return this->scheduleKernel(kChannelKernelName, handle, {BlocksFor(carrierCount), 1, 1},
                                {&impulseTensor, &twiddlesTensor, &linearTensor, &channel},
                                &channelScalars, sizeof(channelScalars));
}

template<DeviceType D>
Result Atsc3ChannelEstimatorImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U32 carrierCount = static_cast<U32>(layout.maximumCarriers);

    const Atsc3ChannelEstimatorReferenceScalars referenceScalars{
        carrierCount,
        static_cast<U32>(spectra.offset()),
        static_cast<U32>(layout.fftSize),
        static_cast<U32>(activeStart),
    };
    JST_CHECK(this->scheduleKernel(kReferenceKernelName, handle, {BlocksFor(carrierCount), 1, 1},
                                   {&spectra, &pilotCarriersTensor, &pilotRowsTensor, &pilotValuesTensor,
                                    &referenceTableTensor, &referenceAlphaTensor, &referenceTensor},
                                   &referenceScalars, sizeof(referenceScalars)));

    const Atsc3ChannelEstimatorFitScalars fitScalars{
        static_cast<U32>(spectra.offset()),
        static_cast<U32>(layout.fftSize),
        static_cast<U32>(activeStart),
        carrierCount,
        static_cast<U32>(kMinimumFitPoints),
        static_cast<F32>(kMinimumResponse),
        static_cast<F32>(kMinimumWeight),
        static_cast<F32>(kMinimumResidual),
        static_cast<F32>(kMedianDeviationScale),
        static_cast<F32>(kMinimumDeviation),
        static_cast<F32>(kHuberThreshold),
    };
    JST_CHECK(this->scheduleKernel(kFitKernelName, handle, {plans.size(), 1, 1},
                                   {&spectra, &pilotCarriersTensor, &pilotValuesTensor, &pilotAmplitudesTensor,
                                    &fitOffsetsTensor, &fitPilotsTensor, &referenceTensor, &symbolCorrection},
                                   &fitScalars, sizeof(fitScalars)));

    JST_CHECK(estimateChannel(handle, preambleObservationOffsetsTensor, preambleObservationPilotsTensor,
                              preambleInterpolationTableTensor, preambleInterpolationAlphaTensor,
                              preambleStart, preambleEnd, preambleWindowStart, preambleWindowLength,
                              false, 1.0f, preambleChannel));

    return estimateChannel(handle, payloadObservationOffsetsTensor, payloadObservationPilotsTensor,
                           payloadInterpolationTableTensor, payloadInterpolationAlphaTensor,
                           payloadStart, payloadEnd, payloadWindowStart, payloadWindowLength,
                           true, static_cast<F32>(kPayloadWindowWeight), payloadChannel);
}

template<DeviceType D>
Result Atsc3ChannelEstimatorImplSamurai<D>::computeDeinitialize() {
    for (U64 index = 0; index < kKernels.size(); ++index) {
        if (kernelCreated[index]) {
            JST_CHECK(this->destroyKernel(kKernels[index].first));
        }
        kernelCreated[index] = false;
    }

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(Atsc3ChannelEstimatorImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE,
                    "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(Atsc3ChannelEstimatorImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE,
                    "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(Atsc3ChannelEstimatorImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE,
                    "samurai");
#endif

}  // namespace Jetstream::Modules
