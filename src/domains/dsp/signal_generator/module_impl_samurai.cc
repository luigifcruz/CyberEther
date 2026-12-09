#include <jetstream/constants.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kSignalGeneratorKernelName = "signal_generator_kernel";

// Waveform codes:
// 0 = sine, 1 = cosine, 2 = square, 3 = sawtooth, 4 = triangle, 5 = noise, 6 = dc, 7 = chirp.
constexpr const char* kSignalGeneratorKernelSource = R"samurai(
(fn add-ds ((x CF32) (y CF32)) CF32
  (let ((s (+ x.re y.re))
        (v (- s x.re))
        (e (+ (- x.re (- s v)) (- y.re v) x.im y.im))
        (hi (+ s e)))
    (cf32 hi (+ (- s hi) e))))
(fn mul-ds ((x CF32) (y CF32)) CF32
  (let ((cx (* x.re 4097.0f))
        (cy (* y.re 4097.0f))
        (xh (- cx (- cx x.re)))
        (yh (- cy (- cy y.re)))
        (xl (- x.re xh))
        (yl (- y.re yh))
        (p (* x.re y.re))
        (e (+ (- (* xh yh) p) (* xh yl) (* xl yh) (* xl yl) (* x.re y.im) (* x.im y.re)))
        (hi (+ p e)))
    (cf32 hi (+ (- p hi) e))))
(kernel signal_generator_kernel
  (workgroup 256 1 1)
  (spec (N U64) (WAVE U64) (IS_COMPLEX Bool) (T Type))
  (params
    (out             (MutBuf T))
    (amplitude       F32)
    (dcOffset        F32)
    (phaseCycles0    F32)
    (freqHi          F32)
    (freqLo          F32)
    (noiseScale      F32)
    (noiseClampInf   U32)
    (seed            U32)
    (chirpTime0      F32)
    (dt              F32)
    (chirpDur        F32)
    (chirpF0         F32)
    (chirpRate       F32)
    (cyclesPerPeriod F32)
    (baseCycles      F32)
    (freqBlockHi     F32)
    (freqBlockLo     F32)
    (timeLo          F32)
    (dtLo            F32)
    (durLo           F32)
    (f0Lo            F32)
    (rateLo          F32)
    (periodLo        F32))
  (let ((idx gid.x))
    (when (< idx N)
      (when-const (== WAVE 6)
        (let ((v (+ amplitude dcOffset)))
          (when-const (== IS_COMPLEX 0) (store out idx v))
          (when-const (== IS_COMPLEX 1) (store out idx (cf32 v 0.0f)))))
      (when-const (< WAVE 5)
        (let ((idxLo (cast F32 (& idx 65535u64)))
              (idxHi (cast F32 (>> idx 16u64)))
              (bHi (* idxHi freqBlockHi))
              (bLo (* idxHi freqBlockLo))
              (bHiR (rint bHi))
              (bHiF (select (> bHiR bHi) (- bHiR 1.0f) bHiR))
              (hi (* idxLo freqHi))
              (lo (* idxLo freqLo))
              (hiR (rint hi))
              (hiF (select (> hiR hi) (- hiR 1.0f) hiR))
              (raw (+ phaseCycles0 (- bHi bHiF) bLo (- hi hiF) lo))
              (rawR (rint raw))
              (rawF (select (> rawR raw) (- rawR 1.0f) rawR))
              (cyc (- raw rawF))
              (ang (* 6.283185307179586f cyc)))
          (when-const (== WAVE 0)
            (when-const (== IS_COMPLEX 0)
              (store out idx (+ (* amplitude (sin ang)) dcOffset)))
            (when-const (== IS_COMPLEX 1)
              (store out idx (cf32 (+ (* amplitude (sin ang)) dcOffset)
                                   (* (- amplitude) (cos ang))))))
          (when-const (== WAVE 1)
            (when-const (== IS_COMPLEX 0)
              (store out idx (+ (* amplitude (cos ang)) dcOffset)))
            (when-const (== IS_COMPLEX 1)
              (store out idx (cf32 (+ (* amplitude (cos ang)) dcOffset)
                                   (* amplitude (sin ang))))))
          (when-const (== WAVE 2)
            (let ((sq (select (< cyc 0.5f) 1.0f -1.0f))
                  (v (+ (* amplitude sq) dcOffset)))
              (when-const (== IS_COMPLEX 0) (store out idx v))
              (when-const (== IS_COMPLEX 1) (store out idx (cf32 v 0.0f)))))
          (when-const (== WAVE 3)
            (let ((v (+ (* amplitude (- (* 2.0f cyc) 1.0f)) dcOffset)))
              (when-const (== IS_COMPLEX 0) (store out idx v))
              (when-const (== IS_COMPLEX 1) (store out idx (cf32 v 0.0f)))))
          (when-const (== WAVE 4)
            (let ((tri (select (< cyc 0.5f) (- (* 4.0f cyc) 1.0f) (- 3.0f (* 4.0f cyc))))
                  (v (+ (* amplitude tri) dcOffset)))
              (when-const (== IS_COMPLEX 0) (store out idx v))
              (when-const (== IS_COMPLEX 1) (store out idx (cf32 v 0.0f)))))))
      (when-const (== WAVE 7)
        (let ((n (add-ds (cf32 (cast F32 (& idx 65535u64)) 0.0f)
                         (cf32 (* (cast F32 (>> idx 16u64)) 65536.0f) 0.0f)))
              (total (add-ds (cf32 chirpTime0 timeLo) (mul-ds n (cf32 dt dtLo))))
              (ratio (/ total.re chirpDur))
              (near (rint ratio))
              (periods (select (> near ratio) (- near 1.0f) near))
              (dur (cf32 chirpDur durLo))
              (remT (add-ds total (mul-ds (cf32 (- periods) 0.0f) dur))))
          (when (< remT.re 0.0f)
            (set! periods (- periods 1.0f))
            (set! remT (add-ds remT dur)))
          (when (or (> remT.re chirpDur) (and (== remT.re chirpDur) (>= remT.im durLo)))
            (set! periods (+ periods 1.0f))
            (set! remT (add-ds remT (cf32 (- chirpDur) (- durLo)))))
          (let ((f0 (cf32 chirpF0 f0Lo))
                (seg (mul-ds remT (add-ds f0 (mul-ds remT (cf32 chirpRate rateLo)))))
                (wrapped (mul-ds (cf32 (- periods 1.0f) 0.0f) (cf32 cyclesPerPeriod periodLo)))
                (raw (+ baseCycles (- seg.re (rint seg.re)) seg.im (- wrapped.re (rint wrapped.re)) wrapped.im))
                (cyc (- raw (rint raw)))
                (ang (* 6.283185307179586f cyc)))
            (when-const (== IS_COMPLEX 0)
              (store out idx (+ (* amplitude (cos ang)) dcOffset)))
            (when-const (== IS_COMPLEX 1)
              (store out idx (cf32 (+ (* amplitude (cos ang)) dcOffset)
                                   (* amplitude (sin ang))))))))
      (when-const (== WAVE 5)
        (let ((maxF 3.402823466e+38f)
              (st0 (^ (+ (* (cast U32 idx) 747796405u32) 2891336453u32) seed))
              (st1 (+ (* st0 747796405u32) 2891336453u32))
              (w1 (* (^ (>> st1 (+ (>> st1 28u32) 4u32)) st1) 277803737u32))
              (r1 (^ (>> w1 22u32) w1))
              (st2 (+ (* st1 747796405u32) 2891336453u32))
              (w2 (* (^ (>> st2 (+ (>> st2 28u32) 4u32)) st2) 277803737u32))
              (r2 (^ (>> w2 22u32) w2))
              (u1 (min 0.99999994f (* (+ (cast F32 r1) 0.5f) 2.3283064365386963e-10f)))
              (u2 (* (cast F32 r2) 2.3283064365386963e-10f))
              ((m e) (frexp u1))
              (low (< m 0.70710678f))
              (mn (select low (* m 2.0f) m))
              (en (select low (- (cast F32 e) 1.0f) (cast F32 e)))
              (t (/ (- mn 1.0f) (+ mn 1.0f)))
              (t2 (* t t))
              (lnM (* (* 2.0f t)
                      (+ 1.0f (* t2 (+ 0.33333334f (* t2 (+ 0.2f (* t2 0.14285715f))))))))
              (lnU1 (+ (* en 0.6931471805599453f) lnM))
              (mag (sqrt (max 0.0f (* -2.0f lnU1))))
              (ang (* 6.283185307179586f u2))
              (gI (* mag (cos ang)))
              (gQ (* mag (sin ang))))
          (when-const (== IS_COMPLEX 0)
            (let ((v dcOffset))
              (if (== noiseClampInf 1u32)
                (set! v (select (> gI 0.0f) maxF (select (< gI 0.0f) (- maxF) dcOffset)))
                (let ((scaled (* noiseScale gI))
                      (sum (+ scaled dcOffset)))
                  (set! v (min maxF (max (- maxF) sum)))))
              (store out idx v)))
          (when-const (== IS_COMPLEX 1)
            (let ((vI dcOffset)
                  (vQ 0.0f))
              (if (== noiseClampInf 1u32)
                (let ()
                  (set! vI (select (> gI 0.0f) maxF (select (< gI 0.0f) (- maxF) dcOffset)))
                  (set! vQ (select (> gQ 0.0f) maxF (select (< gQ 0.0f) (- maxF) 0.0f))))
                (let ()
                  (set! vI (min maxF (max (- maxF) (+ (* noiseScale gI) dcOffset))))
                  (set! vQ (min maxF (max (- maxF) (* noiseScale gQ))))))
              (store out idx (cf32 vI vQ)))))))))
)samurai";

struct SignalGenScalars {
    F32 amplitude;
    F32 dcOffset;
    F32 phaseCycles0;
    F32 freqHi;
    F32 freqLo;
    F32 noiseScale;
    U32 noiseClampInf;
    U32 seed;
    F32 chirpTime0;
    F32 dt;
    F32 chirpDur;
    F32 chirpF0;
    F32 chirpRate;
    F32 cyclesPerPeriod;
    F32 baseCycles;
    F32 freqBlockHi;
    F32 freqBlockLo;
    F32 timeLo;
    F32 dtLo;
    F32 durLo;
    F32 f0Lo;
    F32 rateLo;
    F32 periodLo;
};

F64 WrapPhase(const F64 value, const F64 period) {
    const F64 wrapped = std::fmod(value, period);
    return wrapped < 0.0 ? wrapped + period : wrapped;
}

U64 WaveformCode(const std::string& type) {
    if (type == "sine") return 0;
    if (type == "cosine") return 1;
    if (type == "square") return 2;
    if (type == "sawtooth") return 3;
    if (type == "triangle") return 4;
    if (type == "noise") return 5;
    if (type == "dc") return 6;
    return 7;
}

}  // namespace

template<DeviceType D>
struct SignalGeneratorImplSamurai : public SignalGeneratorImpl,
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
    bool kernelCreated = false;
    F64 oscillatorPhase = 0.0;
    F64 chirpTime = 0.0;
    U32 noiseSeed = 1u;
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result SignalGeneratorImplSamurai<D>::validate() {
    JST_CHECK(SignalGeneratorImpl::validate());

    const U64 elementCount = candidate()->bufferSize;
    const U64 blockCount = elementCount / kThreadsPerBlock +
                           (elementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_SIGNAL_GENERATOR_SAMURAI] Buffer size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result SignalGeneratorImplSamurai<D>::create() {
    JST_CHECK(SignalGeneratorImpl::create());

    oscillatorPhase = WrapPhase(phase, 2.0 * JST_PI);
    chirpTime = 0.0;
    noiseSeed = std::random_device{}();
    if (noiseSeed == 0u) {
        noiseSeed = 1u;
    }

    specs = {
        {"N", bufferSize},
        {"WAVE", WaveformCode(signalType)},
        {"IS_COMPLEX", signal.dtype() == DataType::CF32},
        {"T", signal.dtype()},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result SignalGeneratorImplSamurai<D>::reconfigure() {
    const auto& config = *candidate();
    const bool phaseBased = signalType == "sine" ||
                            signalType == "cosine" ||
                            signalType == "square" ||
                            signalType == "triangle" ||
                            signalType == "sawtooth" ||
                            signalType == "chirp";
    const F64 phaseDelta = phaseBased ?
        WrapPhase(config.phase, 2.0 * JST_PI) -
        WrapPhase(phase, 2.0 * JST_PI) : 0.0;
    const F64 chirpFraction = signalType == "chirp" ?
        chirpTime / chirpDuration : 0.0;

    JST_CHECK(SignalGeneratorImpl::reconfigure());

    if (phaseBased) {
        oscillatorPhase = WrapPhase(oscillatorPhase + phaseDelta, 2.0 * JST_PI);
    }
    if (signalType == "chirp") {
        chirpTime = chirpFraction * chirpDuration;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result SignalGeneratorImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kSignalGeneratorKernelName, kSignalGeneratorKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result SignalGeneratorImplSamurai<D>::computeSubmit(const Handle& handle) {
    if (bufferSize == 0) {
        return Result::SUCCESS;
    }

    const F64 rawNoiseScale = noiseVariance > 0.0
        ? amplitude * std::sqrt(noiseVariance)
        : 0.0;
    constexpr F64 maxF32 = static_cast<F64>(std::numeric_limits<F32>::max());
    const bool clampInf = rawNoiseScale > maxF32;

    const F64 dtVal = 1.0 / sampleRate;
    const F64 chirpRateVal = signalType == "chirp"
        ? (chirpEndFreq - chirpStartFreq) / chirpDuration
        : 0.0;
    const F64 cycPerPeriod = signalType == "chirp"
        ? 0.5 * (chirpStartFreq + chirpEndFreq) * chirpDuration
        : 0.0;
    const F64 initChirpCyc = signalType == "chirp"
        ? (chirpStartFreq + 0.5 * chirpRateVal * chirpTime) * chirpTime
        : 0.0;
    const F64 cycPerPeriodFrac = cycPerPeriod - std::floor(cycPerPeriod);
    const F64 afterWrapRaw = oscillatorPhase / (2.0 * JST_PI) + (cycPerPeriod - initChirpCyc);
    const F64 afterWrapFrac = afterWrapRaw - std::floor(afterWrapRaw);

    const F64 activeRatio = signalType == "chirp"
        ? (chirpStartFreq + chirpRateVal * chirpTime) / sampleRate
        : (frequency / sampleRate);
    // Quantize hi to 8 fractional bits so 16-bit idxLo/idxHi * hi is exact in F32.
    const F32 freqHi = static_cast<F32>(std::floor(activeRatio * 256.0) / 256.0);
    const F32 freqLo = static_cast<F32>(activeRatio - static_cast<F64>(freqHi));
    const F64 blockRatioRaw = activeRatio * 65536.0;
    const F64 blockRatioFrac = blockRatioRaw - std::floor(blockRatioRaw);
    const F32 freqBlockHi = static_cast<F32>(std::floor(blockRatioFrac * 256.0) / 256.0);
    const F32 freqBlockLo = static_cast<F32>(blockRatioFrac - static_cast<F64>(freqBlockHi));

    noiseSeed = noiseSeed * 1664525u + 1013904223u;

    const auto low = [](F64 value) -> F32 {
        return static_cast<F32>(value - static_cast<F64>(static_cast<F32>(value)));
    };
    const SignalGenScalars scalars{
        static_cast<F32>(amplitude),
        static_cast<F32>(dcOffset),
        static_cast<F32>(oscillatorPhase / (2.0 * JST_PI)),
        freqHi,
        freqLo,
        clampInf ? 0.0f : static_cast<F32>(rawNoiseScale),
        clampInf ? 1u : 0u,
        noiseSeed,
        static_cast<F32>(chirpTime),
        static_cast<F32>(dtVal),
        static_cast<F32>(chirpDuration),
        static_cast<F32>(chirpStartFreq),
        static_cast<F32>(0.5 * chirpRateVal),
        static_cast<F32>(cycPerPeriodFrac),
        static_cast<F32>(afterWrapFrac),
        freqBlockHi,
        freqBlockLo,
        low(chirpTime),
        low(dtVal),
        low(chirpDuration),
        low(chirpStartFreq),
        low(0.5 * chirpRateVal),
        low(cycPerPeriodFrac),
    };

    const Extent3D<U64> grid = {
        (bufferSize + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    JST_CHECK(this->scheduleKernel(kSignalGeneratorKernelName, handle, grid, {&signal},
                                   &scalars, sizeof(scalars)));

    // Advance host phase/chirp state in F64 for exact continuity across buffers.
    const U64 wave = WaveformCode(signalType);
    if (wave < 5) {
        const F64 totalCycles = (frequency * static_cast<F64>(bufferSize)) / sampleRate;
        const F64 fracCycles = totalCycles - std::floor(totalCycles);
        oscillatorPhase = WrapPhase(oscillatorPhase + 2.0 * JST_PI * fracCycles, 2.0 * JST_PI);
    } else if (wave == 7) {
        const F64 totalT = chirpTime + static_cast<F64>(bufferSize) * dtVal;
        const F64 periods = std::floor(totalT / chirpDuration);
        const F64 remT = totalT - periods * chirpDuration;
        const F64 endCyc = (chirpStartFreq + 0.5 * chirpRateVal * remT) * remT;
        const F64 deltaCyc = periods * cycPerPeriod + endCyc - initChirpCyc;
        const F64 fracCyc = deltaCyc - std::floor(deltaCyc);
        oscillatorPhase = WrapPhase(oscillatorPhase + 2.0 * JST_PI * fracCyc, 2.0 * JST_PI);
        chirpTime = remT;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result SignalGeneratorImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kSignalGeneratorKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(SignalGeneratorImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(SignalGeneratorImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(SignalGeneratorImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
