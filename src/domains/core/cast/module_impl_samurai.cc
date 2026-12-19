#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <limits>
#include <string>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kCastKernelName = "cast_kernel";

constexpr U64 kModeFloatToFloat = 0;
constexpr U64 kModeIntegerToFloat = 1;
constexpr U64 kModeFloatToInteger = 2;
constexpr U64 kModeIntegerToInteger = 3;

// One component of a cast. Integer samples are decoded to signed I64 levels, scaled
// to or from floating point with saturation, and re-biased for unsigned outputs.
constexpr const char* kCastKernelSource = R"samurai(
(kernel cast_kernel
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool)
        (SHAPE (Array U64)) (STRIDE (Array U64))
        (IN Type) (OUT Type) (WORK Type)
        (IN_COMPONENTS U64) (OUT_COMPONENTS U64) (MODE U64)
        (IN_UNSIGNED Bool) (OUT_INTEGER Bool) (OUT_UNSIGNED Bool) (OUT_64 Bool)
        (IN_BIAS U64) (OUT_BIAS U64) (INV_SCALE F64) (GAIN F64)
        (OUT_MAX I64) (SHIFT_UP Bool) (MUL I64) (RSHIFT I64) (RDIV I64) (HALF I64))
  (params
    (input       (Buf IN))
    (output      (MutBuf OUT))
    (inputOffset U64))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((srcIdx (+ inputOffset idx)))
        (when-const (== CONTIGUOUS 0)
          (let ((rem idx)
                (acc inputOffset))
            (unroll (axis (- RANK 1) -1 -1)
              (let ((dim (at SHAPE axis))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= acc (* coord (at STRIDE axis)))))
            (set! srcIdx acc)))
        (unroll (c 0 IN_COMPONENTS)
          (let ((inVal (load input (+ (* srcIdx IN_COMPONENTS) c)))
                (decoded (cast I64 0u64))
                (q (cast I64 0u64))
                (outVal (cast OUT 0u64)))
            (when-const (== MODE 1)
              (when-const IN_UNSIGNED
                (set! decoded (cast I64 (- (cast U64 inVal) IN_BIAS))))
              (when-const (== IN_UNSIGNED 0)
                (set! decoded (cast I64 inVal))))
            (when-const (== MODE 3)
              (when-const IN_UNSIGNED
                (set! decoded (cast I64 (- (cast U64 inVal) IN_BIAS))))
              (when-const (== IN_UNSIGNED 0)
                (set! decoded (cast I64 inVal))))
            (when-const (== MODE 0)
              (set! outVal (cast OUT inVal)))
            (when-const (== MODE 1)
              (set! outVal (* (cast OUT decoded) (cast OUT INV_SCALE))))
            (when-const (== MODE 2)
              (let ((zero (cast WORK 0u64))
                    (gain (cast WORK GAIN))
                    (negGain (- zero gain))
                    (raw (cast WORK inVal))
                    (level (select (!= raw raw) zero raw))
                    (prod (* level gain))
                    (inRange (and (< prod gain) (> prod negGain)))
                    (bounded (select inRange prod zero))
                    (whole (cast I64 bounded))
                    (frac (- bounded (cast WORK whole)))
                    (half (cast WORK 0.5f))
                    (odd (!= (& whole (cast I64 1)) (cast I64 0)))
                    (up (or (> frac half) (and (== frac half) odd)))
                    (down (or (< frac (- zero half)) (and (== frac (- zero half)) odd)))
                    (rounded (- (+ whole (select up (cast I64 1) (cast I64 0)))
                                (select down (cast I64 1) (cast I64 0))))
                    (scaled (cast WORK rounded)))
                (when-const OUT_64
                  (let ((hi (>= prod gain))
                        (satF (select hi 4611686018427387904.0 -4611686018427387904.0))
                        (satHalf (cast I64 satF))
                        (satVal (+ satHalf (select hi (- satHalf (cast I64 1)) satHalf))))
                    (set! q (select inRange rounded satVal))))
                (when-const (== OUT_64 0)
                  (let ((minLevel (- (- (cast I64 0) OUT_MAX) (cast I64 1))))
                    (set! q (select (or (>= prod gain) (>= scaled gain))
                              OUT_MAX
                              (select (or (<= prod negGain) (< scaled negGain))
                                minLevel
                                rounded)))))))
            (when-const (== MODE 3)
              (when-const SHIFT_UP
                (set! q (* decoded MUL)))
              (when-const (== SHIFT_UP 0)
                (let ((q0 (>> decoded RSHIFT))
                      (remainder (- decoded (* q0 RDIV)))
                      (up (or (> remainder HALF)
                              (and (== remainder HALF)
                                   (!= (& q0 (cast I64 1)) (cast I64 0)))))
                      (q1 (select up (+ q0 (cast I64 1)) q0)))
                  (set! q (select (< q1 OUT_MAX) q1 OUT_MAX)))))
            (when-const OUT_INTEGER
              (when-const OUT_UNSIGNED
                (set! outVal (cast OUT (+ (cast U64 q) OUT_BIAS))))
              (when-const (== OUT_UNSIGNED 0)
                (set! outVal (cast OUT q))))
            (store output (+ (* idx OUT_COMPONENTS) c) outVal)))
        (when-const (> OUT_COMPONENTS IN_COMPONENTS)
          (let ((zeroIm (cast OUT 0u64)))
            (when-const OUT_UNSIGNED
              (set! zeroIm (cast OUT OUT_BIAS)))
            (store output (+ (* idx 2u64) 1u64) zeroIm)))))))
)samurai";

DataType ComponentType(const DataType& dtype) {
    switch (dtype) {
        case DataType::CF32: return DataType::F32;
        case DataType::CF64: return DataType::F64;
        case DataType::CI8:  return DataType::I8;
        case DataType::CU8:  return DataType::U8;
        case DataType::CI16: return DataType::I16;
        case DataType::CU16: return DataType::U16;
        case DataType::CI32: return DataType::I32;
        case DataType::CU32: return DataType::U32;
        case DataType::CI64: return DataType::I64;
        case DataType::CU64: return DataType::U64;
        default:             return dtype;
    }
}

bool NeedsDoubleWork(const DataType& dtype) {
    switch (ComponentType(dtype)) {
        case DataType::F64:
        case DataType::I32:
        case DataType::U32:
        case DataType::I64:
        case DataType::U64:
            return true;
        default:
            return false;
    }
}

U64 CastMode(const CastImpl::Scale& inputScale, const CastImpl::Scale& outputScale) {
    if (!inputScale.integer && !outputScale.integer) {
        return kModeFloatToFloat;
    }
    if (!outputScale.integer) {
        return kModeIntegerToFloat;
    }
    if (!inputScale.integer) {
        return kModeFloatToInteger;
    }
    return kModeIntegerToInteger;
}

U64 IntegerBias(const CastImpl::Scale& scale) {
    return scale.integer && scale.isUnsigned ? (U64{1} << (scale.bits - 1)) : 0;
}

}  // namespace

template<DeviceType D>
struct CastImplSamurai : public CastImpl,
                         public SamuraiRuntimeContext<D>,
                         public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    void computePlan(Samurai::Plan& plan) const override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result CastImplSamurai<D>::validate() {
    JST_CHECK(CastImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& candidateInput = inputs().at("buffer").tensor;
    if (!candidateInput.validShape()) {
        return Result::SUCCESS;
    }

    if (validatedBypass) {
        return Result::SUCCESS;
    }

    if (candidateInput.dtype() == DataType::F16 ||
        candidateInput.dtype() == DataType::CF16) {
        JST_ERROR("[MODULE_CAST_SAMURAI] Unsupported input data type '{}'.",
                  candidateInput.dtype());
        return Result::ERROR;
    }

    if (validatedOutputDtype == DataType::F16 ||
        validatedOutputDtype == DataType::CF16) {
        JST_ERROR("[MODULE_CAST_SAMURAI] Unsupported output data type '{}'.",
                  validatedOutputDtype);
        return Result::ERROR;
    }

    if (candidateInput.size() == 0) {
        return Result::SUCCESS;
    }

    const U64 blockCount = validatedOutputElementCount / kThreadsPerBlock +
                           (validatedOutputElementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_CAST_SAMURAI] Output size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result CastImplSamurai<D>::create() {
    JST_CHECK(CastImpl::create());

    if (bypass) {
        return Result::SUCCESS;
    }

    const U64 mode = CastMode(inputScale, outputScale);
    const bool doubleWork = NeedsDoubleWork(input.dtype()) || NeedsDoubleWork(outputDtype);
    const I64 outputMax = outputScale.integer
        ? std::numeric_limits<I64>::max() >> (64 - outputScale.bits)
        : 0;
    const I64 shift = static_cast<I64>(outputScale.bits) - static_cast<I64>(inputScale.bits);
    const bool shiftUp = shift >= 0;
    const I64 rshift = (mode == kModeIntegerToInteger && !shiftUp) ? -shift : 0;

    specs = {
        {"N", output.size()},
        {"RANK", static_cast<U64>(input.rank())},
        {"CONTIGUOUS", input.contiguous()},
        {"SHAPE", std::vector<U64>(input.shape().begin(), input.shape().end())},
        {"STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
        {"IN", ComponentType(input.dtype())},
        {"OUT", ComponentType(outputDtype)},
        {"WORK", doubleWork ? DataType::F64 : DataType::F32},
        {"IN_COMPONENTS", static_cast<U64>(IsDataTypeComplex(input.dtype()) ? 2 : 1)},
        {"OUT_COMPONENTS", static_cast<U64>(IsDataTypeComplex(outputDtype) ? 2 : 1)},
        {"MODE", mode},
        {"IN_UNSIGNED", inputScale.integer && inputScale.isUnsigned},
        {"OUT_INTEGER", outputScale.integer},
        {"OUT_UNSIGNED", outputScale.integer && outputScale.isUnsigned},
        {"OUT_64", outputScale.integer && outputScale.bits == 64},
        {"IN_BIAS", IntegerBias(inputScale)},
        {"OUT_BIAS", IntegerBias(outputScale)},
        {"INV_SCALE", inputScale.integer ? 1.0 / inputScale.fullScale : 1.0},
        {"GAIN", outputScale.integer ? outputScale.fullScale : 1.0},
        {"OUT_MAX", outputMax},
        {"SHIFT_UP", shiftUp},
        {"MUL", (mode == kModeIntegerToInteger && shiftUp) ? (I64{1} << shift) : I64{1}},
        {"RSHIFT", rshift},
        {"RDIV", I64{1} << rshift},
        {"HALF", rshift > 0 ? (I64{1} << (rshift - 1)) : I64{0}},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result CastImplSamurai<D>::computeInitialize() {
    if (bypass) {
        return Result::SUCCESS;
    }

    JST_CHECK(this->createKernel(kCastKernelName, kCastKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
void CastImplSamurai<D>::computePlan(Samurai::Plan& plan) const {
    if (bypass || output.size() == 0) {
        return;
    }

    const U64 inputOffset = input.offset();
    const Extent3D<U64> grid = {
        (output.size() + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    plan.dispatch(kCastKernelName, grid, {&input, &output}, inputOffset);
}

template<DeviceType D>
Result CastImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kCastKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(CastImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(CastImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(CastImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
