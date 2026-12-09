#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kAmplitudeKernelName = "amplitude_kernel";
constexpr const char* kAmplitudeKernelSource = R"samurai(
(fn approx-log10-norm ((normVal F32) (expBias I32)) F32
  (let (((frac exp) (frexp normVal))
        (adjExp (+ exp expBias)))
    (* (+ (* (+ (* (+ (* 1.23149591368684f frac) -4.11852516267426f) frac)
                6.02197014179219f) frac)
          -3.13396450166353f
          (cast F32 adjExp))
       0.3010299956639812f)))

(kernel amplitude_kernel
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool) (T Type) (IS_COMPLEX Bool)
        (SHAPE (Array U64)) (STRIDE (Array U64)))
  (params
    (input        (Buf T))
    (output       (MutBuf F32))
    (inputOffset  U64)
    (scalingCoeff F32))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((inIdx (+ inputOffset idx)))
        (when-const (== CONTIGUOUS 0)
          (let ((rem idx)
                (acc inputOffset))
            (unroll (axis (- RANK 1) -1 -1)
              (let ((dim (at SHAPE axis))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= acc (* coord (at STRIDE axis)))))
            (set! inIdx acc)))
        (let ((raw (load input inIdx))
              (negInf (bitcast F32 0xFF800000u32))
              (posInf (bitcast F32 0x7F800000u32))
              (nanVal (bitcast F32 0x7FC00000u32))
              (isZero false)
              (isInf false)
              (isNan false)
              (normMag 1.0f)
              (expBias 0i32))
          (when-const (== IS_COMPLEX 1)
            (let ((uRe (& (bitcast U32 raw.re) 0x7FFFFFFFu32))
                  (uIm (& (bitcast U32 raw.im) 0x7FFFFFFFu32))
                  (hiU (max uRe uIm))
                  (loU (min uRe uIm)))
              (set! isInf (or (== uRe 0x7F800000u32) (== uIm 0x7F800000u32)))
              (set! isNan (and (not isInf) (or (> uRe 0x7F800000u32) (> uIm 0x7F800000u32))))
              (set! isZero (== hiU 0u32))
              (when (and (not isInf) (not isNan) (not isZero))
                (let ((isSub (< hiU 0x00800000u32))
                      (hiF (select isSub (cast F32 hiU) (bitcast F32 hiU)))
                      (loF (select isSub (cast F32 loU) (bitcast F32 loU)))
                      (ratio (select (== loU 0u32) 0.0f (/ loF hiF))))
                  (set! normMag (select (== loU 0u32) hiF (* hiF (sqrt (+ 1.0f (* ratio ratio))))))
                  (set! isInf (or isInf (== (& (bitcast U32 normMag) 0x7FFFFFFFu32) 0x7F800000u32)))
                  (set! expBias (select isSub -149i32 0i32))))))
          (when-const (== IS_COMPLEX 0)
            (let ((uMag (& (bitcast U32 raw) 0x7FFFFFFFu32)))
              (set! isInf (== uMag 0x7F800000u32))
              (set! isNan (> uMag 0x7F800000u32))
              (set! isZero (== uMag 0u32))
              (when (and (not isInf) (not isNan) (not isZero))
                (let ((isSub (< uMag 0x00800000u32)))
                  (set! normMag (select isSub (cast F32 uMag) (bitcast F32 uMag)))
                  (set! expBias (select isSub -149i32 0i32))))))
          (let ((db (+ (* 20.0f (approx-log10-norm normMag expBias)) scalingCoeff)))
            (store output idx
              (select isInf posInf
                (select isNan nanVal
                  (select isZero negInf db))))))))))
)samurai";

struct AmplitudeScalars {
    U64 inputOffset;
    F32 scalingCoeff;
};

}  // namespace

template<DeviceType D>
struct AmplitudeImplSamurai : public AmplitudeImpl,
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
    bool kernelCreated = false;
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result AmplitudeImplSamurai<D>::validate() {
    JST_CHECK(AmplitudeImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_AMPLITUDE_SAMURAI] Unsupported data type '{}'.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const U64 blockCount = inputTensor.size() / kThreadsPerBlock +
                           (inputTensor.size() % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_AMPLITUDE_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result AmplitudeImplSamurai<D>::create() {
    JST_CHECK(AmplitudeImpl::create());

    specs = {
        {"N", input.size()},
        {"RANK", static_cast<U64>(input.rank())},
        {"CONTIGUOUS", input.contiguous()},
        {"T", input.dtype()},
        {"IS_COMPLEX", IsDataTypeComplex(input.dtype())},
        {"SHAPE", std::vector<U64>(input.shape().begin(), input.shape().end())},
        {"STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result AmplitudeImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kAmplitudeKernelName, kAmplitudeKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result AmplitudeImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const AmplitudeScalars scalars{input.offset(), scalingCoeff};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kAmplitudeKernelName, handle, grid, {&input, &output},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result AmplitudeImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kAmplitudeKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(AmplitudeImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(AmplitudeImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(AmplitudeImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
