#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kAmplitudeKernelName = "amplitude_samurai";
constexpr const char* kAmplitudeKernelSource = R"samurai(
(fn approx-log10 ((value F32)) F32
  (let ((av (abs value))
        (isSub (< av 1.17549435e-38f))
        (normVal (select isSub (* av 16777216.0f) av))
        ((frac exp) (frexp normVal))
        (adjExp (select isSub (- exp 24i32) exp)))
    (* (+ (* (+ (* (+ (* 1.23149591368684f frac) -4.11852516267426f) frac)
                6.02197014179219f) frac)
          -3.13396450166353f
          (cast F32 adjExp))
       0.3010299956639812f)))

(kernel amplitude_samurai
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
      (let ((inIdx idx))
        (when-const (== CONTIGUOUS 0)
          (let ((rem idx)
                (acc 0u64))
            (unroll (axis (- RANK 1) -1 -1)
              (let ((dim (at SHAPE axis))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= acc (* coord (at STRIDE axis)))))
            (set! inIdx acc)))
        (let ((raw (load input (+ inputOffset inIdx)))
              (mag 0.0f))
          (when-const (== IS_COMPLEX 1)
            (let ((ar (abs raw.re))
                  (ai (abs raw.im))
                  (posInfC (bitcast F32 0x7F800000u32))
                  (anyInf (or (== ar posInfC) (== ai posInfC)))
                  (anyNan (or (!= ar ar) (!= ai ai)))
                  (hi (max ar ai))
                  (lo (min ar ai))
                  (ratio (select (== lo 0.0f) 0.0f (/ lo hi)))
                  (finMag (select (== lo 0.0f) hi (* hi (sqrt (+ 1.0f (* ratio ratio)))))))
              (set! mag (select anyInf posInfC (select anyNan (+ ar ai) finMag)))))
          (when-const (== IS_COMPLEX 0)
            (set! mag (abs raw)))
          (let ((negInf (bitcast F32 0xFF800000u32))
                (posInf (bitcast F32 0x7F800000u32))
                (db (+ (* 20.0f (approx-log10 mag)) scalingCoeff))
                (nonFin (select (== mag mag) posInf mag)))
            (store output idx
              (select (not (isfinite mag))
                nonFin
                (select (== mag 0.0f) negInf db)))))))))
)samurai";

}  // namespace

struct AmplitudeImplNativeCudaSamurai : public AmplitudeImpl,
                                        public NativeCudaRuntimeContext,
                                        public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeInitialize() override;
    Result computeSubmit(const cudaStream_t& stream) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Samurai::SpecMap specs;
};

Result AmplitudeImplNativeCudaSamurai::validate() {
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
    if (blockCount > kMaxGridSizeX) {
        JST_ERROR("[MODULE_AMPLITUDE_SAMURAI] Tensor size exceeds CUDA grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result AmplitudeImplNativeCudaSamurai::create() {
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

Result AmplitudeImplNativeCudaSamurai::computeInitialize() {
    JST_CHECK(createKernelFromSamurai(kAmplitudeKernelName, kAmplitudeKernelSource, specs));
    kernelCreated = true;
    return Result::SUCCESS;
}

Result AmplitudeImplNativeCudaSamurai::computeSubmit(const cudaStream_t& stream) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const auto* inputBase = static_cast<const std::uint8_t*>(input.buffer().data());
    auto* outputBase = static_cast<std::uint8_t*>(output.buffer().data());
    if (!inputBase || !outputBase) {
        JST_ERROR("[MODULE_AMPLITUDE_SAMURAI] Missing input or output device buffer.");
        return Result::ERROR;
    }

    const void* inputData = inputBase;
    void* outputData = outputBase + output.offsetBytes();
    void* inputArgument = const_cast<void*>(inputData);
    U64 inputOffset = input.offset();
    F32 coefficient = scalingCoeff;
    void* arguments[] = {&inputArgument, &outputData, &inputOffset, &coefficient};

    const Extent3D<U64> block = {kThreadsPerBlock, 1, 1};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return scheduleKernel(kAmplitudeKernelName, stream, grid, block, arguments);
}

Result AmplitudeImplNativeCudaSamurai::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(destroyKernel(kAmplitudeKernelName));
    }
    kernelCreated = false;
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(AmplitudeImplNativeCudaSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");

}  // namespace Jetstream::Modules
