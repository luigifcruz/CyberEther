#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kInvertKernelName = "invert_samurai";
constexpr const char* kInvertKernelSource = R"samurai(
(kernel invert_samurai
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool) (T Type)
        (AXIS_LEN U64) (AXIS_INNER U64) (IS_EVEN Bool) (ODD_PHASE_STEP F64)
        (SHAPE (Array U64)) (STRIDE (Array U64)))
  (params
    (input       (Buf T))
    (output      (MutBuf CF32))
    (inputOffset U64))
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
        (let ((v (cast CF32 (load input (+ inputOffset inIdx))))
              (axisCoord (% (/ idx AXIS_INNER) AXIS_LEN)))
          (when-const (== IS_EVEN 1)
            (let ((isOdd (!= (& axisCoord 1u64) 0u64))
                  (re (select isOdd (- v.re) v.re))
                  (im (select isOdd (- v.im) v.im)))
              (store output idx (cf32 re im))))
          (when-const (== IS_EVEN 0)
            (let ((step64 (/ (* 3.14159265358979323846 (cast F64 (- AXIS_LEN 1u64)))
                             (cast F64 AXIS_LEN)))
                  (phase64 (* (cast F64 axisCoord) step64))
                  (turns (rint (/ phase64 6.28318530717958647692)))
                  (phase (cast F32 (- phase64 (* turns 6.28318530717958647692))))
                  (pr (cos phase))
                  (pi (sin phase)))
              (store output idx (* v (cf32 pr pi))))))))))
)samurai";

}  // namespace

struct InvertImplNativeCudaSamurai : public InvertImpl,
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

Result InvertImplNativeCudaSamurai::validate() {
    JST_CHECK(InvertImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_INVERT_SAMURAI] Unsupported data type '{}'.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result InvertImplNativeCudaSamurai::create() {
    JST_CHECK(InvertImpl::create());

    U64 axisInnerSize = 1;
    for (Index axisIndex = resolvedAxis + 1; axisIndex < input.rank(); ++axisIndex) {
        axisInnerSize *= input.shape(axisIndex);
    }
    if (axisInnerSize == 0) {
        axisInnerSize = 1;
    }
    const U64 axisLength = input.shape(resolvedAxis) == 0 ? 1 : input.shape(resolvedAxis);
    const bool isEven = (axisLength & 1ULL) == 0;
    const F64 oddPhaseStep = 2.0 * JST_PI * static_cast<F64>(axisLength / 2ULL) / static_cast<F64>(axisLength);

    specs = {
        {"N", input.size()},
        {"RANK", static_cast<U64>(input.rank())},
        {"CONTIGUOUS", input.contiguous()},
        {"T", input.dtype()},
        {"AXIS_LEN", axisLength},
        {"AXIS_INNER", axisInnerSize},
        {"IS_EVEN", isEven},
        {"ODD_PHASE_STEP", oddPhaseStep},
        {"SHAPE", std::vector<U64>(input.shape().begin(), input.shape().end())},
        {"STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };
    return Result::SUCCESS;
}

Result InvertImplNativeCudaSamurai::computeInitialize() {
    JST_CHECK(createKernelFromSamurai(kInvertKernelName, kInvertKernelSource, specs));
    kernelCreated = true;
    return Result::SUCCESS;
}

Result InvertImplNativeCudaSamurai::computeSubmit(const cudaStream_t& stream) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const auto* inputBase = static_cast<const std::uint8_t*>(input.buffer().data());
    auto* outputBase = static_cast<std::uint8_t*>(output.buffer().data());
    if (!inputBase || !outputBase) {
        JST_ERROR("[MODULE_INVERT_SAMURAI] Missing input or output device buffer.");
        return Result::ERROR;
    }

    const void* inputData = inputBase;
    void* outputData = outputBase + output.offsetBytes();
    void* inputArgument = const_cast<void*>(inputData);
    U64 inputOffset = input.offset();
    void* arguments[] = {&inputArgument, &outputData, &inputOffset};

    const Extent3D<U64> block = {kThreadsPerBlock, 1, 1};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return scheduleKernel(kInvertKernelName, stream, grid, block, arguments);
}

Result InvertImplNativeCudaSamurai::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(destroyKernel(kInvertKernelName));
    }
    kernelCreated = false;
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(InvertImplNativeCudaSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");

}  // namespace Jetstream::Modules
