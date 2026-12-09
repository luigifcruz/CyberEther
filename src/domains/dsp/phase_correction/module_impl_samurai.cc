#include <jetstream/constants.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cmath>
#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kPhaseCorrectionKernelName = "phase_correction_kernel";
constexpr const char* kPhaseCorrectionKernelSource = R"samurai(
(kernel phase_correction_kernel
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool)
        (BATCH_COUNT U64) (BATCH_INNER U64)
        (CHANNEL_COUNT U64) (CHANNEL_INNER U64)
        (SHAPE (Array U64)) (STRIDE_IN (Array U64)))
  (params
    (in         (Buf CF32))
    (increments (Buf F64))
    (out        (MutBuf CF32))
    (offsetIn   U64)
    (batchStart U64))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((inIdx (+ offsetIn idx)))
        (when-const (== CONTIGUOUS 0)
          (let ((rem idx)
                (acc offsetIn))
            (unroll (axis (- RANK 1) -1 -1)
              (let ((dim (at SHAPE axis))
                    (coord (% rem dim)))
                (set! rem (/ rem dim))
                (+= acc (* coord (at STRIDE_IN axis)))))
            (set! inIdx acc)))
        (let ((batch 0)
              (channel 0))
          (when-const (> BATCH_COUNT 1)
            (set! batch (% (/ idx BATCH_INNER) BATCH_COUNT)))
          (when-const (> CHANNEL_COUNT 1)
            (set! channel (% (/ idx CHANNEL_INNER) CHANNEL_COUNT)))
          (let ((twoPi 6.283185307179586)
                (phase (* (load increments channel) (cast F64 (+ batchStart batch))))
                (wrapped (- phase (* twoPi (rint (/ phase twoPi))))))
            (store out idx (* (load in inIdx) (cf32 (cos wrapped) (sin wrapped))))))))))
)samurai";

struct PhaseCorrectionScalars {
    U64 offsetIn;
    U64 batchStart;
};

}  // namespace

template<DeviceType D>
struct PhaseCorrectionImplSamurai : public PhaseCorrectionImpl,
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
    U64 batchCount = 1;
    U64 channelCount = 1;
    U64 batchStart = 0;
    Tensor increments;
    Samurai::SpecMap specs;

    Result uploadIncrements();
};

template<DeviceType D>
Result PhaseCorrectionImplSamurai<D>::validate() {
    JST_CHECK(PhaseCorrectionImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_PHASE_CORRECTION_SAMURAI] Input must be CF32.");
        return Result::ERROR;
    }

    const U64 blockCount = inputTensor.size() / kThreadsPerBlock +
                           (inputTensor.size() % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_PHASE_CORRECTION_SAMURAI] Signal size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result PhaseCorrectionImplSamurai<D>::create() {
    JST_CHECK(PhaseCorrectionImpl::create());

    batchCount = batchAxis ? input.shape(*batchAxis) : 1;
    U64 batchInnerSize = 1;
    if (batchAxis) {
        for (Index axis = *batchAxis + 1; axis < input.rank(); ++axis) {
            batchInnerSize *= input.shape(axis);
        }
    }
    channelCount = channelAxis ? input.shape(*channelAxis) : 1;
    U64 channelInnerSize = 1;
    if (channelAxis) {
        for (Index axis = *channelAxis + 1; axis < input.rank(); ++axis) {
            channelInnerSize *= input.shape(axis);
        }
    }

    Buffer::Config tableConfig{};
    tableConfig.residency = Residency::Shared;
    JST_CHECK(increments.create(input.device(), DataType::F64, {channelCount}, tableConfig));
    JST_CHECK(uploadIncrements());
    batchStart = 0;

    specs = {
        {"N", output.size()},
        {"RANK", static_cast<U64>(output.rank())},
        {"CONTIGUOUS", input.contiguous()},
        {"BATCH_COUNT", batchCount},
        {"BATCH_INNER", batchInnerSize},
        {"CHANNEL_COUNT", channelCount},
        {"CHANNEL_INNER", channelInnerSize},
        {"SHAPE", std::vector<U64>(output.shape().begin(), output.shape().end())},
        {"STRIDE_IN", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result PhaseCorrectionImplSamurai<D>::reconfigure() {
    JST_CHECK(PhaseCorrectionImpl::reconfigure());

    return uploadIncrements();
}

template<DeviceType D>
Result PhaseCorrectionImplSamurai<D>::uploadIncrements() {
    Tensor incrementsCpu;
    JST_CHECK(incrementsCpu.create(DeviceType::CPU, DataType::F64, {channelCount}));
    auto* incrementsData = incrementsCpu.data<F64>();
    for (U64 channel = 0; channel < channelCount; ++channel) {
        const F64 increment = channelPhaseIncrements[channel];
        incrementsData[channel] = std::remainder(increment, 2.0 * JST_PI);
    }
    JST_CHECK(increments.copyFrom(incrementsCpu));

    return Result::SUCCESS;
}

template<DeviceType D>
Result PhaseCorrectionImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kPhaseCorrectionKernelName, kPhaseCorrectionKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result PhaseCorrectionImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const PhaseCorrectionScalars scalars{input.offset(), batchStart};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    JST_CHECK(this->scheduleKernel(kPhaseCorrectionKernelName, handle, grid,
                                   {&input, &increments, &output},
                                   &scalars, sizeof(scalars)));
    batchStart += batchCount;

    return Result::SUCCESS;
}

template<DeviceType D>
Result PhaseCorrectionImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kPhaseCorrectionKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(PhaseCorrectionImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(PhaseCorrectionImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(PhaseCorrectionImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
