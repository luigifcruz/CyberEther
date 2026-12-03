#include <jetstream/constants.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cmath>
#include <limits>
#include <vector>

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
#include <cuda_runtime.h>
#endif

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kKernelName = "phase_correction_samurai";
constexpr const char* kKernelSource = R"samurai(
(kernel phase_correction_samurai
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool)
        (BATCH_COUNT U64) (BATCH_INNER U64)
        (CHANNEL_COUNT U64) (CHANNEL_INNER U64)
        (SHAPE (Array U64)) (STRIDE_IN (Array U64)))
  (params
    (in          (Buf CF32))
    (corrections (Buf CF32))
    (out         (MutBuf CF32))
    (offsetIn    U64))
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
          (let ((corr (load corrections (+ (* channel BATCH_COUNT) batch))))
            (store out idx (* (load in inIdx) corr))))))))
)samurai";

struct PhaseCorrectionScalars {
    U64 offsetIn;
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
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    U64 batchCount = 1;
    U64 channelCount = 1;
    std::vector<F64> phases;
    std::vector<F64> wrappedPhaseIncrements;
    std::vector<CF32> hostCorrections;
    Tensor corrections;
    Samurai::SpecMap specs;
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
    if (blockCount > kMaxGridSizeX) {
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

    phases.assign(channelCount, 0.0);
    wrappedPhaseIncrements.resize(channelCount);
    for (U64 channel = 0; channel < channelCount; ++channel) {
        const F64 increment = channelPhaseIncrements.empty()
            ? phaseIncrement
            : channelPhaseIncrements[channel];
        wrappedPhaseIncrements[channel] = std::remainder(increment, 2.0 * JST_PI);
    }

    hostCorrections.resize(channelCount * batchCount);
    const Residency corrResidency =
        input.device() == DeviceType::CUDA ? Residency::Device : Residency::Shared;
    JST_CHECK(corrections.create(input.device(),
                                 DataType::CF32,
                                 {channelCount * batchCount},
                                 {.residency = corrResidency}));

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
Result PhaseCorrectionImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kKernelName, kKernelSource, specs));
    kernelCreated = true;
    return Result::SUCCESS;
}

template<DeviceType D>
Result PhaseCorrectionImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    for (U64 channel = 0; channel < channelCount; ++channel) {
        for (U64 batch = 0; batch < batchCount; ++batch) {
            const F64 batchPhase = phases[channel] +
                wrappedPhaseIncrements[channel] * static_cast<F64>(batch);
            hostCorrections[channel * batchCount + batch] = {
                static_cast<F32>(std::cos(batchPhase)),
                static_cast<F32>(std::sin(batchPhase)),
            };
        }
    }

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
    if constexpr (D == DeviceType::CUDA) {
        const auto err = cudaMemcpyAsync(corrections.data(),
                                         hostCorrections.data(),
                                         hostCorrections.size() * sizeof(CF32),
                                         cudaMemcpyHostToDevice,
                                         handle);
        if (err != cudaSuccess) {
            JST_ERROR("[MODULE_PHASE_CORRECTION_SAMURAI] Failed to upload corrections: {}.",
                      cudaGetErrorString(err));
            return Result::ERROR;
        }
    } else
#endif
    {
        auto* corrData = static_cast<CF32*>(const_cast<void*>(corrections.buffer().hostData()));
        if (!corrData) {
            JST_ERROR("[MODULE_PHASE_CORRECTION_SAMURAI] Correction buffer is not host-accessible.");
            return Result::ERROR;
        }
        std::copy(hostCorrections.begin(), hostCorrections.end(), corrData);
    }

    const Tensor& liveInput = inputs().at("signal").tensor;
    const PhaseCorrectionScalars scalars{liveInput.offset()};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    JST_CHECK(this->scheduleKernel(kKernelName, handle, grid,
                                   {&liveInput, &corrections, &output},
                                   &scalars, sizeof(scalars)));

    for (U64 channel = 0; channel < channelCount; ++channel) {
        phases[channel] = std::remainder(
            phases[channel] +
                wrappedPhaseIncrements[channel] * static_cast<F64>(batchCount),
            2.0 * JST_PI);
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result PhaseCorrectionImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kKernelName));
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

}  // namespace Jetstream::Modules
