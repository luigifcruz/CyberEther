#include <cmath>
#include <complex>
#include <limits>

#include <jetstream/backend/devices/cpu/helpers.hh>
#include <jetstream/constants.hh>
#include <jetstream/memory/macros.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kOscillatorSyncInterval = 256;

}  // namespace

struct SsbImplNativeCpu : public SsbImpl,
                          public NativeCpuRuntimeContext,
                          public Scheduler::Context {
 public:
    Result validate() final;
    Result computeSubmit() override;
};

Result SsbImplNativeCpu::validate() {
    JST_CHECK(SsbImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_SSB_NATIVE_CPU] Input must be complex (CF32), got {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    U64 alignedOutputBytes = 0;
    if (!detail::CheckedPageAlignedSize(validatedOutputSizeBytes, alignedOutputBytes) ||
        alignedOutputBytes > std::numeric_limits<std::size_t>::max()) {
        JST_ERROR("[MODULE_SSB_NATIVE_CPU] Output allocation size ({} bytes) is too large.",
                  validatedOutputSizeBytes);
        return Result::ERROR;
    }

    U64 alignedLaneStateBytes = 0;
    if (!detail::CheckedPageAlignedSize(validatedLaneStateSizeBytes, alignedLaneStateBytes) ||
        alignedLaneStateBytes > std::numeric_limits<std::size_t>::max()) {
        JST_ERROR("[MODULE_SSB_NATIVE_CPU] Lane state allocation size ({} bytes) is too large.",
                  validatedLaneStateSizeBytes);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result SsbImplNativeCpu::computeSubmit() {
    const CF32* inputData = input.data<CF32>();
    F32* outputData = output.data<F32>();
    const Index sampleAxis = *signalAxes.sample;
    const U64 sampleCount = input.shape(sampleAxis);
    const U64 inputSampleStride = input.stride(sampleAxis);
    const U64 outputSampleStride = output.stride(sampleAxis);
    const U64 batchCount = signalAxes.batch ? input.shape(*signalAxes.batch) : 1;
    const U64 inputBatchStride = signalAxes.batch ? input.stride(*signalAxes.batch) : 0;
    const U64 outputBatchStride = signalAxes.batch ? output.stride(*signalAxes.batch) : 0;
    const F64 inputStepReal = std::cos(inputPhaseIncrement);
    const F64 inputStepImag = std::sin(inputPhaseIncrement);
    const F64 outputStepReal = std::cos(outputPhaseIncrement);
    const F64 outputStepImag = std::sin(outputPhaseIncrement);

    for (U64 lane = 0; lane < laneCount; ++lane) {
        U64 coordinates = lane;
        U64 inputLaneOffset = 0;
        U64 outputLaneOffset = 0;
        for (Index axis = input.rank(); axis-- > 0;) {
            if (axis == sampleAxis || (signalAxes.batch && axis == *signalAxes.batch)) {
                continue;
            }
            const U64 coordinate = coordinates % input.shape(axis);
            coordinates /= input.shape(axis);
            inputLaneOffset += coordinate * input.stride(axis);
            outputLaneOffset += coordinate * output.stride(axis);
        }

        auto& state = laneStates[lane];
        F64 inputPhase = state.inputPhase;
        F64 outputPhase = state.outputPhase;
        F64 inputOscillatorReal = std::cos(inputPhase);
        F64 inputOscillatorImag = std::sin(inputPhase);
        F64 outputOscillatorReal = std::cos(outputPhase);
        F64 outputOscillatorImag = std::sin(outputPhase);
        U64 stepsSinceSync = 0;

        for (U64 batch = 0; batch < batchCount; ++batch) {
            const U64 inputBatchOffset = inputLaneOffset + batch * inputBatchStride;
            const U64 outputBatchOffset = outputLaneOffset + batch * outputBatchStride;
            for (U64 sample = 0; sample < sampleCount; ++sample) {
                const U64 inputOffset = inputBatchOffset + sample * inputSampleStride;
                const U64 outputOffset = outputBatchOffset + sample * outputSampleStride;
                const CF32 current = inputData[inputOffset];

                if (!std::isfinite(current.real()) || !std::isfinite(current.imag())) {
                    outputData[outputOffset] = std::numeric_limits<F32>::quiet_NaN();
                } else {
                    const F64 sampleReal = static_cast<F64>(current.real());
                    const F64 sampleImag = static_cast<F64>(current.imag());
                    F64 shiftedReal = sampleReal * inputOscillatorReal -
                                      sampleImag * inputOscillatorImag;
                    F64 shiftedImag = sampleReal * inputOscillatorImag +
                                      sampleImag * inputOscillatorReal;

                    for (U64 section = 0; section < kBiquadCount; ++section) {
                        const auto& coefficients = lowPassFilter[section];
                        auto& realState = state.realFilter[section];
                        const F64 filteredReal = coefficients.b0 * shiftedReal + realState.z1;
                        realState.z1 = coefficients.b1 * shiftedReal -
                                       coefficients.a1 * filteredReal + realState.z2;
                        realState.z2 = coefficients.b2 * shiftedReal -
                                       coefficients.a2 * filteredReal;
                        shiftedReal = filteredReal;

                        auto& imagState = state.imagFilter[section];
                        const F64 filteredImag = coefficients.b0 * shiftedImag + imagState.z1;
                        imagState.z1 = coefficients.b1 * shiftedImag -
                                       coefficients.a1 * filteredImag + imagState.z2;
                        imagState.z2 = coefficients.b2 * shiftedImag -
                                       coefficients.a2 * filteredImag;
                        shiftedImag = filteredImag;
                    }

                    outputData[outputOffset] = static_cast<F32>(
                        shiftedReal * outputOscillatorReal - shiftedImag * outputOscillatorImag);
                }

                ++stepsSinceSync;
                if (stepsSinceSync == kOscillatorSyncInterval) {
                    inputPhase = std::remainder(
                        inputPhase + static_cast<F64>(stepsSinceSync) * inputPhaseIncrement,
                        2.0 * JST_PI);
                    outputPhase = std::remainder(
                        outputPhase + static_cast<F64>(stepsSinceSync) * outputPhaseIncrement,
                        2.0 * JST_PI);
                    inputOscillatorReal = std::cos(inputPhase);
                    inputOscillatorImag = std::sin(inputPhase);
                    outputOscillatorReal = std::cos(outputPhase);
                    outputOscillatorImag = std::sin(outputPhase);
                    stepsSinceSync = 0;
                } else {
                    const F64 nextInputReal = inputOscillatorReal * inputStepReal -
                                              inputOscillatorImag * inputStepImag;
                    const F64 nextInputImag = inputOscillatorReal * inputStepImag +
                                              inputOscillatorImag * inputStepReal;
                    inputOscillatorReal = nextInputReal;
                    inputOscillatorImag = nextInputImag;

                    const F64 nextOutputReal = outputOscillatorReal * outputStepReal -
                                               outputOscillatorImag * outputStepImag;
                    const F64 nextOutputImag = outputOscillatorReal * outputStepImag +
                                               outputOscillatorImag * outputStepReal;
                    outputOscillatorReal = nextOutputReal;
                    outputOscillatorImag = nextOutputImag;
                }
            }
        }

        if (stepsSinceSync > 0) {
            inputPhase = std::remainder(
                inputPhase + static_cast<F64>(stepsSinceSync) * inputPhaseIncrement,
                2.0 * JST_PI);
            outputPhase = std::remainder(
                outputPhase + static_cast<F64>(stepsSinceSync) * outputPhaseIncrement,
                2.0 * JST_PI);
        }
        state.inputPhase = inputPhase;
        state.outputPhase = outputPhase;
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(SsbImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
