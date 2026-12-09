#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

#include <jetstream/backend/devices/cpu/helpers.hh>
#include <jetstream/memory/macros.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct RrcFilterImplNativeCpu : public RrcFilterImpl,
                                public NativeCpuRuntimeContext,
                                public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    template<typename T>
    Result filterKernel();

    Tensor workspace;
    std::function<Result()> kernel;
};

Result RrcFilterImplNativeCpu::validate() {
    JST_CHECK(RrcFilterImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::CF32 &&
        inputTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_RRC_FILTER_NATIVE_CPU] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    U64 coefficientBytes = 0;
    U64 historyElements = 0;
    U64 historyBytes = 0;
    U64 workspaceElements = 0;
    U64 workspaceBytes = 0;
    U64 alignedBytes = 0;
    if (!detail::CheckedMultiply(candidate()->taps,
                                 static_cast<U64>(sizeof(F32)),
                                 coefficientBytes) ||
        !detail::CheckedPageAlignedSize(coefficientBytes, alignedBytes) ||
        alignedBytes > std::numeric_limits<std::size_t>::max() ||
        !detail::CheckedMultiply(candidate()->taps - 1,
                                 validatedLaneCount,
                                 historyElements) ||
        !detail::CheckedMultiply(historyElements,
                                 static_cast<U64>(DataTypeSize(inputTensor.dtype())),
                                 historyBytes) ||
        !detail::CheckedPageAlignedSize(historyBytes, alignedBytes) ||
        alignedBytes > std::numeric_limits<std::size_t>::max() ||
        !detail::CheckedAdd(candidate()->taps - 1,
                            inputTensor.shape(*validatedSignalAxes.sample),
                            workspaceElements) ||
        !detail::CheckedMultiply(workspaceElements,
                                 static_cast<U64>(DataTypeSize(inputTensor.dtype())),
                                 workspaceBytes) ||
        !detail::CheckedPageAlignedSize(workspaceBytes, alignedBytes) ||
        alignedBytes > std::numeric_limits<std::size_t>::max()) {
        JST_ERROR("[MODULE_RRC_FILTER_NATIVE_CPU] Filter buffers exceed the supported allocation range.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result RrcFilterImplNativeCpu::create() {
    JST_CHECK(RrcFilterImpl::create());

    // Start from silence. GPU implementations track the first run in the kernel instead.
    std::memset(history.data(), 0, history.sizeBytes());

    JST_CHECK(workspace.create(input.device(), input.dtype(),
                               {taps - 1 + input.shape(*signalAxes.sample)}));

    if (input.dtype() == DataType::CF32) {
        kernel = [this]() { return filterKernel<CF32>(); };
    } else {
        kernel = [this]() { return filterKernel<F32>(); };
    }

    return Result::SUCCESS;
}

Result RrcFilterImplNativeCpu::computeSubmit() {
    return kernel();
}

namespace {

constexpr U64 kVectorLanes = 4;
constexpr U64 kBlockVectors = 4;
constexpr U64 kBlockComponents = kVectorLanes * kBlockVectors;

template<typename T>
void convolve(const T* samples,
              T* output,
              const F32* coefficients,
              const U64 sampleCount,
              const U64 taps,
              const U64 outputStride) {
    constexpr U64 kComponentsPerSample = sizeof(T) / sizeof(F32);
    constexpr U64 kBlockSamples = kBlockComponents / kComponentsPerSample;
    const U64 halfTaps = taps / 2;
    const F32 centerCoefficient = coefficients[halfTaps];
    const U64 blockEnd = outputStride == 1
        ? sampleCount - sampleCount % kBlockSamples : 0;

    for (U64 sample = 0; sample < blockEnd; sample += kBlockSamples) {
        const F32* centerWindow = reinterpret_cast<const F32*>(samples + sample + halfTaps);
        alignas(16) F32 sums0[kVectorLanes];
        alignas(16) F32 sums1[kVectorLanes];
        alignas(16) F32 sums2[kVectorLanes];
        alignas(16) F32 sums3[kVectorLanes];
        for (U64 lane = 0; lane < kVectorLanes; ++lane) {
            sums0[lane] = centerWindow[0 * kVectorLanes + lane] * centerCoefficient;
            sums1[lane] = centerWindow[1 * kVectorLanes + lane] * centerCoefficient;
            sums2[lane] = centerWindow[2 * kVectorLanes + lane] * centerCoefficient;
            sums3[lane] = centerWindow[3 * kVectorLanes + lane] * centerCoefficient;
        }

        for (U64 tap = 0; tap < halfTaps; ++tap) {
            const F32 coefficient = coefficients[tap];
            const F32* windowLow = reinterpret_cast<const F32*>(samples + sample + tap);
            const F32* windowHigh = reinterpret_cast<const F32*>(samples + sample + taps - 1 - tap);
            for (U64 lane = 0; lane < kVectorLanes; ++lane) {
                sums0[lane] += (windowLow[0 * kVectorLanes + lane] + windowHigh[0 * kVectorLanes + lane]) * coefficient;
                sums1[lane] += (windowLow[1 * kVectorLanes + lane] + windowHigh[1 * kVectorLanes + lane]) * coefficient;
                sums2[lane] += (windowLow[2 * kVectorLanes + lane] + windowHigh[2 * kVectorLanes + lane]) * coefficient;
                sums3[lane] += (windowLow[3 * kVectorLanes + lane] + windowHigh[3 * kVectorLanes + lane]) * coefficient;
            }
        }

        F32* destination = reinterpret_cast<F32*>(output + sample);
        std::memcpy(destination + 0 * kVectorLanes, sums0, sizeof(sums0));
        std::memcpy(destination + 1 * kVectorLanes, sums1, sizeof(sums1));
        std::memcpy(destination + 2 * kVectorLanes, sums2, sizeof(sums2));
        std::memcpy(destination + 3 * kVectorLanes, sums3, sizeof(sums3));
    }

    for (U64 sample = blockEnd; sample < sampleCount; ++sample) {
        T sum = samples[sample + halfTaps] * centerCoefficient;
        for (U64 tap = 0; tap < halfTaps; ++tap) {
            sum += (samples[sample + tap] + samples[sample + taps - 1 - tap]) * coefficients[tap];
        }
        output[sample * outputStride] = sum;
    }
}

}  // namespace

template<typename T>
Result RrcFilterImplNativeCpu::filterKernel() {
    const T* inPtr = input.data<T>();
    T* outPtr = output.data<T>();
    T* histPtr = history.data<T>();
    T* window = workspace.data<T>();
    const F32* coeffPtr = coeffs.data<F32>();
    const U64 historyCount = taps - 1;
    const Index sampleAxis = *signalAxes.sample;
    const U64 sampleCount = input.shape(sampleAxis);
    const U64 inputSampleStride = input.stride(sampleAxis);
    const U64 outputSampleStride = output.stride(sampleAxis);
    const U64 batchCount = signalAxes.batch
        ? input.shape(*signalAxes.batch) : 1;
    const U64 inputBatchStride = signalAxes.batch
        ? input.stride(*signalAxes.batch) : 0;
    const U64 outputBatchStride = signalAxes.batch
        ? output.stride(*signalAxes.batch) : 0;

    for (U64 lane = 0; lane < laneCount; ++lane) {
        U64 coordinates = lane;
        U64 inputLaneOffset = 0;
        U64 outputLaneOffset = 0;
        for (Index axis = input.rank(); axis-- > 0;) {
            if (axis == sampleAxis ||
                (signalAxes.batch && axis == *signalAxes.batch)) {
                continue;
            }
            const U64 coordinate = coordinates % input.shape(axis);
            coordinates /= input.shape(axis);
            inputLaneOffset += coordinate * input.stride(axis);
            outputLaneOffset += coordinate * output.stride(axis);
        }

        T* laneHistory = histPtr + lane * historyCount;
        for (U64 batch = 0; batch < batchCount; ++batch) {
            const T* batchInput = inPtr + inputLaneOffset + batch * inputBatchStride;
            T* batchOutput = outPtr + outputLaneOffset + batch * outputBatchStride;

            if (inputSampleStride == 1 && sampleCount > historyCount) {
                std::memcpy(window, laneHistory, historyCount * sizeof(T));
                std::memcpy(window + historyCount, batchInput, historyCount * sizeof(T));
                convolve(window, batchOutput, coeffPtr, historyCount, taps, outputSampleStride);
                convolve(batchInput,
                         batchOutput + historyCount * outputSampleStride,
                         coeffPtr,
                         sampleCount - historyCount,
                         taps,
                         outputSampleStride);
                std::memcpy(laneHistory, batchInput + sampleCount - historyCount, historyCount * sizeof(T));
            } else {
                std::copy_n(laneHistory, historyCount, window);
                if (inputSampleStride == 1) {
                    std::copy_n(batchInput, sampleCount, window + historyCount);
                } else {
                    for (U64 sample = 0; sample < sampleCount; ++sample) {
                        window[historyCount + sample] = batchInput[sample * inputSampleStride];
                    }
                }

                convolve(window, batchOutput, coeffPtr, sampleCount, taps, outputSampleStride);

                std::copy_n(window + sampleCount, historyCount, laneHistory);
            }
        }
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(RrcFilterImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
