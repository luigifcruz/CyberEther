#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

#include <jetstream/constants.hh>
#include <jetstream/memory/macros.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/numeric.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

bool FitsHostAllocation(const U64 rows, const U64 columns, const U64 elementSize) {
    U64 bytes = 0;
    U64 alignedBytes = 0;
    return detail::CheckedMultiply(rows, columns, bytes) &&
           detail::CheckedMultiply(bytes, elementSize, bytes) &&
           detail::CheckedPageAlignedSize(bytes, alignedBytes) &&
           alignedBytes <= std::numeric_limits<std::size_t>::max();
}

CF32 ComputeOscillator(const F64 baseCycles,
                       const F64 freqCycles,
                       const F64 freqCyclesHigh,
                       const U64 globalSample,
                       const U64 chunkShift,
                       const U64 chunkMask) {
    const F64 highCount = static_cast<F64>(globalSample >> chunkShift);
    const F64 lowCount = static_cast<F64>(globalSample & chunkMask);
    const F64 cycles = baseCycles +
                       freqCyclesHigh * highCount +
                       freqCycles * lowCount;
    const F64 wrappedCycles = cycles - std::rint(cycles);
    const F32 angle = static_cast<F32>(2.0 * JST_PI * wrappedCycles);
    return CF32(std::cos(angle), std::sin(angle));
}

}  // namespace

struct FilterImplNativeCpu : public FilterImpl,
                             public NativeCpuRuntimeContext,
                             public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result reconfigure() final;
    Result computeSubmit() override;

 private:
    template<typename T>
    Result filterKernel();

    Tensor prototype;
    Tensor shift;
    Tensor history;
    Tensor workspace;
    Tensor pending;
    F64 nextTime = 0.0;
    U64 pendingCount = 0;
};

Result FilterImplNativeCpu::validate() {
    JST_CHECK(FilterImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_FILTER_NATIVE_CPU] Input must be F32 or CF32.");
        return Result::ERROR;
    }

    const auto& candidatePlan = validatedPlan;
    const U64 elementSize = DataTypeSize(inputTensor.dtype());
    if (!FitsHostAllocation(kPhaseCount + 1, candidatePlan.tapSpan, sizeof(F32)) ||
        !FitsHostAllocation(candidatePlan.headCount, candidatePlan.tapSpan, sizeof(CF32)) ||
        !FitsHostAllocation(candidatePlan.outputLaneCount, candidatePlan.historyLength, sizeof(CF32)) ||
        !FitsHostAllocation(1, candidatePlan.streamLength, elementSize) ||
        !FitsHostAllocation(candidatePlan.outputLaneCount, candidatePlan.pendingCapacity, sizeof(CF32)) ||
        !FitsHostAllocation(candidatePlan.outputLaneCount, candidatePlan.outputPerLane, sizeof(CF32))) {
        JST_ERROR("[MODULE_FILTER_NATIVE_CPU] Buffers exceed the allocation range.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result FilterImplNativeCpu::create() {
    JST_CHECK(FilterImpl::create());

    JST_CHECK(prototype.create(input.device(), DataType::F32,
                               {kPhaseCount + 1, plan.tapSpan}));
    JST_CHECK(shift.create(input.device(), DataType::CF32,
                           {plan.headCount, plan.tapSpan}));
    JST_CHECK(history.create(input.device(), DataType::CF32,
                             {plan.outputLaneCount, plan.historyLength}));
    JST_CHECK(workspace.create(input.device(), input.dtype(),
                               {plan.streamLength}));
    JST_CHECK(pending.create(input.device(), DataType::CF32,
                             {plan.outputLaneCount, plan.pendingCapacity}));

    buildPrototypeTable(prototype.data<F32>());
    buildShiftTable(shift.data<CF32>());
    std::memset(history.data(), 0, history.sizeBytes());
    nextTime = 0.0;
    pendingCount = 0;

    return Result::SUCCESS;
}

Result FilterImplNativeCpu::reconfigure() {
    JST_CHECK(FilterImpl::reconfigure());

    buildShiftTable(shift.data<CF32>());

    return Result::SUCCESS;
}

Result FilterImplNativeCpu::computeSubmit() {
    return input.dtype() == DataType::CF32 ? filterKernel<CF32>()
                                           : filterKernel<F32>();
}

template<typename T>
Result FilterImplNativeCpu::filterKernel() {
    U64 produced = 0;
    F64 updatedTime = 0.0;
    computeStepRange(nextTime, produced, updatedTime);

    const Index inputSampleAxis = *plan.inputAxes.sample;
    const Index outputChannelAxis = *plan.outputAxes.channel;
    const Index outputSampleAxis = *plan.outputAxes.sample;
    const bool hasBatch = plan.inputAxes.batch.has_value();
    const U64 inputSampleStride = input.stride(inputSampleAxis);
    const U64 inputBatchStride = hasBatch ? input.stride(*plan.inputAxes.batch) : 0;
    const U64 outputChannelStride = output.stride(outputChannelAxis);
    const U64 outputSampleStride = output.stride(outputSampleAxis);
    const U64 outputBatchStride = hasBatch ? output.stride(*plan.outputAxes.batch) : 0;

    const U64 span = plan.tapSpan;
    const U64 historyLength = plan.historyLength;
    const U64 chunkMask = (U64{1} << kPhaseChunkShift) - 1;
    const F32* prototypeData = prototype.data<F32>();
    const CF32* shiftData = shift.data<CF32>();
    const T* inputData = input.data<T>();
    CF32* outputData = output.data<CF32>();
    T* streamBuffer = workspace.data<T>();

    const U64 newCount = pendingCount + produced;
    const bool emitOutput = newCount >= plan.outputPerLane;
    const U64 remaining = emitOutput ? (newCount - plan.outputPerLane) : newCount;

    for (U64 inputLane = 0; inputLane < plan.inputLaneCount; ++inputLane) {
        U64 coordinates = inputLane;
        U64 inputLaneOffset = 0;
        U64 outputLaneOffset = 0;
        for (Index axis = input.rank(); axis-- > 0;) {
            if (axis == inputSampleAxis || (hasBatch && axis == *plan.inputAxes.batch)) {
                continue;
            }
            const U64 coordinate = coordinates % input.shape(axis);
            coordinates /= input.shape(axis);
            inputLaneOffset += coordinate * input.stride(axis);
            const Index outputAxis = axis > inputSampleAxis ? (axis + 1) : axis;
            outputLaneOffset += coordinate * output.stride(outputAxis);
        }

        for (U64 batch = 0; batch < plan.batchCount; ++batch) {
            const T* source = inputData + inputLaneOffset + batch * inputBatchStride;
            T* destination = streamBuffer + batch * plan.inputSamples;
            for (U64 sample = 0; sample < plan.inputSamples; ++sample) {
                destination[sample] = source[sample * inputSampleStride];
            }
        }

        for (U64 head = 0; head < plan.headCount; ++head) {
            const U64 outputLane = inputLane * plan.headCount + head;
            CF32* laneHistory = history.data<CF32>() + outputLane * historyLength;
            CF32* queued = pending.data<CF32>() + outputLane * plan.pendingCapacity;
            const CF32* headShift = shiftData + head * span;
            const F64 headBaseCycles = basePhaseCycles[head];
            const F64 headFreqCycles = freqCycles[head];
            const F64 headFreqHigh = freqCyclesHigh[head];

            for (U64 stepIndex = 0; stepIndex < produced; ++stepIndex) {
                const F64 sampleTime = nextTime + static_cast<F64>(stepIndex) * plan.step;
                const U64 sampleIndex = std::min(static_cast<U64>(sampleTime),
                                                 plan.streamLength - 1);
                const F64 fraction = std::clamp(sampleTime - static_cast<F64>(sampleIndex),
                                                0.0,
                                                1.0);
                const F64 phaseScaled = fraction * static_cast<F64>(kPhaseCount);
                const U64 phaseIndex = std::min(static_cast<U64>(phaseScaled),
                                                kPhaseCount - 1);
                const F32 alpha = static_cast<F32>(phaseScaled - static_cast<F64>(phaseIndex));
                const F32 beta = 1.0f - alpha;
                const F32* phaseRow0 = prototypeData + phaseIndex * span;
                const F32* phaseRow1 = phaseRow0 + span;

                F32 historySumReal = 0.0f;
                F32 historySumImag = 0.0f;
                F32 inputSumReal = 0.0f;
                F32 inputSumImag = 0.0f;
                for (U64 tap = 0; tap < span; ++tap) {
                    const F32 weight = beta * phaseRow0[tap] + alpha * phaseRow1[tap];
                    const U64 streamPos = sampleIndex + tap;
                    if (streamPos < historyLength) {
                        const CF32 historyValue = laneHistory[streamPos];
                        historySumReal += weight * historyValue.real();
                        historySumImag += weight * historyValue.imag();
                    } else {
                        const U64 relativeSample = streamPos - historyLength;
                        const CF32 shiftedTap = headShift[tap];
                        if constexpr (std::is_same_v<T, CF32>) {
                            const CF32 sampleValue = streamBuffer[relativeSample];
                            const F32 tapReal = weight * shiftedTap.real();
                            const F32 tapImag = weight * shiftedTap.imag();
                            inputSumReal += sampleValue.real() * tapReal - sampleValue.imag() * tapImag;
                            inputSumImag += sampleValue.real() * tapImag + sampleValue.imag() * tapReal;
                        } else {
                            const F32 scaled = weight * streamBuffer[relativeSample];
                            inputSumReal += scaled * shiftedTap.real();
                            inputSumImag += scaled * shiftedTap.imag();
                        }
                    }
                }

                const CF32 rotation = ComputeOscillator(headBaseCycles,
                                                        headFreqCycles,
                                                        headFreqHigh,
                                                        sampleOffset + sampleIndex,
                                                        kPhaseChunkShift,
                                                        chunkMask);
                const F32 rotatedReal = inputSumReal * rotation.real() -
                                        inputSumImag * rotation.imag();
                const F32 rotatedImag = inputSumReal * rotation.imag() +
                                        inputSumImag * rotation.real();

                queued[pendingCount + stepIndex] = CF32(historySumReal + rotatedReal,
                                                        historySumImag + rotatedImag);
            }

            const U64 copiedFromStream = std::min(historyLength, plan.streamLength);
            const U64 keptFromHistory = historyLength - copiedFromStream;
            if (keptFromHistory > 0) {
                std::memmove(laneHistory,
                             laneHistory + plan.streamLength,
                             keptFromHistory * sizeof(CF32));
            }
            const U64 streamStart = plan.streamLength - copiedFromStream;
            for (U64 index = 0; index < copiedFromStream; ++index) {
                const U64 sourceIndex = streamStart + index;
                const CF32 rotation = ComputeOscillator(headBaseCycles,
                                                        headFreqCycles,
                                                        headFreqHigh,
                                                        sampleOffset + sourceIndex,
                                                        kPhaseChunkShift,
                                                        chunkMask);
                if constexpr (std::is_same_v<T, CF32>) {
                    const CF32 sampleValue = streamBuffer[sourceIndex];
                    laneHistory[keptFromHistory + index] = CF32(
                        sampleValue.real() * rotation.real() - sampleValue.imag() * rotation.imag(),
                        sampleValue.real() * rotation.imag() + sampleValue.imag() * rotation.real());
                } else {
                    const F32 sampleValue = streamBuffer[sourceIndex];
                    laneHistory[keptFromHistory + index] = CF32(sampleValue * rotation.real(),
                                                                sampleValue * rotation.imag());
                }
            }

            if (emitOutput) {
                for (U64 batch = 0; batch < plan.batchCount; ++batch) {
                    CF32* destination = outputData +
                                        outputLaneOffset +
                                        head * outputChannelStride +
                                        batch * outputBatchStride;
                    const CF32* source = queued + batch * plan.outputSamples;
                    for (U64 sample = 0; sample < plan.outputSamples; ++sample) {
                        destination[sample * outputSampleStride] = source[sample];
                    }
                }
                if (remaining > 0) {
                    std::memmove(queued, queued + plan.outputPerLane, remaining * sizeof(CF32));
                }
            }
        }
    }

    nextTime = updatedTime;
    sampleOffset += plan.streamLength;
    pendingCount = remaining;

    if (!emitOutput) {
        return Result::SKIP;
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(FilterImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
