#include "module_impl.hh"

#include <algorithm>
#include <cmath>
#include <limits>

#include <jetstream/constants.hh>
#include <jetstream/tools/numeric.hh>

namespace Jetstream::Modules {

namespace {

constexpr F64 kBlackmanA0 = 0.42;
constexpr F64 kBlackmanA1 = 0.50;
constexpr F64 kBlackmanA2 = 0.08;

bool NarrowNonzeroMetadata(const F64 value, F32& narrowed) {
    constexpr F64 kMaxF32 = static_cast<F64>(std::numeric_limits<F32>::max());
    if (value < -kMaxF32 || value > kMaxF32) {
        return false;
    }
    narrowed = static_cast<F32>(value);
    return std::isfinite(narrowed) && (value == 0.0 || narrowed != 0.0f);
}

F64 WrapCycles(const F64 cycles) {
    return cycles - std::rint(cycles);
}

}  // namespace

Result FilterImpl::validate() {
    validatedPlan = {};
    const auto& config = *candidate();

    if (!std::isfinite(config.sampleRate) || config.sampleRate <= 0.0) {
        JST_ERROR("[MODULE_FILTER] Sample rate must be positive ({}).", config.sampleRate);
        return Result::ERROR;
    }

    F32 sampleRateMetadata = 0.0f;
    if (!NarrowNonzeroMetadata(config.sampleRate, sampleRateMetadata)) {
        JST_ERROR("[MODULE_FILTER] Sample rate is not representable as nonzero F32 metadata ({}).",
                  config.sampleRate);
        return Result::ERROR;
    }

    if (!std::isfinite(config.bandwidth) || config.bandwidth <= 0.0) {
        JST_ERROR("[MODULE_FILTER] Bandwidth ({:.2f} MHz) must be between 0 and sample rate ({:.2f} MHz).",
                  config.bandwidth / 1e6, config.sampleRate / 1e6);
        return Result::ERROR;
    }

    F32 bandwidthMetadata = 0.0f;
    if (!NarrowNonzeroMetadata(config.bandwidth, bandwidthMetadata)) {
        JST_ERROR("[MODULE_FILTER] Bandwidth is not representable as nonzero F32 metadata ({}).",
                  config.bandwidth);
        return Result::ERROR;
    }

    if (config.bandwidth > config.sampleRate) {
        JST_ERROR("[MODULE_FILTER] Bandwidth ({:.2f} MHz) must be between 0 and sample rate ({:.2f} MHz).",
                  config.bandwidth / 1e6, config.sampleRate / 1e6);
        return Result::ERROR;
    }

    const F64 step = config.sampleRate / config.bandwidth;
    if (!std::isfinite(step) || step < 1.0) {
        JST_ERROR("[MODULE_FILTER] Sample rate to bandwidth ratio is out of range ({}).", step);
        return Result::ERROR;
    }

    if (config.taps == 0) {
        JST_ERROR("[MODULE_FILTER] Number of taps cannot be zero.");
        return Result::ERROR;
    }

    if ((config.taps % 2) == 0) {
        JST_ERROR("[MODULE_FILTER] Number of taps must be odd ({}).", config.taps);
        return Result::ERROR;
    }

    if (config.center.empty()) {
        JST_ERROR("[MODULE_FILTER] At least one center frequency is required.");
        return Result::ERROR;
    }

    const F64 halfSampleRate = config.sampleRate / 2.0;
    for (U64 head = 0; head < config.center.size(); ++head) {
        if (!std::isfinite(config.center[head])) {
            JST_ERROR("[MODULE_FILTER] Center frequency #{} ({:.2f} MHz) must be between {:.2f} MHz and {:.2f} MHz.",
                      head,
                      config.center[head] / 1e6,
                      -halfSampleRate / 1e6,
                      halfSampleRate / 1e6);
            return Result::ERROR;
        }
        F32 narrowedCenter = 0.0f;
        if (!NarrowNonzeroMetadata(config.center[head], narrowedCenter)) {
            JST_ERROR("[MODULE_FILTER] Center frequency #{} is not representable as F32 metadata ({}).",
                      head, config.center[head]);
            return Result::ERROR;
        }
        if (config.center[head] > halfSampleRate || config.center[head] < -halfSampleRate) {
            JST_ERROR("[MODULE_FILTER] Center frequency #{} ({:.2f} MHz) must be between {:.2f} MHz and {:.2f} MHz.",
                      head,
                      config.center[head] / 1e6,
                      -halfSampleRate / 1e6,
                      halfSampleRate / 1e6);
            return Result::ERROR;
        }
    }

    auto& candidatePlan = validatedPlan;
    candidatePlan.headCount = static_cast<U64>(config.center.size());
    candidatePlan.historyLength = config.taps;
    candidatePlan.step = step;
    candidatePlan.sampleRateMetadata = sampleRateMetadata;
    candidatePlan.bandwidthMetadata = bandwidthMetadata;

    if (!detail::CheckedAdd(config.taps, U64{1}, candidatePlan.tapSpan)) {
        JST_ERROR("[MODULE_FILTER] Filter tap count exceeds the supported range.");
        return Result::ERROR;
    }

    U64 prototypeElements = 0;
    U64 shiftElements = 0;
    if (!detail::CheckedMultiply(kPhaseCount + 1, candidatePlan.tapSpan, prototypeElements) ||
        !detail::CheckedMultiply(candidatePlan.headCount, candidatePlan.tapSpan, shiftElements)) {
        JST_ERROR("[MODULE_FILTER] Filter coefficient table exceeds the supported range.");
        return Result::ERROR;
    }

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (ResolveSignalAxes(inputTensor, candidatePlan.inputAxes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_FILTER] Input must contain valid signal axis metadata.");
        return Result::ERROR;
    }

    if (candidatePlan.inputAxes.channel) {
        JST_ERROR("[MODULE_FILTER] Signal already has channelAxis. Generated filter channels cannot be nested.");
        return Result::ERROR;
    }

    const Index signalSampleAxis = *candidatePlan.inputAxes.sample;
    const U64 inputSamples = inputTensor.shape(signalSampleAxis);
    if (inputSamples == 0) {
        JST_ERROR("[MODULE_FILTER] Signal input's sample dimension cannot be zero.");
        return Result::ERROR;
    }

    candidatePlan.inputSamples = inputSamples;
    candidatePlan.batchCount = candidatePlan.inputAxes.batch
                                   ? inputTensor.shape(*candidatePlan.inputAxes.batch)
                                   : 1;
    if (!detail::CheckedMultiply(candidatePlan.batchCount,
                                 candidatePlan.inputSamples,
                                 candidatePlan.streamLength)) {
        JST_ERROR("[MODULE_FILTER] Input stream length exceeds the supported range.");
        return Result::ERROR;
    }

    candidatePlan.inputLaneCount = inputTensor.size() / candidatePlan.streamLength;
    if (!detail::CheckedMultiply(candidatePlan.inputLaneCount,
                                 candidatePlan.headCount,
                                 candidatePlan.outputLaneCount)) {
        JST_ERROR("[MODULE_FILTER] Output channel layout exceeds the supported range.");
        return Result::ERROR;
    }

    U64 historyElements = 0;
    if (!detail::CheckedMultiply(candidatePlan.outputLaneCount,
                                 candidatePlan.historyLength,
                                 historyElements)) {
        JST_ERROR("[MODULE_FILTER] Filter history exceeds the supported range.");
        return Result::ERROR;
    }

    if (!(step - static_cast<F64>(candidatePlan.streamLength) < step)) {
        JST_ERROR("[MODULE_FILTER] Sample rate to bandwidth ratio ({}) cannot advance by one frame ({} samples).",
                  step, candidatePlan.streamLength);
        return Result::ERROR;
    }

    if (!detail::CheckedAdd(candidatePlan.streamLength,
                            candidatePlan.historyLength,
                            candidatePlan.workspaceSize)) {
        JST_ERROR("[MODULE_FILTER] Input processing geometry is too large.");
        return Result::ERROR;
    }

    const F64 u64Limit = std::ldexp(1.0, std::numeric_limits<U64>::digits);
    const F64 rawOutputSamples = std::ceil(static_cast<F64>(inputSamples) / step);
    if (!std::isfinite(rawOutputSamples) || rawOutputSamples < 0.0 ||
        rawOutputSamples >= u64Limit) {
        JST_ERROR("[MODULE_FILTER] Output sample count exceeds the supported range.");
        return Result::ERROR;
    }

    U64 outputSamples = static_cast<U64>(rawOutputSamples);
    while (outputSamples < inputSamples &&
           static_cast<F64>(outputSamples) * step < static_cast<F64>(inputSamples)) {
        ++outputSamples;
    }
    if (outputSamples == 0) {
        outputSamples = 1;
    }
    candidatePlan.outputSamples = outputSamples;

    if (!detail::CheckedMultiply(candidatePlan.outputSamples,
                                 candidatePlan.batchCount,
                                 candidatePlan.outputPerLane) ||
        !detail::CheckedMultiply(candidatePlan.outputPerLane,
                                 U64{2},
                                 candidatePlan.pendingCapacity)) {
        JST_ERROR("[MODULE_FILTER] Output buffering geometry is too large.");
        return Result::ERROR;
    }

    U64 outputElementCount = 0;
    if (!detail::CheckedMultiply(candidatePlan.outputLaneCount,
                                 candidatePlan.outputPerLane,
                                 outputElementCount)) {
        JST_ERROR("[MODULE_FILTER] Output shape exceeds the supported layout range.");
        return Result::ERROR;
    }

    candidatePlan.outputAxes.channel = signalSampleAxis;
    candidatePlan.outputAxes.sample = signalSampleAxis + 1;
    if (candidatePlan.inputAxes.batch) {
        candidatePlan.outputAxes.batch = *candidatePlan.inputAxes.batch >= signalSampleAxis
                                             ? *candidatePlan.inputAxes.batch + 1
                                             : *candidatePlan.inputAxes.batch;
    }

    candidatePlan.outputShape.reserve(inputTensor.rank() + 1);
    for (Index axis = 0; axis < inputTensor.rank(); ++axis) {
        if (axis == signalSampleAxis) {
            candidatePlan.outputShape.push_back(candidatePlan.headCount);
            candidatePlan.outputShape.push_back(candidatePlan.outputSamples);
        } else {
            candidatePlan.outputShape.push_back(inputTensor.shape(axis));
        }
    }

    return Result::SUCCESS;
}

Result FilterImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::DISCONTIGUOUS));

    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("buffer"));

    return Result::SUCCESS;
}

Result FilterImpl::create() {
    plan = validatedPlan;
    input = inputs().at("signal").tensor;

    JST_CHECK(output.create(input.device(), DataType::CF32, plan.outputShape));
    JST_CHECK(output.propagateAttributes(input));
    JST_CHECK(SetSignalAxes(output, plan.outputAxes));
    JST_CHECK(output.setAttribute("sampleRate", plan.bandwidthMetadata));

    initializePhaseState();

    outputs()["buffer"].produced(name(), "buffer", output);

    return Result::SUCCESS;
}

Result FilterImpl::reconfigure() {
    const auto& config = *candidate();
    if (config.sampleRate != sampleRate ||
        config.bandwidth != bandwidth ||
        config.taps != taps ||
        config.center.size() != center.size()) {
        return Result::RECREATE;
    }

    center = config.center;
    updatePhaseStateForCenter();

    return Result::SUCCESS;
}

void FilterImpl::buildPrototypeTable(F32* destination) const {
    const U64 span = plan.tapSpan;
    const F64 halfWidth = static_cast<F64>(span) / 2.0;
    const F64 centerIndex = halfWidth - 1.0;
    const F64 normalizedBandwidth = bandwidth / sampleRate;

    std::vector<F64> row(span, 0.0);
    for (U64 phase = 0; phase <= kPhaseCount; ++phase) {
        const F64 fraction = static_cast<F64>(phase) / static_cast<F64>(kPhaseCount);
        F64 rowSum = 0.0;
        for (U64 tap = 0; tap < span; ++tap) {
            const F64 tau = centerIndex - static_cast<F64>(tap) + fraction;
            const F64 normalizedPosition = tau / halfWidth;
            if (std::abs(normalizedPosition) >= 1.0) {
                row[tap] = 0.0;
                continue;
            }

            const F64 argument = JST_PI * normalizedBandwidth * tau;
            const F64 sincValue = argument == 0.0 ? 1.0 : std::sin(argument) / argument;
            const F64 windowAngle = JST_PI * normalizedPosition;
            const F64 windowValue = kBlackmanA0 +
                                    kBlackmanA1 * std::cos(windowAngle) +
                                    kBlackmanA2 * std::cos(2.0 * windowAngle);
            const F64 weight = sincValue * windowValue;
            row[tap] = weight;
            rowSum += weight;
        }

        const F64 inverseSum = rowSum != 0.0 ? (1.0 / rowSum) : 0.0;
        for (U64 tap = 0; tap < span; ++tap) {
            destination[phase * span + tap] = static_cast<F32>(row[tap] * inverseSum);
        }
    }
}

void FilterImpl::buildShiftTable(CF32* destination) const {
    const U64 span = plan.tapSpan;
    const U64 historyLength = plan.historyLength;
    for (U64 head = 0; head < plan.headCount; ++head) {
        const F64 cyclesPerSample = -center[head] / sampleRate;
        for (U64 tap = 0; tap < span; ++tap) {
            const F64 relativeTap = static_cast<F64>(tap) - static_cast<F64>(historyLength);
            const F64 wrappedCycles = WrapCycles(cyclesPerSample * relativeTap);
            const F64 angle = 2.0 * JST_PI * wrappedCycles;
            destination[head * span + tap] = CF32(static_cast<F32>(std::cos(angle)),
                                                  static_cast<F32>(std::sin(angle)));
        }
    }
}

void FilterImpl::initializePhaseState() {
    const F64 chunkScale = static_cast<F64>(U64{1} << kPhaseChunkShift);
    basePhaseCycles.assign(plan.headCount, 0.0);
    freqCycles.resize(plan.headCount);
    freqCyclesHigh.resize(plan.headCount);
    for (U64 head = 0; head < plan.headCount; ++head) {
        const F64 cycles = -center[head] / sampleRate;
        freqCycles[head] = cycles;
        freqCyclesHigh[head] = WrapCycles(cycles * chunkScale);
    }
    sampleOffset = 0;
}

void FilterImpl::updatePhaseStateForCenter() {
    const F64 chunkScale = static_cast<F64>(U64{1} << kPhaseChunkShift);
    const U64 chunkMask = (U64{1} << kPhaseChunkShift) - 1;
    const F64 highCount = static_cast<F64>(sampleOffset >> kPhaseChunkShift);
    const F64 lowCount = static_cast<F64>(sampleOffset & chunkMask);

    for (U64 head = 0; head < plan.headCount; ++head) {
        const F64 advanced = basePhaseCycles[head] +
                             freqCyclesHigh[head] * highCount +
                             freqCycles[head] * lowCount;
        basePhaseCycles[head] = WrapCycles(advanced);

        const F64 cycles = -center[head] / sampleRate;
        freqCycles[head] = cycles;
        freqCyclesHigh[head] = WrapCycles(cycles * chunkScale);
    }
    sampleOffset = 0;
}

void FilterImpl::computeStepRange(const F64 currentTime,
                                  U64& produced,
                                  F64& updatedTime) const {
    const F64 streamDuration = static_cast<F64>(plan.streamLength);
    if (currentTime >= streamDuration) {
        produced = 0;
        updatedTime = currentTime - streamDuration;
        return;
    }

    U64 count = static_cast<U64>(std::floor((streamDuration - currentTime) / plan.step)) + 1;
    while (count > 0 &&
           currentTime + static_cast<F64>(count - 1) * plan.step >= streamDuration) {
        --count;
    }
    while (currentTime + static_cast<F64>(count) * plan.step < streamDuration) {
        ++count;
    }

    produced = count;
    updatedTime = currentTime + static_cast<F64>(count) * plan.step - streamDuration;
    if (updatedTime < 0.0) {
        updatedTime = 0.0;
    }
}

}  // namespace Jetstream::Modules
