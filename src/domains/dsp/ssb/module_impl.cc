#include "module_impl.hh"

#include <cmath>
#include <exception>

#include <jetstream/constants.hh>
#include <jetstream/tools/numeric.hh>

namespace Jetstream::Modules {

namespace {

constexpr F64 kPassbandRippleDb = 0.1;
constexpr F64 kMinimumNormalizedHalfBandwidth = 1e-6;

}  // namespace

Result SsbImpl::validate() {
    validatedSignalAxes = {};
    validatedLaneCount = 0;
    validatedOutputSizeBytes = 0;
    validatedLaneStateSizeBytes = 0;

    const auto& config = *candidate();

    if (config.mode != "usb" && config.mode != "lsb") {
        JST_ERROR("[MODULE_SSB] Mode '{}' must be 'usb' or 'lsb'.", config.mode);
        return Result::ERROR;
    }

    if (!std::isfinite(config.sampleRate) || config.sampleRate <= 0.0f) {
        JST_ERROR("[MODULE_SSB] Sample rate ({}) must be finite and positive.",
                  config.sampleRate);
        return Result::ERROR;
    }

    if (!std::isfinite(config.lowCut) || config.lowCut < 0.0f) {
        JST_ERROR("[MODULE_SSB] Low cut ({} Hz) must be finite and non-negative.",
                  config.lowCut);
        return Result::ERROR;
    }

    if (!std::isfinite(config.highCut) || config.highCut <= config.lowCut) {
        JST_ERROR("[MODULE_SSB] High cut ({} Hz) must be finite and greater than low cut ({} Hz).",
                  config.highCut,
                  config.lowCut);
        return Result::ERROR;
    }

    const F64 sampleRateF64 = static_cast<F64>(config.sampleRate);
    const F64 halfSampleRate = sampleRateF64 * 0.5;
    if (static_cast<F64>(config.highCut) >= halfSampleRate) {
        JST_ERROR("[MODULE_SSB] High cut ({} Hz) must be below half the sample rate ({} Hz).",
                  config.highCut,
                  halfSampleRate);
        return Result::ERROR;
    }

    const F64 passbandWidth = static_cast<F64>(config.highCut) - static_cast<F64>(config.lowCut);
    if ((passbandWidth * 0.5) / sampleRateF64 < kMinimumNormalizedHalfBandwidth) {
        JST_ERROR("[MODULE_SSB] Passband width ({} Hz) is too narrow for sample rate ({} Hz).",
                  passbandWidth,
                  config.sampleRate);
        return Result::ERROR;
    }

    if (!std::isfinite(config.frequencyOffset) ||
        std::abs(static_cast<F64>(config.frequencyOffset)) > halfSampleRate) {
        JST_ERROR("[MODULE_SSB] Frequency offset ({} Hz) must be finite and within half the sample rate ({} Hz).",
                  config.frequencyOffset,
                  halfSampleRate);
        return Result::ERROR;
    }

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (ResolveSignalAxes(inputTensor, validatedSignalAxes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_SSB] Input must contain valid signal axis metadata.");
        return Result::ERROR;
    }

    if (!detail::CheckedMultiply(inputTensor.size(),
                                 static_cast<U64>(DataTypeSize(DataType::F32)),
                                 validatedOutputSizeBytes)) {
        JST_ERROR("[MODULE_SSB] Output size ({} elements) exceeds the supported allocation range.",
                  inputTensor.size());
        return Result::ERROR;
    }

    validatedLaneCount = inputTensor.size() /
                         inputTensor.shape(*validatedSignalAxes.sample);
    if (validatedSignalAxes.batch) {
        validatedLaneCount /= inputTensor.shape(*validatedSignalAxes.batch);
    }

    if (validatedLaneCount > laneStates.max_size() ||
        !detail::CheckedMultiply(validatedLaneCount,
                                 static_cast<U64>(sizeof(LaneState)),
                                 validatedLaneStateSizeBytes)) {
        JST_ERROR("[MODULE_SSB] Lane count ({}) exceeds the supported state allocation range.",
                  validatedLaneCount);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result SsbImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::DISCONTIGUOUS));

    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("signal"));

    return Result::SUCCESS;
}

Result SsbImpl::create() {
    input = inputs().at("signal").tensor;
    signalAxes = validatedSignalAxes;
    laneCount = validatedLaneCount;

    JST_CHECK(output.create(input.device(), DataType::F32, input.shape()));
    JST_CHECK(output.propagateAttributes(input));
    JST_CHECK(SetSignalAxes(output, signalAxes));
    JST_CHECK(output.setAttribute("frequency", F32{0.0f}));

    updateCoefficients();
    try {
        laneStates.assign(laneCount, LaneState{});
    } catch (const std::exception&) {
        JST_ERROR("[MODULE_SSB] Failed to allocate state for {} lanes.", laneCount);
        return Result::ERROR;
    }

    outputs()["signal"].produced(name(), "signal", output);

    return Result::SUCCESS;
}

Result SsbImpl::reconfigure() {
    const auto& config = *candidate();
    const bool filterChanged = config.mode != mode ||
                               config.lowCut != lowCut ||
                               config.highCut != highCut ||
                               config.sampleRate != sampleRate;

    mode = config.mode;
    lowCut = config.lowCut;
    highCut = config.highCut;
    frequencyOffset = config.frequencyOffset;
    sampleRate = config.sampleRate;

    updateCoefficients();
    if (filterChanged) {
        for (auto& state : laneStates) {
            state.realFilter = {};
            state.imagFilter = {};
        }
    }

    return Result::SUCCESS;
}

void SsbImpl::updateCoefficients() {
    const F64 sampleRateF64 = static_cast<F64>(sampleRate);
    const F64 sidebandSign = mode == "usb" ? 1.0 : -1.0;
    const F64 centerFrequency = 0.5 * (static_cast<F64>(lowCut) + static_cast<F64>(highCut));
    const F64 halfBandwidth = 0.5 * (static_cast<F64>(highCut) - static_cast<F64>(lowCut));

    inputPhaseIncrement = -2.0 * JST_PI *
                          (static_cast<F64>(frequencyOffset) + sidebandSign * centerFrequency) /
                          sampleRateF64;
    outputPhaseIncrement = 2.0 * JST_PI * (sidebandSign * centerFrequency) / sampleRateF64;

    const F64 epsilon = std::sqrt(std::pow(10.0, kPassbandRippleDb / 10.0) - 1.0);
    const F64 mu = std::asinh(1.0 / epsilon) / static_cast<F64>(kFilterOrder);
    const F64 sinhMu = std::sinh(mu);
    const F64 coshMu = std::cosh(mu);
    const F64 warpedCutoff = std::tan(JST_PI * halfBandwidth / sampleRateF64);
    const F64 warpedCutoffSq = warpedCutoff * warpedCutoff;

    for (U64 section = 0; section < kBiquadCount; ++section) {
        const U64 poleIndex = kBiquadCount - 1 - section;
        const F64 theta = JST_PI * static_cast<F64>(2 * poleIndex + 1) /
                          static_cast<F64>(2 * kFilterOrder);
        const F64 sigma = -sinhMu * std::sin(theta);
        const F64 omega = coshMu * std::cos(theta);
        const F64 poleMagnitudeSq = sigma * sigma + omega * omega;
        const F64 damping = -2.0 * sigma;
        const F64 scaledCutoffSq = poleMagnitudeSq * warpedCutoffSq;
        const F64 a0 = 1.0 + damping * warpedCutoff + scaledCutoffSq;
        const F64 numerator = scaledCutoffSq / a0;

        auto& coefficients = lowPassFilter[section];
        coefficients.b0 = numerator;
        coefficients.b1 = 2.0 * numerator;
        coefficients.b2 = numerator;
        coefficients.a1 = 2.0 * (scaledCutoffSq - 1.0) / a0;
        coefficients.a2 = (1.0 - damping * warpedCutoff + scaledCutoffSq) / a0;
    }

    const F64 passbandScale = 1.0 / std::sqrt(1.0 + epsilon * epsilon);
    lowPassFilter[0].b0 *= passbandScale;
    lowPassFilter[0].b1 *= passbandScale;
    lowPassFilter[0].b2 *= passbandScale;
}

}  // namespace Jetstream::Modules
