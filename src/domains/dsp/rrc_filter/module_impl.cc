#include "module_impl.hh"

#include <cmath>
#include <cstring>

namespace Jetstream::Modules {

Result RrcFilterImpl::validate() {
    validatedSignalAxes = {};
    validatedLaneCount = 0;

    const auto& config = *candidate();

    if (!std::isfinite(config.symbolRate) || config.symbolRate <= 0.0f) {
        JST_ERROR("[MODULE_RRC_FILTER] Symbol rate must be "
                  "positive ({}).", config.symbolRate);
        return Result::ERROR;
    }

    if (!std::isfinite(config.sampleRate) || config.sampleRate <= 0.0f) {
        JST_ERROR("[MODULE_RRC_FILTER] Sample rate must be "
                  "positive ({}).", config.sampleRate);
        return Result::ERROR;
    }

    if (config.sampleRate <= config.symbolRate) {
        JST_ERROR("[MODULE_RRC_FILTER] Sample rate ({}) must be "
                  "greater than symbol rate ({}).",
                  config.sampleRate, config.symbolRate);
        return Result::ERROR;
    }

    if (!std::isfinite(config.rollOff) ||
        config.rollOff < 0.0f || config.rollOff > 1.0f) {
        JST_ERROR("[MODULE_RRC_FILTER] Roll-off factor must be "
                  "between 0.0 and 1.0 ({}).", config.rollOff);
        return Result::ERROR;
    }

    if ((config.taps % 2) == 0) {
        JST_ERROR("[MODULE_RRC_FILTER] Number of taps must be "
                  "odd ({}).", config.taps);
        return Result::ERROR;
    }

    if (config.taps < 3) {
        JST_ERROR("[MODULE_RRC_FILTER] Number of taps must be "
                  "at least 3 ({}).", config.taps);
        return Result::ERROR;
    }

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (ResolveSignalAxes(inputTensor, validatedSignalAxes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_RRC_FILTER] Input must contain valid signal axis metadata.");
        return Result::ERROR;
    }

    validatedLaneCount = inputTensor.size() /
                         inputTensor.shape(*validatedSignalAxes.sample);
    if (validatedSignalAxes.batch) {
        validatedLaneCount /= inputTensor.shape(*validatedSignalAxes.batch);
    }

    return Result::SUCCESS;
}

Result RrcFilterImpl::define() {
    JST_CHECK(defineInterfaceInput("buffer"));
    JST_CHECK(defineInterfaceOutput("buffer"));

    return Result::SUCCESS;
}

Result RrcFilterImpl::create() {
    const Tensor& inputTensor = inputs().at("buffer").tensor;

    input = inputTensor;
    signalAxes = validatedSignalAxes;
    laneCount = validatedLaneCount;

    // Allocate output tensor matching input shape and dtype.
    JST_CHECK(output.create(input.device(), input.dtype(), input.shape()));
    JST_CHECK(output.propagateAttributes(input));
    JST_CHECK(SetSignalAxes(output, signalAxes));

    // Allocate coefficient buffer (always F32).
    const Residency coeffResidency =
        input.device() == DeviceType::Vulkan ? Residency::Shared : Residency::Device;
    JST_CHECK(coeffs.create(input.device(), DataType::F32, {taps}, {.residency = coeffResidency}));

    // Allocate history buffer matching input dtype.
    JST_CHECK(history.create(input.device(), input.dtype(), {laneCount, taps - 1}));

    // Zero the history buffer on CPU; GPU implementations track first-run state in-kernel.
    if (input.device() == DeviceType::CPU) {
        std::memset(history.data(), 0, history.size() * history.elementSize());
    }

    // Generate initial RRC coefficients.
    JST_CHECK(generateCoefficients());

    outputs()["buffer"].produced(name(), "buffer", output);

    return Result::SUCCESS;
}

Result RrcFilterImpl::reconfigure() {
    const auto& config = *candidate();

    // Taps change requires buffer reallocation.
    if (config.taps != taps) {
        return Result::RECREATE;
    }

    // Other parameter changes only need coefficient regeneration.
    symbolRate = config.symbolRate;
    sampleRate = config.sampleRate;
    rollOff = config.rollOff;

    JST_CHECK(generateCoefficients());

    return Result::SUCCESS;
}

Result RrcFilterImpl::generateCoefficients() {
    const F64 samplesPerSymbol = static_cast<F64>(sampleRate) / static_cast<F64>(symbolRate);
    const F64 beta = static_cast<F64>(rollOff);
    const F64 normFactor = std::sqrt(1.0 / samplesPerSymbol);

    F32* coeffData = nullptr;
    if (coeffs.device() == DeviceType::CPU) {
        hostCoeffs.clear();
        coeffData = coeffs.data<F32>();
    } else {
        hostCoeffs.resize(taps);
        coeffData = hostCoeffs.data();
    }

    for (U64 i = 0; i < taps; ++i) {
        const F64 t = (static_cast<F64>(i) - static_cast<F64>(taps - 1) / 2.0) / samplesPerSymbol;

        F64 rrcValue;

        if (std::abs(t) < 1e-10) {
            // t = 0 case.
            rrcValue = normFactor * (1.0 + beta * (4.0 / JST_PI - 1.0));
        } else if (std::abs(std::abs(4.0 * beta * t) - 1.0) < 1e-10) {
            // Singularity case where denominator approaches zero.
            const F64 piOver4Beta = JST_PI / (4.0 * beta);
            rrcValue = normFactor * beta / std::sqrt(2.0) *
                       ((1.0 + 2.0 / JST_PI) * std::sin(piOver4Beta) +
                        (1.0 - 2.0 / JST_PI) * std::cos(piOver4Beta));
        } else {
            // General case.
            const F64 piT = JST_PI * t;
            const F64 fourBetaT = 4.0 * beta * t;
            const F64 denom = 1.0 - (fourBetaT * fourBetaT);

            rrcValue = normFactor *
                       (std::sin(piT * (1.0 - beta)) + 4.0 * beta * t * std::cos(piT * (1.0 + beta))) /
                       (piT * denom);
        }

        coeffData[i] = static_cast<F32>(rrcValue);
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
