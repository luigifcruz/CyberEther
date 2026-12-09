#include "module_impl.hh"

#include <any>
#include <cmath>
#include <numbers>
#include <string>

#include <jetstream/memory/attributes.hh>
#include <jetstream/memory/axis.hh>
#include <jetstream/tools/numeric.hh>

namespace Jetstream::Modules {

namespace {

constexpr F64 kTwoPi = 2.0 * std::numbers::pi;

Result ReadPhaseAttribute(const Tensor& tensor, const std::string& key, F64& value) {
    std::any attribute;
    JST_CHECK(ReadAttribute(tensor, key, attribute));
    if (!attribute.has_value()) {
        return Result::SUCCESS;
    }

    if (attribute.type() != typeid(F64)) {
        return AttributeTypeError(key, "F64", attribute);
    }
    const F64 candidate = std::any_cast<F64>(attribute);
    if (std::isfinite(candidate)) {
        value = candidate;
    }

    return Result::SUCCESS;
}

}  // namespace

Result OfdmSyncImpl::validate() {
    const auto& config = *candidate();

    if (config.fftSize == 0) {
        JST_ERROR("[MODULE_OFDM_SYNC] FFT size cannot be zero.");
        return Result::ERROR;
    }

    if (config.symbolCount == 0) {
        JST_ERROR("[MODULE_OFDM_SYNC] Symbol count cannot be zero.");
        return Result::ERROR;
    }

    if (config.fftShift && config.fftSize % 2 != 0) {
        JST_ERROR("[MODULE_OFDM_SYNC] FFT shift needs an even FFT size ({}).", config.fftSize);
        return Result::ERROR;
    }

    if (!std::isfinite(config.phaseIncrement)) {
        JST_ERROR("[MODULE_OFDM_SYNC] Phase increment must be finite ({}).", config.phaseIncrement);
        return Result::ERROR;
    }

    if (!std::isfinite(config.initialPhase)) {
        JST_ERROR("[MODULE_OFDM_SYNC] Initial phase must be finite ({}).", config.initialPhase);
        return Result::ERROR;
    }

    U64 stride = 0;
    U64 span = 0;
    U64 requiredSamples = 0;
    if (!detail::CheckedAdd(config.fftSize, config.guardInterval, stride) ||
        !detail::CheckedMultiply(stride, config.symbolCount, span) ||
        !detail::CheckedAdd(span, config.startOffset, requiredSamples)) {
        JST_ERROR("[MODULE_OFDM_SYNC] Symbol layout of {} symbols of {} + {} samples after {} overflows.",
                  config.symbolCount, config.fftSize, config.guardInterval, config.startOffset);
        return Result::ERROR;
    }

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& signalTensor = inputs().at("signal").tensor;
    if (!signalTensor.validShape() || signalTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (signalTensor.rank() != 1) {
        JST_ERROR("[MODULE_OFDM_SYNC] Input 'signal' must have rank 1 ({}).", signalTensor.rank());
        return Result::ERROR;
    }

    if (signalTensor.size() < requiredSamples) {
        JST_ERROR("[MODULE_OFDM_SYNC] Input 'signal' has {} samples, but the symbols need {}.",
                  signalTensor.size(), requiredSamples);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result OfdmSyncImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("symbols"));

    return Result::SUCCESS;
}

Result OfdmSyncImpl::create() {
    signal = inputs().at("signal").tensor;
    symbolStride = fftSize + guardInterval;

    JST_CHECK(symbols.create(device(), DataType::CF32, {symbolCount, fftSize}));
    JST_CHECK(symbols.propagateAttributes(signal));
    JST_CHECK(symbols.removeAttribute("phaseIncrement"));
    JST_CHECK(symbols.removeAttribute("initialPhase"));
    JST_CHECK(SetSignalAxes(symbols, {.sample = Index{1}, .batch = Index{0}}));
    outputs()["symbols"].produced(name(), "symbols", symbols);

    return Result::SUCCESS;
}

Result OfdmSyncImpl::reconfigure() {
    const auto& config = *candidate();
    if (config.fftSize != fftSize || config.symbolCount != symbolCount || config.fftShift != fftShift) {
        return Result::RECREATE;
    }

    guardInterval = config.guardInterval;
    startOffset = config.startOffset;
    phaseIncrement = config.phaseIncrement;
    initialPhase = config.initialPhase;
    symbolStride = fftSize + guardInterval;

    return Result::SUCCESS;
}

Result OfdmSyncImpl::readPhases(Phases& phases) const {
    F64 increment = phaseIncrement;
    F64 phase = initialPhase;
    JST_CHECK(ReadPhaseAttribute(signal, "phaseIncrement", increment));
    JST_CHECK(ReadPhaseAttribute(signal, "initialPhase", phase));

    phases.base = std::remainder(phase + increment * static_cast<F64>(guardInterval), kTwoPi);
    phases.symbolStep = std::remainder(increment * static_cast<F64>(symbolStride), kTwoPi);
    phases.sampleStep = increment;

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
