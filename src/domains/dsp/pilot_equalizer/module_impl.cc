#include "module_impl.hh"

#include <string>

#include <jetstream/memory/axis.hh>

namespace Jetstream::Modules {

namespace {

bool HasTensor(const TensorMap& inputs, const std::string& name) {
    if (!inputs.contains(name)) {
        return false;
    }

    const Tensor& tensor = inputs.at(name).tensor;
    return tensor.validShape() && tensor.size() > 0;
}

}  // namespace

Result PilotEqualizerImpl::validate() {
    const auto& config = *candidate();

    if (!HasTensor(inputs(), "spectra") || !HasTensor(inputs(), "channel") || !HasTensor(inputs(), "cellMap")) {
        return Result::SUCCESS;
    }

    const Tensor& spectraTensor = inputs().at("spectra").tensor;
    const Tensor& channelTensor = inputs().at("channel").tensor;
    const Tensor& cellMapTensor = inputs().at("cellMap").tensor;

    if (spectraTensor.rank() != 2) {
        JST_ERROR("[MODULE_PILOT_EQUALIZER] Input 'spectra' must have rank 2 ({}).", spectraTensor.rank());
        return Result::ERROR;
    }

    if (channelTensor.rank() != 1) {
        JST_ERROR("[MODULE_PILOT_EQUALIZER] Input 'channel' must have rank 1 ({}).", channelTensor.rank());
        return Result::ERROR;
    }

    if (cellMapTensor.rank() != 1) {
        JST_ERROR("[MODULE_PILOT_EQUALIZER] Input 'cellMap' must have rank 1 ({}).", cellMapTensor.rank());
        return Result::ERROR;
    }

    validatedCarrierCount = (config.carrierCount > 0) ? config.carrierCount : channelTensor.size();
    if (validatedCarrierCount > channelTensor.size()) {
        JST_ERROR("[MODULE_PILOT_EQUALIZER] Carrier count ({}) exceeds the 'channel' length ({}).",
                  validatedCarrierCount, channelTensor.size());
        return Result::ERROR;
    }

    if (validatedCarrierCount > kCarrierMask + 1) {
        JST_ERROR("[MODULE_PILOT_EQUALIZER] Carrier count ({}) exceeds the cell map limit ({}).",
                  validatedCarrierCount, kCarrierMask + 1);
        return Result::ERROR;
    }

    const U64 candidateFftSize = spectraTensor.shape(1);
    if (config.activeStart > candidateFftSize || validatedCarrierCount > candidateFftSize - config.activeStart) {
        JST_ERROR("[MODULE_PILOT_EQUALIZER] Carriers {} to {} exceed the 'spectra' width ({}).",
                  config.activeStart, config.activeStart + validatedCarrierCount, candidateFftSize);
        return Result::ERROR;
    }

    if (HasTensor(inputs(), "symbolCorrection")) {
        const Tensor& correctionTensor = inputs().at("symbolCorrection").tensor;
        const Shape expected = {spectraTensor.shape(0), kCorrectionFields};
        if (correctionTensor.shape() != expected) {
            JST_ERROR("[MODULE_PILOT_EQUALIZER] Input 'symbolCorrection' shape {} must be {}.",
                      correctionTensor.shape(), expected);
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result PilotEqualizerImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("spectra"));
    JST_CHECK(defineInterfaceInput("channel"));
    JST_CHECK(defineInterfaceInput("cellMap"));
    if (inputs().contains("symbolCorrection")) {
        JST_CHECK(defineInterfaceInput("symbolCorrection"));
    }
    JST_CHECK(defineInterfaceOutput("cells"));
    JST_CHECK(defineInterfaceOutput("reliability"));

    return Result::SUCCESS;
}

Result PilotEqualizerImpl::create() {
    spectra = inputs().at("spectra").tensor;
    channel = inputs().at("channel").tensor;
    cellMap = inputs().at("cellMap").tensor;

    hasSymbolCorrection = HasTensor(inputs(), "symbolCorrection");
    if (hasSymbolCorrection) {
        symbolCorrection = inputs().at("symbolCorrection").tensor;
    }

    symbolCount = spectra.shape(0);
    fftSize = spectra.shape(1);
    activeCarriers = validatedCarrierCount;
    cellCount = cellMap.size();

    JST_CHECK(cells.create(device(), DataType::CF32, {cellCount}));
    JST_CHECK(cells.propagateAttributes(spectra));
    JST_CHECK(SetSignalAxes(cells, {.sample = Index{0}}));
    outputs()["cells"].produced(name(), "cells", cells);

    JST_CHECK(reliability.create(device(), DataType::F32, {cellCount}));
    outputs()["reliability"].produced(name(), "reliability", reliability);

    return Result::SUCCESS;
}

Result PilotEqualizerImpl::reconfigure() {
    const auto& config = *candidate();
    if (validatedCarrierCount != activeCarriers) {
        return Result::RECREATE;
    }

    activeStart = config.activeStart;
    carrierCount = config.carrierCount;

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
