#include "module_impl.hh"

namespace Jetstream::Modules {

Result DabDemodImpl::validate() {
    if (!inputs().contains("spectra")) {
        return Result::SUCCESS;
    }

    const Tensor& spectraTensor = inputs().at("spectra").tensor;
    if (!spectraTensor.validShape() || spectraTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (spectraTensor.shape() != Shape{kSymbols, kFftSize}) {
        JST_ERROR("[MODULE_DAB_DEMOD] Input 'spectra' shape {} must be [{}, {}].",
                  spectraTensor.shape(), kSymbols, kFftSize);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DabDemodImpl::define() {
    JST_CHECK(defineInterfaceInput("spectra"));
    JST_CHECK(defineInterfaceOutput("symbols"));

    return Result::SUCCESS;
}

Result DabDemodImpl::create() {
    spectra = inputs().at("spectra").tensor;

    JST_CHECK(symbols.create(device(), DataType::CF32, {kSymbols - 1, kCarriers}));
    JST_CHECK(symbols.propagateAttributes(spectra));
    outputs()["symbols"].produced(name(), "symbols", symbols);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
