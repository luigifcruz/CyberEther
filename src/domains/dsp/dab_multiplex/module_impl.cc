#include "module_impl.hh"

#include <any>

namespace Jetstream::Modules {

Result DabMultiplexImpl::validate() {
    if (inputs().contains("msc")) {
        const Tensor& mscTensor = inputs().at("msc").tensor;
        if (mscTensor.validShape() && mscTensor.size() > 0 && mscTensor.rank() != 2) {
            JST_ERROR("[MODULE_DAB_MULTIPLEX] Input 'msc' must have rank 2 ({}).", mscTensor.rank());
            return Result::ERROR;
        }
    }

    if (!inputs().contains("fic")) {
        return Result::SUCCESS;
    }

    const Tensor& ficTensor = inputs().at("fic").tensor;
    if (!ficTensor.validShape() || ficTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (ficTensor.rank() != 2 || ficTensor.shape(1) != kFicBlockBytes) {
        JST_ERROR("[MODULE_DAB_MULTIPLEX] Input 'fic' shape {} must be [rows, {}].", ficTensor.shape(), kFicBlockBytes);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DabMultiplexImpl::define() {
    JST_CHECK(defineInterfaceInput("fic"));
    JST_CHECK(defineInterfaceInput("msc"));
    JST_CHECK(defineInterfaceOutput("multiplex"));

    JST_CHECK(defineReadout("ensemble", [this]() -> std::any { return ensembleLabel.get(); }));
    JST_CHECK(defineReadout("serviceTable", [this]() -> std::any { return serviceTable.get(); }));
    JST_CHECK(defineReadout("validFibs", [this]() -> std::any { return validFibs.get(); }));
    JST_CHECK(defineReadout("totalFibs", [this]() -> std::any { return totalFibs.get(); }));

    return Result::SUCCESS;
}

Result DabMultiplexImpl::create() {
    fic = inputs().at("fic").tensor;
    msc = inputs().at("msc").tensor;
    state = std::make_shared<DabMultiplexState>();

    JST_CHECK(multiplex.create(device(), msc.dtype(), msc.shape()));
    JST_CHECK(multiplex.propagateAttributes(msc));
    JST_CHECK(multiplex.setDerivedAttribute("ensemble", [state = state]() -> std::any {
        return state->ensemble.get();
    }));
    outputs()["multiplex"].produced(name(), "multiplex", multiplex);

    ensembleLabel.publish(std::string());
    serviceTable.publish(Parser::Map{});
    validFibs.publish(0);
    totalFibs.publish(0);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
