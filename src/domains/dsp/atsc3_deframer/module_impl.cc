#include "module_impl.hh"

#include <any>
#include <optional>
#include <string>

#include <jetstream/memory/attributes.hh>

namespace Jetstream::Modules {

namespace {

bool HasTensor(const TensorMap& inputs, const std::string& name) {
    if (!inputs.contains(name)) {
        return false;
    }

    const Tensor& tensor = inputs.at(name).tensor;
    return tensor.validShape() && tensor.size() > 0;
}

Result RequireRankOne(const TensorMap& inputs, const std::string& name) {
    if (HasTensor(inputs, name) && inputs.at(name).tensor.rank() != 1) {
        JST_ERROR("[MODULE_ATSC3_DEFRAMER] Input '{}' must have rank 1 ({}).", name, inputs.at(name).tensor.rank());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result RequireMatchingShape(const TensorMap& inputs, const std::string& name, const std::string& reference) {
    if (HasTensor(inputs, name) && HasTensor(inputs, reference) &&
        inputs.at(name).tensor.shape() != inputs.at(reference).tensor.shape()) {
        JST_ERROR("[MODULE_ATSC3_DEFRAMER] Input '{}' shape {} must match '{}' shape {}.", name,
                  inputs.at(name).tensor.shape(), reference, inputs.at(reference).tensor.shape());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

}  // namespace

Result Atsc3DeframerImpl::validate() {
    validatedReliability = false;

    const bool preambleReliabilityPresent = inputs().contains("preambleReliability");
    const bool payloadReliabilityPresent = inputs().contains("payloadReliability");
    if (preambleReliabilityPresent != payloadReliabilityPresent) {
        JST_ERROR("[MODULE_ATSC3_DEFRAMER] Inputs 'preambleReliability' and 'payloadReliability' come together.");
        return Result::ERROR;
    }
    validatedReliability = preambleReliabilityPresent;

    JST_CHECK(RequireRankOne(inputs(), "preambleCells"));
    JST_CHECK(RequireRankOne(inputs(), "payloadCells"));
    JST_CHECK(RequireRankOne(inputs(), "detail"));
    JST_CHECK(RequireMatchingShape(inputs(), "preambleReliability", "preambleCells"));
    JST_CHECK(RequireMatchingShape(inputs(), "payloadReliability", "payloadCells"));

    return Result::SUCCESS;
}

Result Atsc3DeframerImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("preambleCells"));
    JST_CHECK(defineInterfaceInput("payloadCells"));
    JST_CHECK(defineInterfaceInput("detail"));
    if (inputs().contains("preambleReliability")) {
        JST_CHECK(defineInterfaceInput("preambleReliability"));
        JST_CHECK(defineInterfaceInput("payloadReliability"));
    }
    JST_CHECK(defineInterfaceOutput("cells"));
    if (inputs().contains("preambleReliability")) {
        JST_CHECK(defineInterfaceOutput("reliability"));
    }

    JST_CHECK(defineReadout("cellCount", [this]() -> std::any { return plpCells.get(); }));

    return Result::SUCCESS;
}

Result Atsc3DeframerImpl::create() {
    preambleCells = inputs().at("preambleCells").tensor;
    payloadCells = inputs().at("payloadCells").tensor;
    detail = inputs().at("detail").tensor;
    hasReliability = validatedReliability;
    state = std::make_shared<Atsc3DeframerState>();

    const U64 capacity = preambleCells.size() + payloadCells.size();
    JST_CHECK(cells.create(device(), DataType::CF32, {capacity}));
    JST_CHECK(cells.propagateAttributes(detail));
    for (const char* key : {"signalingBits", "signalingCells", "timeInfo", "subframeCount", "firstSubframeMimo",
                            "firstSubframeBoundary"}) {
        JST_CHECK(cells.removeAttribute(key));
    }
    JST_CHECK(cells.setDerivedAttribute("cellCount", [state = state]() -> std::any {
        return state->cellCount.load(std::memory_order_relaxed);
    }));
    outputs()["cells"].produced(name(), "cells", cells);

    if (hasReliability) {
        preambleReliability = inputs().at("preambleReliability").tensor;
        payloadReliability = inputs().at("payloadReliability").tensor;
        JST_CHECK(reliability.create(device(), DataType::F32, {capacity}));
        JST_CHECK(reliability.propagateAttributes(cells));
        outputs()["reliability"].produced(name(), "reliability", reliability);
    }

    plpCells.publish(0);

    return Result::SUCCESS;
}

Result Atsc3DeframerImpl::planGather(Atsc3DeframerPlan& plan) const {
    std::optional<U64> signalingCells;
    std::optional<U64> plpLayer;
    std::optional<U64> plpStart;
    std::optional<U64> plpSize;
    JST_CHECK(ReadAttribute(detail, "signalingCells", signalingCells));
    JST_CHECK(ReadAttribute(detail, "plpLayer", plpLayer));
    JST_CHECK(ReadAttribute(detail, "plpStart", plpStart));
    JST_CHECK(ReadAttribute(detail, "plpSize", plpSize));

    plan = {};
    if ((plpLayer.value_or(0) != 0) != layered) {
        return Result::SUCCESS;
    }

    if (layered) {
        std::optional<U64> corePlpStart;
        std::optional<U64> corePlpSize;
        JST_CHECK(ReadAttribute(detail, "corePlpStart", corePlpStart));
        JST_CHECK(ReadAttribute(detail, "corePlpSize", corePlpSize));
        if (corePlpStart != plpStart || corePlpSize != plpSize) {
            return Result::SUCCESS;
        }
    }

    const U64 preambleStart = signalingCells.value_or(0);
    if (preambleStart == 0 || preambleStart > preambleCells.size()) {
        return Result::SUCCESS;
    }

    const U64 capacity = preambleCells.size() - preambleStart + payloadCells.size();
    const U64 start = plpStart.value_or(0);
    const U64 count = plpSize.value_or(0);
    if (start > capacity || count > capacity - start) {
        return Result::SUCCESS;
    }

    plan = {preambleStart, start, count};

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
