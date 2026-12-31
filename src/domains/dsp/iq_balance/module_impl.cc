#include "module_impl.hh"

#include <jetstream/memory/axis.hh>

#include <algorithm>
#include <cmath>

namespace Jetstream::Modules {

namespace {

constexpr F64 kImageDetectionSigma = 5.0;
constexpr U64 kMaximumHistoryBuffers = 32;
constexpr U64 kMaximumHistorySamples = 131072;

}  // namespace

Result IqBalanceImpl::validate() {
    validatedSampleAxis = 0;

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    SignalAxes axes;
    if (ResolveSignalAxes(inputTensor, axes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_IQ_BALANCE] Input must contain valid signal axis metadata.");
        return Result::ERROR;
    }
    validatedSampleAxis = *axes.sample;

    return Result::SUCCESS;
}

Result IqBalanceImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::DISCONTIGUOUS));

    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("signal"));

    return Result::SUCCESS;
}

Result IqBalanceImpl::create() {
    input = inputs().at("signal").tensor;
    sampleAxis = validatedSampleAxis;
    sampleCount = input.shape(sampleAxis);
    laneCount = input.size() / sampleCount;
    historyLimit = std::min(kMaximumHistoryBuffers, kMaximumHistorySamples / sampleCount);
    detectionThreshold = kImageDetectionSigma / std::sqrt(static_cast<F64>(sampleCount));

    JST_CHECK(output.create(input.device(), input.dtype(), input.shape()));
    JST_CHECK(output.propagateAttributes(input));
    outputs()["signal"].produced(name(), "signal", output);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
