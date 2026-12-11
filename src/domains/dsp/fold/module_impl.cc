#include "module_impl.hh"

#include <optional>
#include <utility>
#include <vector>

#include <jetstream/memory/attributes.hh>
#include <jetstream/memory/axis.hh>
#include <jetstream/tools/numeric.hh>

namespace Jetstream::Modules {

Result FoldImpl::validate() {
    validatedResolvedAxis = 0;
    validatedChannelAxis.reset();
    validatedOffset = 0;
    validatedChannelOffsets.clear();
    validatedFoldSize = 0;
    validatedDecimationFactor = 0;
    validatedOutputSizeBytes = 0;

    const auto& config = *candidate();

    if (config.offsets.empty()) {
        JST_ERROR("[MODULE_FOLD] Offsets cannot be empty.");
        return Result::ERROR;
    }

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    SignalAxes axes;
    if (ResolveSignalAxes(inputTensor, axes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_FOLD] Input must contain valid signal axis metadata.");
        return Result::ERROR;
    }

    std::optional<F32> sampleRate;
    JST_CHECK(ReadAttribute(inputTensor, "sampleRate", sampleRate));

    const U64 axisSize = inputTensor.shape(*axes.sample);
    const U64 foldSize = config.size == 0 ? axisSize : config.size;
    if (axisSize % foldSize != 0) {
        JST_ERROR("[MODULE_FOLD] Size ({}) is not a divisor of "
                  "the input shape ({}) along axis ({}).",
                  foldSize, axisSize, *axes.sample);
        return Result::ERROR;
    }

    std::vector<U64> resolvedOffsets;
    if (axes.channel) {
        const U64 channels = inputTensor.shape(*axes.channel);
        if (config.offsets.size() != 1 && config.offsets.size() != channels) {
            JST_ERROR("[MODULE_FOLD] Offsets must have one entry or one per channel ({}).", channels);
            return Result::ERROR;
        }
        resolvedOffsets = config.offsets.size() == 1 ? std::vector<U64>(channels, config.offsets.front())
                                                    : config.offsets;
    } else if (config.offsets.size() != 1) {
        JST_ERROR("[MODULE_FOLD] Offsets need a channelAxis to hold more than one entry.");
        return Result::ERROR;
    }

    for (U64 index = 0; index < config.offsets.size(); ++index) {
        if (axisSize < config.offsets[index]) {
            JST_ERROR("[MODULE_FOLD] Offset #{} ({}) is greater than the "
                      "input shape ({}) along axis ({}).",
                      index,
                      config.offsets[index],
                      axisSize,
                      *axes.sample);
            return Result::ERROR;
        }
    }

    const U64 decimationFactor = axisSize / foldSize;
    const U64 outputElementCount = inputTensor.size() / decimationFactor;
    U64 outputSizeBytes = 0;
    if (!detail::CheckedMultiply(outputElementCount,
                                 static_cast<U64>(DataTypeSize(inputTensor.dtype())),
                                 outputSizeBytes)) {
        JST_ERROR("[MODULE_FOLD] Output exceeds the supported byte range.");
        return Result::ERROR;
    }

    validatedResolvedAxis = *axes.sample;
    validatedChannelAxis = axes.channel;
    validatedOffset = axes.channel ? 0 : config.offsets.front();
    validatedChannelOffsets = std::move(resolvedOffsets);
    validatedFoldSize = foldSize;
    validatedDecimationFactor = decimationFactor;
    validatedOutputSizeBytes = outputSizeBytes;

    return Result::SUCCESS;
}

Result FoldImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("buffer"));
    JST_CHECK(defineInterfaceOutput("buffer"));

    return Result::SUCCESS;
}

Result FoldImpl::create() {
    const Tensor& inputTensor = inputs().at("buffer").tensor;

    input = inputTensor;
    resolvedAxis = validatedResolvedAxis;
    channelAxis = validatedChannelAxis;
    offset = validatedOffset;
    channelOffsets = validatedChannelOffsets;
    foldSize = validatedFoldSize;
    decimationFactor = validatedDecimationFactor;

    // Build output shape.
    auto outputShape = input.shape();
    outputShape[resolvedAxis] = foldSize;

    // Allocate output tensor with same dtype.
    JST_CHECK(output.create(input.device(), input.dtype(), outputShape));
    JST_CHECK(output.propagateAttributes(input));

    if (input.hasAttribute("sampleRate")) {
        const Tensor inputCopy = input;
        const F32 foldDecimation = static_cast<F32>(decimationFactor);
        JST_CHECK(output.setDerivedAttribute(
            "sampleRate",
            [inputCopy, foldDecimation]() -> std::any {
                const std::any sampleRate = inputCopy.attribute("sampleRate");
                const auto* sampleRateF32 = std::any_cast<F32>(&sampleRate);
                if (sampleRateF32 == nullptr) {
                    return {};
                }
                return std::any(*sampleRateF32 / foldDecimation);
            }));
    }

    outputs()["buffer"].produced(name(), "buffer", output);

    return Result::SUCCESS;
}

Result FoldImpl::reconfigure() {
    const auto& config = *candidate();
    if (config.size != size || channelOffsets.empty() ||
        validatedChannelOffsets.size() != channelOffsets.size()) {
        return Result::RECREATE;
    }

    offsets = config.offsets;
    channelOffsets = validatedChannelOffsets;

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
