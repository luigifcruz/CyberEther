#include "module_impl.hh"

#include <charconv>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#include <jetstream/memory/axis.hh>
#include <jetstream/memory/macros.hh>
#include <jetstream/platform.hh>
#include <jetstream/tools/numeric.hh>

#include "tools/text.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kMaxSamuraiPorts = 64;

Result ParseDataTypeSpec(const std::string& spec,
                         const std::string& label,
                         DataType& dtype) {
    const auto normalized = Text::ToUpper(Text::TrimBlank(spec));
    if (normalized.empty()) {
        JST_ERROR("[MODULE_SAMURAI] {} data type cannot be empty.", label);
        return Result::ERROR;
    }

    dtype = NameToDataType(normalized);
    if (dtype == DataType::None) {
        JST_ERROR("[MODULE_SAMURAI] Invalid {} data type '{}'.", label, spec);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result ParsePositiveList(const std::string& spec,
                         const std::string& label,
                         std::vector<U64>& values) {
    auto normalized = Text::TrimBlank(spec);
    if (normalized.empty()) {
        JST_ERROR("[MODULE_SAMURAI] {} cannot be empty.", label);
        return Result::ERROR;
    }

    if (normalized.front() == '[') {
        if (normalized.back() != ']') {
            JST_ERROR("[MODULE_SAMURAI] Invalid {} '{}'.", label, spec);
            return Result::ERROR;
        }
        normalized = Text::TrimBlank(normalized.substr(1, normalized.size() - 2));
    } else if (normalized.back() == ']') {
        JST_ERROR("[MODULE_SAMURAI] Invalid {} '{}'.", label, spec);
        return Result::ERROR;
    }

    if (normalized.empty()) {
        JST_ERROR("[MODULE_SAMURAI] {} cannot be empty.", label);
        return Result::ERROR;
    }

    if (normalized.back() == ',') {
        JST_ERROR("[MODULE_SAMURAI] Invalid {} '{}'.", label, spec);
        return Result::ERROR;
    }

    std::vector<U64> parsed;
    std::stringstream stream(normalized);
    std::string token;
    while (std::getline(stream, token, ',')) {
        token = Text::TrimBlank(token);
        if (token.empty()) {
            JST_ERROR("[MODULE_SAMURAI] Invalid {} '{}'.", label, spec);
            return Result::ERROR;
        }

        U64 dimension = 0;
        const auto* end = token.data() + token.size();
        const auto [position, error] = std::from_chars(token.data(), end, dimension);
        if (error != std::errc{} || position != end) {
            JST_ERROR("[MODULE_SAMURAI] Invalid {} dimension '{}'.", label, token);
            return Result::ERROR;
        }

        if (dimension == 0) {
            JST_ERROR("[MODULE_SAMURAI] {} dimensions must be greater than zero.", label);
            return Result::ERROR;
        }
        parsed.push_back(dimension);
    }

    values = std::move(parsed);

    return Result::SUCCESS;
}

Result ParseShapeSpec(const std::string& spec,
                      const std::string& label,
                      Shape& shape) {
    std::vector<U64> values;
    JST_CHECK(ParsePositiveList(spec, label + " shape", values));
    shape.assign(values.begin(), values.end());

    return Result::SUCCESS;
}

Result ParseSignalAxesSpec(const std::string& spec,
                           const std::string& label,
                           const Shape& shape,
                           SignalAxesLayout& layout) {
    if (ParseSignalAxesLayout(spec,
                              static_cast<Index>(shape.size()),
                              SignalAxesLayoutMode::Declaration,
                              layout) != Result::SUCCESS) {
        JST_ERROR("[MODULE_SAMURAI] Invalid signal axes of {}.", label);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result ReadSourceFile(const std::string& path, std::string& content) {
    if (Text::IsBlank(path)) {
        JST_ERROR("[MODULE_SAMURAI] File path cannot be empty.");
        return Result::ERROR;
    }

    std::filesystem::path fsPath;
    try {
        fsPath = Platform::PathFromUtf8(path);
    } catch (const std::exception& error) {
        JST_ERROR("[MODULE_SAMURAI] Invalid kernel file path '{}': {}", path, error.what());
        return Result::ERROR;
    }
    std::error_code ec;
    const auto status = std::filesystem::status(fsPath, ec);
    if (ec || !std::filesystem::is_regular_file(status)) {
        JST_ERROR("[MODULE_SAMURAI] Kernel path '{}' is not a regular file.", path);
        return Result::ERROR;
    }

    std::ifstream input(fsPath);
    if (!input.is_open()) {
        JST_ERROR("[MODULE_SAMURAI] Cannot open kernel file '{}'.", path);
        return Result::ERROR;
    }

    std::ostringstream buffer;
    buffer << input.rdbuf();
    if (input.bad() || (!input.eof() && input.fail())) {
        JST_ERROR("[MODULE_SAMURAI] Failed to read kernel file '{}'.", path);
        return Result::ERROR;
    }
    content = buffer.str();
    if (Text::IsBlank(content)) {
        JST_ERROR("[MODULE_SAMURAI] Kernel file '{}' is empty.", path);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

}  // namespace

std::string SamuraiImpl::inputPortName(const U64 index) {
    return "input" + std::to_string(index);
}

std::string SamuraiImpl::outputPortName(const U64 index) {
    return "output" + std::to_string(index);
}

void SamuraiImpl::normalizeOutputSpecs(Samurai& config) {
    config.outputTensorSpecs.resize(config.outputCount);
}

Result SamuraiImpl::validate() {
    validatedKernelSource.clear();
    validatedOutputPlans.clear();

    auto config = *candidate();

    if (config.source != "editor" && config.source != "file") {
        JST_ERROR("[MODULE_SAMURAI] Invalid source '{}'.", config.source);
        return Result::ERROR;
    }

    if (config.source == "editor") {
        if (Text::IsBlank(config.code) && kernelSource.empty()) {
            JST_ERROR("[MODULE_SAMURAI] Code cannot be empty.");
            return Result::ERROR;
        }
        validatedKernelSource = config.code;
    } else {
        JST_CHECK(ReadSourceFile(config.file, validatedKernelSource));
    }

    if (config.inputCount > kMaxSamuraiPorts || config.outputCount > kMaxSamuraiPorts) {
        JST_ERROR("[MODULE_SAMURAI] Input and output counts must be at most {}.", kMaxSamuraiPorts);
        return Result::ERROR;
    }

    if (config.inputCount == 0 && config.outputCount == 0) {
        JST_ERROR("[MODULE_SAMURAI] Block must declare at least one input or output port.");
        return Result::ERROR;
    }

    if (inputTensors.empty() && outputTensors.empty()) {
        for (const auto& [port, _] : inputs()) {
            bool declared = false;
            for (U64 i = 0; i < config.inputCount; ++i) {
                if (port == inputPortName(i)) {
                    declared = true;
                    break;
                }
            }
            if (!declared) {
                JST_ERROR("[MODULE_SAMURAI] Input '{}' is not declared by the input count.", port);
                return Result::ERROR;
            }
        }
    }

    for (U64 i = 0; i < config.inputCount; ++i) {
        const auto port = inputPortName(i);
        if (!inputs().contains(port)) {
            continue;
        }
        const Tensor& inputTensor = inputs().at(port).tensor;
        if (!inputTensor.validShape() || inputTensor.empty()) {
            continue;
        }
        if (!inputTensor.contiguous()) {
            JST_ERROR("[MODULE_SAMURAI] Input '{}' must be contiguous. Insert a Duplicate block with Output Device None first.", port);
            return Result::ERROR;
        }
        if (inputTensor.offset() != 0) {
            JST_ERROR("[MODULE_SAMURAI] Input '{}' has non-zero offset ({}). Insert a Duplicate block with Output Device None first.",
                      port, inputTensor.offset());
            return Result::ERROR;
        }
    }

    normalizeOutputSpecs(config);

    std::vector<OutputPlan> plans;
    plans.reserve(config.outputCount);
    for (U64 i = 0; i < config.outputCount; ++i) {
        const auto label = outputPortName(i);
        const auto& spec = config.outputTensorSpecs.at(i);
        OutputPlan output;

        JST_CHECK(ParseDataTypeSpec(spec.dtype, label, output.dtype));
        JST_CHECK(ParseShapeSpec(spec.shape, label, output.shape));
        JST_CHECK(ParseSignalAxesSpec(spec.axes, label, output.shape, output.axesLayout));

        U64 elementCount = 1;
        for (const U64 dimension : output.shape) {
            if (!detail::CheckedMultiply(elementCount, dimension, elementCount)) {
                JST_ERROR("[MODULE_SAMURAI] {} shape exceeds the supported layout range.", label);
                return Result::ERROR;
            }
        }

        U64 sizeBytes = 0;
        if (!detail::CheckedMultiply(elementCount,
                                     static_cast<U64>(DataTypeSize(output.dtype)),
                                     sizeBytes)) {
            JST_ERROR("[MODULE_SAMURAI] {} exceeds the supported byte range.", label);
            return Result::ERROR;
        }

        U64 alignedSize = 0;
        if (!detail::CheckedPageAlignedSize(sizeBytes, alignedSize) ||
            alignedSize > std::numeric_limits<std::size_t>::max()) {
            JST_ERROR("[MODULE_SAMURAI] {} allocation size is too large.", label);
            return Result::ERROR;
        }

        output.elementCount = elementCount;
        output.sizeBytes = sizeBytes;
        plans.push_back(std::move(output));
    }

    validatedOutputPlans = std::move(plans);

    return Result::SUCCESS;
}

Result SamuraiImpl::define() {
    for (U64 i = 0; i < inputCount; ++i) {
        JST_CHECK(defineInterfaceInput(inputPortName(i)));
    }

    for (U64 i = 0; i < outputCount; ++i) {
        JST_CHECK(defineInterfaceOutput(outputPortName(i)));
    }

    return Result::SUCCESS;
}

Result SamuraiImpl::create() {
    kernelSource = validatedKernelSource;
    outputPlans = validatedOutputPlans;

    inputTensors.clear();
    inputTensors.reserve(inputCount);
    for (U64 i = 0; i < inputCount; ++i) {
        inputTensors.push_back(inputs().at(inputPortName(i)).tensor);
    }

    std::vector<Tensor> createdOutputs;
    createdOutputs.reserve(outputPlans.size());
    for (U64 i = 0; i < outputPlans.size(); ++i) {
        const auto& plan = outputPlans[i];
        Tensor output;
        JST_CHECK(output.create(device(), plan.dtype, plan.shape));

        if (!inputTensors.empty()) {
            JST_CHECK(output.propagateAttributes(inputTensors[0]));
        }

        if (plan.axesLayout.specified) {
            JST_CHECK(SetSignalAxes(output, plan.axesLayout.axes));
        } else if (!inputTensors.empty() && inputTensors[0].shape() != output.shape()) {
            JST_CHECK(SetSignalAxes(output, {}));
        }

        createdOutputs.push_back(std::move(output));
    }

    outputTensors = std::move(createdOutputs);
    for (U64 i = 0; i < outputTensors.size(); ++i) {
        outputs()[outputPortName(i)].produced(name(), outputPortName(i), outputTensors[i]);
    }

    return Result::SUCCESS;
}

Result SamuraiImpl::destroy() {
    kernelSource.clear();
    inputTensors.clear();
    outputTensors.clear();

    return Result::SUCCESS;
}

Result SamuraiImpl::reconfigure() {
    const auto& config = *candidate();
    if (source != "editor" ||
        config.source != source ||
        config.file != file ||
        config.inputCount != inputCount ||
        config.outputCount != outputCount ||
        config.outputTensorSpecs != outputTensorSpecs ||
        config.workItemCount != workItemCount) {
        return Result::RECREATE;
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
