#include <jetstream/domains/core/python/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/python/module.hh>

#include <algorithm>
#include <any>

namespace Jetstream::Blocks {

namespace {

constexpr U64 kMaxPythonPorts = 64;

constexpr const char* kGainTemplate = R"PY(def compute(ctx):
    gain = 2.0
    ctx.outputs[0][...] = ctx.inputs[0] * gain)PY";

constexpr const char* kMagnitudeTemplate = R"PY(def compute(ctx):
    x = ctx.inputs[0]
    if x.dtype.kind == "i":
        x = x.astype(float)
    ctx.outputs[0][...] = abs(x))PY";

constexpr const char* kMovingAverageTemplate = R"PY(def compute(ctx):
    axis = ctx.input_attrs[0].get("sampleAxis", -1)
    x = ctx.inputs[0].swapaxes(axis, -1)
    y = ctx.outputs[0].swapaxes(axis, -1)
    y[..., :1] = x[..., :1]
    y[..., 1:] = 0.5 * x[..., :-1] + 0.5 * x[..., 1:])PY";

constexpr const char* kToneTemplate = R"PY(import numpy as np

def compute(ctx):
    cycles = 4.0
    axis = ctx.output_attrs[0].get("sampleAxis", -1)
    out = ctx.outputs[0].swapaxes(axis, -1)
    n = out.shape[-1]
    phase = 2 * np.pi * cycles * np.arange(n) / n
    out[...] = np.cos(phase))PY";

constexpr const char* kPassAttributesTemplate = R"PY(def compute(ctx):
    ctx.outputs[0][...] = ctx.inputs[0]
    for key, value in ctx.input_attrs[0].items():
        if key not in ("sampleAxis", "batchAxis", "channelAxis"):
            ctx.output_attrs[0][key] = value)PY";

constexpr const char* kEnvironmentTemplate = R"PY(def compute(ctx):
    gain = ctx.env.get("station", {}).get("gain", 1.0)
    out = ctx.outputs[0]
    out[...] = ctx.inputs[0] * gain
    samples = out.astype(float) if out.dtype.kind == "i" else out
    status = ctx.env.setdefault("status", {})
    status["peak"] = float(abs(samples).max()))PY";

Parser::Sequence Templates(U64 inputs, U64 outputs) {
    if (outputs != 1) {
        return {};
    }
    if (inputs == 0) {
        return {Parser::Map{{"label", "Tone Generator"}, {"code", kToneTemplate}}};
    }
    if (inputs == 1) {
        return {
            Parser::Map{{"label", "Gain"}, {"code", kGainTemplate}},
            Parser::Map{{"label", "Magnitude"}, {"code", kMagnitudeTemplate}},
            Parser::Map{{"label", "Moving Average"}, {"code", kMovingAverageTemplate}},
            Parser::Map{{"label", "Tone Generator"}, {"code", kToneTemplate}},
            Parser::Map{{"label", "Pass Attributes"}, {"code", kPassAttributesTemplate}},
            Parser::Map{{"label", "Environment"}, {"code", kEnvironmentTemplate}},
        };
    }
    return {};
}

template<typename Config>
void NormalizeOutputSpecs(Config& config) {
    config.outputTensorSpecs.resize(config.outputCount);
}

std::string InputPortName(const U64 index) {
    return "input" + std::to_string(index);
}

std::string OutputPortName(const U64 index) {
    return "output" + std::to_string(index);
}

}  // namespace

struct PythonImpl : public Block::Impl, public DynamicConfig<Blocks::Python> {
    Result validate() override;
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Python> moduleConfig = std::make_shared<Modules::Python>();
};

Result PythonImpl::validate() {
    auto config = *candidate();

    if (runtime() != RuntimeType::PYTHON) {
        JST_ERROR("[PYTHON] Block must be created with the Python runtime.");
        return Result::ERROR;
    }

    if (config.source != "editor" && config.source != "file") {
        JST_ERROR("[PYTHON] Invalid source '{}'.", config.source);
        return Result::ERROR;
    }

    if (config.inputCount > kMaxPythonPorts || config.outputCount > kMaxPythonPorts) {
        JST_ERROR("[PYTHON] Input and output counts must be at most {}.", kMaxPythonPorts);
        return Result::ERROR;
    }

    if (source != config.source ||
        (config.source == "file" && file != config.file) ||
        inputCount != config.inputCount ||
        outputCount != config.outputCount ||
        throttled != config.throttled) {
        return Result::RECREATE;
    }

    return Result::SUCCESS;
}

Result PythonImpl::configure() {
    NormalizeOutputSpecs(*this);

    moduleConfig->source = source;
    moduleConfig->code = code;
    moduleConfig->file = file;
    moduleConfig->inputCount = inputCount;
    moduleConfig->outputCount = outputCount;
    moduleConfig->outputTensorSpecs = outputTensorSpecs;
    moduleConfig->throttled = throttled;

    return Result::SUCCESS;
}

Result PythonImpl::define() {
    const auto& config = *candidate();
    const U64 interfaceInputCount = std::min(config.inputCount, kMaxPythonPorts);
    const U64 interfaceOutputCount = std::min(config.outputCount, kMaxPythonPorts);

    for (U64 i = 0; i < interfaceInputCount; ++i) {
        const auto index = std::to_string(i);
        JST_CHECK(defineInterfaceInput(InputPortName(i),
                                       "Input " + index,
                                       "Tensor exposed as ctx.inputs[" + index + "]."));
    }

    for (U64 i = 0; i < interfaceOutputCount; ++i) {
        const auto index = std::to_string(i);
        JST_CHECK(defineInterfaceOutput(OutputPortName(i),
                                        "Output " + index,
                                        "Tensor exposed as ctx.outputs[" + index + "]."));
    }

    JST_CHECK(defineInterfaceConfig("source",
                                    "Source",
                                    "Where the Python code comes from.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Code Editor"}, {"value", "editor"}},
                                        Parser::Map{{"label", "File"}, {"value", "file"}},
                                    }}}));
    if (config.source == "file") {
        JST_CHECK(defineInterfaceConfig("file",
                                        "File",
                                        "Path to a Python file defining compute(ctx).",
                                        {{"type", "filepicker"}, {"extensions", Parser::MakeSequence({"py"})}}));
        JST_CHECK(defineInterfaceConfig("console",
                                        "Console",
                                        "Output and status of the running script.",
                                        {{"type", "python-console"}, {"file", "file"}}));
    } else {
        JST_CHECK(defineInterfaceConfig("code",
                                        "Code",
                                        "Python source defining compute(ctx).",
                                        {{"type", "python"},
                                         {"starter", Python{}.code},
                                         {"templates", Templates(interfaceInputCount, interfaceOutputCount)}}));
    }
    JST_CHECK(defineInterfaceConfig("inputCount",
                                    "Input Count",
                                    "Number of input tensor ports.",
                                    {{"type", "uint"}}));
    JST_CHECK(defineInterfaceConfig("outputCount",
                                    "Output Count",
                                    "Number of output tensor ports.",
                                    {{"type", "uint"}}));
    JST_CHECK(defineInterfaceConfig("throttled",
                                    "Throttled",
                                    "Run compute at a slow fixed rate instead of every cycle.",
                                    {{"type", "bool"}}));
    for (U64 i = 0; i < interfaceOutputCount; ++i) {
        const auto index = std::to_string(i);
        JST_CHECK(defineInterfaceConfig("outputTensor" + index,
                                        "Output " + index,
                                        "Tensor shape, data type, device, and signal axes for output " + index + ".",
                                        {{"type", "tensor-config"}, {"index", i}, {"source", "outputTensorSpecs"}}));
    }
    JST_CHECK(defineInterfaceMetric("pythonDiagnostic",
                                    "Python Diagnostic",
                                    "Console output from the Python runtime context.",
                                    {{"type", "python-diagnostic"}, {"visibility", "internal"}},
        [this]() -> std::any {
            return moduleDiagnostic("python");
        }));

    return Result::SUCCESS;
}

Result PythonImpl::create() {
    TensorMap moduleInputs;
    for (U64 i = 0; i < inputCount; ++i) {
        const auto port = InputPortName(i);
        moduleInputs[port] = inputs().at(port);
    }

    JST_CHECK(moduleCreate("python", moduleConfig, moduleInputs));

    for (U64 i = 0; i < outputCount; ++i) {
        const auto port = OutputPortName(i);
        JST_CHECK(moduleExposeOutput(port, {"python", port}));
    }

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(PythonImpl, {"python"});

}  // namespace Jetstream::Blocks
