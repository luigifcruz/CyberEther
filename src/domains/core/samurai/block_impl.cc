#include <jetstream/domains/core/samurai/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/samurai/module.hh>

#include <algorithm>

namespace Jetstream::Blocks {

namespace {

constexpr U64 kMaxSamuraiPorts = 64;

template<typename Config>
void NormalizeOutputSpecs(Config& config) {
    config.outputTensorSpecs.resize(std::min(config.outputCount, kMaxSamuraiPorts));
}

std::string InputPortName(const U64 index) {
    return "input" + std::to_string(index);
}

std::string OutputPortName(const U64 index) {
    return "output" + std::to_string(index);
}

}  // namespace

struct SamuraiImpl : public Block::Impl, public DynamicConfig<Blocks::Samurai> {
    Result validate() override;
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Samurai> moduleConfig = std::make_shared<Modules::Samurai>();
};

Result SamuraiImpl::validate() {
    const auto& config = *candidate();

    if (config.inputCount > kMaxSamuraiPorts || config.outputCount > kMaxSamuraiPorts) {
        JST_ERROR("[BLOCK_SAMURAI] Input and output counts must be at most {}.", kMaxSamuraiPorts);
        return Result::ERROR;
    }

    if (config.inputCount == 0 && config.outputCount == 0) {
        JST_ERROR("[BLOCK_SAMURAI] Block must declare at least one input or output port.");
        return Result::ERROR;
    }

    if (source != config.source ||
        (config.source == "file" && file != config.file) ||
        inputCount != config.inputCount ||
        outputCount != config.outputCount) {
        return Result::RECREATE;
    }

    return Result::SUCCESS;
}

Result SamuraiImpl::configure() {
    NormalizeOutputSpecs(*this);

    moduleConfig->source = source;
    moduleConfig->code = code;
    moduleConfig->file = file;
    moduleConfig->inputCount = inputCount;
    moduleConfig->outputCount = outputCount;
    moduleConfig->outputTensorSpecs = outputTensorSpecs;

    return Result::SUCCESS;
}

Result SamuraiImpl::define() {
    const auto& config = *candidate();
    const U64 interfaceInputCount = std::min(config.inputCount, kMaxSamuraiPorts);
    const U64 interfaceOutputCount = std::min(config.outputCount, kMaxSamuraiPorts);

    for (U64 i = 0; i < interfaceInputCount; ++i) {
        const auto index = std::to_string(i);
        JST_CHECK(defineInterfaceInput(InputPortName(i),
                                       "Input " + index,
                                       "Read-only input buffer passed to the kernel."));
    }

    for (U64 i = 0; i < interfaceOutputCount; ++i) {
        const auto index = std::to_string(i);
        JST_CHECK(defineInterfaceOutput(OutputPortName(i),
                                        "Output " + index,
                                        "Mutable output buffer written by the kernel."));
    }

    JST_CHECK(defineInterfaceConfig("source",
                                    "Source",
                                    "Where the Samurai kernel source comes from.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Code Editor"}, {"value", "editor"}},
                                        Parser::Map{{"label", "File"}, {"value", "file"}},
                                    }}}));

    if (config.source == "file") {
        JST_CHECK(defineInterfaceConfig("file",
                                        "File",
                                        "Path to a Samurai kernel file.",
                                        {{"type", "filepicker"}, {"extensions", Parser::MakeSequence({"samurai"})}}));
    } else {
        JST_CHECK(defineInterfaceConfig("code",
                                        "Code",
                                        "Samurai S-expression GPU kernel source.",
                                        {{"type", "samurai"}}));
    }

    JST_CHECK(defineInterfaceConfig("inputCount",
                                    "Input Count",
                                    "Number of input buffer ports.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceConfig("outputCount",
                                    "Output Count",
                                    "Number of output buffer ports.",
                                    {{"type", "uint"}}));

    for (U64 i = 0; i < interfaceOutputCount; ++i) {
        const auto index = std::to_string(i);
        JST_CHECK(defineInterfaceConfig("outputTensor" + index,
                                        "Output " + index,
                                        "Tensor shape, data type, and signal axes for output " + index + ".",
                                        {{"type", "tensor-config"},
                                         {"index", i},
                                         {"source", "outputTensorSpecs"},
                                         {"showDevice", false}}));
    }

    return Result::SUCCESS;
}

Result SamuraiImpl::create() {
    TensorMap moduleInputs;
    for (U64 i = 0; i < inputCount; ++i) {
        const auto port = InputPortName(i);
        moduleInputs[port] = inputs().at(port);
    }

    JST_CHECK(moduleCreate("samurai", moduleConfig, moduleInputs));

    for (U64 i = 0; i < outputCount; ++i) {
        const auto port = OutputPortName(i);
        JST_CHECK(moduleExposeOutput(port, {"samurai", port}));
    }

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(SamuraiImpl, {"samurai"});

}  // namespace Jetstream::Blocks
