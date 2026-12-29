#include <jetstream/domains/core/samurai/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/samurai/module.hh>

#include <algorithm>

namespace Jetstream::Blocks {

namespace {

constexpr U64 kMaxSamuraiPorts = 64;

constexpr const char* kGainTemplate = R"samurai((kernel gain
  (workgroup 256)
  (spec (IN0_N U64) (IN0_T Type) (N U64) (T Type))
  (params (input (Buf IN0_T)) (output (MutBuf T)))
  (let ((i gid.x) (gain 2.0f))
    (when (and (< i IN0_N) (< i N))
      (store output i (cast T (* (cast CF32 (load input i)) gain)))))))samurai";

constexpr const char* kMagnitudeTemplate = R"samurai((kernel magnitude
  (workgroup 256)
  (spec (IN0_N U64) (IN0_T Type) (IN0_IS_COMPLEX Bool) (N U64) (T Type))
  (params (input (Buf IN0_T)) (output (MutBuf T)))
  (let ((i gid.x))
    (when (and (< i IN0_N) (< i N))
      (when-const (== IN0_IS_COMPLEX 1)
        (store output i (cast T (abs (load input i)))))
      (when-const (== IN0_IS_COMPLEX 0)
        (store output i (cast T (abs (cast F32 (load input i))))))))))samurai";

constexpr const char* kMovingAverageTemplate = R"samurai((kernel moving_average
  (workgroup 256)
  (spec (IN0_N U64) (IN0_T Type) (N U64) (T Type))
  (params (input (Buf IN0_T)) (output (MutBuf T)))
  (let ((i gid.x))
    (when (and (< i IN0_N) (< i N))
      (let ((previous (- (max i 1u64) 1u64))
            (a (cast CF32 (load input previous)))
            (b (cast CF32 (load input i))))
        (store output i (cast T (* 0.5f (+ a b)))))))))samurai";

constexpr const char* kToneTemplate = R"samurai((kernel tone
  (workgroup 256)
  (spec (N U64) (T Type))
  (params (output (MutBuf T)))
  (let ((i gid.x) (cycles 4.0f))
    (when (< i N)
      (let ((phase (/ (* 6.2831853f cycles (cast F32 i)) (cast F32 N))))
        (store output i (cast T (cos phase))))))))samurai";

constexpr const char* kReferenceToneTemplate = R"samurai((kernel tone
  (workgroup 256)
  (spec (IN0_T Type) (N U64) (T Type))
  (params (reference (Buf IN0_T)) (output (MutBuf T)))
  (let ((i gid.x) (cycles 4.0f))
    (when (< i N)
      (let ((phase (/ (* 6.2831853f cycles (cast F32 i)) (cast F32 N))))
        (store output i (cast T (cos phase))))))))samurai";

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
            Parser::Map{{"label", "Tone Generator"}, {"code", kReferenceToneTemplate}},
        };
    }
    return {};
}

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
    moduleConfig->workItemCount = workItemCount;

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

    if (config.source == "file") {
        JST_CHECK(defineInterfaceConfig("file",
                                        "File",
                                        "Path to a Samurai kernel file.",
                                        {{"type", "filepicker"}, {"extensions", Parser::MakeSequence({"samurai"})}}));
    } else {
        JST_CHECK(defineInterfaceConfig("code",
                                        "Code",
                                        "Samurai S-expression GPU kernel source.",
                                        {{"type", "samurai"},
                                         {"starter", Samurai{}.code},
                                         {"templates", Templates(interfaceInputCount, interfaceOutputCount)}}));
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

    JST_CHECK(defineInterfaceConfig("workItemCount",
                                    "Work Items",
                                    "Number of kernel threads to launch, rounded up to whole workgroups. "
                                    "Zero uses the element count of the first output, or of the first input without outputs.",
                                    {{"type", "uint"}, {"advanced", true}}));

    JST_CHECK(defineInterfaceMetric("samuraiDiagnostic",
                                    "Samurai Diagnostic",
                                    "Source location and message from the last kernel submission.",
                                    {{"type", "samurai-diagnostic"}, {"visibility", "internal"}},
        [this]() -> std::any {
            return moduleDiagnostic("samurai");
        }));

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
