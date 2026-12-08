#include <jetstream/domains/core/selector/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/duplicate/module.hh>
#include <jetstream/domains/core/slice/module.hh>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream::Blocks {

namespace {

constexpr U64 kMaxSelectorInputs = 16;
constexpr U64 kMaxSelectorAxis = 32;
constexpr U64 kMaxChannelOptions = 64;

}  // namespace

struct SelectorImpl : public Block::Impl, public DynamicConfig<Blocks::Selector> {
    Result validate() override;
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Slice> sliceModuleConfig = std::make_shared<Modules::Slice>();
    std::shared_ptr<Modules::Duplicate> duplicateModuleConfig = std::make_shared<Modules::Duplicate>();

 private:
    Parser::Map channelFormat(const Blocks::Selector& config);
    std::optional<U64> axisSize(const Blocks::Selector& config) const;
};

Result SelectorImpl::validate() {
    const auto& config = *candidate();
    const bool axisMode = config.mode == "axis";

    if (config.mode != "input" && config.mode != "axis") {
        JST_ERROR("[BLOCK_SELECTOR] Mode must be input or axis (got '{}').", config.mode);
        return Result::ERROR;
    }

    if (axisMode && config.axis >= kMaxSelectorAxis) {
        JST_ERROR("[BLOCK_SELECTOR] Axis must be below {} (got {}).", kMaxSelectorAxis, config.axis);
        return Result::ERROR;
    }

    if (!axisMode && (config.inputCount < 2 || config.inputCount > kMaxSelectorInputs)) {
        JST_ERROR("[BLOCK_SELECTOR] Input count must be between 2 and {} (got {}).",
                  kMaxSelectorInputs,
                  config.inputCount);
        return Result::ERROR;
    }

    std::vector<std::string> ports;
    for (const auto& [port, _] : inputs()) {
        ports.push_back(port);
    }
    std::sort(ports.begin(), ports.end());

    for (const auto& port : ports) {
        if (axisMode) {
            if (port != "buffer") {
                JST_ERROR("[BLOCK_SELECTOR] Disconnect '{}' before switching to axis mode.", port);
                return Result::ERROR;
            }
            continue;
        }

        if (port == "buffer") {
            JST_ERROR("[BLOCK_SELECTOR] Disconnect 'buffer' before switching to input mode.");
            return Result::ERROR;
        }

        bool declared = false;
        for (U64 i = 0; i < config.inputCount; ++i) {
            if (port == jst::fmt::format("input{}", i)) {
                declared = true;
                break;
            }
        }

        if (!declared) {
            JST_ERROR("[BLOCK_SELECTOR] Disconnect '{}' before reducing input count.", port);
            return Result::ERROR;
        }
    }

    if (axisMode && inputs().contains("buffer")) {
        const Tensor& tensor = inputs().at("buffer").tensor;
        if (tensor.validShape() && tensor.rank() < 2) {
            JST_ERROR("[BLOCK_SELECTOR] Axis mode needs an input with at least 2 axes (got {}).", tensor.rank());
            return Result::ERROR;
        }
    }

    if (!axisMode && config.channel >= config.inputCount) {
        JST_ERROR("[BLOCK_SELECTOR] Channel must be below {} (got {}).", config.inputCount, config.channel);
        return Result::ERROR;
    }

    if (config.mode != mode || config.inputCount != inputCount || config.axis != axis || config.channel != channel ||
        config.contiguous != contiguous) {
        return Result::RECREATE;
    }

    return Result::SUCCESS;
}

Result SelectorImpl::configure() {
    duplicateModuleConfig->residency = "device";
    duplicateModuleConfig->outputDevice = GetDeviceName(device());

    if (mode != "axis") {
        sliceModuleConfig->slice = "[...]";
        return Result::SUCCESS;
    }

    std::vector<std::string> entries(axis, ":");
    entries.push_back(std::to_string(channel));
    entries.push_back("...");
    sliceModuleConfig->slice = jst::fmt::format("[{}]", jst::fmt::join(entries, ", "));

    return Result::SUCCESS;
}

Result SelectorImpl::define() {
    const auto& config = *candidate();
    const bool axisMode = config.mode == "axis";

    std::vector<std::string> declared;
    if (axisMode) {
        JST_CHECK(defineInterfaceInput("buffer", "Input", "Tensor to pick one slice from."));
        declared.push_back("buffer");
    } else {
        const U64 interfaceInputCount = std::min(config.inputCount, kMaxSelectorInputs);
        for (U64 i = 0; i < interfaceInputCount; ++i) {
            declared.push_back(jst::fmt::format("input{}", i));
            JST_CHECK(defineInterfaceInput(declared.back(),
                                           jst::fmt::format("Input {}", i),
                                           "Tensor that can be selected as the output."));
        }
    }
    for (const auto& [port, _] : inputs()) {
        if (std::find(declared.begin(), declared.end(), port) != declared.end()) {
            continue;
        }
        JST_CHECK(defineInterfaceInput(port, port, "Connected port to disconnect before this layout applies."));
    }

    JST_CHECK(defineInterfaceOutput("buffer", "Output", "View of the selected input or slice."));

    JST_CHECK(defineInterfaceConfig("mode",
                                    "Mode",
                                    "Select between whole inputs or slices along one axis of a single input.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Input"}, {"value", "input"}},
                                        Parser::Map{{"label", "Axis"}, {"value", "axis"}},
                                    }}}));

    if (axisMode) {
        JST_CHECK(defineInterfaceConfig("axis",
                                        "Axis",
                                        "Input axis to pick a slice from. It is removed from the output.",
                                        {{"type", "uint"}}));
    } else {
        JST_CHECK(defineInterfaceConfig("inputCount",
                                        "Input Count",
                                        "Number of input ports (2 to 16).",
                                        {{"type", "uint"}}));
    }

    JST_CHECK(defineInterfaceConfig("channel",
                                    "Channel",
                                    "Input or slice index passed to the output.",
                                    channelFormat(config)));

    JST_CHECK(defineInterfaceConfig("contiguous",
                                    "Contiguous",
                                    "Copy the selection into a contiguous buffer.",
                                    {{"type", "bool"}}));

    return Result::SUCCESS;
}

Result SelectorImpl::create() {
    JST_CHECK(updateInterfaceConfigFormat("channel", channelFormat(*this)));

    const auto port = mode == "axis" ? std::string("buffer") : jst::fmt::format("input{}", channel);
    JST_CHECK(moduleCreate("slice", sliceModuleConfig, {{"buffer", inputs().at(port)}}));

    if (contiguous) {
        JST_CHECK(moduleCreate("duplicate", duplicateModuleConfig, {
            {"buffer", moduleGetOutput({"slice", "buffer"})}
        }));
        JST_CHECK(moduleExposeOutput("buffer", {"duplicate", "buffer"}));
    } else {
        JST_CHECK(moduleExposeOutput("buffer", {"slice", "buffer"}));
    }

    return Result::SUCCESS;
}

Parser::Map SelectorImpl::channelFormat(const Blocks::Selector& config) {
    const bool axisMode = config.mode == "axis";

    const U64 optionCount = axisMode ? axisSize(config).value_or(1)
                                     : std::clamp<U64>(config.inputCount, 1, kMaxSelectorInputs);
    if (optionCount > kMaxChannelOptions) {
        return {{"type", "uint"}};
    }

    Parser::Sequence options;
    for (U64 i = 0; i < optionCount; ++i) {
        std::string value;
        Parser::TypedToString(i, value);
        const auto label = axisMode ? std::to_string(i) : jst::fmt::format("Input {}", i);
        options.emplace_back(Parser::Map{{"label", label}, {"value", std::move(value)}});
    }

    return {{"type", "channel"}, {"options", std::move(options)}};
}

std::optional<U64> SelectorImpl::axisSize(const Blocks::Selector& config) const {
    if (!inputs().contains("buffer")) {
        return std::nullopt;
    }
    const Tensor& tensor = inputs().at("buffer").tensor;
    if (!tensor.validShape() || config.axis >= tensor.rank() || tensor.shape(config.axis) == 0) {
        return std::nullopt;
    }
    return tensor.shape(config.axis);
}

JST_REGISTER_BLOCK(SelectorImpl,
                   {"slice"},
                   {"duplicate", true});

}  // namespace Jetstream::Blocks
