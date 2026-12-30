#include <jetstream/detail/block_interface_impl.hh>

#include <cmath>
#include <map>
#include <set>

namespace Jetstream {

Result Block::Interface::ValidateFormat(const Parser::Map& format, const bool metric) {
    return ValidateInterfaceFormat(format, metric, false);
}

Result ValidateInterfaceFormat(const Parser::Map& format, const bool metric, const bool liveOptions) {
    const auto invalid = [](const std::string& reason) {
        JST_ERROR("[INTERFACE] Invalid format: {}", reason);
        return Result::ERROR;
    };
    std::string type;
    if (!format.contains("type") || Parser::Deserialize(format, "type", type) != Result::SUCCESS || type.empty()) {
        return invalid("a nonempty 'type' is required.");
    }
    std::string visibility = "public";
    if (!metric && format.contains("visibility")) {
        return invalid("'visibility' is only supported on metric descriptors.");
    }
    if (format.contains("visibility") &&
        Parser::Deserialize(format, "visibility", visibility) != Result::SUCCESS) {
        return invalid("'visibility' must be a string.");
    }
    if (visibility != "public" && visibility != "internal") {
        return invalid("'visibility' must be public or internal.");
    }
    static const std::set<std::string> controls{
        "bool", "int", "uint", "float", "range", "dropdown", "text", "multiline",
        "vector", "vector-inline", "filepicker", "filesave", "playback", "recording", "audio", "squelch", "tuner", "device", "channel", "tensor-config",
        "markdown", "python", "python-console", "samurai",
    };
    if ((!metric && !controls.contains(type)) ||
        (metric && visibility != "internal" && type != "label" && type != "progressbar" && type != "table")) {
        return invalid("unsupported type '" + type + "'.");
    }
    for (const auto* key : {"unit", "step_config", "source", "item_label", "starter"}) {
        std::string value;
        if (format.contains(key) && Parser::Deserialize(format, key, value) != Result::SUCCESS) {
            return invalid(std::string("'") + key + "' must be a string.");
        }
    }
    F32 scale = 1.0f;
    if (format.contains("scale") &&
        (Parser::Deserialize(format, "scale", scale) != Result::SUCCESS || !std::isfinite(scale) || scale <= 0.0f)) {
        return invalid("'scale' must be finite and positive.");
    }
    I32 precision = 2;
    if (format.contains("precision") &&
        (Parser::Deserialize(format, "precision", precision) != Result::SUCCESS || precision < 0 || precision > 16)) {
        return invalid("'precision' must be an integer between 0 and 16.");
    }
    if (format.contains("item_label") && type != "vector") {
        return invalid("'item_label' is only supported on vectors.");
    }
    if (format.contains("item_label") && Parser::Get<std::string>(format, "item_label").empty()) {
        return invalid("'item_label' must not be empty.");
    }
    std::string valueType = "float";
    if (format.contains("value_type")) {
        JST_CHECK(Parser::Deserialize(format, "value_type", valueType));
        if (valueType == "string" && type != "vector") {
            return invalid("'value_type' string is only supported on vectors.");
        }
        if (valueType != "float" && valueType != "uint" && valueType != "string") {
            return invalid("'value_type' must be float, uint, or string.");
        }
    }
    if (format.contains("style") && type != "dropdown") {
        return invalid("'style' is only supported on dropdowns.");
    }
    const bool detailed = type == "dropdown" && format.contains("style");
    if (detailed && Parser::Get<std::string>(format, "style") != "detailed") {
        return invalid("a dropdown 'style' must be 'detailed'.");
    }
    const auto optionsError = [&](const std::string& control) -> std::string {
        std::vector<Parser::Map> options;
        if (!format.contains("options") || Parser::Deserialize(format, "options", options) != Result::SUCCESS) {
            return control + " requires an 'options' sequence.";
        }
        for (const auto& option : options) {
            std::string label;
            std::string value;
            if (!option.contains("label") || Parser::Deserialize(option, "label", label) != Result::SUCCESS ||
                !option.contains("value") || Parser::Deserialize(option, "value", value) != Result::SUCCESS) {
                return "each option requires a string label and string value.";
            }
            if (detailed) {
                std::vector<std::string> tags;
                if (option.contains("tags") && Parser::Deserialize(option, "tags", tags) != Result::SUCCESS) {
                    return "option tags must be a sequence of strings.";
                }
                for (const auto* key : {"name", "note"}) {
                    std::string text;
                    if (option.contains(key) && Parser::Deserialize(option, key, text) != Result::SUCCESS) {
                        return std::string("option '") + key + "' must be a string.";
                    }
                }
                if (option.contains("missing")) {
                    bool missing = false;
                    if (Parser::Deserialize(option, "missing", missing) != Result::SUCCESS) {
                        return "option 'missing' must be a boolean.";
                    }
                }
            }
        }
        return {};
    };
    if (valueType == "string") {
        if (const auto error = optionsError("a string vector"); !error.empty()) {
            return invalid(error);
        }
    }
    if (type == "range") {
        F32 minimum = 0.0f;
        F32 maximum = valueType == "uint" ? 100.0f : 1.0f;
        if ((format.contains("min") && Parser::Deserialize(format, "min", minimum) != Result::SUCCESS) ||
            (format.contains("max") && Parser::Deserialize(format, "max", maximum) != Result::SUCCESS) ||
            !std::isfinite(minimum) || !std::isfinite(maximum) || minimum > maximum ||
            (valueType == "uint" && (minimum < 0.0f || std::trunc(minimum) != minimum || std::trunc(maximum) != maximum))) {
            return invalid("invalid range bounds.");
        }
    }
    if ((type == "python" || type == "samurai") && format.contains("templates")) {
        std::vector<Parser::Map> templates;
        if (Parser::Deserialize(format, "templates", templates) != Result::SUCCESS) {
            return invalid("'templates' must be a sequence of code templates.");
        }
        for (const auto& entry : templates) {
            std::string label;
            std::string code;
            if (!entry.contains("label") || Parser::Deserialize(entry, "label", label) != Result::SUCCESS || label.empty() ||
                !entry.contains("code") || Parser::Deserialize(entry, "code", code) != Result::SUCCESS || code.empty()) {
                return invalid("each template requires a nonempty string label and code.");
            }
        }
    }
    if (type == "tensor-config") {
        U64 index = 0;
        if (format.contains("index") &&
            (Parser::Deserialize(format, "index", index) != Result::SUCCESS || index == std::numeric_limits<U64>::max())) {
            return invalid("invalid tensor index.");
        }
        if (Parser::Get<std::string>(format, "source").empty()) {
            return invalid("a tensor control requires a 'source' config key.");
        }
        if (format.contains("showDevice")) {
            bool showDevice = true;
            if (Parser::Deserialize(format, "showDevice", showDevice) != Result::SUCCESS) {
                return invalid("'showDevice' must be a boolean.");
            }
        }
    }
    std::map<std::string, F32> thresholds;
    for (const auto* key : {"warning_above", "error_above", "warning_below", "error_below"}) {
        if (!format.contains(key)) {
            continue;
        }
        if (!metric || type != "progressbar") {
            return invalid(std::string("'") + key + "' is only supported on progress bar metrics.");
        }
        F32 threshold = 0.0f;
        if (Parser::Deserialize(format, key, threshold) != Result::SUCCESS || !std::isfinite(threshold)) {
            return invalid(std::string("'") + key + "' must be a finite number.");
        }
        thresholds[key] = threshold;
    }
    const bool above = thresholds.contains("warning_above") || thresholds.contains("error_above");
    const bool below = thresholds.contains("warning_below") || thresholds.contains("error_below");
    if (above && below) {
        return invalid("progress bar thresholds must all be above or all be below.");
    }
    if ((thresholds.contains("warning_above") && thresholds.contains("error_above") &&
         thresholds["error_above"] < thresholds["warning_above"]) ||
        (thresholds.contains("warning_below") && thresholds.contains("error_below") &&
         thresholds["error_below"] > thresholds["warning_below"])) {
        return invalid("the error threshold must be past the warning threshold.");
    }
    if (format.contains("advanced")) {
        bool value;
        if (metric) {
            return invalid("'advanced' is only supported on config descriptors.");
        }
        if (Parser::Deserialize(format, "advanced", value) != Result::SUCCESS) {
            return invalid("'advanced' must be a boolean.");
        }
        if (value && (type == "markdown" || type == "python" || type == "python-console" || type == "samurai")) {
            return invalid("'advanced' is not supported on editor fields.");
        }
    }
    if (format.contains("collapsible")) {
        bool value;
        if (Parser::Deserialize(format, "collapsible", value) != Result::SUCCESS) {
            return invalid("'collapsible' must be a boolean.");
        }
    }
    if (format.contains("extensions")) {
        std::vector<std::string> extensions;
        if (Parser::Deserialize(format, "extensions", extensions) != Result::SUCCESS) {
            return invalid("'extensions' must be a sequence of strings.");
        }
    }
    if ((type == "dropdown" && (!liveOptions || format.contains("options"))) || type == "device" || type == "channel") {
        const char* control = type == "device" ? "a device picker" : (type == "channel" ? "a channel picker" : "a dropdown");
        if (const auto error = optionsError(control); !error.empty()) {
            return invalid(error);
        }
    }
    for (const auto& [key, value] : format) {
        if (!Parser::Equal(value, value)) {
            return invalid("property '" + key + "' cannot be compared reliably for change detection.");
        }
    }

    return Result::SUCCESS;
}

Result Block::Interface::ValidateActionFormat(const Parser::Map& format) {
    std::string type;
    if (!format.contains("type") || Parser::Deserialize(format, "type", type) != Result::SUCCESS || type != "hidden") {
        JST_ERROR("[INTERFACE] Invalid action format: 'type' must be hidden.");
        return Result::ERROR;
    }
    for (const auto& [key, value] : format) {
        if (!Parser::Equal(value, value)) {
            JST_ERROR("[INTERFACE] Invalid action format: property '{}' cannot be compared reliably.", key);
            return Result::ERROR;
        }
    }
    return Result::SUCCESS;
}

Block::Interface::Interface() {
    impl = std::make_shared<Impl>();
}

Block::Interface::~Interface() {
    impl.reset();
}

const Block::Interface::EntryList& Block::Interface::configs() const {
    return impl->configs;
}

const Block::Interface::EntryList& Block::Interface::inputs() const {
    return impl->inputs;
}

const Block::Interface::EntryList& Block::Interface::outputs() const {
    return impl->outputs;
}

const Block::Interface::EntryList& Block::Interface::metrics() const {
    return impl->metrics;
}

const Block::Interface::OptionList& Block::Interface::options() const {
    return impl->options;
}

const Block::Interface::ActionList& Block::Interface::actions() const {
    return impl->actions;
}

}  // namespace Jetstream
