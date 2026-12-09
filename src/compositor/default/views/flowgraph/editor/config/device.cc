#include "device.hh"

namespace Jetstream {

namespace {

constexpr U64 kSerialCharacters = 16;

std::string SerialTail(const std::string& serial) {
    if (serial.size() <= kSerialCharacters) {
        return serial;
    }
    U64 start = serial.size() - kSerialCharacters;
    while (start < serial.size() && (static_cast<U8>(serial[start]) & 0xC0) == 0x80) {
        ++start;
    }
    return "..." + serial.substr(start);
}

}  // namespace

Result FlowgraphConfigDeviceField::update(Config config) {
    this->config = std::move(config);
    if (this->config.format != parsedFormat) {
        parseFormat();
    }
    std::string selected;
    if (this->config.values.contains(this->config.name)) {
        JST_CHECK(Parser::TypedToString(this->config.values.at(this->config.name), selected));
    }
    std::optional<U64> current;
    for (U64 i = 0; i < values.size(); ++i) {
        if (values[i] == selected) {
            current = i;
            break;
        }
    }
    help.update(this->config.id, this->config.help);
    frame.update({
        .id = this->config.id,
        .label = this->config.label,
        .tooltip = help.overlay(),
        .content = &picker,
    });
    picker.update({
        .id = this->config.id + "Device",
        .options = options,
        .selected = current,
        .placeholder = Placeholder(),
        .onSelect = [this](const U64 index) {
            if (index >= values.size() || !this->config.onApply) {
                return;
            }
            Parser::Map patch;
            patch[this->config.name] = values.at(index);
            this->config.onApply(std::move(patch), false, {});
        },
    });
    return Result::SUCCESS;
}

Sakura::Component& FlowgraphConfigDeviceField::component() {
    return frame;
}

void FlowgraphConfigDeviceField::parseFormat() {
    parsedFormat = config.format;
    values.clear();
    options.clear();
    for (const auto& option : Parser::Get<std::vector<Parser::Map>>(config.format, "options")) {
        const auto value = Parser::Get<std::string>(option, "value");
        const auto driverLabel = Parser::Get<std::string>(option, "driverLabel");
        const auto serial = Parser::Get<std::string>(option, "serial");
        const auto channels = Parser::Get<U64>(option, "channels", 0);
        const bool missing = Parser::Get<bool>(option, "missing", false);
        Sakura::NodeDevicePicker::Option entry;
        if (value.empty()) {
            entry = Placeholder();
        } else {
            const auto name = Parser::Get<std::string>(option, "name");
            entry.title = missing || name.empty() ? Parser::Get<std::string>(option, "label") : name;
            entry.warning = missing;
            if (!driverLabel.empty()) {
                entry.tags.push_back(driverLabel);
            }
            if (!serial.empty()) {
                entry.tags.push_back("S/N " + SerialTail(serial));
            }
            if (channels > 0) {
                entry.tags.push_back(jst::fmt::format("{} CH", channels));
            }
            if (missing) {
                entry.tags.push_back("Not connected");
            }
        }
        options.push_back(std::move(entry));
        values.push_back(value);
    }
}

Sakura::NodeDevicePicker::Option FlowgraphConfigDeviceField::Placeholder() {
    return {.title = "None", .note = "No radio selected", .muted = true};
}

}  // namespace Jetstream
