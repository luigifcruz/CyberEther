#include "channel.hh"

namespace Jetstream {

Result FlowgraphConfigChannelField::update(Config config) {
    if (this->config.id != config.id) {
        pendingIndex.reset();
    }
    this->config = std::move(config);
    if (this->config.format != parsedFormat) {
        parseFormat();
    }
    if (pendingIndex && pendingIndex->complete) {
        pendingIndex.reset();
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
    if (pendingIndex && pendingIndex->value < values.size()) {
        current = pendingIndex->value;
    }

    help.update(this->config.id, this->config.help);
    frame.update({
        .id = this->config.id,
        .label = this->config.label,
        .tooltip = help.overlay(),
        .content = &picker,
    });
    picker.update({
        .id = this->config.id + "Channel",
        .options = labels,
        .selected = current,
        .onSelect = [this](const U64 index) {
            if (index >= values.size() || !this->config.onApply) {
                return;
            }
            Parser::Map patch;
            patch[this->config.name] = values.at(index);
            pendingIndex = std::make_shared<PendingIndex>(index);
            this->config.onApply(std::move(patch), false,
                [submission = pendingIndex](Result) {
                    submission->complete = true;
                });
        },
    });

    return Result::SUCCESS;
}

Sakura::Component& FlowgraphConfigChannelField::component() {
    return frame;
}

void FlowgraphConfigChannelField::parseFormat() {
    parsedFormat = config.format;
    values.clear();
    labels.clear();
    for (const auto& option : Parser::Get<std::vector<Parser::Map>>(config.format, "options")) {
        labels.push_back(Parser::Get<std::string>(option, "label"));
        values.push_back(Parser::Get<std::string>(option, "value"));
    }
}

}  // namespace Jetstream
