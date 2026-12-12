#include "code.hh"

#include "tools/text.hh"

namespace Jetstream {

FlowgraphNodeHeightSpec FlowgraphConfigCodeField::heightSpec() const {
    return {
        .policy = FlowgraphNodeHeightPolicy::FillRemaining,
        .minimum = 120.0f,
    };
}

Result FlowgraphConfigCodeField::update(Config config) {
    this->config = std::move(config);
    if (this->config.format != parsedFormat) {
        JST_CHECK(parseFormat());
    }
    std::string nextValue;
    JST_CHECK(Parser::Deserialize(this->config.values, this->config.name, nextValue));
    parsedEncoded = std::move(nextValue);
    const auto& shown = this->config.draft ? *this->config.draft : parsedEncoded;
    const bool samurai = Parser::Get<std::string>(this->config.format, "type") == "samurai";
    const bool dirty = shown != parsedEncoded;
    const bool staleError = dirty && this->config.statusTone == Sakura::StatusTone::Error;
    const bool showTemplates = shown == starter || Text::IsBlank(shown);
    frame.update({
        .id = this->config.id,
        .label = this->config.label,
        .title = false,
        .background = false,
        .content = &editor,
    });
    editor.update({
        .id = this->config.id + "Editor",
        .value = shown,
        .consoleOutput = staleError ? std::vector<std::string>{} : this->config.consoleOutput,
        .templates = showTemplates ? templateLabels : std::vector<std::string>{},
        .status = dirty ? jst::fmt::format("Edited. Press {}+Enter to run.", Sakura::Shortcuts::PrimaryName())
                        : this->config.status,
        .height = 0.0f,
        .statusTone = dirty ? Sakura::StatusTone::Info : this->config.statusTone,
        .alwaysShowStatusBar = true,
        .consoleVisible = this->config.consoleVisible && !staleError,
        .maxAutoHeightWindowRatio = 0.65f,
        .language = samurai ? Sakura::CodeEditor::Language::Samurai : Sakura::CodeEditor::Language::Python,
        .lineNumbers = true,
        .lineWrapping = false,
        .errorLine = dirty ? std::nullopt : this->config.errorLine,
        .fontSize = 15.0f,
        .onChange = [this](std::string nextValue) {
            if (this->config.onDraft) {
                this->config.onDraft(std::move(nextValue), parsedEncoded);
            }
        },
        .onSubmit = [this](std::string nextValue) {
            if (this->config.onDraft) {
                this->config.onDraft(nextValue, parsedEncoded);
            }
            Parser::Map patch;
            patch[this->config.name] = std::move(nextValue);
            if (this->config.onApply) {
                this->config.onApply(std::move(patch), false, {});
            }
        },
        .onTemplateSelect = [this](U64 index) {
            if (this->config.onDraft && index < templateSources.size()) {
                this->config.onDraft(templateSources[index], parsedEncoded);
            }
        },
        .onContentOverflow = this->config.onContentOverflow,
    });

    return Result::SUCCESS;
}

Sakura::Component& FlowgraphConfigCodeField::component() {
    return frame;
}

Result FlowgraphConfigCodeField::parseFormat() {
    std::vector<Parser::Map> templates;
    if (config.format.contains("templates")) {
        JST_CHECK(Parser::Deserialize(config.format, "templates", templates));
    }
    parsedFormat = config.format;
    starter = Parser::Get<std::string>(parsedFormat, "starter");
    templateLabels.clear();
    templateSources.clear();
    for (const auto& entry : templates) {
        templateLabels.push_back(Parser::Get<std::string>(entry, "label"));
        templateSources.push_back(Parser::Get<std::string>(entry, "code"));
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream
