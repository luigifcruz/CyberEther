#include "dependencies.hh"

#include <unordered_set>

namespace Jetstream {

void DependencyReviewView::update(Config config) {
    this->config = std::move(config);

    using Text = Sakura::Text;

    icon.update({
        .str = ICON_LC_PACKAGE,
        .colorKey = "text_primary",
        .scale = Sakura::Typography::Scale::Heading,
    });
    title.update({
        .str = "Install Python Dependencies",
        .font = Text::Font::Display,
        .scale = Sakura::Typography::Scale::Headline,
    });
    titleRow.update({
        .axis = Sakura::Stack::Axis::Horizontal,
        .spacing = Sakura::Spacing::Small,
        .items = {
            {.child = &icon},
            {.child = &title},
        },
    });
    description.update({
        .str = descriptionText(),
        .font = Text::Font::Sans,
        .tone = Text::Tone::Secondary,
        .wrapped = true,
        .scale = Sakura::Typography::Scale::Lead,
    });
    header.update({
        .spacing = Sakura::Spacing::XSmall,
        .items = {
            {.child = &titleRow},
            {.child = &description},
        },
    });

    std::vector<std::vector<std::string>> rows;
    rows.reserve(this->config.dependencies.size());
    for (const auto& entry : this->config.dependencies) {
        rows.push_back({entry.requirement, entry.requestedBy.empty() ? "Unknown" : entry.requestedBy});
    }
    table.update({
        .columns = {"Package", "Requested By"},
        .rows = std::move(rows),
        .fixedColumnWidths = {0.0f, RequesterWidth},
        .maxHeight = ContentHeight,
        .wrapped = true,
    });

    staleCallout.update({
        .str = "The dependency list changed. Close this window and review it again.",
        .tone = Callout::Tone::Warning,
    });

    console.update({
        .value = consoleText(),
        .height = ContentHeight - 2.0f * ConsoleInset,
        .padding = ConsolePadding,
        .stickToBottom = this->config.state != State::Failed,
        .backgroundColorKey = ConsoleFill,
        .textColorKey = "text_primary",
    });
    if (this->config.terminal.has_value()) {
        auto view = *this->config.terminal;
        view.size = {Sakura::Fill, ContentHeight - 2.0f * ConsoleInset};
        view.fontSize = Sakura::Typography::FontSize * Sakura::Typography::ConsoleScale;
        view.padding = ConsolePadding;
        terminal.update(std::move(view));
    } else {
        terminal.update({});
    }
    Sakura::Component* output = &console;
    if (this->config.terminal.has_value()) {
        output = &terminal;
    }
    consoleCard.update({
        .content = output,
        .size = {Sakura::Fill, ContentHeight},
        .padding = ConsoleInset,
        .rounding = Sakura::Rounding::Card,
        .border = true,
        .borderWidth = ConsoleBorder,
        .chrome = true,
        .shadow = true,
        .shadowSoftness = ConsoleShadowSoftness,
        .shadowDrop = ConsoleShadowDrop,
        .colorKey = ConsoleFill,
        .hoveredColorKey = ConsoleFill,
    });

    Sakura::PillButton::Config closeButton{
        .label = closeLabel(),
        .hoverColorKey = "chrome_button_hover",
        .height = ButtonHeight,
        .onClick = [this]() {
            if (this->config.onClose) {
                this->config.onClose();
            }
        },
    };
    if (this->config.state == State::Installed) {
        closeButton.icon = ICON_LC_CHECK;
        closeButton.colorKey = "action_btn_text";
        closeButton.backgroundColorKey = "action_btn";
        closeButton.hoverColorKey = "action_btn_hovered";
        closeButton.raised = true;
    } else if (!showAction()) {
        closeButton.backgroundColorKey = "pill_field_bg";
        closeButton.hoverColorKey = "pill_hover_bg";
        closeButton.outlineColorKey = "tile_border";
        closeButton.raised = true;
    }
    close.update(std::move(closeButton));
    action.update({
        .icon = this->config.state == State::Failed ? ICON_LC_ROTATE_CW : ICON_LC_DOWNLOAD,
        .label = actionLabel(),
        .colorKey = "action_btn_text",
        .backgroundColorKey = "action_btn",
        .hoverColorKey = "action_btn_hovered",
        .raised = true,
        .disabled = !this->config.installEnabled,
        .height = ButtonHeight,
        .onClick = [this]() {
            if (this->config.installEnabled && this->config.onInstall) {
                this->config.onInstall();
            }
        },
    });
    footerSpacer.update({});
    std::vector<Sakura::Stack::Item> buttons = {
        {.child = &footerSpacer, .grow = 1.0f},
        {.child = &close},
    };
    if (showAction()) {
        buttons.push_back({.child = &action});
    }
    footer.update({
        .axis = Sakura::Stack::Axis::Horizontal,
        .spacing = Sakura::Spacing::Small,
        .items = std::move(buttons),
    });

    std::vector<Sakura::Stack::Item> items = {{.child = &header}};
    if (showTable()) {
        items.push_back({.child = &table});
    }
    if (showConsole()) {
        items.push_back({.child = &consoleCard});
    }
    if (this->config.stale) {
        items.push_back({.child = &staleCallout});
    }
    items.push_back({.child = &footer});
    stack.update({
        .spacing = Sakura::Spacing::Large,
        .items = std::move(items),
    });
    panel.update({
        .id = "DependencyReview",
        .content = &stack,
        .backgroundColorKey = "popup_bg",
    });
}

Sakura::Component& DependencyReviewView::component() {
    return panel;
}

bool DependencyReviewView::showConsole() const {
    return config.state == State::Installing || config.state == State::Installed || config.state == State::Failed;
}

bool DependencyReviewView::showTable() const {
    if (config.dependencies.empty()) {
        return false;
    }
    return config.state == State::Review || config.state == State::Denied ||
           (config.state == State::Failed && !config.approved);
}

bool DependencyReviewView::showAction() const {
    return config.state == State::Review || config.state == State::Failed;
}

U64 DependencyReviewView::packageCount() const {
    std::unordered_set<std::string_view> requirements;
    for (const auto& entry : config.dependencies) {
        requirements.insert(entry.requirement);
    }
    return requirements.size();
}

std::string DependencyReviewView::packageNoun() const {
    const auto count = packageCount();
    if (count == 0) {
        return "Python packages";
    }
    return jst::fmt::format("{} Python {}", count, count == 1 ? "package" : "packages");
}

std::string DependencyReviewView::pronoun() const {
    return packageCount() == 1 ? "it" : "them";
}

std::string DependencyReviewView::descriptionText() const {
    switch (config.state) {
        case State::Review:
            if (config.dependencies.empty()) {
                return "No dependencies are waiting for approval.";
            }
            return jst::fmt::format("Blocks need {0} that {2} not installed yet. CyberEther installs {1} with pip into its "
                                    "own environment, separate from your system Python. Packages are third-party "
                                    "code, so only install ones you trust.",
                                    packageNoun(), pronoun(), packageCount() == 1 ? "is" : "are");
        case State::Denied:
            return config.message.empty()
                       ? jst::fmt::format("Blocks need {}, but installing Python packages is turned off in "
                                          "Settings.",
                                          packageNoun())
                       : config.message;
        case State::Installing:
            return jst::fmt::format("Installing {} with pip. This can take a few minutes. Closing this window "
                                    "does not stop the install.",
                                    packageNoun());
        case State::Installed:
            return jst::fmt::format("Installed {}. Blocks that need {} reload automatically.", packageNoun(),
                                    pronoun());
        case State::Failed:
            return config.approved ? "The install did not finish. Check the output below, then try again."
                                   : "Preparing the Python environment failed. Check the output below, then try again.";
    }
    return "";
}

std::string DependencyReviewView::consoleText() const {
    if (!config.output.empty()) {
        return config.output;
    }
    if (config.state == State::Failed) {
        return config.message.empty() ? "Installation failed." : config.message;
    }
    return "Waiting for pip output...";
}

std::string DependencyReviewView::closeLabel() const {
    switch (config.state) {
        case State::Review:
            return "Not Now";
        case State::Installed:
            return "Done";
        default:
            return "Close";
    }
}

std::string DependencyReviewView::actionLabel() const {
    if (config.state == State::Failed && config.approved) {
        return "Try Again";
    }
    return packageCount() == 1 ? "Install Package" : "Install Packages";
}

}  // namespace Jetstream
