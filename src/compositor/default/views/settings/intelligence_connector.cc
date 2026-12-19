#include "intelligence_connector.hh"

namespace Jetstream {

void IntelligenceConnectorView::update(Config config) {
    this->config = std::move(config);

    if (this->config.session != lastSession) {
        lastSession = this->config.session;
        apply(this->config.editMode ? this->config.editConnector : Settings::Intelligence::Connector{});
    }

    const std::string title = this->config.editMode ? "Edit MCP Server" : "Add MCP Server";
    breadcrumb.update({
        .root = "Intelligence",
        .current = this->config.editMode ? this->config.editConnector.name : title,
        .onRoot = this->config.onBack,
    });
    header.update({
        .title = title,
        .description = "Connect an MCP server over HTTP so the assistant can use its tools.",
    });

    nameInput.update({
        .icon = ICON_LC_TAG,
        .value = name,
        .hint = "GitHub",
        .submit = Sakura::TextInput::Submit::OnEdit,
        .onChange = [this](const std::string& value) {
            name = value;
        },
    });
    urlInput.update({
        .icon = ICON_LC_GLOBE,
        .value = url,
        .hint = "https://example.com/mcp",
        .submit = Sakura::TextInput::Submit::OnEdit,
        .onChange = [this](const std::string& value) {
            url = value;
        },
    });
    enabledToggle.update({
        .value = enabled,
        .onChange = [this](bool value) {
            enabled = value;
        },
    });
    serverGroup.update({
        .title = "Server",
        .description = "Where the server lives and what to call it.",
        .rows = {
            {
                .label = "Name",
                .description = "Display name, also used to label the server's tools.",
                .control = &nameInput,
            },
            {
                .label = "URL",
                .description = "Streamable HTTP endpoint of the server.",
                .control = &urlInput,
            },
            {
                .label = "Enabled",
                .description = "Connect to this server while the assistant is on.",
                .control = &enabledToggle,
            },
        },
    });

    accessTabs.update({
        .items = {{.icon = ICON_LC_LOG_IN, .label = SignInLabel}, {.icon = ICON_LC_KEY_ROUND, .label = TokenLabel}},
        .selected = usesToken ? 1u : 0u,
        .compact = true,
        .track = true,
        .onSelect = [this](U64 index) {
            usesToken = index == 1;
        },
    });
    tokenInput.update({
        .icon = ICON_LC_KEY_ROUND,
        .value = token,
        .hint = tokenHint(),
        .submit = Sakura::TextInput::Submit::OnEdit,
        .password = true,
        .onChange = [this](const std::string& value) {
            token = value;
        },
    });
    trustedToggle.update({
        .value = trusted,
        .onChange = [this](bool value) {
            trusted = value;
        },
    });

    std::vector<Sakura::SettingCard::Row> rows = {{
        .label = "Authentication",
        .description = usesToken ? "Send a fixed bearer token with every request."
                                 : "Sign in through the browser when the server asks for it. Servers without "
                                   "authentication connect directly.",
        .control = &accessTabs,
        .wide = true,
    }};
    if (usesToken) {
        rows.push_back({
            .label = "Token",
            .description = "Saved in the system keychain, never in the settings file.",
            .control = &tokenInput,
        });
    }
    rows.push_back({
        .label = "Trusted",
        .description = "Let the assistant call this server's tools without asking.",
        .control = &trustedToggle,
    });

    saveButton.update({
        .str = this->config.editMode ? "Save Server" : "Add Server",
        .size = {Sakura::Fill, 40.0f},
        .variant = Sakura::Button::Variant::Action,
        .disabled = !saveEnabled(),
        .rounding = Sakura::Rounding::Card,
        .onClick = [this]() {
            if (saveEnabled() && this->config.onSave) {
                this->config.onSave(build(), usesToken ? token : std::string{});
            }
        },
        .font = Sakura::Text::Font::SansBold,
    });
    accessGroup.update({
        .title = "Access",
        .description = "How CyberEther authenticates and whether the assistant may use the tools.",
        .warning = "Only trust servers you control or know. Their tools act with your account and can read what "
                   "the assistant sends them.",
        .rows = std::move(rows),
        .footer = &saveButton,
    });

    stack.update({
        .spacing = Sakura::Spacing::XSmall,
        .items = {
            {.child = &breadcrumb},
            {.child = &header},
            {.child = &serverGroup},
            {.child = &accessGroup},
        },
    });
}

Sakura::Component& IntelligenceConnectorView::content() {
    return stack;
}

void IntelligenceConnectorView::apply(const Settings::Intelligence::Connector& connector) {
    name = connector.name;
    url = connector.url;
    token.clear();
    usesToken = connector.token;
    enabled = connector.enabled;
    trusted = connector.trusted;
}

Settings::Intelligence::Connector IntelligenceConnectorView::build() const {
    auto connector = config.editMode ? config.editConnector : Settings::Intelligence::Connector{};
    connector.name = name;
    connector.url = url;
    connector.token = usesToken;
    connector.enabled = enabled;
    connector.trusted = trusted;
    return connector;
}

bool IntelligenceConnectorView::nameTaken() const {
    if (config.editMode && name == config.editConnector.name) {
        return false;
    }
    return std::find(config.existingNames.begin(), config.existingNames.end(), name) != config.existingNames.end();
}

bool IntelligenceConnectorView::tokenNeeded() const {
    const auto& previous = config.editConnector;
    const bool stored = config.editMode && previous.token && previous.url == url;
    return usesToken && token.empty() && !stored;
}

bool IntelligenceConnectorView::saveEnabled() const {
    return config.isValid && config.isValid(build()) && !nameTaken() && !tokenNeeded();
}

std::string IntelligenceConnectorView::tokenHint() const {
    if (config.editMode && config.editConnector.token && config.editConnector.url == url) {
        return "Stored in the keychain. Type to replace.";
    }
    return "Bearer token";
}

}  // namespace Jetstream
