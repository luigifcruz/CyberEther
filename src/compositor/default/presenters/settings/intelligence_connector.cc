#include "intelligence_connector.hh"

namespace Jetstream {

IntelligenceConnectorPresenter::IntelligenceConnectorPresenter(const PresenterContext& context) : context(context) {}

IntelligenceConnectorView::Config IntelligenceConnectorPresenter::build() const {
    const auto enqueue = context.callbacks.enqueueMail;
    const auto& connectors = context.state.agent.connectors;

    IntelligenceConnectorView::Config config;
    config.session = connectors.editSession;
    config.editMode = connectors.editTarget.has_value();
    if (config.editMode) {
        config.editConnector = connectors.editTarget.value();
    }
    for (const auto& connector : context.state.agent.settings.connectors) {
        config.existingNames.push_back(connector.name);
    }
    config.isValid = AgentConnectors::Valid;

    std::optional<std::string> replaceName;
    if (config.editMode) {
        replaceName = connectors.editTarget->name;
    }
    config.onSave = [enqueue, replaceName](const Settings::Intelligence::Connector& connector,
                                           const std::string& token) {
        enqueue(MailSaveAgentConnector{
            .value = connector,
            .replaceName = replaceName,
            .token = token,
        });
    };

    return config;
}

}  // namespace Jetstream
