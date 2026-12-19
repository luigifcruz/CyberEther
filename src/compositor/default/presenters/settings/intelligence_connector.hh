#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_SETTINGS_INTELLIGENCE_CONNECTOR_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_SETTINGS_INTELLIGENCE_CONNECTOR_HH

#include "../context.hh"
#include "../../support/agent/connectors.hh"
#include "../../model/messages.hh"
#include "../../views/settings/intelligence_connector.hh"

#include <optional>
#include <string>

namespace Jetstream {

struct IntelligenceConnectorPresenter {
    const PresenterContext& context;

    explicit IntelligenceConnectorPresenter(const PresenterContext& context);
    IntelligenceConnectorView::Config build() const;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_SETTINGS_INTELLIGENCE_CONNECTOR_HH
