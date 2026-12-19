#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_SETTINGS_INTELLIGENCE_CONNECTOR_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_SETTINGS_INTELLIGENCE_CONNECTOR_HH

#include "components/settings_breadcrumb.hh"
#include "../components/section_group.hh"
#include "components/settings_header.hh"

#include "jetstream/render/sakura/base.hh"
#include "jetstream/render/tools/icons_lucide.hh"
#include "jetstream/settings.hh"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace Jetstream {

struct IntelligenceConnectorView {
    static constexpr const char* SignInLabel = "Sign In";
    static constexpr const char* TokenLabel = "Token";

    struct Config {
        U64 session = 0;
        bool editMode = false;
        Settings::Intelligence::Connector editConnector;
        std::vector<std::string> existingNames;
        Sakura::Callback<bool(const Settings::Intelligence::Connector&)> isValid;
        Sakura::Callback<void(const Settings::Intelligence::Connector&, const std::string&)> onSave;
        Sakura::Callback<void()> onBack;
    };

    void update(Config config);
    Sakura::Component& content();

 private:
    void apply(const Settings::Intelligence::Connector& connector);
    Settings::Intelligence::Connector build() const;
    bool nameTaken() const;
    bool tokenNeeded() const;
    bool saveEnabled() const;
    std::string tokenHint() const;

    Config config;
    std::optional<U64> lastSession;
    std::string name;
    std::string url;
    std::string token;
    bool usesToken = false;
    bool enabled = true;
    bool trusted = false;
    SettingsBreadcrumb breadcrumb;
    SettingsHeader header;
    Sakura::PillInput nameInput;
    Sakura::PillInput urlInput;
    Sakura::Toggle enabledToggle;
    SectionGroup serverGroup;
    Sakura::PillTabs accessTabs;
    Sakura::PillInput tokenInput;
    Sakura::Toggle trustedToggle;
    Sakura::Button saveButton;
    SectionGroup accessGroup;
    Sakura::Stack stack;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_SETTINGS_INTELLIGENCE_CONNECTOR_HH
