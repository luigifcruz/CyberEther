#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_SETTINGS_LEGAL_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_SETTINGS_LEGAL_HH

#include "../components/compact_button.hh"
#include "../components/section_group.hh"
#include "components/settings_header.hh"

#include "jetstream/render/sakura/base.hh"
#include "jetstream/render/tools/icons_lucide.hh"

#include <utility>

namespace Jetstream {

struct LegalSettingsView {
    struct Config {
        Sakura::Callback<void()> onViewFullLicenses;
    };

    void update(Config config);
    Sakura::Component& content();

 private:
    Config config;
    SettingsHeader header;
    SectionGroup licenseGroup;
    CompactButton fullLicensesButton;
    SectionGroup thirdPartyGroup;
    Sakura::Stack stack;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_SETTINGS_LEGAL_HH
