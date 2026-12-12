#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_MODAL_DEPENDENCIES_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_MODAL_DEPENDENCIES_HH

#include "../components/callout.hh"
#include "jetstream/render/sakura/base.hh"
#include "jetstream/render/tools/icons_lucide.hh"

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Jetstream {

struct DependencyReviewView {
    static constexpr F32 Width = 760.0f;
    static constexpr F32 ButtonHeight = 34.0f;
    static constexpr F32 RequesterWidth = 190.0f;
    static constexpr F32 ContentHeight = 260.0f;
    static constexpr F32 ConsoleInset = 6.0f;
    static constexpr F32 ConsolePadding = 8.0f;
    static constexpr F32 ConsoleBorder = 1.5f;
    static constexpr F32 ConsoleShadowSoftness = 4.0f;
    static constexpr F32 ConsoleShadowDrop = 1.0f;
    static constexpr const char* ConsoleFill = "pill_field_bg";

    enum class State {
        Review,      // Waiting for the user's decision.
        Denied,      // Installation is disabled by policy.
        Installing,  // Installation is in progress.
        Installed,   // The shared environment is ready.
        Failed,      // Installation failed.
    };

    struct DependencyEntry {
        std::string requirement;
        std::string requestedBy;
    };

    struct Config {
        std::vector<DependencyEntry> dependencies;
        State state = State::Review;
        bool stale = false;
        bool approved = false;
        bool installEnabled = false;
        std::string output;
        std::string message;
        std::optional<Sakura::Terminal::Config> terminal;
        Sakura::Callback<void()> onInstall;
        Sakura::Callback<void()> onClose;
    };

    void update(Config config);
    Sakura::Component& component();

 private:
    bool showConsole() const;
    bool showTable() const;
    bool showAction() const;
    U64 packageCount() const;
    std::string packageNoun() const;
    std::string pronoun() const;
    std::string descriptionText() const;
    std::string consoleText() const;
    std::string closeLabel() const;
    std::string actionLabel() const;

    Config config;
    Sakura::Text icon;
    Sakura::Text title;
    Sakura::Stack titleRow;
    Sakura::Text description;
    Sakura::Stack header;
    Sakura::Table table;
    Callout staleCallout;
    Sakura::LogView console;
    Sakura::Terminal terminal;
    Sakura::Div consoleCard;
    Sakura::Spacer footerSpacer;
    Sakura::PillButton close;
    Sakura::PillButton action;
    Sakura::Stack footer;
    Sakura::Stack stack;
    Sakura::Panel panel;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_MODAL_DEPENDENCIES_HH
