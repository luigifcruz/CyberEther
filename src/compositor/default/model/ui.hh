#pragma once

#include <jetstream/types.hh>

namespace Jetstream {

enum class ModalContent : I32 {
    About = 0,
    FlowgraphInfo,
    RenameBlock,
    Benchmark,
    Dependencies,
    Feedback,
    RemoteQr,
    DocsSearch,
    Onboarding,
    CrashReport,
    MissingPlugins,
    PluginUpdates,
    PlanNotice,
};

enum class OnboardingPage : I32 {
    Welcome = 0,
    WhatsNew,
};


enum class RegistryPage : I32 {
    Overview = 0,
    AddPlugin,
    Plugin,
};

enum class IntelligencePage : I32 {
    Overview = 0,
    Provider,
    AddModel,
    Connector,
};

enum class WelcomeSection : I32 {
    All = 0,
    Flowgraphs,
    Plugins,
};

enum class WorkspaceTab : I32 {
    Start = 0,
    Settings,
    Docs,
};

enum class SettingsSection : I32 {
    General = 0,
    Remote,
    Maps,
    Runtime,
    Registry,
    Intelligence,
    Developer,
    About,
    Legal,
};

}  // namespace Jetstream
