#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_STATE_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_STATE_HH

#include "jetstream/benchmark.hh"
#include "jetstream/block.hh"
#include "jetstream/flowgraph.hh"
#include "jetstream/flowgraph_view.hh"
#include "jetstream/home.hh"
#include "jetstream/instance.hh"
#include "jetstream/instance_remote.hh"
#include "jetstream/parser.hh"
#include "jetstream/plugin.hh"
#include "jetstream/registry.hh"
#include "jetstream/render/base/window.hh"
#include "jetstream/runtime_context_python.hh"
#include "jetstream/settings.hh"
#include "jetstream/viewport/adapters/generic.hh"

#include "plugin_gallery.hh"
#include "render/sakura/runtime.hh"
#include "runtime/python/dependencies/coordinator.hh"

#include "ui.hh"
#include "meta.hh"
#include "history.hh"
#include "file_picker.hh"
#include "surface_theme.hh"

#include "jetstream/agent/provider.hh"
#include "jetstream/agent/session.hh"
#include "jetstream/render/sakura/components/terminal.hh"
#include "jetstream/render/sakura/toast.hh"

#include <atomic>
#include <chrono>
#include <deque>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Jetstream {

struct DefaultCompositorState {
    struct AgentState {
        struct ModelListResult {
            std::vector<Settings::Intelligence::Model> models;
            std::string error;
            std::map<std::string, Agent::Provider::Error::Kind> health;
        };

        struct ProviderKeyResult {
            bool success = false;
            std::string message;
            std::string warning;
        };

        struct ProviderKeyTask {
            enum class Kind {
                Save,
                Remove,
            };

            bool running = false;
            Kind kind = Kind::Save;
            bool signedIn = false;
            U64 session = 0;
            Settings::Intelligence::Provider provider;
            std::string previousName;
            std::future<ProviderKeyResult> future;
        };

        struct SignInResult {
            bool success = false;
            std::string message;
            std::string record;
            std::string email;
        };

        struct SignInLink {
            std::mutex mutex;
            std::string url;
        };

        struct SignInState {
            bool running = false;
            U64 session = 0;
            U64 revision = 0;
            std::string record;
            std::string email;
            std::string message;
            std::optional<Settings::Intelligence::Provider> draft;
            std::optional<std::string> replaceName;
            std::future<SignInResult> future;
            std::shared_ptr<std::atomic<bool>> cancel;
            std::shared_ptr<SignInLink> link;
        };

        struct ProvidersState {
            std::map<std::string, Agent::Provider::Error::Kind> health;
            std::optional<Settings::Intelligence::Provider> editTarget;
            U64 editSession = 0;
            ProviderKeyTask keyTask;
            SignInState signIn;
        };

        struct CatalogState {
            std::vector<Settings::Intelligence::Model> models;
            std::string search;
            bool loading = false;
            bool refreshPending = false;
            bool contextLengthsChecked = false;
            std::string error;
            std::future<ModelListResult> future;
            std::shared_ptr<std::atomic<bool>> cancel;
        };

        struct ProviderTestState {
            bool running = false;
            bool completed = false;
            bool success = false;
            U64 revision = 0;
            std::string message;
            std::future<std::pair<bool, std::string>> future;
            std::shared_ptr<std::atomic<bool>> cancel;
        };

        struct Conversation {
            U64 generation = 0;
            bool streaming = false;
            U64 contextTokens = 0;
            std::vector<std::shared_ptr<const Agent::Session::Entry>> messages;
            std::vector<Agent::Session::Pending> pending;
        };

        struct ChatState {
            Conversation conversation;
            U64 dockAccepted = 0;
            U64 welcomeAccepted = 0;
        };

        struct ScheduledPrompt {
            U64 id = 0;
            std::string prompt;
            std::chrono::steady_clock::time_point due;
            U64 repeatSeconds = 0;
            U64 runs = 0;
        };

        struct ScheduleState {
            std::vector<ScheduledPrompt> prompts;
            U64 nextId = 1;
        };

        struct VoiceState {
            Agent::Session::Phase phase = Agent::Session::Phase::Idle;
            F32 input = 0.0f;
            F32 output = 0.0f;
            bool muted = false;
        };

        struct UiState {
            bool visible = false;
            bool unread = false;
            bool voiceVisible = false;
            bool settingsShown = false;
            U64 chatFocusRequests = 0;
        };

        struct McpState {
            std::string url;
            std::string error;
        };

        struct ConnectorStatus {
            enum class Phase {
                Off,
                Connecting,
                Authorizing,
                SignIn,
                Ready,
                Failed,
            };

            Phase phase = Phase::Off;
            U64 tools = 0;
            bool signedIn = false;
            std::string message;

            bool operator==(const ConnectorStatus&) const = default;
        };

        struct ConnectorsState {
            U64 revision = 0;
            std::map<std::string, ConnectorStatus> status;
            std::vector<Agent::Provider::Function> tools;
            std::optional<Settings::Intelligence::Connector> editTarget;
            U64 editSession = 0;
        };

        Settings::Intelligence settings;
        bool captureSupported = false;
        ProvidersState providers;
        CatalogState catalog;
        ProviderTestState providerTest;
        ChatState chat;
        ScheduleState schedule;
        VoiceState voice;
        UiState ui;
        McpState mcp;
        ConnectorsState connectors;
    };

    struct SystemState {
        std::shared_ptr<Instance> instance;
        std::shared_ptr<Render::Window> render;
        std::shared_ptr<Viewport::Generic> viewport;
    };

    struct SakuraState {
        Sakura::Runtime runtime;
        std::string themeKey = "Dark";
        Sakura::Palette colorMap;

        bool dark() const;
    };

    struct InterfaceState {
        static constexpr U64 MaxRecentFlowgraphs = 5;

        bool filePending = false;
        bool backgroundParticles = true;
        bool showTips = true;
        F32 touchpadScrollSpeed = Settings::Interface::DefaultTouchpadScrollSpeed;
        std::vector<Settings::Interface::FlowgraphEntry> recentFlowgraphs;
        std::vector<Settings::Interface::FlowgraphEntry> favoriteFlowgraphs;

        std::optional<std::string> focusedFlowgraph;
        std::optional<std::string> pendingFocusedFlowgraph;
        std::optional<std::string> requestedFlowgraph;
        U64 flowgraphRequests = 0;
        std::optional<std::string> closingFlowgraph;
        bool quitting = false;
        std::unordered_set<std::string> discardedFlowgraphs;
        std::optional<WorkspaceTab> focusedTab;
        bool tabNavigationPending = false;
        bool startTab = false;
        U64 startTabBaseline = 0;
        U64 startTabRequests = 0;
        WelcomeSection welcomeSection = WelcomeSection::All;
        bool welcomeSidebarOpen = true;
        std::string welcomeQuery;
        std::string welcomeCategory;
        U64 welcomePage = 0;
        bool settingsTab = false;
        U64 settingsTabRequests = 0;
        bool docsTab = false;
        U64 docsTabRequests = 0;
        std::string docsPage;
        std::string docsAnchor;
        U64 docsNavigations = 0;
        std::string docsQuery;
    };

    struct GraphicsState {
        std::optional<DeviceType> device;
        Settings::Gpu gpu;
        F32 scale = 1.0f;
    };

    struct SettingsState {
        SettingsSection section = SettingsSection::General;
        RegistryPage registryPage = RegistryPage::Overview;
        std::string registryPlugin;
        IntelligencePage intelligencePage = IntelligencePage::Overview;
    };

    struct RuntimeState {
        std::string pythonPath;
        std::string dependencyPolicy = "prompt";
        std::vector<PythonRuntimeContext::Candidate> pythonCandidates;
        PythonRuntimeContext::Validation pythonValidation;
        PythonRuntimeContext::Validation initialPythonValidation;
        PythonDependencyRequest dependencyRequest;
        U64 dependencyGeneration = 0;
        Sakura::Terminal::Screen dependencyConsole;
        U64 dependencyConsoleRevision = 0;
    };

    struct ModalState {
        std::optional<ModalContent> content;
        std::optional<std::string> flowgraph;
        std::optional<std::string> renameBlockOldName;
        std::optional<PythonDependencyRequest> dependencyRequest;
        OnboardingPage onboardingPage = OnboardingPage::WhatsNew;
    };

    struct DebugState {
        int logLevel = JST_LOG_DEBUG_DEFAULT_LEVEL;
        bool timingEnabled = false;
        bool renderStatsEnabled = false;
    };

    struct UpdateState {
        bool supported = false;
        bool upToDate = false;
        bool failed = false;
        bool checking = false;
        bool available = false;
        bool downloading = false;
        bool ready = false;
        bool applying = false;
        F32 progress = 0.0f;
        std::string version;
        std::string releaseNotes;
        std::string message;
    };

    struct FlowgraphState {
        struct Timing {
            struct Sample {
                F64 elapsedMs = 0.0;
                U64 workCycles = 0;
                Runtime::Timing::Totals totals;
                std::unordered_map<U64, Runtime::Timing::Totals> groups;
                std::vector<Runtime::Timing::Link> links;
                std::vector<Runtime::Timing::Activity> activity;
            };

            std::string flowgraph;
            Runtime::Timing snapshot;
            std::chrono::steady_clock::time_point sampled;
            std::deque<Sample> history;
            Sample baseline;
            std::unordered_set<std::string> expanded;
            std::string search;
        };

        struct BlockSnapshot {
            std::string name;
            Flowgraph::View::BlockData data;
        };

        struct Documentation {
            std::string block;
            std::string title;
            std::string markdown;
        };

        struct Selection {
            U64 requests = 0;
            std::vector<std::string> blocks;
            bool locate = false;
        };

        struct ConfigDraft {
            std::string flowgraph;
            std::string block;
            std::string field;
            std::string base;
            std::string text;
        };

        static std::string FieldKey(const std::string& flowgraphId,
                                    const std::string& blockName,
                                    const std::string& fieldName);

        std::unordered_map<std::string, std::shared_ptr<Flowgraph>> items;
        std::unordered_map<std::string, TileMeta> layouts;
        std::unordered_map<std::string, FlowgraphHistory> history;
        std::unordered_set<std::string> restoredLayouts;
        std::unordered_map<std::string, std::vector<BlockSnapshot>> blocks;
        std::unordered_map<std::string, std::string> liveMarkdown;
        std::unordered_map<std::string, ConfigDraft> configDrafts;
        std::unordered_map<std::string, Documentation> documentation;
        std::unordered_map<std::string, std::string> environment;
        Timing timing;
        std::unordered_set<std::string> closedDescriptions;
        std::unordered_map<std::string, Selection> selections;
        SurfaceTracks surfaces;
    };

    struct TerminalState {
        struct Item {
            struct Placement {
                std::string anchor;
                bool stacked = false;
            };

            std::string title;
            std::string directory;
            std::optional<std::string> flowgraph;
            std::optional<U64> tab;
            std::optional<Placement> placement;
            Sakura::Terminal::Screen screen;
            U64 revision = 0;
            U64 focusRequests = 0;
            U64 focusedAt = 0;
            I32 zoom = 0;
            std::optional<std::string> search;
        };

        std::map<U64, Item> items;
        std::map<U64, TileMeta> tabs;
        U64 next = 1;
        U64 nextTab = 1;
        U64 focusSerial = 0;
        std::optional<U64> focused;
        std::optional<U64> requested;
        U64 requests = 0;
    };

    struct BenchmarkState {
        bool running = false;
        F32 progress = 0.0f;
        std::string selectedModule;
        Benchmark::ResultMapType results;
        std::future<void> future;
        std::stringstream output;
    };

    struct MapsState {
        struct CacheResult {
            bool available = false;
            bool cleared = false;
            U64 bytes = 0;
        };

        bool highResolution = true;
        Render::Components::MapRenderingOptions rendering;
        bool measured = false;
        bool clearing = false;
        bool cacheAvailable = false;
        std::optional<U64> cacheBytes;
        std::future<CacheResult> task;
    };

    struct RemoteState {
        Instance::Remote::Config config;

        bool supported = false;
        bool started = false;
        U64 clientCount = 0;
        std::string inviteUrl;
        std::vector<Instance::Remote::ClientInfo> clients;
        std::vector<std::string> waitlist;
        Instance::Remote::Stats stats;
    };

    struct RegistryState {
        struct BlockEntry {
            std::string type;
            std::string domain;
            std::string title;
            std::string summary;
        };

        struct GalleryFetch {
            struct Fetched {
                std::vector<Home::Gallery::Flowgraph> flowgraphs;
                bool complete = true;
            };

            std::future<std::optional<Fetched>> future;
            std::shared_ptr<std::atomic<bool>> cancel;
            std::chrono::steady_clock::time_point started;
            std::chrono::steady_clock::time_point next;
            bool cached = false;
            bool loading = false;
            bool attempted = false;
            bool failed = false;
        };

        struct Request {
            std::string key;
            bool refreshed = false;
        };

        bool stale = true;
        U64 revision = 0;
        std::vector<BlockEntry> blocks;
        std::vector<Home::Gallery::Section> sections;
        GalleryFetch fetch;
        std::vector<Request> requests;
        std::vector<Plugin::Info> plugins;

        const Home::Gallery::Flowgraph* flowgraph(const std::string& key) const;
    };

    struct FilePickerState {
        bool active = false;
        bool overwritePending = false;
        U64 generation = 0;
        FilePickerMode mode = FilePickerMode::Open;
        std::string root;
        std::string directory;
        std::string selectedPath;
        std::string filename;
        std::string error;
        std::vector<std::string> extensions;
        std::vector<FilePickerEntry> entries;
    };

    struct FeedbackState {
        enum class Status {
            Idle,
            Submitting,
        };

        Status status = Status::Idle;
        std::string text;
        std::string debugInfo;
        bool blockReport = false;
        U64 session = 0;
    };

    struct CrashReportState {
        std::vector<std::filesystem::path> reports;
        std::string preview;
        bool submitting = false;
    };

    struct PluginState {
        struct Catalog {
            std::vector<Plugin::Gallery::Entry> entries;
            std::future<std::optional<std::vector<Plugin::Gallery::Entry>>> future;
            std::chrono::steady_clock::time_point next;
            bool loading = false;
            bool failed = false;
        };

        struct Task {
            struct Outcome {
                Result result = Result::SUCCESS;
                std::vector<std::string> ids;
                std::string error;
            };

            std::future<Outcome> future;
            std::vector<std::string> ids;
            std::string path;
            std::vector<char> blob;
            bool loading = false;
        };

        Catalog catalog;
        Catalog updates;
        Task install;
        Task update;
        std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
        std::string updatePolicy = "prompt";
        bool checked = false;
        bool prompt = false;
        std::vector<std::string> missing;
        std::string path;
        std::vector<char> blob;
        std::string details;
    };

    SystemState system;
    SakuraState sakura;
    InterfaceState interface;
    GraphicsState graphics;
    SettingsState settings;
    AgentState agent;
    RuntimeState runtime;
    ModalState modal;
    DebugState debug;
    UpdateState update;
    FlowgraphState flowgraph;
    TerminalState terminal;
    BenchmarkState benchmark;
    RemoteState remote;
    RegistryState registry;
    MapsState maps;
    FilePickerState filePicker;
    FeedbackState feedback;
    CrashReportState crashReport;
    PluginState plugins;

    std::vector<Plugin::Gallery::Entry> pluginUpdates() const;
    bool startTabShown() const;
    bool tabShown(WorkspaceTab tab) const;
    bool tabActive(WorkspaceTab tab) const;
    bool startTabActive() const;
    bool settingsTabActive() const;
    bool docsTabActive() const;
    bool agentChatShown() const;
    std::optional<std::string> activeFlowgraph() const;
    bool flowgraphUnsaved(const std::string& id) const;
    bool flowgraphMayLoseChanges(const std::string& id) const;
    bool tabsHidden() const;
    U64 workspaceTabs() const;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_STATE_HH
