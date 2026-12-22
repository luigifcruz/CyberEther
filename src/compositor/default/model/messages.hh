#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_MESSAGES_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_MESSAGES_HH

#include "meta.hh"
#include "tagged_box.hh"
#include "ui.hh"

#include "jetstream/instance_remote.hh"
#include "jetstream/module_surface.hh"
#include "jetstream/parser.hh"
#include "jetstream/settings.hh"
#include "jetstream/render/sakura/base.hh"
#include "jetstream/types.hh"

#include <algorithm>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace Jetstream {

struct MailSetAgentEnabled {
    bool value = true;
};

struct MailSetAgentChatVisible {
    bool value = false;
    bool focus = false;
};

struct MailSetAgentVoiceVisible {
    bool value = false;
};

struct MailStartAgentVoice {};

struct MailSetAgentVoiceMuted {
    bool value = false;
};

enum class AgentComposer : U8 {
    Dock,
    Welcome,
};

struct MailSubmitAgentChat {
    AgentComposer composer = AgentComposer::Dock;
    std::string text;
    bool reveal = false;
};

struct MailCancelAgentChat {};
struct MailClearAgentChat {};

struct MailWithdrawAgentChat {
    U64 key = 0;
};

struct MailResumeAgentChat {};

struct MailCancelAgentScheduledPrompt {
    U64 id = 0;
};

struct MailSelectAgentModel {
    std::string provider;
    std::string model;
};

struct MailSetAgentReasoningEffort {
    std::string provider;
    std::string model;
    std::string value;
};

struct MailOpenAgentModelPicker {};

struct MailSetAgentModelSearch {
    std::string value;
};

struct MailAddAgentModel {
    Settings::Intelligence::Model value;
};

struct MailRemoveAgentModel {
    Settings::Intelligence::Model value;
};

struct MailOpenAgentProviderEditor {
    std::optional<std::string> name;
};

struct MailSaveAgentProvider {
    Settings::Intelligence::Provider value;
    std::optional<std::string> replaceName;
    std::string apiKey;
};

struct MailRemoveAgentProvider {
    std::string name;
};

struct MailTestAgentProvider {
    Settings::Intelligence::Provider value;
    U64 revision = 0;
    std::string apiKey;
};

struct MailSignInAgentProvider {
    U64 revision = 0;
    Settings::Intelligence::Provider value;
    std::optional<std::string> replaceName;
};

struct MailCancelAgentProviderSignIn {};

struct MailSetAgentVoiceBackend {
    Settings::Intelligence::Model value;
};

struct MailSetAgentVoiceModel {
    std::string value;
};

struct MailSetAgentVoiceName {
    std::string value;
};

struct MailSetAgentMcp {
    Settings::Intelligence::Mcp value;
};

struct MailOpenAgentConnectorEditor {
    std::optional<std::string> name;
};

struct MailSaveAgentConnector {
    Settings::Intelligence::Connector value;
    std::optional<std::string> replaceName;
    std::string token;
};

struct MailRemoveAgentConnector {
    std::string name;
};

struct MailSignInAgentConnector {
    std::string name;
};

struct MailCancelAgentConnectorSignIn {
    std::string name;
};

struct MailSignOutAgentConnector {
    std::string name;
};

struct MailNewFlowgraph {};

struct MailOpenStartTab {};

struct MailCloseStartTab {};

struct MailFocusStartTab {};

struct MailSetWelcomeSection {
    WelcomeSection section = WelcomeSection::All;
};

struct MailSetWelcomeSidebar {
    bool open = true;
};

struct MailSetWelcomeQuery {
    std::string query;
};

struct MailSetWelcomeCategory {
    std::string category;
};

struct MailSetWelcomePage {
    U64 page = 0;
};

struct MailOpenSettings {
    SettingsSection section = SettingsSection::General;
};

struct MailCloseSettings {};

struct MailFocusSettings {};

struct MailOpenDocs {
    std::string page;
    std::string anchor;
};

struct MailCloseDocs {};

struct MailSetDocsQuery {
    std::string query;
};

struct MailFocusDocs {};

struct MailOpenFlowgraph {};

struct MailCloseFlowgraph {
    std::string flowgraph;
    bool force = false;
};

struct MailCancelCloseFlowgraph {};

struct MailSaveFlowgraph {
    std::string flowgraph;
    std::string path;
    bool pick = false;
};

struct MailOpenFlowgraphPath {
    std::string path;
    Sakura::Callback<void(Result, std::shared_ptr<Flowgraph>)> onComplete;
};

struct MailToggleFavoriteFlowgraph {
    std::string path;
};

struct MailForgetRecentFlowgraph {
    std::string path;
};

struct MailRememberFlowgraph {
    std::string path;
    std::string title;
};

struct MailDropFlowgraphFiles {
    std::vector<std::string> paths;
    std::optional<std::string> flowgraph;
    std::optional<Extent2D<F32>> gridPosition;
};

struct MailOpenFlowgraphBlob {
    std::vector<char> blob;
};

struct MailOpenFlowgraphExample {
    std::string key;
};

struct MailFocusFlowgraph {
    std::string flowgraph;
    bool reveal = false;
};

struct MailSetFlowgraphPaused {
    std::string flowgraph;
    bool paused = false;
};

struct MailApplyTheme {
    std::string themeKey;
};

struct MailOpenModal {
    ModalContent content;
    std::optional<std::string> flowgraph;
};

struct MailSetSettingsSection {
    SettingsSection section = SettingsSection::General;
};

struct MailSetIntelligencePage {
    IntelligencePage page = IntelligencePage::Overview;
};

struct MailSetRegistryPage {
    RegistryPage page = RegistryPage::Overview;
    std::string plugin;
};

struct MailInstallPlugin {
    std::string path;
};

struct MailRemovePlugin {
    std::string id;
};

struct MailReloadPlugin {
    std::string id;
};

struct MailReloadAllPlugins {};

struct MailInstallGalleryPlugins {
    std::vector<std::string> ids;
    bool reopen = false;
};

struct MailUpdateGalleryPlugins {
    std::vector<std::string> ids;
};

struct MailOpenPluginDetails {
    std::string id;
};

struct MailClosePluginDetails {};

struct MailCloseModal {};

struct MailNotify {
    Sakura::ToastType type;
    I32 durationMs = 0;
    std::string message;
};

struct MailNotifyResult {
    Result result;
    std::string message;
};

struct MailOpenUrl {
    std::string url;
    bool notifyResult = false;
};

struct MailOpenLink {
    std::string url;
};

struct MailRevealPath {
    std::string path;
};

struct MailCopyText {
    std::string label;
    std::string value;
};

struct MailQuit {};

struct MailSetBackgroundParticles {
    bool value = false;
};

struct MailSetMapsHighResolution {
    bool value = true;
};

struct MailClearMapsCache {};

struct MailSetMapsRendering {
    Render::Components::MapRenderingOptions value;
};

struct MailSetShowTips {
    bool value = false;
};

struct MailSetTouchpadScrollSpeed {
    F32 value = 1.0f;
};

struct MailSetFlowgraphEnvironmentVisible {
    std::string flowgraph;
    bool value = false;
};

struct MailSetFlowgraphEnvironmentSearch {
    std::string flowgraph;
    std::string value;
};

struct MailSetFlowgraphTimingSearch {
    std::string flowgraph;
    std::string value;
};

struct MailToggleFlowgraphTimingDetails {
    U64 session = 0;
    std::string id;
};

struct MailOpenTerminal {
    std::string flowgraph;
    std::optional<U64> split;
    bool stacked = false;
    bool tile = false;
};

struct MailCloseTerminal {
    U64 terminal = 0;
};

struct MailCloseTerminalTab {
    U64 tab = 0;
};

struct MailFocusTerminalTab {
    U64 tab = 0;
};

struct MailSetTerminalTabLayout {
    U64 tab = 0;
    std::optional<TileMeta> tiles;
};

struct MailTerminalInput {
    struct Text {
        std::string value;
        std::optional<KeyModifiers> modifiers;
    };

    struct Paste {
        std::string value;
    };

    struct DropFiles {
        std::vector<std::string> paths;
    };

    struct Scroll {
        I32 rows = 0;
        Extent2D<F32> position = {0.0f, 0.0f};
        KeyModifiers modifiers;
    };

    struct ScrollTo {
        U64 row = 0;
    };

    struct Focus {
        bool value = false;
    };

    struct Zoom {
        I32 step = 0;
    };

    struct OpenLink {
        std::string uri;
    };

    struct Search {
        std::optional<std::string> query;
    };

    struct SearchStep {
        bool older = true;
    };

    using Input = std::variant<Sakura::Terminal::Grid,
                               KeyEvent,
                               Text,
                               Paste,
                               DropFiles,
                               Scroll,
                               ScrollTo,
                               Sakura::Terminal::Selection,
                               MouseEvent,
                               Focus,
                               Zoom,
                               OpenLink,
                               Search,
                               SearchStep>;

    U64 terminal = 0;
    Input input;
};

struct MailSetGraphicsScale {
    F32 value = 1.0f;
};

struct MailSetGraphicsDevice {
    DeviceType value = DeviceType::None;
};

struct MailSetGraphicsGpu {
    Settings::Gpu value;
};

struct MailSetDebugTimingEnabled {
    bool value = false;
};

struct MailSetDebugRenderStatsEnabled {
    bool value = false;
};

struct MailSetDebugLogLevel {
    int value = JST_LOG_DEBUG_DEFAULT_LEVEL;
};

struct MailCheckForUpdates {};

struct MailDownloadUpdate {};

struct MailApplyUpdate {};

struct MailSetRemoteBroker {
    Instance::Remote::Config::Broker value;
};

struct MailSetRemoteCodec {
    Instance::Remote::CodecType value = Instance::Remote::CodecType::H264;
};

struct MailSetRemoteFramerate {
    U32 value = 30;
};

struct MailSetRemoteEncoder {
    Instance::Remote::EncoderType value = Instance::Remote::EncoderType::Auto;
};

struct MailSetRemoteMatchViewer {
    bool value = true;
};

struct MailSetRemoteAudio {
    bool value = true;
};

struct MailSetRemoteAutoApprove {
    bool value = false;
};

struct MailSetRemoteToken {
    std::string value;
};

struct MailSetRemoteTransport {
    Instance::Remote::TransportType value = Instance::Remote::TransportType::Auto;
};

struct MailSetRemotePortRange {
    U16 minPort = 0;
    U16 maxPort = 0;
};

struct MailSetRemoteMediaAddress {
    std::string value;
};

struct MailSetPythonRuntimePath {
    std::string value;
};

struct MailSetRuntimeDependencyPolicy {
    std::string value;
};

struct MailSetPluginUpdatePolicy {
    std::string value;
};

struct MailOpenPythonEnvironmentCache {};

struct MailInstallPythonDependencies {
    U64 generation = 0;
};

struct MailDependencyConsoleInput {
    using Input = std::variant<Sakura::Terminal::Grid,
                               MailTerminalInput::Scroll,
                               MailTerminalInput::ScrollTo,
                               Sakura::Terminal::Selection>;

    Input input;
};

struct MailSaveFlowgraphPath {
    std::string flowgraph;
    std::string path;
};

struct MailBrowseConfigPath {
    std::string path;
    bool save = false;
    std::vector<std::string> extensions;
    Sakura::Callback<void(std::string)> onSelect;
};

struct MailFilePickerNavigate {
    U64 generation = 0;
    std::string path;
};

struct MailFilePickerSelect {
    U64 generation = 0;
    std::string path;
};

struct MailFilePickerSetFilename {
    U64 generation = 0;
    std::string value;
};

struct MailFilePickerConfirm {
    U64 generation = 0;
};

struct MailFilePickerCancel {
    U64 generation = 0;
};

struct MailRunBenchmark {};

struct MailResetBenchmark {};

struct MailSetBenchmarkModule {
    std::string moduleType;
};

struct MailSetFeedbackText {
    std::string value;
};

struct MailSetFeedbackDebugInfo {
    std::string value;
};

struct MailReportBlockProblem {
    std::string flowgraph;
    std::string block;
};

struct MailSubmitFeedback {};

struct MailOpenOnboarding {
    OnboardingPage page = OnboardingPage::WhatsNew;
};

struct MailDismissOnboarding {};

struct MailOpenCrashReport {
    std::vector<std::filesystem::path> reports;
    std::string preview;
};

struct MailSubmitCrashReport {};

struct MailDismissCrashReport {};

struct MailSetFlowgraphInfo {
    std::string flowgraph;
    std::optional<std::string> title;
    std::optional<std::string> summary;
    std::optional<std::string> author;
    std::optional<std::string> license;
    std::optional<std::string> description;
};

struct MailCreateBlock {
    std::string flowgraph;
    std::string moduleId;
    std::optional<Extent2D<F32>> gridPosition;
    DeviceType device;
    RuntimeType runtime;
    ProviderType provider;
};

struct MailRenameBlock {
    std::string flowgraph;
    std::string oldId;
    std::string newId;
};

struct MailOpenRenameBlock {
    std::string flowgraph;
    std::string blockId;
};

struct MailDeleteBlock {
    std::string flowgraph;
    std::vector<std::string> blockIds;
};

struct MailToggleBlockFrozen {
    std::string flowgraph;
    std::vector<std::string> blockIds;
};

struct MailReloadBlock {
    std::string flowgraph;
    std::string blockId;
};

struct MailChangeBlockDevice {
    std::string flowgraph;
    std::string blockId;
    DeviceType device;
    RuntimeType runtime;
    ProviderType provider;
};

struct MailConnectBlock {
    std::string flowgraph;
    std::string blockName;
    std::string inputPort;
    std::string sourceBlock;
    std::string sourcePort;
};

struct MailDisconnectBlock {
    std::string flowgraph;
    std::string blockName;
    std::string inputPort;
};

struct MailReconfigureBlock {
    std::string flowgraph;
    std::string blockId;
    Parser::Map config;
    bool silent = false;
    Sakura::Callback<void(Result)> onComplete;
};

struct MailInvokeBlockAction {
    std::string flowgraph;
    std::string blockId;
    std::string action;
    Parser::Map args;
    Sakura::Callback<void(Result)> onComplete;
};

struct MailSetConfigDraft {
    std::string flowgraph;
    std::string block;
    std::string field;
    std::string base;
    std::optional<std::string> text;
};

struct MailCopyBlock {
    std::string flowgraph;
    std::vector<std::string> blockIds;
    bool cut = false;
};

struct MailPasteBlock {
    std::string flowgraph;
    std::optional<Extent2D<F32>> gridPosition;
};

struct MailDuplicateBlock {
    std::string flowgraph;
    std::vector<std::string> blockIds;
};

struct MailSelectBlocks {
    std::string flowgraph;
    std::vector<std::string> blockIds;
    bool locate = false;
};

struct MailSetNodeMeta {
    std::string flowgraph;
    std::string block;
    NodeMeta meta;
    std::optional<NodeMeta> base;
};

struct MailUndoFlowgraph {
    std::string flowgraph;
};

struct MailRedoFlowgraph {
    std::string flowgraph;
};

struct MailRecordFlowgraphLayout {
    std::string flowgraph;
};

struct MailSetEditorMeta {
    std::string flowgraph;
    EditorMeta meta;
};

struct MailSetConfigCollapsed {
    std::string flowgraph;
    std::string block;
    bool collapsed = false;
};

struct MailSetMetricsCollapsed {
    std::string flowgraph;
    std::string block;
    bool collapsed = false;
};

struct MailSetConfigAdvanced {
    std::string flowgraph;
    std::string block;
    bool advanced = false;
};

struct MailSetConfigDetached {
    std::string flowgraph;
    std::string block;
    bool detached = false;
};

struct MailSetFlowgraphLayout {
    std::string flowgraph;
    std::optional<TileMeta> tiles;
    bool track = false;
};

struct MailRemoveLayoutBlock {
    std::string flowgraph;
    std::string block;
};

struct MailRenameLayoutBlock {
    std::string flowgraph;
    std::string oldId;
    std::string newId;
};

struct MailOpenDocumentation {
    std::string flowgraph;
    std::string block;
};

struct MailCloseDocumentation {
    std::string flowgraph;
};

struct MailCloseFlowgraphDescription {
    std::string flowgraph;
};

struct MailSetSurfaceDetached {
    std::string flowgraph;
    std::string block;
    std::string surface;
    bool detached = false;
};

struct MailSetSurfaceConfigCollapsed {
    std::string flowgraph;
    std::string block;
    std::string surface;
    bool collapsed = true;
};

struct MailStartRemote {
    Instance::Remote::Config config;
};

struct MailStopRemote {};

struct MailApproveRemoteClient {
    std::string sessionId;
};

struct MailRemoveRemoteClient {
    std::string sessionId;
};

struct MailSurfaceInput {
    std::shared_ptr<Module::Surface> surface;
    InputEvent event;
};

enum class SurfacePlacement {
    Attached,
    Detached,
};

struct SurfaceResizePayload {
    Extent2D<U64> logicalSize = {0, 0};
    Extent2D<U64> framebufferSize = {0, 0};
    F32 scale = 1.0f;
};

struct MailResizeSurface {
    std::shared_ptr<Module::Surface> surface;
    std::string flowgraph;
    std::string block;
    std::string metaKey;
    SurfacePlacement placement = SurfacePlacement::Attached;
    SurfaceResizePayload resize;
};

inline constexpr U64 MailInlineBytes = std::max({sizeof(MailSetNodeMeta),
                                                 sizeof(MailSurfaceInput),
                                                 sizeof(MailResizeSurface),
                                                 sizeof(MailTerminalInput)});

struct Mail final : TaggedBox<MailInlineBytes,
                          MailNewFlowgraph,
                          MailOpenStartTab,
                          MailCloseStartTab,
                          MailFocusStartTab,
                          MailSetWelcomeSection,
                          MailSetWelcomeSidebar,
                          MailSetWelcomeQuery,
                          MailSetWelcomeCategory,
                          MailSetWelcomePage,
                          MailOpenSettings,
                          MailCloseSettings,
                          MailFocusSettings,
                          MailOpenDocs,
                          MailCloseDocs,
                          MailSetDocsQuery,
                          MailFocusDocs,
                          MailOpenFlowgraph,
                          MailCreateBlock,
                          MailCloseFlowgraph,
                          MailCancelCloseFlowgraph,
                          MailSaveFlowgraph,
                          MailOpenFlowgraphPath,
                          MailToggleFavoriteFlowgraph,
                          MailForgetRecentFlowgraph,
                          MailRememberFlowgraph,
                          MailDropFlowgraphFiles,
                          MailOpenFlowgraphBlob,
                          MailOpenFlowgraphExample,
                          MailFocusFlowgraph,
                          MailSetFlowgraphPaused,
                          MailApplyTheme,
                          MailOpenModal,
                          MailSetSettingsSection,
                          MailSetRegistryPage,
                          MailSetIntelligencePage,
                          MailInstallPlugin,
                          MailRemovePlugin,
                          MailReloadPlugin,
                          MailReloadAllPlugins,
                          MailInstallGalleryPlugins,
                          MailUpdateGalleryPlugins,
                          MailOpenPluginDetails,
                          MailClosePluginDetails,
                          MailCloseModal,
                          MailNotify,
                          MailNotifyResult,
                          MailOpenUrl,
                          MailOpenLink,
                          MailCopyText,
                          MailRevealPath,
                          MailQuit,
                          MailSetBackgroundParticles,
                          MailSetShowTips,
                          MailSetTouchpadScrollSpeed,
                          MailSetMapsHighResolution,
                          MailSetMapsRendering,
                          MailClearMapsCache,
                          MailSetFlowgraphEnvironmentVisible,
                          MailSetFlowgraphEnvironmentSearch,
                          MailSetFlowgraphTimingSearch,
                          MailToggleFlowgraphTimingDetails,
                          MailOpenTerminal,
                          MailCloseTerminal,
                          MailCloseTerminalTab,
                          MailFocusTerminalTab,
                          MailSetTerminalTabLayout,
                          MailTerminalInput,
                          MailSetGraphicsScale,
                          MailSetGraphicsDevice,
                          MailSetGraphicsGpu,
                          MailSetAgentEnabled,
                          MailSetAgentChatVisible,
                          MailSetAgentVoiceVisible,
                          MailStartAgentVoice,
                          MailSetAgentVoiceMuted,
                          MailSubmitAgentChat,
                          MailCancelAgentChat,
                          MailClearAgentChat,
                          MailWithdrawAgentChat,
                          MailResumeAgentChat,
                          MailCancelAgentScheduledPrompt,
                          MailSelectAgentModel,
                          MailSetAgentReasoningEffort,
                          MailOpenAgentModelPicker,
                          MailSetAgentModelSearch,
                          MailAddAgentModel,
                          MailRemoveAgentModel,
                          MailOpenAgentProviderEditor,
                          MailSaveAgentProvider,
                          MailRemoveAgentProvider,
                          MailTestAgentProvider,
                          MailSignInAgentProvider,
                          MailCancelAgentProviderSignIn,
                          MailSetAgentVoiceBackend,
                          MailSetAgentVoiceModel,
                          MailSetAgentVoiceName,
                          MailSetAgentMcp,
                          MailOpenAgentConnectorEditor,
                          MailSaveAgentConnector,
                          MailRemoveAgentConnector,
                          MailSignInAgentConnector,
                          MailCancelAgentConnectorSignIn,
                          MailSignOutAgentConnector,
                          MailSetDebugTimingEnabled,
                          MailSetDebugRenderStatsEnabled,
                          MailSetDebugLogLevel,
                          MailCheckForUpdates,
                          MailDownloadUpdate,
                          MailApplyUpdate,
                          MailSetRemoteBroker,
                          MailSetRemoteCodec,
                          MailSetRemoteFramerate,
                          MailSetRemoteEncoder,
                          MailSetRemoteMatchViewer,
                          MailSetRemoteAudio,
                          MailSetRemoteAutoApprove,
                          MailSetRemoteToken,
                          MailSetRemoteTransport,
                          MailSetRemotePortRange,
                          MailSetRemoteMediaAddress,
                          MailSetPythonRuntimePath,
                          MailSetRuntimeDependencyPolicy,
                          MailSetPluginUpdatePolicy,
                          MailOpenPythonEnvironmentCache,
                          MailInstallPythonDependencies,
                          MailDependencyConsoleInput,
                          MailSaveFlowgraphPath,
                          MailBrowseConfigPath,
                          MailFilePickerNavigate,
                          MailFilePickerSelect,
                          MailFilePickerSetFilename,
                          MailFilePickerConfirm,
                          MailFilePickerCancel,
                          MailRunBenchmark,
                          MailResetBenchmark,
                          MailSetBenchmarkModule,
                          MailSetFeedbackText,
                          MailSetFeedbackDebugInfo,
                          MailReportBlockProblem,
                          MailSubmitFeedback,
                          MailOpenOnboarding,
                          MailDismissOnboarding,
                          MailOpenCrashReport,
                          MailSubmitCrashReport,
                          MailDismissCrashReport,
                          MailSetFlowgraphInfo,
                          MailOpenRenameBlock,
                          MailRenameBlock,
                          MailDeleteBlock,
                          MailToggleBlockFrozen,
                          MailReloadBlock,
                          MailChangeBlockDevice,
                          MailConnectBlock,
                          MailDisconnectBlock,
                          MailReconfigureBlock,
                          MailInvokeBlockAction,
                          MailSetConfigDraft,
                          MailCopyBlock,
                          MailPasteBlock,
                          MailDuplicateBlock,
                          MailSelectBlocks,
                          MailSetNodeMeta,
                          MailUndoFlowgraph,
                          MailRedoFlowgraph,
                          MailRecordFlowgraphLayout,
                          MailSetEditorMeta,
                          MailSetConfigCollapsed,
                          MailSetMetricsCollapsed,
                          MailSetConfigAdvanced,
                          MailSetConfigDetached,
                          MailSetFlowgraphLayout,
                          MailRemoveLayoutBlock,
                          MailRenameLayoutBlock,
                          MailOpenDocumentation,
                          MailCloseDocumentation,
                          MailCloseFlowgraphDescription,
                          MailSetSurfaceDetached,
                          MailSetSurfaceConfigCollapsed,
                          MailStartRemote,
                          MailStopRemote,
                          MailApproveRemoteClient,
                          MailRemoveRemoteClient,
                          MailSurfaceInput,
                          MailResizeSurface> {
    using Base = TaggedBox;
    using Base::Base;

    Mail() noexcept = default;
    Mail(const Mail& other);
    Mail(Mail&& other) noexcept;
    Mail& operator=(const Mail& other);
    Mail& operator=(Mail&& other) noexcept;
    ~Mail();
};

static_assert(Mail::IsInline<MailSetNodeMeta>);
static_assert(Mail::IsInline<MailSurfaceInput>);
static_assert(Mail::IsInline<MailResizeSurface>);
static_assert(Mail::IsInline<MailTerminalInput>);

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_MESSAGES_HH
