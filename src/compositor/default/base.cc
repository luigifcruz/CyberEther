#include "base.hh"

#include "render/sakura/runtime.hh"

#include "jetstream/render/sakura/clipboard.hh"
#include "jetstream/render/sakura/toast.hh"

#include "actions/base.hh"
#include "presenters/base.hh"
#include "render/sakura/themes.hh"

#include "jetstream/config.hh"
#include "jetstream/platform.hh"
#include "jetstream/logger.hh"
#include "jetstream/instance_remote.hh"
#include "jetstream/settings.hh"

#include <chrono>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace Jetstream {

DefaultCompositor::DefaultCompositor() :
    callbacks{
        .enqueueMail = [this](Mail&& mail) {
            enqueue(std::move(mail));
        },
        .enqueueCommand = [this](Sakura::Callback<Result()> fn, bool silent) {
            Compositor::Impl::enqueue(std::move(fn).release(), silent);
        },
        .enqueueCommandWithCompletion = [this](Sakura::Callback<Result()> fn, bool silent,
                                               Sakura::Callback<void(Result)> onComplete) {
            Compositor::Impl::enqueue(std::move(fn).release(), silent, std::move(onComplete).release());
        },
        .enqueueFlowgraphEdit = [this](FlowgraphEdit edit) {
            actions.enqueueFlowgraphEdit(std::move(edit));
        },
        .notify = [](Sakura::ToastType type, I32 durationMs, const std::string& message) {
            Sakura::PushToast(type, durationMs, message);
        },
        .notifyResult = [](Result result, const std::string& message) {
            Sakura::PushToastResult(result, message);
        },
        .setClipboardText = [this](const std::string& value) {
            Sakura::SetClipboardText(state.system.render.get(), value);
        },
        .getClipboardText = [this]() {
            return Sakura::GetClipboardText(state.system.render.get());
        },
        .requestFile = [this](FilePickerRequest request) {
            return actions.requestFile(std::move(request));
        },
        .layout = [this](const std::string& flowgraph, Agent::Tools::Layout layout) {
            agent.executor().layout(flowgraph, std::move(layout));
        },
        .checkForUpdates = [this]() {
            updater.check();
        },
        .downloadUpdate = [this]() {
            updater.download();
        },
        .applyUpdate = [this]() {
            return updater.apply();
        },
        .submitFeedback = [this](const std::string& text) {
            feedback.submit(text);
        },
        .submitCrashReports = [this](const std::vector<std::filesystem::path>& reports) {
            crashReport.submit(reports);
        },
    },
    agent(state, callbacks),
    actions(state, callbacks, agent),
    presenters(state, callbacks) {}

DefaultCompositor::~DefaultCompositor() {
    if (viewport && previousIntegratedTitlebar.has_value()) {
        viewport->setIntegratedTitlebar(*previousIntegratedTitlebar);
    }
    if (viewport) {
        viewport->setInterceptClose(false);
    }
}

Result DefaultCompositor::create() {
    JST_INFO("[COMPOSITOR_IMPL_DEFAULT] Creating compositor.");

    // Bind compositor-owned runtime services.

    state.system.instance = instance;
    state.system.render = render;
    state.system.viewport = viewport;

    // Load persisted application settings.

    Settings settings;
    JST_CHECK(Settings::Get(settings));

    // Restore Sakura theme state.

    state.sakura.themeKey = Sakura::ResolveThemeKey(settings.interface.themeKey);
    state.sakura.colorMap = Sakura::Themes.at(state.sakura.themeKey);
    if (render) {
        render->setDarkAppearance(state.sakura.dark());
    }

    // Restore graphics preferences.

    state.graphics.device = settings.graphics.device;
    state.graphics.gpu = settings.graphics.gpu;
    state.graphics.scale = settings.graphics.scale;

    // Restore interface preferences.

    state.interface.backgroundParticles = settings.interface.backgroundParticles;
    state.interface.showTips = settings.interface.showTips;
    state.interface.touchpadScrollSpeed = settings.interface.touchpadScrollSpeed;
    if (render) {
        render->setTouchpadScrollSpeed(state.interface.touchpadScrollSpeed);
    }
    state.interface.recentFlowgraphs = settings.interface.recentFlowgraphs;
    state.interface.favoriteFlowgraphs = settings.interface.favoriteFlowgraphs;
    if (!viewport || viewport->id() != "headless") {
        if (auto onboarding = OnboardingActions::Detect(settings.interface, JETSTREAM_VERSION_STR)) {
            enqueue(std::move(*onboarding));
        }
    }

    // Restore map preferences.

    state.maps.highResolution = settings.maps.highResolution;
    state.maps.rendering = settings.maps.rendering;
    Render::Components::GeoMapTiles::SetEnabled(settings.maps.highResolution);
    Render::Components::GeoMap::SetRenderingOptions(settings.maps.rendering);

    // Restore intelligence preferences.

    state.agent.captureSupported = render && render->supportsCapture();

    state.agent.settings = settings.intelligence;
#ifdef JST_OS_BROWSER
    state.agent.settings.enabled = false;
#endif

    // Restore debug preferences.

    state.debug.logLevel = settings.developer.logLevel;
    state.debug.timingEnabled = settings.developer.timingEnabled;
    state.debug.renderStatsEnabled = settings.developer.renderStatsEnabled;
    JST_LOG_SET_DEBUG_LEVEL(state.debug.logLevel);

    // Restore remote streaming preferences.

    state.remote.config.broker.address = settings.remote.broker.address;
    state.remote.config.broker.publicUrl = settings.remote.broker.publicUrl;
    state.remote.config.broker.certificate = settings.remote.broker.certificate;
    state.remote.config.broker.key = settings.remote.broker.key;
    if (settings.remote.broker.port <= 65535) {
        state.remote.config.broker.port = static_cast<U16>(settings.remote.broker.port);
    } else {
        JST_WARN("[COMPOSITOR_IMPL_DEFAULT] Invalid saved broker port {}. Using default.",
                 settings.remote.broker.port);
    }
    state.remote.config.access.autoApprove = settings.remote.access.autoApprove;
    if (settings.remote.access.token.empty() || IsRemoteTokenValid(settings.remote.access.token)) {
        state.remote.config.access.token = settings.remote.access.token;
    } else {
        JST_WARN("[COMPOSITOR_IMPL_DEFAULT] Invalid saved remote access token. Using a random token.");
    }
    state.remote.config.video.framerate = static_cast<U32>(settings.remote.video.framerate);
    state.remote.config.video.matchViewer = settings.remote.video.matchViewer;
    state.remote.config.audio.enabled = settings.remote.audio.enabled;

    // Restore runtime preferences.

    SetPythonDependencyTerminal(TerminalSession::Supported());
    state.runtime.pythonPath = settings.runtime.python.path;
    state.runtime.dependencyPolicy = settings.runtime.dependencyPolicy;
    if (state.runtime.dependencyPolicy != "prompt" &&
        state.runtime.dependencyPolicy != "allow" &&
        state.runtime.dependencyPolicy != "deny") {
        JST_WARN("[COMPOSITOR_IMPL_DEFAULT] Invalid saved runtime dependency policy '{}'. Using default.",
                 state.runtime.dependencyPolicy);
        state.runtime.dependencyPolicy = "prompt";
    }
    state.runtime.pythonCandidates = PythonRuntimeContext::DiscoverRuntimes();
    state.runtime.pythonValidation = PythonRuntimeContext::ValidateRuntimePath(state.runtime.pythonPath);
    state.runtime.initialPythonValidation = state.runtime.pythonValidation;

    state.plugins.updatePolicy = settings.plugins.updatePolicy;
    if (!PluginActions::ValidUpdatePolicy(state.plugins.updatePolicy)) {
        JST_WARN("[COMPOSITOR_IMPL_DEFAULT] Invalid saved plugin update policy '{}'. Using default.",
                 state.plugins.updatePolicy);
        state.plugins.updatePolicy = "prompt";
    }

    try {
        state.remote.config.video.codec = StringToRemoteCodec(settings.remote.video.codec);
    } catch (const Result&) {
        JST_WARN("[COMPOSITOR_IMPL_DEFAULT] Invalid saved remote codec '{}'. Using default.",
                 settings.remote.video.codec);
    }

    try {
        state.remote.config.video.encoder = StringToRemoteEncoder(settings.remote.video.encoder);
    } catch (const Result&) {
        JST_WARN("[COMPOSITOR_IMPL_DEFAULT] Invalid saved remote encoder '{}'. Using default.",
                 settings.remote.video.encoder);
    }

    try {
        state.remote.config.media.transport = StringToRemoteTransport(settings.remote.media.transport);
    } catch (const Result&) {
        JST_WARN("[COMPOSITOR_IMPL_DEFAULT] Invalid saved remote transport '{}'. Using default.",
                 settings.remote.media.transport);
    }

    if (IsRemotePortRangeValid(settings.remote.media.minPort, settings.remote.media.maxPort)) {
        state.remote.config.media.minPort = static_cast<U16>(settings.remote.media.minPort);
        state.remote.config.media.maxPort = static_cast<U16>(settings.remote.media.maxPort);
    } else {
        JST_WARN("[COMPOSITOR_IMPL_DEFAULT] Invalid saved remote port range {}-{}. Using default.",
                 settings.remote.media.minPort, settings.remote.media.maxPort);
    }

    state.remote.config.media.address = settings.remote.media.address;

    // Initialize Sakura rendering resources.

    state.sakura.runtime.update({
        .palette = &state.sakura.colorMap,
        .render = state.system.render.get(),
    });

    // Prime the initial workbench view state.

    if (viewport && !previousIntegratedTitlebar.has_value()) {
        previousIntegratedTitlebar = viewport->integratedTitlebar();
        viewport->setIntegratedTitlebar(true);
    }
    if (viewport) {
        viewport->setInterceptClose(true);
    }
    workbench.update(presenters.build());

    updater.start();
    updater.check();

    return Result::SUCCESS;
}

Result DefaultCompositor::destroy() {
    JST_INFO("[COMPOSITOR_IMPL_DEFAULT] Destroying compositor.");

    actions.cancelFilePicker();
    agent.shutdown();
    actions.shutdownAgent();
    actions.shutdownGallery();
    actions.shutdownPlugins();
    actions.shutdownTerminals();
    actions.shutdownMaps();
    updater.shutdown();
    feedback.shutdown();
    crashReport.shutdown();
    if (Settings::Flush() != Result::SUCCESS) {
        JST_ERROR("[COMPOSITOR_IMPL_DEFAULT] Failed to save settings during shutdown. Continuing cleanup.");
    }

    if (viewport && previousIntegratedTitlebar.has_value()) {
        viewport->setIntegratedTitlebar(*previousIntegratedTitlebar);
        previousIntegratedTitlebar.reset();
    }
    if (viewport) {
        viewport->setInterceptClose(false);
    }

    return Result::SUCCESS;
}

Result DefaultCompositor::poll() {
    std::deque<Mail> pending;
    pending.swap(pendingMail);

    // Refresh the action-visible flowgraph list for this poll tick.

    JST_CHECK(state.system.instance->flowgraphList(state.flowgraph.items));

    // Dispatch the mail tree after snapshots are refreshed.

    if (state.system.instance) {
        JST_CHECK(actions.dispatch(pending));
    }

    agent.poll();
    while (const auto error = Settings::TakePersistenceError()) {
        callbacks.notify(Sakura::ToastType::Error, 5000, *error);
    }

    // Surface completed async command results as notifications.

    Command completed;
    while (dequeue(completed)) {
        if (completed.onComplete) {
            completed.onComplete(completed.result);
        }
        if (completed.silent) {
            continue;
        }
        callbacks.notifyResult(completed.result, completed.message);
    }

    pending.clear();
    pending.swap(pendingMail);
    if (state.system.instance) {
        JST_CHECK(actions.dispatch(pending));
    }

    // Update the state snapshots used by presenters.

    updateWorkbenchState();
    updateFlowgraphBlockState();
    updateFilePendingState();
    updateDependencyState();
    updateBenchmarkState();
    updateRemoteState();
    updateUpdaterState();
    actions.reconcileFilePicker();
    actions.restoreLayouts();
    actions.reconcileHistory();
    actions.settleStartTab();
    actions.reconcileGallery();
    actions.reconcilePlugins();
    actions.refreshRegistry();
    actions.settleLinks();
    actions.refreshLiveMarkdown();
    actions.refreshConfigDrafts();
    actions.refreshMetrics();
    actions.reconcileAgent();
    actions.reconcileDependencies();
    actions.reconcileTerminals();
    actions.reconcileMaps();
    updateFeedbackState();
    updateCrashReportState();

    // Build view configs while flowgraph access is confined to poll.

    workbench.update(presenters.build());
    state.flowgraph.blocks.clear();

    return Result::SUCCESS;
}

Result DefaultCompositor::present() {
    state.sakura.runtime.update({
        .palette = &state.sakura.colorMap,
        .render = state.system.render.get(),
    });

    const auto& ctx = state.sakura.runtime.context();
    workbench.render(ctx);

    // Offer dropped files to the component under the pointer, one frame after their pointer event.

    if (!droppedFiles.empty() && !workbench.dropFiles(droppedFiles)) {
        enqueue(MailDropFlowgraphFiles{.paths = std::move(droppedFiles)});
    }
    droppedFiles.clear();
    if (state.system.viewport) {
        droppedFiles = state.system.viewport->takeDroppedFiles();
        for (auto& url : state.system.viewport->takeOpenRequests()) {
            enqueue(MailOpenLink{.url = std::move(url)});
        }
        if (state.system.viewport->takeCloseRequest()) {
            enqueue(MailQuit{});
        }
    }

    return Result::SUCCESS;
}

void DefaultCompositor::updateWorkbenchState() {
    actions.settlePendingFocus();
    actions.reconcileFlowgraphs();
    actions.reconcileModal();
}

void DefaultCompositor::updateFlowgraphBlockState() {
    state.flowgraph.blocks.clear();
    for (const auto& [flowgraphId, flowgraph] : state.flowgraph.items) {
        auto& blocks = state.flowgraph.blocks[flowgraphId];
        std::vector<std::string> names;
        if (!flowgraph || flowgraph->view().keys(names) != Result::SUCCESS) {
            continue;
        }
        blocks.reserve(names.size());
        for (auto& name : names) {
            Flowgraph::View::BlockData data;
            if (flowgraph->view().block(name, data) != Result::SUCCESS) {
                continue;
            }
            blocks.push_back({std::move(name), std::move(data)});
        }
    }
}

void DefaultCompositor::updateFilePendingState() {
#ifdef JST_OS_BROWSER
    state.interface.filePending = Platform::IsFilePending();
#else
    state.interface.filePending = false;
#endif
}

void DefaultCompositor::updateDependencyState() {
    auto snapshot = SnapshotPythonDependencyState();
    state.runtime.dependencyRequest = std::move(snapshot.request);
    state.runtime.dependencyGeneration = snapshot.generation;
}

void DefaultCompositor::updateBenchmarkState() {
    if (state.benchmark.running && state.benchmark.future.valid()) {
        const auto status = state.benchmark.future.wait_for(std::chrono::milliseconds(0));
        if (status == std::future_status::ready) {
            state.benchmark.future.get();
            state.benchmark.running = false;
        }
    }

    if (!state.benchmark.running && state.modal.content != ModalContent::Benchmark) {
        return;
    }

    const U64 current = Benchmark::CurrentCount();
    const U64 total = Benchmark::TotalCount(state.benchmark.selectedModule);
    state.benchmark.progress = total > 0 ? static_cast<F32>(current) / static_cast<F32>(total) : 0.0f;
    state.benchmark.results = Benchmark::GetResults();
}

void DefaultCompositor::updateRemoteState() {
    const auto remote = state.system.instance->remote();
    const bool remoteStarted = remote->started();
    state.remote.supported = remote->supported();
    state.remote.started = remoteStarted;
    state.remote.clientCount = remoteStarted ? remote->clients().size() : 0;
    state.remote.inviteUrl = remoteStarted ? remote->inviteUrl() : "";
    state.remote.clients = remoteStarted ? remote->clients() : std::vector<Instance::Remote::ClientInfo>{};
    state.remote.waitlist = remoteStarted ? remote->waitlist() : std::vector<std::string>{};
    state.remote.stats = remoteStarted && state.debug.renderStatsEnabled ? remote->stats() : Instance::Remote::Stats{};
}

void DefaultCompositor::updateUpdaterState() {
    const auto update = updater.snapshot();
    state.update.supported = update.supported;
    state.update.upToDate = update.upToDate;
    state.update.failed = update.failed;
    state.update.checking = update.checking;
    state.update.available = update.available;
    state.update.downloading = update.downloading;
    state.update.ready = update.ready;
    state.update.applying = update.applying;
    state.update.progress = update.progress;
    state.update.version = update.version;
    state.update.releaseNotes = update.releaseNotes;
    state.update.message = update.message;
}

void DefaultCompositor::enqueue(Mail&& mail) {
    pendingMail.emplace_back(std::move(mail));
}

void DefaultCompositor::updateFeedbackState() {
    const bool modalOpen = state.modal.content.has_value() &&
                           state.modal.content.value() == ModalContent::Feedback;

    const auto snapshot = feedback.snapshot();

    switch (snapshot.status) {
        case Feedback::Snapshot::Status::Idle:
            if (state.feedback.status == DefaultCompositorState::FeedbackState::Status::Submitting) {
                state.feedback.status = DefaultCompositorState::FeedbackState::Status::Idle;
            }
            if (!modalOpen &&
                (state.feedback.status != DefaultCompositorState::FeedbackState::Status::Idle ||
                 !state.feedback.text.empty() ||
                 !state.feedback.debugInfo.empty() ||
                 state.feedback.blockReport)) {
                state.feedback.status = DefaultCompositorState::FeedbackState::Status::Idle;
                state.feedback.text.clear();
                state.feedback.debugInfo.clear();
                state.feedback.blockReport = false;
                feedback.clear();
            }
            break;
        case Feedback::Snapshot::Status::Submitting:
            state.feedback.status = DefaultCompositorState::FeedbackState::Status::Submitting;
            break;
        case Feedback::Snapshot::Status::Success:
            if (state.feedback.status == DefaultCompositorState::FeedbackState::Status::Submitting) {
                callbacks.notify(Sakura::ToastType::Success, 5000,
                                 "Feedback submitted. Thank you!");
                feedback.clear();
                state.feedback.status = DefaultCompositorState::FeedbackState::Status::Idle;
                if (!modalOpen) {
                    state.feedback.text.clear();
                    state.feedback.debugInfo.clear();
                    state.feedback.blockReport = false;
                }
            }
            break;
        case Feedback::Snapshot::Status::Error:
            if (state.feedback.status == DefaultCompositorState::FeedbackState::Status::Submitting) {
                callbacks.notify(Sakura::ToastType::Error, 5000,
                                 snapshot.message);
                feedback.clear();
                state.feedback.status = DefaultCompositorState::FeedbackState::Status::Idle;
                if (!modalOpen) {
                    state.feedback.text.clear();
                    state.feedback.debugInfo.clear();
                    state.feedback.blockReport = false;
                }
            }
            break;
    }
}

void DefaultCompositor::updateCrashReportState() {
    if (!crashReportChecked && !state.modal.content.has_value() && (!viewport || viewport->id() != "headless")) {
        crashReportChecked = true;
        if (auto pending = CrashReportActions::Detect(state.update.supported)) {
            enqueue(std::move(*pending));
        }
    }

    if (!state.crashReport.submitting) {
        return;
    }

    const auto snapshot = crashReport.snapshot();
    switch (snapshot.status) {
        case CrashReport::Snapshot::Status::Idle:
        case CrashReport::Snapshot::Status::Submitting:
            return;
        case CrashReport::Snapshot::Status::Success:
            callbacks.notify(Sakura::ToastType::Success, 5000, "Crash report sent. Thank you!");
            break;
        case CrashReport::Snapshot::Status::Error:
            callbacks.notify(Sakura::ToastType::Error, 8000, snapshot.message);
            break;
    }

    crashReport.clear();
    state.crashReport = {};
}

std::shared_ptr<Compositor::Impl> DefaultCompositorFactory() {
    return std::make_shared<DefaultCompositor>();
}

}  // namespace Jetstream
