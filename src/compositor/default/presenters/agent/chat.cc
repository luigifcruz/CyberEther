#include "chat.hh"

namespace Jetstream {

namespace {

std::optional<Sakura::ChatComposer::Usage> AgentChatUsage(U64 tokens, U64 window) {
    if (window == 0) {
        return std::nullopt;
    }
    const F32 used = std::clamp(static_cast<F32>(tokens) / static_cast<F32>(window), 0.0f, 1.0f);
    const U64 percent = static_cast<U64>(std::round(used * 100.0f));
    return Sakura::ChatComposer::Usage{
        .value = used,
        .title = "Context window:",
        .details = {
            jst::fmt::format("{}% used", percent),
            jst::fmt::format("{} / {} tokens used", AgentLabels::Tokens(tokens), AgentLabels::Tokens(window)),
        },
    };
}

}  // namespace

AgentChatPresenter::AgentChatPresenter(const PresenterContext& context) : context(context) {}

Sakura::ChatComposer::Selector AgentChatPresenter::ModelSelector(const PresenterContext& context) {
    const auto& settings = context.state.agent.settings;
    const auto enqueue = context.callbacks.enqueueMail;
    const auto modelKey = [](const auto& model) {
        return jst::fmt::format("{}:{}{}", model.provider.size(), model.provider, model.id);
    };
    Sakura::ChatComposer::Selector selector{.placeholder = "No models"};
    for (const auto& model : settings.models) {
        const auto key = modelKey(model);
        selector.options.push_back({key, AgentLabels::Model(model), model.id.empty() ? "" : model.provider});
        if (AgentProviders::Same(model, settings.provider, settings.model)) {
            selector.value = key;
            selector.effort = AgentProviders::Effort(model);
            for (const auto& effort : model.reasoningEfforts) {
                selector.efforts.push_back({effort, AgentLabels::Effort(effort), ""});
            }
            selector.onEffort = [enqueue, provider = model.provider, id = model.id](const std::string& value) {
                enqueue(MailSetAgentReasoningEffort{.provider = provider, .model = id, .value = value});
            };
            const auto provider = AgentProviders(context.state.agent).find(model.provider);
            if (AgentProviders::PlanBilled(provider)) {
                selector.footer = Sakura::ModelPicker::Footer{
                    .text = "Using ChatGPT plan",
                    .action = "Manage usage",
                    .onAction = [enqueue]() {
                        enqueue(MailOpenUrl{.url = AgentChatGpt::UsageUrl, .notifyResult = true});
                    },
                };
            }
        }
    }
    selector.disabled = selector.options.empty();
    selector.onSelect = [enqueue, saved = settings.models, modelKey](const std::string& key) {
        for (const auto& model : saved) {
            if (modelKey(model) == key) {
                enqueue(MailSelectAgentModel{.provider = model.provider, .model = model.id});
                return;
            }
        }
    };
    return selector;
}

AgentChatView::Config AgentChatPresenter::build() const {
    const auto& agent = context.state.agent;
    const auto& settings = agent.settings;
    const auto& conversation = agent.chat.conversation;
    const auto enqueue = context.callbacks.enqueueMail;
    AgentChatView::Config config;
    auto& chat = config.chat;
    chat.snapshot = formatter.format(conversation);
    chat.clearRequest = agent.chat.dockAccepted;
    for (const auto& pending : conversation.pending) {
        chat.pending.push_back({.key = pending.key, .text = pending.text});
    }
    chat.pendingPaused = !conversation.streaming && !conversation.pending.empty();
    chat.steering = !agent.ui.voiceVisible;
    config.open = agent.ui.visible;
    config.focusRequest = agent.ui.chatFocusRequests;
    config.hidden = !settings.enabled;

    U64 contextWindow = 0;
    for (const auto& model : settings.models) {
        if (AgentProviders::Same(model, settings.provider, settings.model)) {
            contextWindow = model.contextLength;
        }
    }
    chat.selector = ModelSelector(context);
    chat.usage = AgentChatUsage(conversation.contextTokens, contextWindow);
    config.onClose = [enqueue]() {
        enqueue(MailSetAgentChatVisible{.value = false});
    };
    chat.onSubmit = [enqueue, reveal = !agent.ui.visible](const std::string& text) {
        enqueue(MailSubmitAgentChat{.composer = AgentComposer::Dock, .text = text, .reveal = reveal});
    };
    chat.onCancel = [enqueue]() {
        enqueue(MailCancelAgentChat{});
    };
    chat.onClear = [enqueue]() {
        enqueue(MailClearAgentChat{});
    };
    chat.onWithdraw = [enqueue](U64 key) {
        enqueue(MailWithdrawAgentChat{.key = key});
    };
    chat.onResume = [enqueue]() {
        enqueue(MailResumeAgentChat{});
    };
    chat.onVoice = [enqueue]() {
        enqueue(MailSetAgentVoiceVisible{.value = true});
    };
    config.placeholder = placeholder();
    config.schedule = schedule();
    return config;
}

AgentChatSchedule::Config AgentChatPresenter::schedule() const {
    const auto enqueue = context.callbacks.enqueueMail;
    auto prompts = context.state.agent.schedule.prompts;
    std::sort(prompts.begin(), prompts.end(), [](const auto& a, const auto& b) {
        return a.due < b.due;
    });

    const auto now = AgentSchedule::Clock::now();
    AgentChatSchedule::Config config;
    for (const auto& prompt : prompts) {
        const U64 seconds = AgentSchedule::DueIn(prompt.due, now);
        const auto next = seconds == 0 ? std::string("when the chat is idle")
                                       : jst::fmt::format("in {}", AgentLabels::Duration(seconds));
        config.prompts.push_back({
            .id = prompt.id,
            .text = Text::Join(Text::SplitLines(prompt.prompt), " "),
            .timing = prompt.repeatSeconds > 0
                ? jst::fmt::format("Every {}, next {}", AgentLabels::Duration(prompt.repeatSeconds), next)
                : jst::fmt::format("Runs {}", next),
            .repeats = prompt.repeatSeconds > 0,
        });
    }
    config.onCancel = [enqueue](U64 id) {
        enqueue(MailCancelAgentScheduledPrompt{.id = id});
    };
    return config;
}

AgentChatPlaceholder::Config AgentChatPresenter::placeholder() const {
    const auto enqueue = context.callbacks.enqueueMail;
    if (context.state.agent.settings.models.empty()) {
        return {
            .title = "Connect a model",
            .subtitle = "Add a model provider in Settings to start chatting.",
            .setupLabel = "Open Settings",
            .onSetup = [enqueue]() {
                enqueue(MailOpenSettings{.section = SettingsSection::Intelligence});
            },
        };
    }
    const auto suggest = [enqueue](const char* icon, std::string label) {
        return AgentChatPlaceholder::Suggestion{
            .icon = icon,
            .label = label,
            .onClick = [enqueue, label]() {
                enqueue(MailSubmitAgentChat{.composer = AgentComposer::Dock, .text = label, .reveal = false});
            },
        };
    };
    const auto active = context.state.activeFlowgraph();
    if (!active.has_value()) {
        return {
            .title = "What should we build?",
            .subtitle = "Describe a signal chain or ask anything about CyberEther.",
            .suggestions = {
                suggest(ICON_LC_RADIO, "Build an FM radio receiver."),
                suggest(ICON_LC_AUDIO_WAVEFORM, "Make a spectrum analyzer for my radio."),
                suggest(ICON_LC_PLANE, "Track nearby aircraft with ADS-B."),
                suggest(ICON_LC_CIRCLE_QUESTION_MARK, "What can CyberEther do?"),
            },
        };
    }
    const auto blocks = context.state.flowgraph.blocks.find(*active);
    if (blocks == context.state.flowgraph.blocks.end() || blocks->second.empty()) {
        return {
            .title = "What goes in here?",
            .subtitle = "Describe the signal chain and the assistant will build it in this flowgraph.",
            .suggestions = {
                suggest(ICON_LC_ACTIVITY, "Generate a test tone and plot its spectrum."),
                suggest(ICON_LC_RADIO, "Build an FM radio receiver."),
                suggest(ICON_LC_AUDIO_WAVEFORM, "Make a spectrum analyzer for my radio."),
                suggest(ICON_LC_FILE_AUDIO, "Open a recording and plot its waterfall."),
            },
        };
    }
    return {
        .title = "What should we change?",
        .subtitle = "Ask how it works, look for problems, or describe an edit.",
        .suggestions = {
            suggest(ICON_LC_BOOK_OPEN, "Explain how this flowgraph works."),
            suggest(ICON_LC_SEARCH_CHECK, "Look for problems in this flowgraph."),
            suggest(ICON_LC_LIGHTBULB, "Suggest what to add next."),
            suggest(ICON_LC_GAUGE, "Make this flowgraph run faster."),
        },
    };
}

}  // namespace Jetstream
