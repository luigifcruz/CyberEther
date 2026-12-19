#include "schedule.hh"

#include "../../model/callbacks.hh"
#include "../../model/state.hh"
#include "tools/text.hh"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <optional>
#include <set>

namespace Jetstream {

namespace {

using Json = nlohmann::json;

constexpr const char* kSchedule = "schedule_prompt";
constexpr const char* kList = "list_scheduled_prompts";
constexpr const char* kCancel = "cancel_scheduled_prompt";
constexpr I64 kMinDelaySeconds = 1;
constexpr I64 kMinRepeatSeconds = 60;
constexpr I64 kMaxSeconds = 86400;
constexpr U64 kMaxPromptBytes = 4000;

Agent::Tools::Output Reply(const Json& body) {
    return {body.dump(-1, ' ', false, Json::error_handler_t::replace)};
}

std::optional<Json> Parse(const std::string& args, const std::set<std::string>& fields, std::string& error) {
    auto request = Json::parse(args, nullptr, false);
    if (!request.is_object()) {
        error = "Arguments must be a JSON object.";
        return std::nullopt;
    }
    for (const auto& [key, _] : request.items()) {
        if (!fields.contains(key)) {
            error = jst::fmt::format("Unknown field '{}'.", key);
            return std::nullopt;
        }
    }
    return request;
}

std::optional<I64> Integer(const Json& request, const std::string& key, I64 low, I64 high, std::string& error) {
    const auto value = request.find(key);
    if (value == request.end() || !value->is_number_integer() || value->get<I64>() < low ||
        value->get<I64>() > high) {
        error = jst::fmt::format("'{}' must be an integer from {} to {}.", key, low, high);
        return std::nullopt;
    }
    return value->get<I64>();
}

std::string Message(const DefaultCompositorState::AgentState::ScheduledPrompt& entry) {
    return jst::fmt::format("[Scheduled prompt {}] {}", entry.id, entry.prompt);
}

}  // namespace

AgentSchedule::AgentSchedule(DefaultCompositorState& state, const DefaultCompositorCallbacks& callbacks) :
    state(state),
    callbacks(callbacks) {}

bool AgentSchedule::Handles(const std::string& name) {
    return name == kSchedule || name == kList || name == kCancel;
}

std::vector<Agent::Tools::Definition> AgentSchedule::Definitions() {
    return {
        {
            kSchedule,
            "Schedule a prompt to run later as a new turn in this chat, such as checking a measurement again "
            "after it settles or watching a value over time. When the prompt is due and the chat is idle, it "
            "is sent as a user message that starts with [Scheduled prompt <id>], and that turn acts on the "
            "graph focused at that time. A due prompt waits while a turn or voice call is running or queued "
            "messages are paused. Write the prompt so it stands on its own, because it runs after this turn "
            "ends. With repeat_seconds the prompt runs again at that interval until it is cancelled. Clearing "
            "the chat or turning the assistant off cancels every scheduled prompt. Returns the prompt id.",
            R"({"type":"object","required":["prompt","delay_seconds"],"properties":{"prompt":{"type":"string","description":"Self-contained instruction to run when the prompt is due. At most 4000 bytes."},"delay_seconds":{"type":"integer","minimum":1,"maximum":86400,"description":"Seconds from now until the first run."},"repeat_seconds":{"type":"integer","minimum":60,"maximum":86400,"description":"Seconds between later runs. Omit to run once."}},"additionalProperties":false})",
        },
        {
            kList,
            "List the prompts scheduled in this chat with schedule_prompt. Returns each prompt's id, text, "
            "seconds until it is due, how many times it has run, and repeat_seconds when it repeats.",
            R"({"type":"object","properties":{},"additionalProperties":false})",
            {.permission = Agent::Tools::Permission::Read},
        },
        {
            kCancel,
            "Cancel a prompt scheduled with schedule_prompt so it no longer runs. Returns the cancelled id.",
            R"({"type":"object","required":["id"],"properties":{"id":{"type":"integer","description":"Prompt id from schedule_prompt or list_scheduled_prompts."}},"additionalProperties":false})",
        },
    };
}

U64 AgentSchedule::DueIn(const Clock::time_point due, const Clock::time_point now) {
    return static_cast<U64>(std::max<I64>(0, std::chrono::ceil<std::chrono::seconds>(due - now).count()));
}

Agent::Tools::Output AgentSchedule::execute(const std::string& name,
                                            const std::string& args,
                                            const Clock::time_point now) const {
    if (name == kSchedule) {
        return schedule(args, now);
    }
    if (name == kList) {
        return list(now);
    }
    return cancel(args);
}

void AgentSchedule::poll(const Clock::time_point now, const Submit& submit) const {
    auto& agent = state.agent;
    auto& prompts = agent.schedule.prompts;
    const auto& conversation = agent.chat.conversation;
    const bool voice = agent.ui.voiceVisible || agent.voice.phase != Agent::Session::Phase::Idle;
    if (!agent.settings.enabled || voice || conversation.streaming || !conversation.pending.empty()) {
        return;
    }

    const auto next = std::min_element(prompts.begin(), prompts.end(), [](const auto& a, const auto& b) {
        return a.due < b.due;
    });
    if (next == prompts.end() || next->due > now || !submit(Message(*next))) {
        return;
    }

    if (next->repeatSeconds == 0) {
        prompts.erase(next);
        return;
    }
    next->due = now + std::chrono::seconds(next->repeatSeconds);
    ++next->runs;
}

Agent::Tools::Output AgentSchedule::schedule(const std::string& args, const Clock::time_point now) const {
    std::string error;
    const auto request = Parse(args, {"prompt", "delay_seconds", "repeat_seconds"}, error);
    if (!request) {
        return Agent::Tools::Error(error);
    }

    const auto prompt = request->find("prompt");
    if (prompt == request->end() || !prompt->is_string() || Text::IsBlank(prompt->get<std::string>())) {
        return Agent::Tools::Error("schedule_prompt requires a non-empty string 'prompt'.");
    }
    if (prompt->get<std::string>().size() > kMaxPromptBytes) {
        return Agent::Tools::Error(jst::fmt::format("'prompt' must be at most {} bytes.", kMaxPromptBytes));
    }

    const auto delay = Integer(*request, "delay_seconds", kMinDelaySeconds, kMaxSeconds, error);
    if (!delay) {
        return Agent::Tools::Error(error);
    }

    U64 repeat = 0;
    if (request->contains("repeat_seconds")) {
        const auto interval = Integer(*request, "repeat_seconds", kMinRepeatSeconds, kMaxSeconds, error);
        if (!interval) {
            return Agent::Tools::Error(error);
        }
        repeat = static_cast<U64>(*interval);
    }

    auto& schedule = state.agent.schedule;
    if (schedule.prompts.size() >= MaxPrompts) {
        return Agent::Tools::Error(jst::fmt::format("At most {} prompts can be scheduled. Cancel one with "
                                                    "cancel_scheduled_prompt first.", MaxPrompts));
    }

    const U64 id = schedule.nextId++;
    schedule.prompts.push_back({
        .id = id,
        .prompt = prompt->get<std::string>(),
        .due = now + std::chrono::seconds(*delay),
        .repeatSeconds = repeat,
    });

    Json body = {
        {"scheduled", id},
        {"due_in_seconds", *delay},
    };
    if (repeat > 0) {
        body["repeat_seconds"] = repeat;
    }
    return Reply(body);
}

Agent::Tools::Output AgentSchedule::list(const Clock::time_point now) const {
    Json prompts = Json::array();
    for (const auto& entry : state.agent.schedule.prompts) {
        Json item = {
            {"id", entry.id},
            {"prompt", entry.prompt},
            {"due_in_seconds", DueIn(entry.due, now)},
            {"runs", entry.runs},
        };
        if (entry.repeatSeconds > 0) {
            item["repeat_seconds"] = entry.repeatSeconds;
        }
        prompts.push_back(std::move(item));
    }

    return Reply({{"prompts", std::move(prompts)}});
}

Agent::Tools::Output AgentSchedule::cancel(const std::string& args) const {
    std::string error;
    const auto request = Parse(args, {"id"}, error);
    if (!request) {
        return Agent::Tools::Error(error);
    }

    const auto id = request->find("id");
    if (id == request->end() || !id->is_number_unsigned()) {
        return Agent::Tools::Error("cancel_scheduled_prompt requires an integer 'id' from list_scheduled_prompts.");
    }

    const auto value = id->get<U64>();
    const auto& prompts = state.agent.schedule.prompts;
    const bool exists = std::any_of(prompts.begin(), prompts.end(), [&](const auto& entry) {
        return entry.id == value;
    });
    if (!exists) {
        return Agent::Tools::Error(jst::fmt::format("Scheduled prompt {} does not exist. Use an id from "
                                                    "list_scheduled_prompts.", value));
    }

    callbacks.enqueueMail(MailCancelAgentScheduledPrompt{.id = value});
    return Reply({{"cancelled", value}});
}

}  // namespace Jetstream
