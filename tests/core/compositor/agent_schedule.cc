#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <future>
#include <thread>

#include <nlohmann/json.hpp>

#include "compositor/default/actions/agent.hh"
#include "compositor/default/model/callbacks.hh"
#include "compositor/default/model/state.hh"
#include "compositor/default/presenters/agent/chat.hh"
#include "compositor/default/presenters/agent/labels.hh"
#include "compositor/default/support/agent/executor.hh"
#include "compositor/default/support/agent/runtime.hh"
#include "compositor/default/support/agent/schedule.hh"
#include "environment.hh"

using namespace Jetstream;
using namespace std::chrono_literals;

namespace {

nlohmann::json Run(AgentSchedule& schedule,
                   const std::string& name,
                   const std::string& args,
                   AgentSchedule::Clock::time_point now) {
    return nlohmann::json::parse(schedule.execute(name, args, now).content);
}

bool Listed(const std::vector<Agent::Provider::Function>& functions, const std::string& name) {
    return std::any_of(functions.begin(), functions.end(), [&](const auto& function) {
        return function.name == name;
    });
}

}  // namespace

TEST_CASE("Scheduled prompts are listed, cancelled, and validated", "[core][compositor][agent][schedule]") {
    DefaultCompositorState state;
    std::vector<Mail> mails;
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueMail = [&](Mail&& mail) {
        mails.push_back(std::move(mail));
    };
    AgentRuntime runtime(state, callbacks);
    AgentActions actions(state, callbacks, runtime);
    AgentSchedule schedule(state, callbacks);
    const auto now = AgentSchedule::Clock::now();

    const auto once = Run(schedule, "schedule_prompt", R"({"prompt":"check the spectrum","delay_seconds":30})", now);
    CHECK(once == nlohmann::json({{"scheduled", 1}, {"due_in_seconds", 30}}));

    const auto repeating = Run(schedule,
                               "schedule_prompt",
                               R"({"prompt":"read the power","delay_seconds":5,"repeat_seconds":120})",
                               now);
    CHECK(repeating == nlohmann::json({{"scheduled", 2}, {"due_in_seconds", 5}, {"repeat_seconds", 120}}));

    const auto listed = Run(schedule, "list_scheduled_prompts", "{}", now + 10s);
    REQUIRE(listed["prompts"].size() == 2);
    CHECK(listed["prompts"][0] == nlohmann::json({
        {"id", 1},
        {"prompt", "check the spectrum"},
        {"due_in_seconds", 20},
        {"runs", 0},
    }));
    CHECK(listed["prompts"][1]["due_in_seconds"] == 0);
    CHECK(listed["prompts"][1]["repeat_seconds"] == 120);

    CHECK(Run(schedule, "cancel_scheduled_prompt", R"({"id":1})", now) == nlohmann::json({{"cancelled", 1}}));
    REQUIRE(mails.size() == 1);
    const auto* cancel = mails.front().getIf<MailCancelAgentScheduledPrompt>();
    REQUIRE(cancel != nullptr);
    CHECK(cancel->id == 1);
    REQUIRE(actions.handle(*cancel) == Result::SUCCESS);
    CHECK(Run(schedule, "cancel_scheduled_prompt", R"({"id":1})", now)["error"] ==
          "Scheduled prompt 1 does not exist. Use an id from list_scheduled_prompts.");
    REQUIRE(state.agent.schedule.prompts.size() == 1);
    CHECK(state.agent.schedule.prompts.front().id == 2);
    CHECK(mails.size() == 1);

    for (const auto& args : {
             R"({"delay_seconds":5})",
             R"({"prompt":"  ","delay_seconds":5})",
             R"({"prompt":"check","delay_seconds":0})",
             R"({"prompt":"check","delay_seconds":1.5})",
             R"({"prompt":"check","delay_seconds":5,"repeat_seconds":10})",
             R"({"prompt":"check","delay_seconds":5,"when":"later"})",
             R"(["check"])",
         }) {
        CAPTURE(args);
        CHECK(Run(schedule, "schedule_prompt", args, now).contains("error"));
    }
    CHECK(Run(schedule, "schedule_prompt", nlohmann::json({
        {"prompt", std::string(4001, 'a')},
        {"delay_seconds", 5},
    }).dump(), now).contains("error"));
    CHECK(Run(schedule, "cancel_scheduled_prompt", R"({"id":"2"})", now).contains("error"));
    CHECK(state.agent.schedule.prompts.size() == 1);

    for (U64 count = 1; count < AgentSchedule::MaxPrompts; ++count) {
        REQUIRE_FALSE(Run(schedule, "schedule_prompt", R"({"prompt":"check","delay_seconds":5})", now)
                          .contains("error"));
    }
    CHECK(Run(schedule, "schedule_prompt", R"({"prompt":"check","delay_seconds":5})", now)["error"] ==
          "At most 8 prompts can be scheduled. Cancel one with cancel_scheduled_prompt first.");
}

TEST_CASE("Due scheduled prompts start one idle chat turn at a time", "[core][compositor][agent][schedule]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    state.agent.settings.enabled = true;
    AgentSchedule schedule(state, callbacks);
    const auto now = AgentSchedule::Clock::now();

    std::vector<std::string> sent;
    bool accept = true;
    const auto submit = [&](const std::string& text) {
        if (accept) {
            sent.push_back(text);
        }
        return accept;
    };

    Run(schedule, "schedule_prompt", R"({"prompt":"once","delay_seconds":10})", now);
    Run(schedule, "schedule_prompt", R"({"prompt":"again","delay_seconds":20,"repeat_seconds":60})", now);

    schedule.poll(now + 9s, submit);
    CHECK(sent.empty());

    state.agent.chat.conversation.streaming = true;
    schedule.poll(now + 30s, submit);
    state.agent.chat.conversation.streaming = false;
    state.agent.ui.voiceVisible = true;
    schedule.poll(now + 30s, submit);
    state.agent.ui.voiceVisible = false;
    state.agent.voice.phase = Agent::Session::Phase::Listening;
    schedule.poll(now + 30s, submit);
    state.agent.voice.phase = Agent::Session::Phase::Idle;
    state.agent.chat.conversation.pending = {{.key = 1, .text = "queued"}};
    schedule.poll(now + 30s, submit);
    state.agent.chat.conversation.pending.clear();
    accept = false;
    schedule.poll(now + 30s, submit);
    CHECK(sent.empty());
    CHECK(state.agent.schedule.prompts.size() == 2);

    accept = true;
    schedule.poll(now + 30s, submit);
    CHECK(sent == std::vector<std::string>{"[Scheduled prompt 1] once"});
    REQUIRE(state.agent.schedule.prompts.size() == 1);

    schedule.poll(now + 31s, submit);
    CHECK(sent.back() == "[Scheduled prompt 2] again");
    REQUIRE(state.agent.schedule.prompts.size() == 1);
    CHECK(state.agent.schedule.prompts.front().runs == 1);
    CHECK(Run(schedule, "list_scheduled_prompts", "{}", now + 31s)["prompts"][0]["due_in_seconds"] == 60);

    schedule.poll(now + 90s, submit);
    CHECK(sent.size() == 2);
    schedule.poll(now + 91s, submit);
    CHECK(sent.size() == 3);
    CHECK(state.agent.schedule.prompts.front().runs == 2);
}

TEST_CASE("Clearing the chat or turning the assistant off drops scheduled prompts", "[core][compositor][agent][schedule]") {
    TestSupport::SettingsSandbox sandbox("agent-schedule");
    sandbox.require();
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    state.agent.settings.enabled = true;
    AgentRuntime runtime(state, callbacks);
    AgentActions actions(state, callbacks, runtime);
    AgentSchedule schedule(state, callbacks);
    const auto now = AgentSchedule::Clock::now();
    const auto add = [&] {
        Run(schedule, "schedule_prompt", R"({"prompt":"check","delay_seconds":10})", now);
    };

    add();
    state.agent.chat.conversation.generation = 1;
    schedule.poll(now, [](const std::string&) {
        return true;
    });
    CHECK(state.agent.schedule.prompts.size() == 1);

    REQUIRE(actions.handle(MailClearAgentChat{}) == Result::SUCCESS);
    CHECK(state.agent.schedule.prompts.empty());

    add();
    REQUIRE(actions.handle(MailSetAgentEnabled{.value = false}) == Result::SUCCESS);
    CHECK(state.agent.schedule.prompts.empty());
}

TEST_CASE("Schedule tools reach the chat through the executor but not voice or MCP", "[core][compositor][agent][schedule]") {
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;

    const auto chat = AgentRuntime::Chat(state.agent, {}).tools;
    const auto call = AgentRuntime::Call(state.agent, {}, {}).tools;
    for (const auto& definition : AgentSchedule::Definitions()) {
        const auto& name = definition.function.name;
        CAPTURE(name);
        CHECK(AgentSchedule::Handles(name));
        CHECK(Listed(chat, name));
        CHECK_FALSE(Listed(call, name));
        CHECK_FALSE(Listed(AgentRuntime::Functions(true), name));

        const auto schema = nlohmann::json::parse(definition.function.parametersJson);
        CHECK(schema["type"] == "object");
        CHECK(schema["additionalProperties"] == false);
        for (const auto& [key, property] : schema["properties"].items()) {
            CAPTURE(key);
            CHECK(property.contains("description"));
        }
    }

    AgentExecutor bridge(state, callbacks);
    auto execute = bridge.bind();
    auto result = std::async(std::launch::async, [&] {
        return execute("schedule_prompt", R"({"prompt":"check","delay_seconds":60})", {});
    });
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (result.wait_for(0ms) != std::future_status::ready && std::chrono::steady_clock::now() < deadline) {
        bridge.poll();
        std::this_thread::sleep_for(1ms);
    }
    if (result.wait_for(0ms) != std::future_status::ready) {
        bridge.shutdown();
    }

    const auto reply = nlohmann::json::parse(result.get().content);
    CHECK(reply["scheduled"] == 1);
    REQUIRE(state.agent.schedule.prompts.size() == 1);
    CHECK(state.agent.schedule.prompts.front().prompt == "check");
    bridge.shutdown();
}

TEST_CASE("Scheduled prompt durations read in the largest two units", "[core][compositor][agent][schedule]") {
    CHECK(AgentLabels::Duration(0) == "0s");
    CHECK(AgentLabels::Duration(45) == "45s");
    CHECK(AgentLabels::Duration(60) == "1m");
    CHECK(AgentLabels::Duration(272) == "4m 32s");
    CHECK(AgentLabels::Duration(3600) == "1h");
    CHECK(AgentLabels::Duration(3720) == "1h 2m");
    CHECK(AgentLabels::Duration(3725) == "1h 2m");
}

TEST_CASE("The chat lists scheduled prompts by due time and cancels them through mail",
          "[core][compositor][agent][schedule]") {
    DefaultCompositorState state;
    state.agent.settings.enabled = true;
    std::vector<Mail> mails;
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueMail = [&](Mail&& mail) {
        mails.push_back(std::move(mail));
    };

    PresenterContext context{state, callbacks};
    CHECK(AgentChatPresenter(context).build().schedule.prompts.empty());

    const auto now = AgentSchedule::Clock::now();
    state.agent.schedule.prompts = {
        {.id = 1, .prompt = "read the power", .due = now + 272s, .repeatSeconds = 300},
        {.id = 2, .prompt = "validate\nthe graph", .due = now + 95s},
        {.id = 3, .prompt = "summarize the hour", .due = now - 1s},
    };

    const auto schedule = AgentChatPresenter(context).build().schedule;
    REQUIRE(schedule.prompts.size() == 3);
    CHECK(schedule.prompts[0].id == 3);
    CHECK(schedule.prompts[0].timing == "Runs when the chat is idle");
    CHECK_FALSE(schedule.prompts[0].repeats);
    CHECK(schedule.prompts[1].id == 2);
    CHECK(schedule.prompts[1].text == "validate the graph");
    CHECK((schedule.prompts[1].timing == "Runs in 1m 35s" || schedule.prompts[1].timing == "Runs in 1m 34s"));
    CHECK(schedule.prompts[2].id == 1);
    CHECK(schedule.prompts[2].repeats);
    CHECK(schedule.prompts[2].timing.starts_with("Every 5m, next in 4m 3"));

    schedule.onCancel(2);
    REQUIRE(mails.size() == 1);
    const auto* cancel = mails[0].getIf<MailCancelAgentScheduledPrompt>();
    REQUIRE(cancel != nullptr);
    CHECK(cancel->id == 2);

    AgentRuntime runtime(state, callbacks);
    AgentActions actions(state, callbacks, runtime);
    REQUIRE(actions.handle(*cancel) == Result::SUCCESS);
    REQUIRE(state.agent.schedule.prompts.size() == 2);
    CHECK(std::none_of(state.agent.schedule.prompts.begin(), state.agent.schedule.prompts.end(), [](const auto& entry) {
        return entry.id == 2;
    }));
    REQUIRE(actions.handle(MailCancelAgentScheduledPrompt{.id = 9}) == Result::SUCCESS);
    CHECK(state.agent.schedule.prompts.size() == 2);
}
