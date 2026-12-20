#include <catch2/catch_test_macros.hpp>

#include "jetstream/agent/tools.hh"
#include "compositor/default/actions/agent.hh"
#include "compositor/default/actions/flowgraph.hh"
#include "compositor/default/support/agent/providers.hh"
#include "compositor/default/support/agent/runtime.hh"
#include "compositor/default/support/agent/executor.hh"
#include "compositor/default/support/agent/schedule.hh"
#include "compositor/default/model/callbacks.hh"
#include "compositor/default/model/state.hh"
#include "compositor/default/model/tiles.hh"
#include "compositor/default/presenters/settings/intelligence_model.hh"
#include "jetstream/flowgraph_metadata.hh"
#include "jetstream/flowgraph_view.hh"
#include "jetstream/registry.hh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <map>
#include <mutex>
#include <thread>

#include <nlohmann/json.hpp>

#if defined(JETSTREAM_LOADER_CPPHTTPLIB_AVAILABLE)
#include "agent_provider.hh"
#include "environment.hh"
#endif

using namespace Jetstream;
using namespace std::chrono_literals;

namespace {

AgentExecutor::Layouts Bounds(const std::string& flowgraph, Jetstream::Rect bounds, Extent2D<F32> size) {
    AgentExecutor::Layouts layouts;
    layouts[flowgraph].nodes["source"] = {bounds, size, std::nullopt};
    return layouts;
}

void Measure(AgentExecutor& bridge, const AgentExecutor::Layouts& layouts) {
    for (const auto& [flowgraph, layout] : layouts) {
        bridge.layout(flowgraph, layout);
    }
    bridge.poll();
}

template<typename Done>
void PollBridge(AgentExecutor& bridge, const Done& done) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!done() && std::chrono::steady_clock::now() < deadline) {
        bridge.poll();
        std::this_thread::sleep_for(1ms);
    }
}

struct ShutdownOnFailure {
    AgentExecutor& bridge;
    bool done = false;

    ~ShutdownOnFailure() {
        if (!done) {
            bridge.shutdown();
        }
    }
};

}  // namespace

TEST_CASE("Unavailable voice leaves the active text conversation alone",
          "[agent][compositor][mode]") {
    DefaultCompositorState state;
    state.agent.settings.enabled = true;
    state.agent.settings.customProviders.clear();
    state.agent.settings.models.clear();
    state.agent.ui.visible = true;

    U64 connections = 0;
    std::string notice;
    DefaultCompositorCallbacks callbacks;
    callbacks.notify = [&](auto, auto, const std::string& message) {
        notice = message;
    };

    AgentRuntime runtime(state, callbacks, {.live = [&](auto, auto) {
        ++connections;
        return std::unique_ptr<Agent::Live>{};
    }});
    AgentActions actions(state, callbacks, runtime);

    REQUIRE(actions.handle(MailSetAgentVoiceVisible{true}) == Result::SUCCESS);
    CHECK(connections == 0);
    CHECK(state.agent.ui.visible);
    CHECK_FALSE(state.agent.ui.voiceVisible);
    CHECK_FALSE(notice.empty());
}

TEST_CASE("Cancelled compositor commands cannot apply queued graph mutations",
          "[agent][compositor][cancellation]") {
    REQUIRE(Registry::DrainStaticRegistrations() == Result::SUCCESS);

    auto graph = std::make_shared<Flowgraph>();
    REQUIRE(graph->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    REQUIRE(graph->blockCreate("source", "signal_generator", {}, {}, DeviceType::CPU,
                                RuntimeType::NATIVE, "generic") == Result::SUCCESS);

    DefaultCompositorState state;
    state.flowgraph.items["focused"] = graph;
    state.interface.focusedFlowgraph = "focused";

    std::vector<std::function<Result()>> commands;
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueCommand = [&](std::function<Result()> command, bool) {
        commands.push_back(std::move(command));
    };
    callbacks.enqueueFlowgraphEdit = [&](FlowgraphEdit edit) {
        callbacks.enqueueCommand(std::move(edit.command), edit.silent);
    };

    AgentExecutor bridge(state, callbacks);
    auto cancelled = std::make_shared<std::atomic<bool>>(false);
    std::atomic<U64> cancellationChecks{0};
    auto execute = bridge.bind();
    auto result = std::async(std::launch::async, [&] {
        const auto cancel = [cancelled, &cancellationChecks] {
            ++cancellationChecks;
            return cancelled->load();
        };
        return execute("apply_flowgraph_patch",
                       R"({"operations":[{"op":"set_node_layout","name":"source","x":123}]})",
                       cancel);
    });

    struct Shutdown {
        AgentExecutor& bridge;

        ~Shutdown() {
            bridge.shutdown();
        }
    } shutdown{bridge};

    PollBridge(bridge, [&] {
        return !commands.empty();
    });
    REQUIRE(commands.size() == 1);

    cancelled->store(true);
    REQUIRE(result.wait_for(1s) == std::future_status::ready);
    REQUIRE(result.get().content.find("cancelled") != std::string::npos);

    const auto checks = cancellationChecks.load();
    REQUIRE(commands.front()() == Result::SUCCESS);
    CHECK(cancellationChecks.load() == checks);
    CHECK_FALSE(graph->metadata().has("node", "source"));

    REQUIRE(graph->blockDestroy("source", false) == Result::SUCCESS);
    REQUIRE(graph->destroy() == Result::SUCCESS);
}

TEST_CASE("Agent timing samples leave the command queue responsive and release when inspection ends",
          "[core][compositor][agent][timing]") {
    REQUIRE(Registry::DrainStaticRegistrations() == Result::SUCCESS);
    auto graph = std::make_shared<Flowgraph>();
    REQUIRE(graph->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    REQUIRE(graph->blockCreate("source", "signal_generator", {}, {}, DeviceType::CPU,
                                RuntimeType::NATIVE, "generic") == Result::SUCCESS);
    DefaultCompositorState state;
    state.flowgraph.items["focused"] = graph;
    state.interface.focusedFlowgraph = "focused";
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueCommand = [](std::function<Result()> command, bool) {
        CHECK(command() == Result::SUCCESS);
    };

    AgentExecutor bridge(state, callbacks);
    const auto execute = bridge.bind();
    SECTION("A completed sample returns metrics with the measured layout") {
        auto sample = std::async(std::launch::async, [&] {
            return execute("inspect_block", R"({"name":"source","timing_ms":1})", {});
        });
        ShutdownOnFailure shutdown{bridge};
        const auto layout = Bounds("focused", {10, 20, 100, 120}, {100, 120});
        PollBridge(bridge, [&] {
            bridge.layout("focused", layout.at("focused"));
            return sample.wait_for(0ms) == std::future_status::ready;
        });
        REQUIRE(sample.wait_for(0ms) == std::future_status::ready);
        const auto response = nlohmann::json::parse(sample.get().content);
        CHECK(response.at("layout_status") == "measured");
        CHECK(std::ranges::any_of(response.at("metrics"), [](const nlohmann::json& metric) {
            return metric.at("name").get<std::string>().starts_with("runtime:");
        }));
        shutdown.done = true;
    }

    const auto sampling = [&] {
        std::vector<Flowgraph::View::MetricEntry> metrics;
        REQUIRE(graph->view().metrics("source", metrics) == Result::SUCCESS);
        return std::ranges::any_of(metrics, [](const auto& metric) {
            return metric.name.starts_with("runtime:");
        });
    };
    SECTION("An interrupted sample stops collecting without another compositor poll") {
        std::atomic<bool> cancelled = false;
        auto sample = std::async(std::launch::async, [&] {
            return execute("inspect_block", R"({"name":"source","timing_ms":2000})", [&] {
                return cancelled.load();
            });
        });
        ShutdownOnFailure shutdown{bridge};
        PollBridge(bridge, sampling);
        REQUIRE(sampling());

        SECTION("Cancellation after a second command completes") {
            auto immediate = std::async(std::launch::async, [&] {
                return execute("inspect_block", R"({"name":"source"})", {});
            });
            ShutdownOnFailure stopOnFailure{bridge};
            PollBridge(bridge, [&] {
                return immediate.wait_for(0ms) == std::future_status::ready;
            });
            REQUIRE(immediate.wait_for(0ms) == std::future_status::ready);
            CHECK_FALSE(immediate.get().error);
            CHECK(sampling());
            cancelled.store(true);
            REQUIRE(sample.wait_for(1s) == std::future_status::ready);
            CHECK(sample.get().content.find("cancelled") != std::string::npos);
            stopOnFailure.done = true;
        }
        SECTION("Shutdown during a sample") {
            bridge.shutdown();
            REQUIRE(sample.wait_for(1s) == std::future_status::ready);
            CHECK(sample.get().content.find("shutting down") != std::string::npos);
        }
        shutdown.done = true;
    }

    CHECK_FALSE(sampling());
    bridge.shutdown();
    REQUIRE(graph->destroy() == Result::SUCCESS);
}

TEST_CASE("Workbench model metadata reaches automatic output budgets without overriding user limits",
          "[agent][compositor][models]") {
    DefaultCompositorState state;
    auto& settings = state.agent.settings;
    settings.provider = "OpenCode Go";
    settings.model = "deepseek-v4.1-flash";

    Settings::Intelligence::Model model;
    model.provider = settings.provider;
    model.id = settings.model;
    model.contextLength = 1000000;
    model.outputLength = 384000;
    settings.models.push_back(model);

    auto config = AgentRuntime::Chat(state.agent, {});
    CHECK(config.maxOutputTokens == 0);
    CHECK(config.modelOutputTokens == 384000);
    CHECK(config.contextLength == 1000000);

    settings.models.front().maxOutputTokens = 8192;
    config = AgentRuntime::Chat(state.agent, {});
    CHECK(config.maxOutputTokens == 8192);
    CHECK(config.modelOutputTokens == 384000);
}

TEST_CASE("A tool executor retains its graph across focus changes and rejects closed targets",
          "[agent][compositor][target]") {
    REQUIRE(Registry::DrainStaticRegistrations() == Result::SUCCESS);

    auto first = std::make_shared<Flowgraph>();
    auto second = std::make_shared<Flowgraph>();
    for (const auto& graph : {first, second}) {
        REQUIRE(graph->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
        REQUIRE(graph->blockCreate("source", "signal_generator", {}, {}, DeviceType::CPU,
                                  RuntimeType::NATIVE, "generic") == Result::SUCCESS);
    }

    DefaultCompositorState state;
    state.flowgraph.items = {{"first", first}, {"second", second}};
    state.interface.focusedFlowgraph = "first";

    std::vector<std::string> edited;
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueCommand = [](std::function<Result()> command, bool) {
        command();
    };
    callbacks.enqueueFlowgraphEdit = [&](FlowgraphEdit edit) {
        edited.push_back(edit.flowgraph);
        callbacks.enqueueCommand(std::move(edit.command), edit.silent);
    };

    AgentExecutor bridge(state, callbacks);
    auto executor = bridge.bind();
    state.interface.focusedFlowgraph = "second";

    const auto invoke = [&] {
        auto future = std::async(std::launch::async, [&] {
            return executor("apply_flowgraph_patch",
                            R"({"operations":[{"op":"set_node_layout","name":"source","x":123}]})",
                            {});
        });

        PollBridge(bridge, [&] {
            return future.wait_for(0ms) == std::future_status::ready;
        });
        if (future.wait_for(0ms) != std::future_status::ready) {
            bridge.shutdown();
        }

        return nlohmann::json::parse(future.get().content);
    };

    CHECK(invoke()["status"] == "success");
    CHECK(edited == std::vector<std::string>{"first"});

    Flowgraph::Metadata::NodeLayout layout;
    REQUIRE(first->metadata().get("node", layout, "source") == Result::SUCCESS);
    CHECK(layout.x == 123);
    CHECK_FALSE(second->metadata().has("node", "source"));

    state.flowgraph.items.erase("first");
    CHECK(invoke().contains("error"));
    CHECK_FALSE(second->metadata().has("node", "source"));
    CHECK(edited == std::vector<std::string>{"first"});

    bridge.shutdown();
    for (const auto& graph : {first, second}) {
        REQUIRE(graph->blockDestroy("source", false) == Result::SUCCESS);
        REQUIRE(graph->destroy() == Result::SUCCESS);
    }
}

TEST_CASE("Tools bound while the Start, Settings or Docs tab is active never touch the hidden flowgraph",
          "[agent][compositor][target]") {
    REQUIRE(Registry::DrainStaticRegistrations() == Result::SUCCESS);

    auto graph = std::make_shared<Flowgraph>();
    REQUIRE(graph->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    REQUIRE(graph->blockCreate("source", "signal_generator", {}, {}, DeviceType::CPU,
                              RuntimeType::NATIVE, "generic") == Result::SUCCESS);

    DefaultCompositorState state;
    state.flowgraph.items = {{"hidden", graph}};
    state.interface.focusedFlowgraph = "hidden";

    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueCommand = [](std::function<Result()> command, bool) {
        command();
    };
    callbacks.enqueueFlowgraphEdit = [&](FlowgraphEdit edit) {
        callbacks.enqueueCommand(std::move(edit.command), edit.silent);
    };

    AgentExecutor bridge(state, callbacks);

    const auto invoke = [&](F32 x) {
        auto executor = bridge.bind();
        const auto args = jst::fmt::format(
            R"({{"operations":[{{"op":"set_node_layout","name":"source","x":{}}}]}})", x);
        auto future = std::async(std::launch::async, [&] {
            return executor("apply_flowgraph_patch", args, {});
        });

        PollBridge(bridge, [&] {
            return future.wait_for(0ms) == std::future_status::ready;
        });
        if (future.wait_for(0ms) != std::future_status::ready) {
            bridge.shutdown();
        }

        return nlohmann::json::parse(future.get().content);
    };

    state.interface.settingsTab = true;
    state.interface.focusedTab = WorkspaceTab::Settings;
    REQUIRE_FALSE(state.activeFlowgraph().has_value());
    CHECK(invoke(111).contains("error"));
    CHECK_FALSE(graph->metadata().has("node", "source"));

    state.interface.startTab = true;
    state.interface.focusedTab = WorkspaceTab::Start;
    REQUIRE_FALSE(state.activeFlowgraph().has_value());
    CHECK(invoke(222).contains("error"));
    CHECK_FALSE(graph->metadata().has("node", "source"));

    state.interface.docsTab = true;
    state.interface.focusedTab = WorkspaceTab::Docs;
    REQUIRE_FALSE(state.activeFlowgraph().has_value());
    CHECK(invoke(444).contains("error"));
    CHECK_FALSE(graph->metadata().has("node", "source"));

    state.interface.focusedTab.reset();
    REQUIRE(state.activeFlowgraph() == "hidden");
    CHECK(invoke(333)["status"] == "success");

    Flowgraph::Metadata::NodeLayout layout;
    REQUIRE(graph->metadata().get("node", layout, "source") == Result::SUCCESS);
    CHECK(layout.x == 333);

    bridge.shutdown();
    REQUIRE(graph->blockDestroy("source", false) == Result::SUCCESS);
    REQUIRE(graph->destroy() == Result::SUCCESS);
}

TEST_CASE("Malformed open_example arguments return errors from the UI poll",
          "[agent][compositor][validation]") {
    DefaultCompositorState state;
    U64 queuedCommands = 0;
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueCommand = [&](std::function<Result()>, bool) {
        ++queuedCommands;
    };
    callbacks.enqueueFlowgraphEdit = [&](FlowgraphEdit edit) {
        callbacks.enqueueCommand(std::move(edit.command), edit.silent);
    };

    AgentExecutor bridge(state, callbacks);
    auto execute = bridge.bind();

    const auto cases = {
        R"({"key":null})",
        R"({"key":42})",
        R"({"key":true})",
        R"({"key":[]})",
        R"({"key":{}})",
        R"({"key":""})",
        "{}",
        "[]",
        "null",
        "{",
        R"({"key":"missing-example"})",
    };

    for (const auto* args : cases) {
        CAPTURE(args);

        auto result = std::async(std::launch::async, [&] {
            return execute("open_example", args, {});
        });
        ShutdownOnFailure guard{bridge};

        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (result.wait_for(0ms) != std::future_status::ready &&
               std::chrono::steady_clock::now() < deadline) {
            REQUIRE_NOTHROW(bridge.poll());
            std::this_thread::sleep_for(1ms);
        }
        REQUIRE(result.wait_for(0ms) == std::future_status::ready);

        const auto reply = result.get();
        const auto body = nlohmann::json::parse(reply.content);
        REQUIRE(body.contains("error"));
        CHECK(body["error"].is_string());
        CHECK(reply.images.empty());
        CHECK(queuedCommands == 0);
        CHECK_FALSE(state.interface.pendingFocusedFlowgraph.has_value());

        guard.done = true;
    }
}

TEST_CASE("Tile tools list placeable tiles and arrange them through layout mail",
          "[agent][compositor][tiles]") {
    REQUIRE(Registry::DrainStaticRegistrations() == Result::SUCCESS);

    auto graph = std::make_shared<Flowgraph>();
    REQUIRE(graph->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    REQUIRE(graph->blockCreate("source", "signal_generator", {}, {}, DeviceType::CPU,
                                RuntimeType::NATIVE, "generic") == Result::SUCCESS);

    DefaultCompositorState state;
    state.flowgraph.items["graph"] = graph;
    state.flowgraph.layouts["graph"] = TileMeta{.pane = "flowgraph"};
    state.interface.focusedFlowgraph = "graph";

    std::vector<Mail> mails;
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueMail = [&](Mail&& mail) {
        mails.push_back(std::move(mail));
    };
    callbacks.enqueueCommand = [](std::function<Result()> command, bool) {
        command();
    };

    AgentExecutor bridge(state, callbacks);
    auto executor = bridge.bind();
    const auto invoke = [&](const std::string& name, const std::string& args) {
        auto future = std::async(std::launch::async, [&] {
            return executor(name, args, {});
        });
        PollBridge(bridge, [&] {
            return future.wait_for(0ms) == std::future_status::ready;
        });
        if (future.wait_for(0ms) != std::future_status::ready) {
            bridge.shutdown();
        }
        return nlohmann::json::parse(future.get().content);
    };

    const auto listed = invoke("inspect_tiles", "{}");
    CHECK(listed["layout"]["tile"] == "flowgraph");
    REQUIRE(listed["unplaced"].size() == 1);
    CHECK(listed["unplaced"][0]["tile"] == "config:source");

    const auto arranged = invoke("arrange_tiles", R"({"layout":{"split":"row","children":[
        {"tile":"flowgraph","minimized":true},
        {"split":"column","size":300,"children":[{"tile":"config:source"}]}]}})");
    CHECK(arranged["opened"] == nlohmann::json::array({"config:source"}));
    CHECK(arranged["closed"].empty());
    REQUIRE(mails.size() == 2);

    const auto* detach = mails[0].getIf<MailSetConfigDetached>();
    REQUIRE(detach != nullptr);
    CHECK(detach->block == "source");
    CHECK(detach->detached);

    const auto* layout = mails[1].getIf<MailSetFlowgraphLayout>();
    REQUIRE(layout != nullptr);
    CHECK(layout->track);
    REQUIRE(layout->tiles.has_value());
    CHECK(IsTileLayout(*layout->tiles));
    REQUIRE(layout->tiles->children.has_value());
    REQUIRE(layout->tiles->children->size() == 2);
    CHECK(layout->tiles->children->at(0).minimized == true);
    CHECK(layout->tiles->children->at(1).pane == "config:source");
    CHECK(layout->tiles->children->at(1).size == 300.0f);

    mails.clear();
    CHECK(invoke("arrange_tiles", R"({"layout":{"tile":"surface:source:missing"}})").contains("error"));
    CHECK(invoke("arrange_tiles", R"({"layout":{"tile":"config:source"}})").contains("error"));
    CHECK(invoke("arrange_tiles", R"({"layout":{"split":"row","children":[
        {"tile":"flowgraph"},{"tile":"flowgraph"}]}})").contains("error"));
    CHECK(mails.empty());

    ConfigMeta config;
    config.detached = true;
    REQUIRE(graph->metadata().set("config", config, "source") == Result::SUCCESS);
    const auto closed = invoke("arrange_tiles", R"({"layout":{"tile":"flowgraph"}})");
    CHECK(closed["closed"] == nlohmann::json::array({"config:source"}));
    REQUIRE(mails.size() == 2);
    const auto* attach = mails[0].getIf<MailSetConfigDetached>();
    REQUIRE(attach != nullptr);
    CHECK_FALSE(attach->detached);

    invoke("arrange_tiles", R"({"layout":{"split":"row","children":[{"tile":"flowgraph"},{"tile":"config:source"}]}})");
    REQUIRE(mails.size() == 4);
    const auto* reopen = mails[2].getIf<MailSetConfigDetached>();
    REQUIRE(reopen != nullptr);
    CHECK(reopen->detached);

    bridge.shutdown();
    REQUIRE(graph->blockDestroy("source", false) == Result::SUCCESS);
    REQUIRE(graph->destroy() == Result::SUCCESS);
}

TEST_CASE("Flowgraph tools list favorite and recent files and open them through the open mail",
          "[agent][compositor][flowgraphs]") {
    auto focused = std::make_shared<Flowgraph>();
    auto opened = std::make_shared<Flowgraph>();
    auto blank = std::make_shared<Flowgraph>();

    DefaultCompositorState state;
    state.flowgraph.items["focused"] = focused;
    state.interface.focusedFlowgraph = "focused";
    state.interface.favoriteFlowgraphs = {{.path = "/flowgraphs/hf.yml", .title = "HF Dashboard"}};
    state.interface.recentFlowgraphs = {
        {.path = "/flowgraphs/ism.yml", .title = "ISM"},
        {.path = "/flowgraphs/hf.yml", .title = "HF Dashboard"},
        {.path = "/flowgraphs/untitled.yml"},
    };

    std::vector<Mail> mails;
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueMail = [&](Mail&& mail) {
        mails.push_back(std::move(mail));
    };

    AgentExecutor bridge(state, callbacks);
    auto executor = bridge.bind();
    const auto invoke = [&](const std::string& name, const std::string& args, const auto& respond) {
        auto future = std::async(std::launch::async, [&] {
            return executor(name, args, {});
        });
        PollBridge(bridge, [&] {
            respond();
            return future.wait_for(0ms) == std::future_status::ready;
        });
        if (future.wait_for(0ms) != std::future_status::ready) {
            bridge.shutdown();
        }
        return nlohmann::json::parse(future.get().content);
    };
    const auto idle = [] {};
    const auto complete = [&](Result result, std::shared_ptr<Flowgraph> flowgraph) {
        return [&, result, flowgraph] {
            for (auto& mail : mails) {
                auto* open = mail.getIf<MailOpenFlowgraphPath>();
                if (open && open->onComplete) {
                    std::exchange(open->onComplete, {})(result, flowgraph);
                }
            }
        };
    };

    const auto listed = invoke("list_flowgraphs", "{}", idle);
    REQUIRE(listed["flowgraphs"].size() == 3);
    CHECK(listed["flowgraphs"][0] == nlohmann::json({
        {"path", "/flowgraphs/hf.yml"}, {"title", "HF Dashboard"}, {"favorite", true}, {"recent", true}}));
    CHECK(listed["flowgraphs"][1] == nlohmann::json({
        {"path", "/flowgraphs/ism.yml"}, {"title", "ISM"}, {"favorite", false}, {"recent", true}}));
    CHECK(listed["flowgraphs"][2] == nlohmann::json({
        {"path", "/flowgraphs/untitled.yml"}, {"favorite", false}, {"recent", true}}));

    CHECK(invoke("open_flowgraph", R"({"path":"/elsewhere/other.yml"})", idle).contains("error"));
    CHECK(invoke("open_flowgraph", R"({"path":42})", idle).contains("error"));
    CHECK(invoke("open_flowgraph", R"({"path":"/flowgraphs/ism.yml","extra":1})", idle).contains("error"));
    CHECK(mails.empty());

    const auto missing = invoke("open_flowgraph", R"({"path":"/flowgraphs/ism.yml"})",
                                complete(Result::ERROR, nullptr));
    CHECK(missing["error"] == "Could not open flowgraph '/flowgraphs/ism.yml'.");
    REQUIRE(mails.size() == 1);
    CHECK(mails[0].get<MailOpenFlowgraphPath>().path == "/flowgraphs/ism.yml");

    mails.clear();
    const auto empty = invoke("open_flowgraph", R"({"path":"/flowgraphs/ism.yml"})",
                              complete(Result::ERROR, blank));
    CHECK(empty["error"] == "Could not load flowgraph '/flowgraphs/ism.yml'. An empty graph was opened in "
                           "its place and is now selected.");
    CHECK(invoke("inspect_tiles", "{}", idle)["error"] == "The graph selected for this turn was closed.");
    state.flowgraph.items["blank"] = blank;

    mails.clear();
    const auto success = invoke("open_flowgraph", R"({"path":"/flowgraphs/hf.yml"})",
                                complete(Result::SUCCESS, opened));
    CHECK(success == nlohmann::json({{"opened", "/flowgraphs/hf.yml"}}));
    REQUIRE(mails.size() == 1);

    const auto bound = invoke("inspect_tiles", "{}", idle);
    CHECK(bound["error"] == "The graph selected for this turn was closed.");

    bridge.shutdown();
}

TEST_CASE("Flowgraph tools list open graphs and focus one through the focus mail",
          "[agent][compositor][flowgraphs]") {
    auto first = std::make_shared<Flowgraph>();
    auto second = std::make_shared<Flowgraph>();
    REQUIRE(first->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
    REQUIRE(second->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);

    DefaultCompositorState state;
    state.flowgraph.items["first"] = first;
    state.flowgraph.items["second"] = second;
    state.interface.focusedFlowgraph = "first";

    std::vector<Mail> mails;
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueMail = [&](Mail&& mail) {
        mails.push_back(std::move(mail));
    };

    AgentExecutor bridge(state, callbacks);
    auto executor = bridge.bind();
    const auto invoke = [&](const std::string& name, const std::string& args) {
        auto future = std::async(std::launch::async, [&] {
            return executor(name, args, {});
        });
        PollBridge(bridge, [&] {
            return future.wait_for(0ms) == std::future_status::ready;
        });
        if (future.wait_for(0ms) != std::future_status::ready) {
            bridge.shutdown();
        }
        return nlohmann::json::parse(future.get().content);
    };

    const auto listed = invoke("list_open_flowgraphs", "{}");
    CHECK(listed["selected"] == "first");
    REQUIRE(listed["flowgraphs"].size() == 2);
    CHECK(listed["flowgraphs"][0]["flowgraph"] == "first");
    CHECK(listed["flowgraphs"][1]["flowgraph"] == "second");
    CHECK_FALSE(listed["flowgraphs"][0].contains("path"));

    const auto unknown = invoke("focus_flowgraph", R"({"flowgraph":"missing"})");
    CHECK(unknown["error"] == "Flowgraph 'missing' is not open. Use an exact identifier from list_open_flowgraphs.");
    CHECK(invoke("focus_flowgraph", R"({"flowgraph":5})").contains("error"));
    CHECK(invoke("focus_flowgraph", R"({"graph":"second"})").contains("error"));
    CHECK(mails.empty());

    const auto focused = [&](const std::string& flowgraph) {
        mails.clear();
        const auto reply = invoke("focus_flowgraph", nlohmann::json({{"flowgraph", flowgraph}}).dump());
        REQUIRE(mails.size() == 1);
        const auto* focus = mails[0].getIf<MailFocusFlowgraph>();
        REQUIRE(focus != nullptr);
        CHECK(focus->flowgraph == flowgraph);
        CHECK(focus->reveal);
        return reply;
    };

    CHECK(focused("first") == nlohmann::json({{"focused", "first"}}));
    CHECK(invoke("list_open_flowgraphs", "{}")["selected"] == "first");

    CHECK(focused("second") == nlohmann::json({{"focused", "second"}}));
    CHECK(invoke("list_open_flowgraphs", "{}")["selected"] == "second");

    FlowgraphActions actions(state, callbacks);
    REQUIRE(actions.handle(mails[0].get<MailFocusFlowgraph>()) == Result::SUCCESS);
    CHECK(state.interface.focusedFlowgraph == "second");
    CHECK(state.interface.requestedFlowgraph == "second");
    CHECK(state.interface.flowgraphRequests == 1);
    REQUIRE(actions.handle(MailFocusFlowgraph{.flowgraph = "first"}) == Result::SUCCESS);
    CHECK(state.interface.focusedFlowgraph == "first");
    CHECK(state.interface.requestedFlowgraph == "second");
    CHECK(state.interface.flowgraphRequests == 1);

    mails.clear();
    auto followed = bridge.focused();
    auto mcp = std::async(std::launch::async, [&] {
        return followed("list_open_flowgraphs", "{}", {});
    });
    PollBridge(bridge, [&] {
        return mcp.wait_for(0ms) == std::future_status::ready;
    });
    REQUIRE(mcp.wait_for(0ms) == std::future_status::ready);
    CHECK(nlohmann::json::parse(mcp.get().content)["selected"] == "first");

    bridge.shutdown();
    REQUIRE(first->destroy() == Result::SUCCESS);
    REQUIRE(second->destroy() == Result::SUCCESS);
}

TEST_CASE("Agent tools return fresh rendered bounds without changing automatic sizing",
          "[agent][compositor][bounds]") {
    REQUIRE(Registry::DrainStaticRegistrations() == Result::SUCCESS);

    auto graph = std::make_shared<Flowgraph>();
    REQUIRE(graph->create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);

    DefaultCompositorState state;
    state.flowgraph.items["focused"] = graph;
    state.interface.focusedFlowgraph = "focused";

    std::vector<std::function<Result()>> commands;
    DefaultCompositorCallbacks callbacks;
    callbacks.enqueueCommand = [&](std::function<Result()> command, bool) {
        commands.push_back(std::move(command));
    };
    callbacks.enqueueFlowgraphEdit = [&](FlowgraphEdit edit) {
        callbacks.enqueueCommand(std::move(edit.command), edit.silent);
    };

    AgentExecutor bridge(state, callbacks);

    const auto invoke = [&](const std::string& tool,
                            const std::string& args,
                            const std::function<AgentExecutor::Layouts()>& render) {
        auto execute = bridge.bind();
        auto result = std::async(std::launch::async, [&] {
            return execute(tool, args, {});
        });
        ShutdownOnFailure guard{bridge};

        PollBridge(bridge, [&] {
            return !commands.empty();
        });
        REQUIRE(commands.size() == 1);

        auto command = std::move(commands.front());
        commands.clear();
        REQUIRE(command() == Result::SUCCESS);

        Measure(bridge, Bounds("focused", {-100.0f, -100.0f, 999.0f, 999.0f}, {983.0f, 983.0f}));
        REQUIRE(result.wait_for(0ms) == std::future_status::timeout);

        for (U64 frame = 0; frame < 8 && result.wait_for(0ms) != std::future_status::ready; ++frame) {
            if (render) {
                Measure(bridge, render());
            } else {
                bridge.poll();
            }
        }
        REQUIRE(result.wait_for(1s) == std::future_status::ready);

        auto body = nlohmann::json::parse(result.get().content);
        guard.done = true;
        return body;
    };

    const auto render = [] {
        return Bounds("focused", {20.0f, 30.0f, 236.0f, 186.0f}, {220.0f, 170.0f});
    };
    const nlohmann::json expected = {
        {"x", 20.0f},
        {"y", 30.0f},
        {"width", 236.0f},
        {"height", 186.0f},
    };

    const auto created = invoke("apply_flowgraph_patch", R"({"operations":[
        {"op":"create_block","type":"signal_generator","name":"source","ref":"new"},
        {"op":"set_node_layout","name":"$new","x":20,"y":30}
    ]})", render);
    REQUIRE(created["status"] == "success");
    for (const auto& result : created["results"]) {
        CHECK(result["node"]["x"] == 20.0f);
        CHECK_FALSE(result["node"].contains("width"));
        CHECK_FALSE(result["node"].contains("height"));
        CHECK(result["layout_status"] == "measured");
        CHECK(result["bounds"] == expected);
    }

    const auto inspected = invoke("inspect_block", R"({"name":"source"})", render);
    CHECK(inspected["layout_status"] == "measured");
    CHECK(inspected["bounds"] == expected);

    for (const auto* detail : {"summary", "full", "routing"}) {
        const auto args = nlohmann::json({{"detail", detail}, {"sink", "source"}}).dump();
        const auto inspectedGraph = invoke("inspect_flowgraph", args, render);

        const bool routing = std::string(detail) == "routing";
        const auto& blocks = routing ? inspectedGraph["active_route"]["blocks"] : inspectedGraph["blocks"];
        CHECK(blocks[0]["bounds"] == expected);
    }

    const auto hidden = invoke("inspect_block", R"({"name":"source"})", {});
    CHECK(hidden["layout_status"] == "pending");
    CHECK(hidden["bounds"].is_null());

    const auto wrongGraph = invoke("inspect_block", R"({"name":"source"})", [] {
        return Bounds("other", {20.0f, 30.0f, 236.0f, 186.0f}, {220.0f, 170.0f});
    });
    CHECK(wrongGraph["layout_status"] == "pending");
    CHECK(wrongGraph["bounds"].is_null());

    const auto partial = invoke("apply_flowgraph_patch", R"({"operations":[
        {"op":"set_node_layout","name":"source","x":20},
        {"op":"delete_block","name":"missing"}
    ]})", render);
    CHECK(partial["status"] == "partial");
    CHECK(partial["results"][0]["bounds"] == expected);

    Flowgraph::Metadata::NodeLayout saved;
    REQUIRE(graph->metadata().get("node", saved, "source") == Result::SUCCESS);
    CHECK(saved.width == 0.0f);
    CHECK(saved.height == 0.0f);
    CHECK_FALSE(graph->metadata().has("bounds", "source"));

    REQUIRE(graph->blockDestroy("source", false) == Result::SUCCESS);
    REQUIRE(graph->destroy() == Result::SUCCESS);
}

TEST_CASE("Intelligence sub-pages open and focus the settings tab through the shared settings path",
          "[agent][compositor][settings]") {
    DefaultCompositorState state;
    state.agent.settings.enabled = false;
    state.interface.startTab = true;
    state.interface.focusedTab = WorkspaceTab::Start;
    state.settings.registryPage = RegistryPage::AddPlugin;
    DefaultCompositorCallbacks callbacks;
    AgentRuntime runtime(state, callbacks);
    AgentActions actions(state, callbacks, runtime);

    REQUIRE(actions.handle(MailOpenAgentProviderEditor{}) == Result::SUCCESS);
    CHECK(state.interface.settingsTab);
    CHECK(state.settingsTabActive());
    CHECK_FALSE(state.startTabActive());
    CHECK(state.interface.settingsTabRequests == 1);
    CHECK(state.settings.section == SettingsSection::Intelligence);
    CHECK(state.settings.intelligencePage == IntelligencePage::Provider);
    CHECK(state.settings.registryPage == RegistryPage::Overview);

    REQUIRE(actions.handle(MailOpenAgentModelPicker{}) == Result::SUCCESS);
    CHECK(state.interface.settingsTabRequests == 2);
    CHECK(state.settings.intelligencePage == IntelligencePage::AddModel);
}

TEST_CASE("A reply that finishes while the assistant is hidden stays unread until the chat is shown",
          "[agent][compositor][unread]") {
    DefaultCompositorState state;
    state.agent.settings.enabled = true;
    state.agent.settings.models.clear();
    DefaultCompositorCallbacks callbacks;
    AgentRuntime runtime(state, callbacks);
    AgentActions actions(state, callbacks, runtime);
    auto& conversation = state.agent.chat.conversation;
    const auto reply = [&](bool visible) {
        state.agent.ui.visible = visible;
        conversation.streaming = true;
        actions.reconcile();
        conversation.messages.push_back(std::make_shared<const Agent::Session::Entry>());
        conversation.streaming = false;
        actions.reconcile();
    };

    reply(true);
    CHECK_FALSE(state.agent.ui.unread);

    reply(false);
    CHECK(state.agent.ui.unread);
    actions.reconcile();
    CHECK(state.agent.ui.unread);

    state.plugins.details = "alpha";
    REQUIRE(actions.handle(MailSetAgentChatVisible{.value = true}) == Result::SUCCESS);
    CHECK_FALSE(state.agent.ui.unread);
    CHECK(state.plugins.details.empty());

    reply(false);
    CHECK(state.agent.ui.unread);
    REQUIRE(actions.handle(MailSetAgentChatVisible{.value = true}) == Result::SUCCESS);
    state.plugins.details = "alpha";
    reply(true);
    CHECK(state.agent.ui.unread);
    state.plugins.details.clear();
    conversation.messages.clear();
    actions.reconcile();
    CHECK_FALSE(state.agent.ui.unread);
}

#if defined(JETSTREAM_LOADER_CPPHTTPLIB_AVAILABLE)

TEST_CASE("Missing environment provider keys block requests instead of allowing anonymous access",
          "[agent][compositor][authentication]") {
    AgentTest::ProviderServer server;
    std::atomic<int> requests{0};
    std::atomic<bool> authenticated{false};
    server.server.Post("/chat", [&](const auto& request, auto& response) {
        ++requests;
        authenticated = request.get_header_value("Authorization") == "Bearer external-test-key";
        response.set_content(AgentTest::Sse::Delta({{"content", "Hello"}}) + AgentTest::Sse::Done(),
                             "text/event-stream");
    });
    server.server.Get("/models", [&](const auto&, auto& response) {
        ++requests;
        response.set_content(R"({"data":[{"id":"test-model"}]})", "application/json");
    });
    server.start();

    TestSupport::ScopedEnvironment environment("CYBERETHER_TEST_PROVIDER_API_KEY");
    Settings::Intelligence::Provider provider{
        .name = "Local",
        .host = server.origin,
        .chatPath = "/chat",
        .modelsPath = "/models",
        .apiKeyEnv = environment.name(),
    };

    REQUIRE(environment.set("external-test-key\n"));
    const auto client = AgentProviders::Client(provider);
    const std::vector<Agent::Provider::Message> messages{{.role = "user", .content = "Hello"}};
    Agent::Provider::Response response;
    REQUIRE(client->stream(AgentTest::Request(messages), {}, response) == Result::SUCCESS);
    CHECK(authenticated.load());
    REQUIRE(requests.load() == 1);

    for (const auto& value : {std::optional<std::string>{}, std::optional<std::string>{" \t\r\n"}}) {
        REQUIRE(environment.set(value));
        CHECK(client->stream(AgentTest::Request(messages), {}, response) == Result::ERROR);
        CHECK(response.error.kind == Agent::Provider::Error::Kind::MissingCredentials);

        std::vector<Agent::Provider::Model> models;
        Agent::Provider::Error error;
        CHECK(client->models(models, &error) == Result::ERROR);
        CHECK(error.kind == Agent::Provider::Error::Kind::MissingCredentials);
        CHECK(requests.load() == 1);
    }

    REQUIRE(environment.set("external-test-key\n"));
    REQUIRE(client->stream(AgentTest::Request(messages), {}, response) == Result::SUCCESS);
    CHECK(authenticated.load());
    CHECK(requests.load() == 2);

    provider.apiKeyEnv.clear();
    REQUIRE(AgentProviders::Client(provider)->stream(AgentTest::Request(messages), {}, response) == Result::SUCCESS);
    CHECK_FALSE(authenticated.load());
    CHECK(requests.load() == 3);
}

TEST_CASE("Model discovery failures reach the model picker with provider diagnostics",
          "[agent][compositor][models]") {
    AgentTest::ProviderServer provider;
    provider.server.Get("/models", [](const auto&, auto& response) {
        response.status = 503;
        response.set_content(R"({"error":{"message":"Catalog maintenance"}})", "application/json");
    });
    provider.start();

    DefaultCompositorState state;
    state.agent.settings.enabled = true;
    state.agent.settings.customProviders.push_back({
        .name = "Local",
        .host = provider.origin,
        .chatPath = "/chat",
        .modelsPath = "/models",
    });

    DefaultCompositorCallbacks callbacks;
    AgentRuntime runtime(state, callbacks);
    AgentActions actions(state, callbacks, runtime);

    actions.refresh();
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (state.agent.catalog.loading && std::chrono::steady_clock::now() < deadline) {
        actions.reconcile();
        std::this_thread::sleep_for(1ms);
    }
    REQUIRE_FALSE(state.agent.catalog.loading);

    PresenterContext context{state, callbacks};
    const auto config = IntelligenceModelPresenter(context).build();
    REQUIRE(config.warning);
    REQUIRE(config.status.find("HTTP 503") != std::string::npos);
    REQUIRE(config.status.find("Catalog maintenance") != std::string::npos);
    REQUIRE(config.status.find("API key") == std::string::npos);
}

TEST_CASE("Shutdown cancels in-flight model discovery and connection tests", "[agent][compositor][models]") {
    AgentTest::ProviderServer provider;
    std::atomic<int> entered{0};
    std::promise<void> release;
    auto released = release.get_future().share();
    provider.server.Get("/models", [&](const auto&, auto& response) {
        const auto provide = [&](size_t, httplib::DataSink& sink) {
            ++entered;
            released.wait();
            sink.done();
            return true;
        };
        response.set_chunked_content_provider("application/json", provide);
    });
    provider.start();

    const Settings::Intelligence::Provider local{
        .name = "Local",
        .host = provider.origin,
        .chatPath = "/chat",
        .modelsPath = "/models",
    };

    DefaultCompositorState state;
    state.agent.settings.enabled = true;
    state.agent.settings.customProviders.push_back(local);

    DefaultCompositorCallbacks callbacks;
    AgentRuntime runtime(state, callbacks);
    AgentActions actions(state, callbacks, runtime);

    actions.refresh();
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (entered.load() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    REQUIRE(entered.load() == 1);

    const auto start = std::chrono::steady_clock::now();
    actions.shutdown();
    REQUIRE(std::chrono::steady_clock::now() - start < 1s);
    REQUIRE_FALSE(state.agent.catalog.loading);
    REQUIRE(state.agent.catalog.models.empty());

    std::atomic<bool> abort{false};
    auto test = std::async(std::launch::async, [&] {
        return AgentProviders::Test(local, "", std::nullopt, [&] {
            return abort.load();
        });
    });
    while (entered.load() < 2 && std::chrono::steady_clock::now() < deadline + 3s) {
        std::this_thread::sleep_for(1ms);
    }
    REQUIRE(entered.load() == 2);
    abort.store(true);
    REQUIRE(test.wait_for(1s) == std::future_status::ready);
    REQUIRE_FALSE(test.get().first);

    release.set_value();
    provider.stop();
}

namespace {

class GatedProvider {
 public:
    GatedProvider() {
        server.server.Post("/chat", [this](const httplib::Request& request, httplib::Response& response) {
            const auto body = nlohmann::json::parse(request.body);
            std::unique_lock lock(mutex);
            const U64 index = prompts.size();
            prompts.push_back(body["messages"].back()["content"].dump());
            changed.notify_all();
            changed.wait_for(lock, 5s, [&] {
                return closing || verdicts.contains(index);
            });
            const int status = verdicts.contains(index) ? verdicts.at(index) : 401;
            lock.unlock();

            if (status == 200) {
                response.set_content(AgentTest::Sse::Delta({{"content", "Done."}}) + AgentTest::Sse::Done(),
                                     "text/event-stream");
                return;
            }
            response.status = status;
            response.set_content(R"({"error":{"message":"Rejected"}})", "application/json");
        });
        server.start();
    }

    ~GatedProvider() {
        {
            std::lock_guard lock(mutex);
            closing = true;
        }
        changed.notify_all();
        server.stop();
    }

    std::string origin() const {
        return server.origin;
    }

    void release(int status) {
        {
            std::lock_guard lock(mutex);
            verdicts[prompts.size() - 1] = status;
        }
        changed.notify_all();
    }

    std::vector<std::string> received() {
        std::lock_guard lock(mutex);
        return prompts;
    }

 private:
    AgentTest::ProviderServer server;
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<std::string> prompts;
    std::map<U64, int> verdicts;
    bool closing = false;
};

struct ChatSteerRig {
    GatedProvider provider;
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    AgentRuntime runtime{state, callbacks};
    AgentActions actions{state, callbacks, runtime};

    ChatSteerRig() {
        auto& settings = state.agent.settings;
        settings.enabled = true;
        settings.customProviders = {{
            .name = "Local",
            .host = provider.origin(),
            .chatPath = "/chat",
            .modelsPath = "/models",
        }};
        settings.models.clear();
        settings.provider = "Local";
        settings.model = AgentTest::ProviderServer::modelValue;
        state.agent.ui.visible = true;
    }

    ~ChatSteerRig() {
        runtime.shutdown();
    }

    void submit(const std::string& text) {
        REQUIRE(actions.handle(MailSubmitAgentChat{.composer = AgentComposer::Dock, .text = text}) ==
                Result::SUCCESS);
    }

    template<typename Done>
    bool pump(const Done& done) {
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (!done()) {
            if (std::chrono::steady_clock::now() > deadline) {
                return false;
            }
            runtime.poll();
            actions.reconcile();
            std::this_thread::sleep_for(1ms);
        }
        return true;
    }

    bool requested(U64 count) {
        return pump([&] {
            return provider.received().size() == count;
        });
    }

    bool idle(U64 messages) {
        const auto& conversation = state.agent.chat.conversation;
        return pump([&] {
            return !conversation.streaming && conversation.messages.size() == messages;
        });
    }

    void settle() {
        const auto deadline = std::chrono::steady_clock::now() + 100ms;
        while (std::chrono::steady_clock::now() < deadline) {
            runtime.poll();
            actions.reconcile();
            std::this_thread::sleep_for(1ms);
        }
    }

    bool asked(U64 index, const std::string& text) {
        const auto prompts = provider.received();
        return index < prompts.size() && prompts[index].find(text) != std::string::npos;
    }

    std::vector<std::string> pending() const {
        std::vector<std::string> texts;
        for (const auto& entry : state.agent.chat.conversation.pending) {
            texts.push_back(entry.text);
        }
        return texts;
    }
};

}  // namespace

TEST_CASE("Chat messages submitted while a turn runs steer it and continue after its answer",
          "[agent][compositor][steer]") {
    ChatSteerRig rig;
    rig.submit("alpha");
    REQUIRE(rig.requested(1));
    CHECK(rig.asked(0, "alpha"));

    rig.submit("bravo");
    rig.submit("charlie");
    CHECK(rig.state.agent.chat.dockAccepted == 3);
    REQUIRE(rig.pump([&] {
        return rig.pending() == std::vector<std::string>{"bravo", "charlie"};
    }));
    CHECK(rig.provider.received().size() == 1);

    rig.provider.release(200);
    REQUIRE(rig.requested(2));
    CHECK(rig.asked(1, "bravo"));
    CHECK(rig.asked(1, "charlie"));
    rig.provider.release(200);
    REQUIRE(rig.idle(4));
    CHECK(rig.pending().empty());
    CHECK(rig.state.agent.chat.conversation.messages[2]->user);
}

TEST_CASE("A failed turn keeps pending steers until the next submit sends them first",
          "[agent][compositor][steer]") {
    ChatSteerRig rig;
    rig.submit("alpha");
    REQUIRE(rig.requested(1));
    rig.submit("bravo");

    rig.provider.release(401);
    REQUIRE(rig.idle(2));
    rig.settle();
    CHECK(rig.provider.received().size() == 1);
    CHECK(rig.pending() == std::vector<std::string>{"bravo"});

    rig.submit("charlie");
    CHECK(rig.state.agent.chat.dockAccepted == 3);
    REQUIRE(rig.requested(2));
    CHECK(rig.asked(1, "bravo"));
    CHECK(rig.asked(1, "charlie"));
    rig.provider.release(200);
    REQUIRE(rig.idle(4));
    CHECK(rig.pending().empty());
}

TEST_CASE("Stopping a turn keeps pending steers until Resume sends them", "[agent][compositor][steer]") {
    ChatSteerRig rig;
    rig.submit("alpha");
    REQUIRE(rig.requested(1));
    rig.submit("bravo");

    REQUIRE(rig.actions.handle(MailCancelAgentChat{}) == Result::SUCCESS);
    REQUIRE(rig.idle(2));
    rig.settle();
    CHECK(rig.provider.received().size() == 1);
    CHECK(rig.pending() == std::vector<std::string>{"bravo"});

    REQUIRE(rig.actions.handle(MailResumeAgentChat{}) == Result::SUCCESS);
    REQUIRE(rig.requested(2));
    CHECK(rig.asked(1, "bravo"));
    rig.provider.release(200);
    REQUIRE(rig.idle(4));
    CHECK(rig.pending().empty());
}

TEST_CASE("Withdrawing a pending steer keeps it out of the turn", "[agent][compositor][steer]") {
    ChatSteerRig rig;
    rig.submit("alpha");
    REQUIRE(rig.requested(1));
    rig.submit("bravo");
    rig.submit("charlie");
    REQUIRE(rig.pump([&] {
        return rig.pending().size() == 2;
    }));

    const auto bravo = rig.state.agent.chat.conversation.pending.front().key;
    REQUIRE(rig.actions.handle(MailWithdrawAgentChat{.key = bravo}) == Result::SUCCESS);
    REQUIRE(rig.pump([&] {
        return rig.pending() == std::vector<std::string>{"charlie"};
    }));

    rig.provider.release(200);
    REQUIRE(rig.requested(2));
    CHECK(rig.asked(1, "charlie"));
    CHECK_FALSE(rig.asked(1, "bravo"));
    rig.provider.release(200);
    REQUIRE(rig.idle(4));
}

TEST_CASE("Clearing the chat drops pending steers and switching models keeps them", "[agent][compositor][steer]") {
    TestSupport::SettingsSandbox sandbox("agent-chat-steer");
    sandbox.require();
    ChatSteerRig rig;
    rig.submit("alpha");
    REQUIRE(rig.requested(1));
    rig.submit("bravo");

    REQUIRE(rig.actions.handle(MailSelectAgentModel{.provider = "Local", .model = "other-model"}) == Result::SUCCESS);
    REQUIRE(rig.pump([&] {
        return rig.pending() == std::vector<std::string>{"bravo"};
    }));

    REQUIRE(rig.actions.handle(MailClearAgentChat{}) == Result::SUCCESS);
    REQUIRE(rig.idle(0));
    rig.settle();
    CHECK(rig.pending().empty());
    CHECK(rig.provider.received().size() == 1);

    rig.submit("charlie");
    REQUIRE(rig.requested(2));
    CHECK(rig.asked(1, "charlie"));
    rig.provider.release(200);
    REQUIRE(rig.idle(2));
}

TEST_CASE("Voice mode refuses chat submits instead of steering", "[agent][compositor][steer]") {
    ChatSteerRig rig;
    rig.submit("alpha");
    REQUIRE(rig.requested(1));
    rig.state.agent.ui.voiceVisible = true;
    rig.submit("bravo");
    rig.settle();
    CHECK(rig.pending().empty());
    CHECK(rig.state.agent.chat.dockAccepted == 1);
    rig.state.agent.ui.voiceVisible = false;
    rig.provider.release(200);
    REQUIRE(rig.idle(2));
    rig.settle();
    CHECK(rig.provider.received().size() == 1);
}

TEST_CASE("A due scheduled prompt waits for the running turn and then starts its own",
          "[core][compositor][agent][schedule]") {
    ChatSteerRig rig;
    rig.submit("alpha");
    REQUIRE(rig.requested(1));

    const auto past = AgentSchedule::Clock::now() - 2s;
    const auto scheduled = AgentSchedule(rig.state, rig.callbacks).execute("schedule_prompt",
                                                                           R"({"prompt":"check the spectrum","delay_seconds":1})",
                                                                           past);
    REQUIRE_FALSE(scheduled.error);
    rig.settle();
    CHECK(rig.provider.received().size() == 1);
    CHECK(rig.pending().empty());

    rig.provider.release(200);
    REQUIRE(rig.requested(2));
    CHECK(rig.asked(1, "[Scheduled prompt 1] check the spectrum"));
    CHECK(rig.state.agent.schedule.prompts.empty());
    rig.provider.release(200);
    REQUIRE(rig.idle(4));
    rig.settle();
    CHECK(rig.provider.received().size() == 2);
}

TEST_CASE("A due scheduled prompt leaves paused messages for the user to resume",
          "[core][compositor][agent][schedule]") {
    ChatSteerRig rig;
    rig.submit("alpha");
    REQUIRE(rig.requested(1));
    rig.submit("bravo");

    const AgentSchedule schedule(rig.state, rig.callbacks);
    const auto past = AgentSchedule::Clock::now() - 2s;
    REQUIRE_FALSE(schedule.execute("schedule_prompt", R"({"prompt":"check","delay_seconds":1})", past).error);
    REQUIRE(rig.actions.handle(MailCancelAgentChat{}) == Result::SUCCESS);
    REQUIRE(rig.idle(2));
    rig.settle();
    CHECK(rig.provider.received().size() == 1);
    CHECK(rig.pending() == std::vector<std::string>{"bravo"});
    CHECK(rig.state.agent.schedule.prompts.size() == 1);
}

#endif
