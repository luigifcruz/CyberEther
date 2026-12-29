#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "jetstream/config.hh"
#include "compositor/default/support/agent/connectors_auth.hh"
#include "tools/oauth.hh"

#if defined(JETSTREAM_LOADER_CPPHTTPLIB_AVAILABLE)
#include "agent_provider.hh"
#include "environment.hh"
#include "compositor/default/actions/agent.hh"
#include "compositor/default/model/callbacks.hh"
#include "compositor/default/model/state.hh"
#include "compositor/default/support/agent/connectors.hh"
#include "compositor/default/support/agent/connectors_client.hh"
#include "compositor/default/support/agent/endpoint.hh"
#include "compositor/default/support/agent/mcp.hh"
#include "compositor/default/support/agent/runtime.hh"
#include "tools/base64.hh"
#endif

namespace {

struct MemoryVault {
    std::mutex mutex;
    std::map<std::string, std::string> entries;
    std::atomic<bool> locked{false};

    Jetstream::AgentConnectors::Vault handle() {
        return {
            .read = [this](const std::string& id, std::string& value) {
                std::lock_guard lock(mutex);
                const auto found = entries.find(id);
                if (found == entries.end()) {
                    return Jetstream::Result::ERROR;
                }
                value = found->second;
                return Jetstream::Result::SUCCESS;
            },
            .write = [this](const std::string& id, const std::string& value) {
                std::lock_guard lock(mutex);
                if (locked) {
                    return Jetstream::Result::ERROR;
                }
                entries[id] = value;
                return Jetstream::Result::SUCCESS;
            },
            .erase = [this](const std::string& id) {
                std::lock_guard lock(mutex);
                if (locked) {
                    return Jetstream::Result::ERROR;
                }
                entries.erase(id);
                return Jetstream::Result::SUCCESS;
            },
        };
    }

    std::string all() {
        std::lock_guard lock(mutex);
        std::string text;
        for (const auto& [id, value] : entries) {
            text += value;
        }
        return text;
    }
};

}  // namespace

#if defined(JETSTREAM_LOADER_CPPHTTPLIB_AVAILABLE)

using namespace Jetstream;
using namespace std::chrono_literals;

namespace {

using Json = nlohmann::json;
using Connector = AgentConnectors::Connector;
using Phase = AgentConnectors::Status::Phase;

class McpServer {
 public:
    std::atomic<bool> stream{false};
    std::atomic<bool> modern{false};
    std::atomic<U64> lists{0};
    std::atomic<bool> tokensDown{false};
    std::atomic<bool> tokensSlow{false};
    std::atomic<U64> tokenRequests{0};
    std::atomic<I64> lifetime{3600};
    std::optional<Json> expiresIn;
    std::string padding;
    std::string redirect;
    std::atomic<U64> initialized{0};
    std::atomic<U64> refreshed{0};
    std::atomic<U64> calls{0};
    Json metadata = Json::object();
    Json registration;
    std::string answered;
    std::string grant = "tools";
    std::function<Json(const std::string&, const Json&)> respond;

    McpServer() {
        http.server.Post("/mcp", [this](const auto& request, auto& response) {
            serve(request, response);
        });
        http.server.Get("/.well-known/oauth-protected-resource/mcp", [this](const auto&, auto& response) {
            response.set_content(Json{
                {"resource", http.origin + "/mcp"},
                {"authorization_servers", Json::array({http.origin})},
                {"scopes_supported", Json::array({"tools"})},
            }.dump(), "application/json");
        });
        http.server.Get("/.well-known/oauth-authorization-server", [this](const auto&, auto& response) {
            Json document = {
                {"issuer", http.origin},
                {"authorization_endpoint", http.origin + "/authorize"},
                {"token_endpoint", http.origin + "/token"},
                {"registration_endpoint", http.origin + "/register"},
                {"code_challenge_methods_supported", Json::array({"S256"})},
            };
            document.merge_patch(metadata);
            response.set_header("Content-Security-Policy", std::string(12000, 'x'));
            response.set_content(document.dump(), "application/json");
        });
        http.server.Post("/register", [this](const auto& request, auto& response) {
            registration = Json::parse(request.body);
            response.status = 201;
            response.set_content(R"({"client_id":"registered"})", "application/json");
        });
        http.server.Post("/moved", [this](const auto&, auto& response) {
            response.status = 307;
            response.set_header("Location", redirect);
        });
        http.server.Post("/token", [this](const auto& request, auto& response) {
            token(request, response);
        });
        http.start();
    }

    ~McpServer() {
        http.stop();
    }

    std::string url() const {
        return http.origin + "/mcp";
    }

    void require(const std::string& token) {
        std::lock_guard lock(mutex);
        accepted = token;
    }

    std::map<std::string, std::string> mirrored() {
        std::lock_guard lock(mutex);
        return parameters;
    }

    void demand(const std::string& scope) {
        std::lock_guard lock(mutex);
        missing = scope;
    }

    std::string origin() const {
        return http.origin;
    }

    void expire() {
        std::lock_guard lock(mutex);
        session.clear();
    }

    void approve(const std::string& link) {
        const auto params = OAuth::ParseQuery(link.substr(link.find('?') + 1));
        REQUIRE(params.at("client_id") == "registered");
        REQUIRE(params.at("code_challenge_method") == "S256");
        REQUIRE(params.at("resource") == url());
        CHECK(params.at("scope") == grant);
        CHECK(registration["application_type"] == "native");
        CHECK(registration["scope"] == grant);
        {
            std::lock_guard lock(mutex);
            challenge = params.at("code_challenge");
        }
        const auto redirect = AgentEndpoint::Parse(params.at("redirect_uri"));
        REQUIRE(redirect);
        httplib::Client browser(redirect->origin);
        const auto forged = browser.Get(redirect->path + "?code=forged&state=wrong");
        REQUIRE(forged);
        CHECK(forged->status == 400);
        const auto incomplete = browser.Get(redirect->path + "?state=" + params.at("state"));
        REQUIRE(incomplete);
        CHECK(incomplete->status == 400);
        const auto emptyCode = browser.Get(redirect->path + "?code=&state=" + params.at("state"));
        REQUIRE(emptyCode);
        CHECK(emptyCode->status == 400);
        const auto landed = browser.Get(redirect->path + "?code=granted&state=" + params.at("state") + answered);
        REQUIRE(landed);
        CHECK(landed->status == 200);
    }

 private:
    void serve(const httplib::Request& request, httplib::Response& response) {
        std::unique_lock lock(mutex);
        if (!accepted.empty() && request.get_header_value("Authorization") != "Bearer " + accepted) {
            response.status = 401;
            response.set_header("WWW-Authenticate", "Bearer resource_metadata=\"" + http.origin +
                                                        "/.well-known/oauth-protected-resource/mcp\"");
            return;
        }

        const auto message = Json::parse(request.body);
        const auto method = message["method"].get<std::string>();
        if (!missing.empty() && method == "tools/call") {
            response.status = 403;
            response.set_header("WWW-Authenticate",
                                "Bearer error=\"insufficient_scope\", scope=\"" + missing + "\"");
            return;
        }
        if (method == "tools/call") {
            parameters.clear();
            for (const auto& [name, value] : request.headers) {
                if (name.starts_with("Mcp-Param-")) {
                    parameters[name.substr(10)] = value;
                }
            }
        }
        if (modern) {
            if (const auto code = Validate(request, message)) {
                response.status = 400;
                response.set_content(Json{
                    {"jsonrpc", "2.0"},
                    {"id", message.value("id", Json())},
                    {"error", {
                        {"code", code},
                        {"message", "Refused"},
                        {"data", {{"supported", Json::array({kModern})}}},
                    }},
                }.dump(), "application/json");
                return;
            }
        } else if (request.get_header_value("MCP-Protocol-Version") == kModern) {
            response.status = 400;
            return;
        } else if (method == "initialize") {
            session = "session-" + std::to_string(++initialized);
            response.set_header("Mcp-Session-Id", session);
        } else if (request.get_header_value("Mcp-Session-Id") != session) {
            response.status = request.has_header("Mcp-Session-Id") ? 404 : 400;
            return;
        }
        lock.unlock();

        if (!message.contains("id")) {
            response.status = 202;
            return;
        }
        Json result;
        if (method == "initialize") {
            result = {{"protocolVersion", "2025-11-25"}, {"capabilities", {{"tools", Json::object()}}}};
        } else if (method == "server/discover") {
            result = {{"supportedVersions", Json::array({kModern})}, {"capabilities", {{"tools", Json::object()}}}};
        } else if (method == "tools/list") {
            ++lists;
            result = {{"tools", Json::array({
                {{"name", "echo"}, {"description", "Echoes."}, {"inputSchema", {{"type", "object"}}}},
                {{"name", "a.b"}, {"description", nullptr}},
                {{"name", "a b"}},
            })}};
        } else {
            ++calls;
            result = {{"content", Json::array({{{"type", "text"}, {"text", message["params"].dump()}}})}};
        }
        if (modern) {
            result["resultType"] = "complete";
        }
        if (respond) {
            result = respond(method, std::move(result));
        }
        const auto reply = Json{{"jsonrpc", "2.0"}, {"id", message["id"]}, {"result", std::move(result)}}.dump();
        if (stream) {
            response.set_content(": hello\r\n\r\nevent: message\r\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"x\"}\r\n\r\n"
                                 "data: " + reply + "\r\n\r\n", "text/event-stream");
        } else {
            response.set_content(reply, "application/json");
        }
    }

    static constexpr const char* kModern = "2026-07-28";

    static std::string Decode(const std::string& value) {
        if (!value.starts_with("=?base64?")) {
            return value;
        }
        const auto bytes = Base64::Decode(value.substr(9, value.size() - 11));
        return {bytes.begin(), bytes.end()};
    }

    static I32 Validate(const httplib::Request& request, const Json& message) {
        const auto params = message.value("params", Json::object());
        const auto meta = params.value("_meta", Json::object());
        if (!meta.contains("io.modelcontextprotocol/protocolVersion") ||
            !meta["io.modelcontextprotocol/clientCapabilities"].is_object()) {
            return message["method"] == "initialize" ? -32022 : -32602;
        }
        const bool named = message["method"] == "tools/call";
        const bool matches = request.get_header_value("MCP-Protocol-Version") == kModern &&
                             meta["io.modelcontextprotocol/protocolVersion"] == kModern &&
                             request.get_header_value("Mcp-Method") == message["method"].get<std::string>() &&
                             !request.has_header("Mcp-Session-Id") && request.has_header("Mcp-Name") == named &&
                             (!named || Decode(request.get_header_value("Mcp-Name")) ==
                                           params["name"].get<std::string>());
        return matches ? 0 : -32020;
    }

    void token(const httplib::Request& request, httplib::Response& response) {
        const auto params = OAuth::ParseQuery(request.body);
        ++tokenRequests;
        if (tokensSlow) {
            std::this_thread::sleep_for(100ms);
        }
        if (tokensDown) {
            response.status = 503;
            return;
        }
        std::lock_guard lock(mutex);
        if (params.at("grant_type") == "authorization_code") {
            const bool proven = params.at("code") == "granted" &&
                                OAuth::Challenge(params.at("code_verifier")) == challenge;
            response.status = proven ? 200 : 400;
            accepted = "access-0" + padding;
            missing.clear();
        } else {
            if (params.at("refresh_token") != renewable) {
                response.status = 400;
                response.set_content(R"({"error":"invalid_grant"})", "application/json");
                return;
            }
            accepted = "access-" + std::to_string(++refreshed) + padding;
            renewable = "refresh-" + std::to_string(refreshed);
        }
        Json payload{
            {"access_token", accepted},
            {"refresh_token", renewable},
        };
        if (!expiresIn) {
            payload["expires_in"] = lifetime.load();
        } else if (!expiresIn->is_discarded()) {
            payload["expires_in"] = *expiresIn;
        }
        response.set_content(payload.dump(), "application/json");
    }

    AgentTest::ProviderServer http;
    std::mutex mutex;
    std::string session;
    std::string accepted;
    std::string renewable = "refresh";
    std::string challenge;
    std::string missing;
    std::map<std::string, std::string> parameters;
};

struct Rig {
    MemoryVault vault;
    AgentConnectors connectors{vault.handle()};
    std::vector<Connector> list;

    explicit Rig(Connector connector) : list({std::move(connector)}) {}

    ~Rig() {
        connectors.shutdown();
    }

    AgentConnectors::Status status() const {
        const auto statuses = connectors.statuses();
        const auto found = statuses.find(list.front().name);
        return found == statuses.end() ? AgentConnectors::Status{} : found->second;
    }

    bool reach(Phase phase) {
        return until([&] {
            return status().phase == phase;
        });
    }

    bool until(const std::function<bool()>& done) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (std::chrono::steady_clock::now() < deadline) {
            connectors.sync(list, true);
            if (done()) {
                return true;
            }
            std::this_thread::sleep_for(1ms);
        }
        return false;
    }

    std::string link() {
        std::vector<std::string> links;
        REQUIRE(until([&] {
            links = connectors.takeLinks();
            return !links.empty();
        }));
        return links.front();
    }
};

Agent::Tools::Output Local(const std::string& name, const std::string&, const Agent::Cancellation&) {
    return {.content = "local " + name};
}

Connector Server(const McpServer& server) {
    return {.name = "My Lab", .url = server.url(), .credentialId = "credential", .trusted = true};
}

}  // namespace

TEST_CASE("External MCP tools are listed with unique valid names and routed beside the local tools",
          "[core][compositor][connectors]") {
    McpServer server;
    server.stream = GENERATE(false, true);
    server.modern = GENERATE(false, true);
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::Ready));
    CHECK(rig.status().tools == 3);
    CHECK(server.initialized == (server.modern ? 0 : 1));

    const auto functions = rig.connectors.functions();
    REQUIRE(functions.size() == 3);
    CHECK(functions[0].name == "my_lab__echo");
    CHECK(functions[1].name == "my_lab__a_b");
    CHECK(functions[2].name == "my_lab__a_b_2");
    for (const auto& function : functions) {
        const auto schema = Json::parse(function.parametersJson);
        CHECK(schema["type"] == "object");
        CHECK(schema["properties"].is_object());
    }

    const auto execute = rig.connectors.route(Local);
    CHECK(execute("inspect_block", "{}", {}).content == "local inspect_block");

    const auto output = execute("my_lab__a_b_2", R"({"value":1})", {});
    CHECK_FALSE(output.error);
    const auto received = Json::parse(output.content);
    CHECK(received["name"] == "a b");
    CHECK(received["arguments"] == Json{{"value", 1}});
    CHECK(received.contains("_meta") == server.modern);
    CHECK(execute("my_lab__echo", "[]", {}).error);
    CHECK(server.calls == 1);
}

TEST_CASE("An expired MCP session is opened again without losing the tool call", "[core][compositor][connectors]") {
    McpServer server;
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::Ready));
    const auto execute = rig.connectors.route(Local);

    server.expire();
    CHECK_FALSE(execute("my_lab__echo", "{}", {}).error);
    CHECK(server.initialized == 2);
    CHECK(server.calls == 1);
}

TEST_CASE("Only trusted MCP servers offer tools and losing trust stops a running turn",
          "[core][compositor][connectors]") {
    McpServer server;
    Rig rig(Server(server));
    rig.list.front().trusted = false;
    REQUIRE(rig.reach(Phase::Ready));
    CHECK(rig.connectors.functions().empty());

    rig.list.front().trusted = true;
    rig.connectors.sync(rig.list, true);
    REQUIRE(rig.connectors.functions().size() == 3);
    const auto execute = rig.connectors.route(Local);
    CHECK_FALSE(execute("my_lab__echo", "{}", {}).error);

    rig.list.front().trusted = false;
    rig.connectors.sync(rig.list, true);
    CHECK(execute("my_lab__echo", "{}", {}).error);

    rig.list.front().trusted = true;
    rig.connectors.sync(rig.list, true);
    CHECK_FALSE(execute("my_lab__echo", "{}", {}).error);
    rig.connectors.sync(rig.list, false);
    CHECK(execute("my_lab__echo", "{}", {}).error);
    CHECK(server.calls == 2);
}

TEST_CASE("Malformed MCP replies fail without taking the assistant down", "[core][compositor][connectors]") {
    McpServer server;
    SECTION("initialize") {
        server.respond = [](const std::string& method, Json result) {
            return method == "initialize" ? Json{{"protocolVersion", 7}} : std::move(result);
        };
        Rig rig(Server(server));
        CHECK(rig.reach(Phase::Failed));
    }
    SECTION("tool list") {
        server.respond = [](const std::string& method, Json result) {
            return method == "tools/list" ? Json{{"tools", 4}} : std::move(result);
        };
        Rig rig(Server(server));
        CHECK(rig.reach(Phase::Failed));
    }
    SECTION("tool result") {
        server.respond = [](const std::string& method, Json result) {
            if (method != "tools/call") {
                return result;
            }
            return Json{{"content", Json::array({3, {{"type", nullptr}}, {{"type", "text"}, {"text", 5}}})},
                        {"isError", nullptr}};
        };
        Rig rig(Server(server));
        REQUIRE(rig.reach(Phase::Ready));
        const auto output = rig.connectors.route(Local)("my_lab__echo", "{}", {});
        CHECK_FALSE(output.error);
        CHECK(output.content == "The tool returned no content.");
    }
}

TEST_CASE("Stored tokens authenticate MCP requests and rejected ones are reported",
          "[core][compositor][connectors]") {
    McpServer server;
    server.require("secret");
    auto connector = Server(server);
    connector.token = true;
    Rig rig(connector);

    rig.connectors.store(connector, "wrong");
    REQUIRE(rig.until([&] {
        return rig.status().message == "The server rejected the token.";
    }));
    CHECK(rig.status().phase == Phase::Failed);

    rig.connectors.store(connector, "secret");
    CHECK(rig.reach(Phase::Ready));

    rig.vault.locked = true;
    rig.connectors.store(connector, "other");
    CHECK(rig.connectors.functions().empty());
    REQUIRE(rig.reach(Phase::Failed));
    CHECK(rig.status().message == "Can't update the keychain entry for this server.");
    CHECK(rig.connectors.takeErrors().size() == 1);

    rig.list.front().enabled = false;
    rig.connectors.sync(rig.list, true);
    rig.connectors.store(rig.list.front(), "other");
    REQUIRE(rig.until([&] {
        return !rig.connectors.takeErrors().empty();
    }));
    rig.list.front().enabled = true;
    REQUIRE(rig.reach(Phase::Failed));
    CHECK(rig.connectors.functions().empty());
    rig.vault.locked = false;
    rig.connectors.store(connector, "secret");
    CHECK(rig.reach(Phase::Ready));

    rig.connectors.forget(connector);
    CHECK(rig.until([&] {
        return rig.vault.all().empty();
    }));
}

TEST_CASE("Switching an MCP server from sign-in to a token uses the token at once",
          "[core][compositor][connectors]") {
    McpServer server;
    server.require("secret");
    Rig rig(Server(server));
    REQUIRE(rig.until([&] {
        const auto phase = rig.status().phase;
        return phase != Phase::Off && phase != Phase::Connecting;
    }));

    rig.list.front().token = true;
    rig.connectors.store(rig.list.front(), "secret");
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (rig.vault.all().empty() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    std::this_thread::sleep_for(20ms);
    CHECK(rig.reach(Phase::Ready));
}

TEST_CASE("Keychain failures reach the user and stay quiet when nothing was stored",
          "[core][compositor][connectors]") {
    McpServer server;
    MemoryVault vault;
    vault.locked = true;
    DefaultCompositorState state;
    state.agent.settings.enabled = true;
    std::vector<std::string> notices;
    DefaultCompositorCallbacks callbacks;
    callbacks.notify = [&](auto, auto, const std::string& message) {
        notices.push_back(message);
    };
    AgentRuntime runtime(state, callbacks, {}, vault.handle());
    auto connector = Server(server);
    connector.token = true;
    state.agent.settings.connectors = {connector};

    const auto poll = [&](const std::function<bool()>& done) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!done() && std::chrono::steady_clock::now() < deadline) {
            runtime.poll();
            std::this_thread::sleep_for(1ms);
        }
        return done();
    };

    runtime.connectors().forget(connector);
    runtime.connectors().store(connector, "secret");
    REQUIRE(poll([&] {
        return !notices.empty() && state.agent.connectors.status["My Lab"].phase == Phase::Failed;
    }));
    CHECK(notices == std::vector<std::string>{"Can't update the keychain entry of MCP server 'My Lab'."});

    {
        std::lock_guard lock(vault.mutex);
        vault.entries[connector.credentialId] = "{}";
    }
    runtime.connectors().forget(connector);
    REQUIRE(poll([&] {
        return notices.size() == 2;
    }));
    CHECK(notices.back() == "Can't remove the keychain entry of MCP server 'My Lab'.");

    runtime.shutdown();
}

TEST_CASE("OAuth sign-in connects, renews rejected access and signs out", "[core][compositor][connectors][oauth]") {
    if (!OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }
    McpServer server;
    server.require("unknown");
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::SignIn));

    rig.connectors.signIn("My Lab");
    CHECK(rig.status().phase == Phase::Authorizing);
    server.approve(rig.link());
    REQUIRE(rig.reach(Phase::Ready));
    CHECK(rig.status().signedIn);
    CHECK(rig.vault.all().find("access-0") != std::string::npos);

    const auto execute = rig.connectors.route(Local);
    server.require("revoked");
    CHECK_FALSE(execute("my_lab__echo", "{}", {}).error);
    CHECK(server.refreshed == 1);
    CHECK(rig.vault.all().find("access-1") != std::string::npos);

    rig.connectors.signOut(rig.list.front());
    CHECK(rig.connectors.functions().empty());
    CHECK(execute("my_lab__echo", "{}", {}).error);
    REQUIRE(rig.reach(Phase::SignIn));
    CHECK(rig.vault.all().empty());
    CHECK_FALSE(rig.status().signedIn);
    CHECK(execute("my_lab__echo", "{}", {}).error);
    CHECK(rig.vault.all().empty());
}

TEST_CASE("A provider outage keeps the sign-in and recovers without asking again",
          "[core][compositor][connectors][oauth]") {
    if (!OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }
    McpServer server;
    server.require("unknown");
    server.lifetime = 0;
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::SignIn));
    rig.connectors.signIn("My Lab");
    server.approve(rig.link());
    REQUIRE(rig.reach(Phase::Ready));

    server.tokensDown = true;
    CHECK(rig.connectors.route(Local)("my_lab__echo", "{}", {}).error);
    CHECK(rig.status().phase == Phase::Ready);
    CHECK(server.calls == 0);
    rig.connectors.sync(rig.list, false);
    REQUIRE(rig.reach(Phase::Failed));
    CHECK(rig.status().signedIn);
    CHECK(rig.status().message == "Can't refresh the sign-in for this server right now.");

    server.tokensDown = false;
    rig.connectors.sync(rig.list, false);
    REQUIRE(rig.reach(Phase::Ready));
    CHECK(rig.connectors.takeErrors().empty());
    rig.vault.locked = true;
    CHECK_FALSE(rig.connectors.route(Local)("my_lab__echo", "{}", {}).error);
    CHECK_FALSE(rig.connectors.takeErrors().empty());
    rig.vault.locked = false;
    CHECK_FALSE(rig.connectors.route(Local)("my_lab__echo", "{}", {}).error);
}

TEST_CASE("Renaming an MCP server during a refresh spends the refresh token only once",
          "[core][compositor][connectors][oauth]") {
    if (!OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }
    McpServer server;
    server.require("unknown");
    server.lifetime = 0;
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::SignIn));
    rig.connectors.signIn("My Lab");
    server.approve(rig.link());
    REQUIRE(rig.reach(Phase::Ready));

    server.tokensSlow = true;
    const U64 before = server.tokenRequests;
    auto call = std::async(std::launch::async, [execute = rig.connectors.route(Local)] {
        return execute("my_lab__echo", "{}", {});
    });
    REQUIRE(rig.until([&] {
        return server.tokenRequests > before;
    }));
    rig.list.front().name = "Renamed";
    REQUIRE(rig.reach(Phase::Ready));
    call.wait();
    CHECK_FALSE(rig.connectors.route(Local)("renamed__echo", "{}", {}).error);
}

TEST_CASE("Sign-ins too large for the keychain are stored without the access token",
          "[core][compositor][connectors][oauth]") {
    if (!OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }
    McpServer server;
    server.require("unknown");
    server.padding = std::string(3000, 'a');
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::SignIn));
    rig.connectors.signIn("My Lab");
    server.approve(rig.link());
    REQUIRE(rig.reach(Phase::Ready));
    CHECK(server.refreshed == 0);
    CHECK(rig.vault.all().size() < 2560);
    CHECK(rig.vault.all().find("refresh") != std::string::npos);

    rig.connectors.sync(rig.list, false);
    REQUIRE(rig.reach(Phase::Ready));
    CHECK(rig.status().signedIn);
}

TEST_CASE("Losing trust interrupts an MCP tool call that is still running", "[core][compositor][connectors]") {
    McpServer server;
    std::atomic<bool> entered{false};
    std::atomic<bool> release{false};
    server.respond = [&](const std::string& method, Json result) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (method == "tools/call" && !release && std::chrono::steady_clock::now() < deadline) {
            entered = true;
            std::this_thread::sleep_for(1ms);
        }
        return result;
    };
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::Ready));
    auto call = std::async(std::launch::async, [execute = rig.connectors.route(Local)] {
        return execute("my_lab__echo", "{}", {});
    });
    REQUIRE(rig.until([&] {
        return entered.load();
    }));

    rig.list.front().trusted = false;
    rig.connectors.sync(rig.list, true);
    CHECK(call.wait_for(2s) == std::future_status::ready);
    release = true;
    CHECK(call.get().error);
}

TEST_CASE("MCP requests follow redirects only on the same server", "[core][compositor][connectors]") {
    McpServer server;
    McpServer other;
    auto connector = Server(server);
    connector.url = server.origin() + "/moved";
    const bool same = GENERATE(true, false);
    server.redirect = same ? "/mcp" : other.url();
    Rig rig(connector);
    if (same) {
        REQUIRE(rig.reach(Phase::Ready));
        CHECK_FALSE(rig.connectors.route(Local)("my_lab__echo", "{}", {}).error);
    } else {
        REQUIRE(rig.reach(Phase::Failed));
        CHECK(rig.status().message.find(other.origin()) != std::string::npos);
        CHECK(other.initialized == 0);
        CHECK(other.lists == 0);
    }
}

TEST_CASE("Structured MCP results join the text unless the text repeats them", "[core][compositor][connectors]") {
    const auto convert = [](const Json& structured, const std::vector<std::string>& texts) {
        Json result = {{"content", Json::array()}, {"structuredContent", structured}};
        for (const auto& text : texts) {
            result["content"].push_back({{"type", "text"}, {"text", text}});
        }
        return AgentConnectors::Client::Convert(result).content;
    };
    const Json records = {{"records", Json::array({1, 2})}};
    CHECK(convert(records, {"Found 2 records."}) == "Found 2 records.\n" + records.dump());
    CHECK(convert(records, {}) == records.dump());
    CHECK(convert(records, {records.dump(4)}) == records.dump(4));
    CHECK(convert({{"result", 42}}, {"42"}) == "42");
    CHECK(convert({{"result", "plain"}}, {"plain"}) == "plain");
    CHECK(convert({{"result", Json::array({"a", 2})}}, {"a", "2"}) == "a\n2");
}

TEST_CASE("OAuth sign-in can be cancelled and never opens an unsafe address",
          "[core][compositor][connectors][oauth]") {
    if (!OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }
    McpServer server;
    server.require("unknown");
    Rig rig(Server(server));

    SECTION("cancelled") {
        REQUIRE(rig.reach(Phase::SignIn));
        rig.connectors.signIn("My Lab");
        rig.link();
        rig.connectors.cancelSignIn("My Lab");
        REQUIRE(rig.reach(Phase::SignIn));
        CHECK(rig.status().message == "Sign-in cancelled.");
    }
    SECTION("unsafe") {
        server.metadata = GENERATE(Json{{"authorization_endpoint", "file:///Applications/Calculator.app"}},
                                   Json{{"authorization_endpoint", "http://example.com/authorize"}},
                                   Json{{"issuer", "https://honest.example"}},
                                   Json{{"code_challenge_methods_supported", nullptr}});
        REQUIRE(rig.reach(Phase::SignIn));
        rig.connectors.signIn("My Lab");
        REQUIRE(rig.reach(Phase::SignIn));
        CHECK(rig.connectors.takeLinks().empty());
        const bool foreign = server.metadata.contains("issuer");
        const bool malformed = server.metadata.value("authorization_endpoint", "").starts_with("file:");
        const std::string expected =
            foreign     ? "Can't find how to sign in to this server. Try again or use a token instead."
            : malformed ? "The server names a sign-in address that is not valid."
                        : "The server does not support a secure OAuth sign-in. Use a token instead.";
        CHECK(rig.status().message == expected);
    }
}

TEST_CASE("OAuth replies must come from the authorization server that was asked",
          "[core][compositor][connectors][oauth]") {
    if (!OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }
    McpServer server;
    server.require("unknown");
    server.metadata = {{"authorization_response_iss_parameter_supported", true}};
    const bool honest = GENERATE(false, true);
    const bool named = GENERATE(false, true);
    if (named) {
        server.answered = honest ? "&iss=" + server.origin() : "&iss=https%3A%2F%2Fattacker.example";
    }
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::SignIn));
    rig.connectors.signIn("My Lab");
    server.approve(rig.link());
    if (honest && named) {
        CHECK(rig.reach(Phase::Ready));
    } else {
        REQUIRE(rig.reach(Phase::SignIn));
        CHECK(rig.status().message == (named ? "The sign-in reply came from a different server."
                                             : "The sign-in reply did not say which server it came from."));
        CHECK(rig.vault.all().empty());
    }
}

TEST_CASE("A tool that needs more scope asks for it on top of the granted one",
          "[core][compositor][connectors][oauth]") {
    if (!OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }
    McpServer server;
    server.require("unknown");
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::SignIn));
    rig.connectors.signIn("My Lab");
    server.approve(rig.link());
    REQUIRE(rig.reach(Phase::Ready));

    server.demand("files:write");
    CHECK(rig.connectors.route(Local)("my_lab__echo", "{}", {}).error);
    CHECK(server.refreshed == 0);
    REQUIRE(rig.status().phase == Phase::SignIn);
    CHECK(rig.status().signedIn);

    server.grant = "tools files:write";
    rig.connectors.signIn("My Lab");
    rig.link();
    rig.connectors.cancelSignIn("My Lab");
    REQUIRE(rig.reach(Phase::SignIn));
    CHECK(rig.status().signedIn);

    rig.connectors.signIn("My Lab");
    server.approve(rig.link());
    REQUIRE(rig.reach(Phase::Ready));
    CHECK_FALSE(rig.connectors.route(Local)("my_lab__echo", "{}", {}).error);
}

TEST_CASE("Annotated tool parameters are mirrored into headers and invalid annotations drop the tool",
          "[core][compositor][connectors][stateless]") {
    McpServer server;
    server.modern = true;
    const auto tool = [](const char* name, Json properties) {
        return Json{{"name", name}, {"inputSchema", {{"type", "object"}, {"properties", std::move(properties)}}}};
    };
    const auto header = [](const char* type, const char* name) {
        return Json{{"type", type}, {"x-mcp-header", name}};
    };
    server.respond = [&](const std::string& method, Json result) {
        if (method == "tools/list") {
            result["tools"] = Json::array({
                tool("query", {
                    {"region", header("string", "Region")},
                    {"place", {{"type", "object"}, {"properties", {{"city", header("string", "City")}}}}},
                    {"limit", header("integer", "Limit")},
                    {"dry", header("boolean", "Dry")},
                    {"skipped", header("string", "Skipped")},
                    {"plain", {{"type", "string"}, {"default", {{"x-mcp-header", "Data"}}}}},
                }),
                tool("number", {{"value", header("number", "Value")}}),
                tool("token", {{"value", header("string", "Bad Name")}}),
                tool("twice", {{"a", header("string", "Same")}, {"b", header("string", "same")}}),
                tool("nested", {{"list", {{"type", "array"}, {"items", header("string", "Item")}}}}),
            });
        }
        return result;
    };
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::Ready));
    REQUIRE(rig.connectors.functions().size() == 1);

    const Json arguments = {
        {"region", " us-west1"}, {"place", {{"city", "S\u00e3o Paulo"}}}, {"limit", 42}, {"dry", true},
        {"skipped", nullptr}, {"plain", "text"},
    };
    REQUIRE_FALSE(rig.connectors.route(Local)("my_lab__query", arguments.dump(), {}).error);
    const auto headers = server.mirrored();
    CHECK(headers == std::map<std::string, std::string>{
        {"City", "=?base64?U8OjbyBQYXVsbw==?="}, {"Dry", "true"}, {"Limit", "42"},
        {"Region", "=?base64?IHVzLXdlc3Qx?="},
    });
}

TEST_CASE("Unfinished MCP results are retried with their state and refused when they need input",
          "[core][compositor][connectors][stateless]") {
    McpServer server;
    server.modern = true;
    std::atomic<U64> rounds{0};
    const bool asks = GENERATE(false, true);
    server.respond = [&](const std::string& method, Json result) {
        if (method != "tools/call" || ++rounds > 2) {
            return result;
        }
        Json pending = {{"resultType", "input_required"}, {"requestState", "state-" + std::to_string(rounds)}};
        if (asks) {
            pending["inputRequests"] = {{"login", {{"method", "elicitation/create"}}}};
        }
        return pending;
    };
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::Ready));
    const auto output = rig.connectors.route(Local)("my_lab__echo", "{}", {});
    if (asks) {
        CHECK(output.error);
        CHECK(rounds == 1);
    } else {
        REQUIRE_FALSE(output.error);
        CHECK(rounds == 3);
        CHECK(Json::parse(output.content)["requestState"] == "state-2");
    }
}

TEST_CASE("MCP servers that change protocol version are negotiated again without losing the tool call",
          "[core][compositor][connectors][stateless]") {
    McpServer server;
    const bool modern = GENERATE(false, true);
    server.modern = modern;
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::Ready));
    const auto execute = rig.connectors.route(Local);

    server.modern = !modern;
    server.expire();
    CHECK_FALSE(execute("my_lab__echo", "{}", {}).error);
    CHECK(server.calls == 1);
    CHECK(server.initialized == 1);
}

TEST_CASE("MCP servers without a shared protocol version are reported", "[core][compositor][connectors][stateless]") {
    McpServer server;
    server.modern = true;
    server.respond = [](const std::string& method, Json result) {
        if (method == "server/discover") {
            result["supportedVersions"] = Json::array({"2099-01-01"});
        }
        return result;
    };
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::Failed));
    CHECK(rig.status().message == "The server uses an MCP version this client does not support.");
}

TEST_CASE("Stale MCP tool lists are refreshed between turns", "[core][compositor][connectors][stateless]") {
    McpServer server;
    server.modern = true;
    std::atomic<bool> changed{false};
    const U64 lifetime = GENERATE(1, 3600000);
    server.respond = [&](const std::string& method, Json result) {
        if (method == "tools/list") {
            result["ttlMs"] = lifetime;
            if (changed) {
                result["tools"] = Json::array({Json{{"name", "fresh"}}});
            }
        }
        return result;
    };
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::Ready));
    changed = true;
    std::this_thread::sleep_for(5ms);
    rig.connectors.route(Local);
    if (lifetime == 1) {
        REQUIRE(rig.until([&] {
            return rig.connectors.functions().size() == 1;
        }));
        CHECK(rig.connectors.functions().front().name == "my_lab__fresh");
        CHECK(rig.status().tools == 1);
    } else {
        CHECK(server.lists == 1);
        CHECK(rig.connectors.functions().size() == 3);
    }
}

TEST_CASE("Shutdown interrupts a pending MCP sign-in", "[core][compositor][connectors][oauth]") {
    if (!OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }
    McpServer server;
    server.require("unknown");
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::SignIn));
    rig.connectors.signIn("My Lab");
    rig.link();

    auto stopped = std::async(std::launch::async, [&] {
        rig.connectors.shutdown();
    });
    CHECK(stopped.wait_for(2s) == std::future_status::ready);
}

TEST_CASE("MCP endpoints accept only plain http and https addresses", "[core][compositor][connectors]") {
    using Endpoint = AgentEndpoint;
    for (const auto* url : {"", "example.com/mcp", "file:///etc/passwd", "ftp://example.com", "https://",
                            "https://user@example.com/mcp", "https://example.com/a b"}) {
        INFO(url);
        CHECK_FALSE(Endpoint::Parse(url).has_value());
    }

    const auto endpoint = Endpoint::Parse(" HTTPS://Example.com:8443/Mcp?key=1#part ");
    REQUIRE(endpoint);
    CHECK(endpoint->origin == "https://example.com:8443");
    CHECK(endpoint->path == "/Mcp?key=1");
    CHECK(endpoint->secure());
    CHECK(Endpoint::Parse("http://[::1]:80/mcp")->secure());
    CHECK(Endpoint::Parse("http://localhost")->secure());
    CHECK_FALSE(Endpoint::Parse("http://localhost.example.com")->secure());

    using Auth = AgentConnectors::Auth;
    const std::string challenge = R"(Bearer error="x", resource_metadata="https://a/b", scope=read)";
    CHECK(Auth::Parameter(challenge, "resource_metadata") == "https://a/b");
    CHECK(Auth::Parameter(challenge, "scope") == "read");
    CHECK(Auth::Parameter(challenge, "metadata").empty());
}

TEST_CASE("The assistant offers the tools of a connected MCP server in its next turn",
          "[core][compositor][connectors]") {
    AgentMcp server;
    REQUIRE(server.start({
        .address = "127.0.0.1",
        .tools = {{.function = {"measure", "Measures.", R"({"type":"object","properties":{}})"}}},
        .executeTool = [](const std::string& name, const std::string& args, const Agent::Cancellation&) {
            return Agent::Tools::Output{.content = name + args, .images = {"data:image/png;base64,AAAA"}};
        },
    }) == Result::SUCCESS);

    MemoryVault vault;
    DefaultCompositorState state;
    state.agent.settings.enabled = true;
    const auto local = AgentRuntime::Chat(state.agent, {});
    state.agent.settings.connectors = {{.name = "Bench", .url = server.url(), .trusted = true}};
    DefaultCompositorCallbacks callbacks;
    AgentRuntime runtime(state, callbacks, {}, vault.handle());

    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (state.agent.connectors.tools.empty() && std::chrono::steady_clock::now() < deadline) {
        runtime.poll();
        std::this_thread::sleep_for(1ms);
    }
    const auto chat = AgentRuntime::Chat(state.agent, {});
    REQUIRE(chat.tools.size() == local.tools.size() + 1);
    CHECK(std::ranges::count(chat.tools, "bench__measure", &Agent::Provider::Function::name) == 1);
    CHECK(chat.systemContext.find("server__tool") != std::string::npos);
    CHECK(local.systemContext.find("server__tool") == std::string::npos);

    const auto output = runtime.connectors().route(Local)("bench__measure", "{}", {});
    CHECK(output.content == "measure{}");
    CHECK(output.images == std::vector<std::string>{"data:image/png;base64,AAAA"});

    runtime.shutdown();
}

TEST_CASE("Saving an MCP server keeps its token out of settings and asks for it again when the URL moves",
          "[core][compositor][connectors]") {
    TestSupport::SettingsSandbox sandbox("compositor-connectors");
    sandbox.require();

    MemoryVault vault;
    DefaultCompositorState state;
    std::vector<std::string> notices;
    DefaultCompositorCallbacks callbacks;
    callbacks.notify = [&](auto, auto, const std::string& message) {
        notices.push_back(message);
    };
    AgentRuntime runtime(state, callbacks, {}, vault.handle());
    AgentActions actions(state, callbacks, runtime);
    auto& connectors = state.agent.settings.connectors;

    const Connector draft{.name = " Lab ", .url = "https://example.com/mcp", .token = true};
    (void)actions.handle(MailSaveAgentConnector{.value = draft});
    CHECK(connectors.empty());
    CHECK(notices.size() == 1);

    (void)actions.handle(MailSaveAgentConnector{.value = draft, .token = " secret\n"});
    REQUIRE(connectors.size() == 1);
    CHECK(connectors.front().name == "Lab");
    CHECK_FALSE(connectors.front().credentialId.empty());

    (void)actions.handle(MailSaveAgentConnector{.value = draft, .token = "other"});
    CHECK(connectors.size() == 1);
    CHECK(notices.size() == 3);

    auto moved = connectors.front();
    moved.url = "https://elsewhere.example/mcp";
    (void)actions.handle(MailSaveAgentConnector{.value = moved, .replaceName = "Lab"});
    CHECK(connectors.front().url == draft.url);
    CHECK(notices.size() == 4);

    runtime.shutdown();
    const auto stored = Json::parse(vault.all());
    CHECK(stored["token"] == "secret");
    CHECK(stored["url"] == draft.url);

    Settings settings;
    REQUIRE(Settings::Flush() == Result::SUCCESS);
    REQUIRE(Settings::Get(settings) == Result::SUCCESS);
    CHECK(settings.intelligence.connectors == connectors);
}

namespace {

void RunTokenLifetimeCase(std::optional<Json> expiresIn, bool expectReady, const std::string& expectedMessage) {
    McpServer server;
    server.require("unknown");
    server.expiresIn = std::move(expiresIn);
    Rig rig(Server(server));
    REQUIRE(rig.reach(Phase::SignIn));

    rig.connectors.signIn("My Lab");
    server.approve(rig.link());
    if (expectReady) {
        REQUIRE(rig.reach(Phase::Ready));
        const auto stored = Json::parse(rig.vault.all());
        const bool explicitZero = server.expiresIn && server.expiresIn->is_number_integer() &&
                                  server.expiresIn->get<I64>() == 0;
        if (explicitZero) {
            const auto storedExpiry = stored["session"]["expiresAt"].get<I64>();
            CHECK(storedExpiry > 0);
            CHECK(storedExpiry <= OAuth::Now());
            CHECK(server.refreshed > 0);
        } else {
            CHECK(stored["session"]["expiresAt"] == 0);
        }
    } else {
        REQUIRE(rig.reach(Phase::SignIn));
        CHECK(rig.status().message == expectedMessage);
        CHECK(rig.vault.all().empty());
    }
}

}  // namespace

#else

namespace {

void RunTokenLifetimeCase(std::optional<nlohmann::json>, bool, const std::string&) {
    FAIL("OAuth is unexpectedly available without cpp-httplib.");
}

}  // namespace

#endif

TEST_CASE("OAuth token responses reject invalid lifetimes and allow zero, null, and omitted ones",
          "[core][compositor][connectors][oauth]") {
    if (!Jetstream::OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }

    SECTION("Out-of-range expires_in fails sign-in without saving credentials") {
        RunTokenLifetimeCase(nlohmann::json(1e30),
                             false,
                             "Can't finish signing in. The server sent an invalid token lifetime.");
    }

    SECTION("Negative expires_in fails sign-in without saving credentials") {
        RunTokenLifetimeCase(nlohmann::json(-10),
                             false,
                             "Can't finish signing in. The server sent an invalid token lifetime.");
    }

    SECTION("Negative fractional expires_in fails sign-in without saving credentials") {
        RunTokenLifetimeCase(nlohmann::json(-0.5),
                             false,
                             "Can't finish signing in. The server sent an invalid token lifetime.");
    }

    SECTION("Zero expires_in completes sign-in with an immediate expiry") {
        RunTokenLifetimeCase(nlohmann::json(0), true, {});
    }

    SECTION("Null expires_in completes sign-in with an unset expiry") {
        RunTokenLifetimeCase(nlohmann::json(nullptr), true, {});
    }

    SECTION("Omitted expires_in completes sign-in with an unset expiry") {
        RunTokenLifetimeCase(nlohmann::json(nlohmann::json::value_t::discarded), true, {});
    }
}

TEST_CASE("Connector auth rejects stored sessions with out-of-range expiries",
          "[core][compositor][connectors][oauth]") {
    MemoryVault vault;
    Jetstream::AgentConnectors::Connector connector{
        .name = "Lab",
        .url = "https://mcp.example.test/v1",
        .credentialId = "cred-malformed",
        .enabled = true,
    };
    vault.entries[connector.credentialId] = nlohmann::json({
        {"url", connector.url},
        {"session", {
            {"clientId", "client-1"},
            {"accessToken", "access-1"},
            {"refreshToken", "refresh-1"},
            {"expiresAt", 1e30},
        }},
    }).dump();

    Jetstream::AgentConnectors::Auth auth(vault.handle(), connector, [](auto) {});
    auth.load({});
    const auto header = auth.header({});
    REQUIRE(header.has_value());
    CHECK(header->empty());
}
