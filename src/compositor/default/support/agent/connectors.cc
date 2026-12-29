#include "connectors.hh"
#include "connectors_auth.hh"
#include "connectors_client.hh"
#include "endpoint.hh"
#include "providers.hh"

#include "jetstream/logger.hh"
#include "jetstream/platform.hh"

#include "tools/oauth.hh"
#include "tools/text.hh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <tuple>
#include <utility>

namespace Jetstream {

namespace {

constexpr auto kRetryDelay = std::chrono::seconds(15);
constexpr auto kDefaultLifetime = std::chrono::seconds(60);
constexpr U64 kMaxFunctionName = 64;
constexpr U64 kMaxFunctionPrefix = 24;
constexpr U64 kMaxFunctionSuffix = 4;

std::string Slug(const std::string& value) {
    std::string slug;
    for (const unsigned char c : value) {
        if (c < 0x80 && (std::isalnum(c) || c == '_' || c == '-')) {
            slug.push_back(static_cast<char>(c));
        } else if (!slug.empty() && slug.back() != '_') {
            slug.push_back('_');
        }
    }
    while (!slug.empty() && slug.back() == '_') {
        slug.pop_back();
    }
    return slug;
}

std::string FunctionName(const std::string& server, const std::string& tool, std::set<std::string>& taken) {
    auto prefix = Text::ToLower(Slug(server)).substr(0, kMaxFunctionPrefix);
    if (prefix.empty()) {
        prefix = "mcp";
    }
    const auto base = (prefix + "__" + Slug(tool)).substr(0, kMaxFunctionName - kMaxFunctionSuffix);

    auto name = base;
    for (U64 index = 2; !taken.insert(name).second; ++index) {
        name = jst::fmt::format("{}_{}", base, index);
    }
    return name;
}

bool Reconnects(const Settings::Intelligence::Connector& a, const Settings::Intelligence::Connector& b) {
    return a.url != b.url || a.credentialId != b.credentialId || a.token != b.token || a.enabled != b.enabled;
}

}  // namespace

struct AgentConnectors::Impl {
    using Flag = std::shared_ptr<std::atomic<bool>>;
    using Clock = std::chrono::steady_clock;

    struct Server {
        Connector connector;
        std::shared_ptr<Client> client;
        std::vector<Client::Tool> tools;
        Status status;
        std::string challenge;
        U64 attempt = 0;
        std::optional<Clock::time_point> retry;
        Clock::time_point fresh;
        bool refreshing = false;
        Flag cancel = std::make_shared<std::atomic<bool>>(false);
        Flag signInCancel;
    };

    struct Entry {
        Agent::Provider::Function function;
        std::shared_ptr<Server> server;
        std::string tool;
    };

    struct Worker {
        std::thread thread;
        Flag done;
    };

    Vault vault;
    mutable std::mutex mutex;
    std::map<std::string, std::shared_ptr<Server>> servers;
    std::map<std::tuple<std::string, std::string, bool>, std::shared_ptr<Auth>> auths;
    std::set<std::string> broken;
    std::vector<Connector> applied;
    std::vector<std::string> links;
    std::vector<std::string> errors;
    std::vector<Worker> workers;
    bool enabled = false;
    bool stopped = false;
    U64 revision = 1;

    void launch(std::function<void()> job) {
        if (stopped) {
            return;
        }
        auto done = std::make_shared<std::atomic<bool>>(false);
        workers.push_back({
            .thread = std::thread([job = std::move(job), done] {
                job();
                done->store(true);
            }),
            .done = done,
        });
    }

    void reap() {
        std::erase_if(workers, [](Worker& worker) {
            if (!worker.done->load()) {
                return false;
            }
            worker.thread.join();
            return true;
        });
    }

    std::shared_ptr<Server> find(const Connector& connector) const {
        const auto found = servers.find(connector.name);
        const bool matches = found != servers.end() &&
                             found->second->connector.credentialId == connector.credentialId &&
                             found->second->connector.token == connector.token;
        return matches ? found->second : nullptr;
    }

    bool current(const std::shared_ptr<Server>& server) const {
        const auto found = servers.find(server->connector.name);
        return found != servers.end() && found->second == server && !server->cancel->load();
    }

    bool offers(const std::shared_ptr<Server>& server) const {
        const auto& connector = server->connector;
        return connector.enabled && connector.trusted && server->client &&
               server->status.phase == Status::Phase::Ready;
    }

    void update(const std::shared_ptr<Server>& server, Status status) {
        if (server->status == status) {
            return;
        }
        server->status = std::move(status);
        ++revision;
    }

    void report(const std::string& message) {
        JST_WARN("[AGENT] {}", message);
        std::lock_guard lock(mutex);
        errors.push_back(message);
    }

    void retire(const std::string& credentialId) {
        std::erase_if(auths, [&](const auto& item) {
            const bool matches = std::get<0>(item.first) == credentialId;
            if (matches) {
                item.second->retire();
            }
            return matches;
        });
    }

    std::shared_ptr<Auth> credentials(const Connector& connector) {
        auto& auth = auths[{connector.credentialId, connector.url, connector.token}];
        if (!auth) {
            auth = std::make_shared<Auth>(vault, connector, [this](const std::string& message) {
                report(message);
            });
        }
        return auth;
    }

    void refuse(const std::shared_ptr<Server>& server, const Client::Failure& failure) {
        server->client.reset();
        server->tools.clear();
        server->challenge = failure.challenge;

        const bool signedIn = credentials(server->connector)->signedIn();
        const bool scoped = Auth::Parameter(failure.challenge, "error") == "insufficient_scope";
        if (server->connector.token) {
            update(server, {
                .phase = Status::Phase::Failed,
                .message = failure.status == 403 ? "The token does not have enough permission for this server."
                                                 : "The server rejected the token.",
            });
        } else if (OAuth::Available()) {
            update(server, {
                .phase = Status::Phase::SignIn,
                .signedIn = signedIn,
                .message = scoped ? "Sign in again to give CyberEther more permission." : "Sign in to use this server.",
            });
        } else {
            update(server, {
                .phase = Status::Phase::Failed,
                .message = "This server needs a sign-in, which is unavailable in this build.",
            });
        }
    }

    void attach(const std::shared_ptr<Server>& server) {
        std::shared_ptr<Auth> auth;
        std::string url;
        U64 attempt = 0;
        {
            std::lock_guard lock(mutex);
            if (!current(server) || !server->connector.enabled) {
                return;
            }
            attempt = ++server->attempt;
            server->retry.reset();
            if (broken.contains(server->connector.credentialId)) {
                update(server, {
                    .phase = Status::Phase::Failed,
                    .message = "Can't update the keychain entry for this server.",
                });
                return;
            }
            auth = credentials(server->connector);
            url = server->connector.url;
        }

        const Agent::Cancellation cancelled = [cancel = server->cancel] {
            return cancel->load();
        };
        auth->load(cancelled);

        std::shared_ptr<Client> client;
        Client::Catalog catalog;
        Client::Failure failure;
        if (auth->missing()) {
            failure = {
                .kind = Client::Failure::Kind::Rejected,
                .message = "Can't read the token for this server. Edit the server to enter it again.",
            };
        } else {
            client = std::make_shared<Client>(*AgentEndpoint::Parse(url), auth);
            failure = client->connect(cancelled);
        }
        if (!failure) {
            failure = client->list(catalog, cancelled);
        }

        std::lock_guard lock(mutex);
        if (!current(server) || server->attempt != attempt) {
            return;
        }
        if (failure.kind == Client::Failure::Kind::Unauthorized) {
            refuse(server, failure);
            return;
        }
        if (failure) {
            server->client.reset();
            server->tools.clear();
            if (failure.kind == Client::Failure::Kind::Connection ||
                failure.kind == Client::Failure::Kind::Unavailable) {
                server->retry = Clock::now() + kRetryDelay;
            }
            update(server, {
                .phase = Status::Phase::Failed,
                .signedIn = auth->signedIn(),
                .message = failure.message,
            });
            return;
        }

        server->client = std::move(client);
        server->challenge.clear();
        server->status = {.phase = Status::Phase::Ready, .signedIn = auth->signedIn()};
        adopt(server, std::move(catalog));
    }

    void adopt(const std::shared_ptr<Server>& server, Client::Catalog catalog) {
        const auto lifetime = catalog.lifetime.count() > 0 ? catalog.lifetime : kDefaultLifetime;
        server->fresh = Clock::now() + lifetime;
        server->tools = std::move(catalog.tools);
        server->status.tools = server->tools.size();
        ++revision;
    }

    void refresh() {
        for (const auto& [name, server] : servers) {
            if (!offers(server) || server->refreshing || Clock::now() < server->fresh) {
                continue;
            }
            server->refreshing = true;
            launch([this, server = server, client = server->client] {
                Client::Catalog catalog;
                const auto failure = client->list(catalog, [cancel = server->cancel] {
                    return cancel->load();
                });

                std::lock_guard lock(mutex);
                server->refreshing = false;
                if (!current(server) || server->client != client) {
                    return;
                }
                if (failure.kind == Client::Failure::Kind::Unauthorized) {
                    refuse(server, failure);
                } else if (failure) {
                    JST_WARN("[AGENT] Can't refresh the tools of MCP server '{}': {}", server->connector.name,
                             failure.message);
                } else {
                    adopt(server, std::move(catalog));
                }
            });
        }
    }

    void connect(const std::shared_ptr<Server>& server) {
        server->retry.reset();
        launch([this, server] {
            attach(server);
        });
    }

    std::vector<Entry> catalog() const {
        std::vector<Entry> entries;
        std::set<std::string> taken;
        for (const auto& [name, server] : servers) {
            if (!offers(server)) {
                continue;
            }
            for (const auto& tool : server->tools) {
                auto description = "Tool from the '" + name + "' MCP server.";
                if (!tool.description.empty()) {
                    description += " " + tool.description;
                }
                entries.push_back({
                    .function = {FunctionName(name, tool.name, taken), std::move(description), tool.schema},
                    .server = server,
                    .tool = tool.name,
                });
            }
        }
        return entries;
    }

    Agent::Tools::Output invoke(const std::shared_ptr<Server>& server, const std::string& tool,
                                const std::string& args, const Agent::Cancellation& cancelled) {
        std::shared_ptr<Client> client;
        {
            std::lock_guard lock(mutex);
            if (!current(server) || !offers(server)) {
                return Agent::Tools::Error("This MCP server is no longer available.");
            }
            client = server->client;
        }

        const auto arguments = nlohmann::json::parse(args.empty() ? "{}" : args, nullptr, false);
        if (!arguments.is_object()) {
            return Agent::Tools::Error("Tool arguments must be a JSON object.");
        }

        const auto stopped = [&] {
            return cancelled && cancelled();
        };
        const auto reply = client->call(tool, arguments, [&] {
            if (stopped()) {
                return true;
            }
            std::lock_guard lock(mutex);
            return !current(server) || !offers(server) || server->client != client;
        });
        if (!reply.failure) {
            return Client::Convert(reply.result);
        }
        if (reply.failure.kind == Client::Failure::Kind::Cancelled && !stopped()) {
            return Agent::Tools::Error("This MCP server is no longer available.", true);
        }
        if (reply.failure.kind == Client::Failure::Kind::Unauthorized) {
            std::lock_guard lock(mutex);
            const bool fixedScope = server->connector.token && reply.failure.status == 403;
            if (current(server) && server->client == client && !fixedScope) {
                refuse(server, reply.failure);
            }
        }
        return Agent::Tools::Error(reply.failure.message, reply.failure.mayHaveApplied());
    }
};

AgentConnectors::Vault AgentConnectors::Vault::Keychain() {
    return {
        .read = [](const std::string& id, std::string& value) {
            return Platform::ReadSecret(AgentProviders::KeyService, id, value);
        },
        .write = [](const std::string& id, const std::string& value) {
            return Platform::WriteSecret(AgentProviders::KeyService, id, value);
        },
        .erase = [](const std::string& id) {
            return Platform::DeleteSecret(AgentProviders::KeyService, id);
        },
    };
}

AgentConnectors::AgentConnectors(Vault vault) : impl(std::make_shared<Impl>()) {
    impl->vault = std::move(vault);
}

AgentConnectors::~AgentConnectors() {
    shutdown();
}

void AgentConnectors::sync(const std::vector<Connector>& connectors, bool enabled) {
    std::lock_guard lock(impl->mutex);
    impl->reap();
    if (impl->stopped) {
        return;
    }
    if (impl->enabled == enabled && impl->applied == connectors) {
        for (const auto& [name, server] : impl->servers) {
            if (server->retry && Impl::Clock::now() >= *server->retry) {
                impl->connect(server);
            }
        }
        return;
    }

    auto& servers = impl->servers;
    std::erase_if(servers, [&](const auto& item) {
        const auto& [name, server] = item;
        const auto match = std::find_if(connectors.begin(), connectors.end(), [&](const Connector& connector) {
            return connector.name == name;
        });
        const bool keep = enabled && match != connectors.end() && !Reconnects(server->connector, *match);
        if (!keep) {
            server->cancel->store(true);
        }
        return !keep;
    });

    for (const auto& connector : connectors) {
        if (!enabled) {
            break;
        }
        const auto found = servers.find(connector.name);
        if (found != servers.end()) {
            found->second->connector = connector;
            continue;
        }

        auto server = std::make_shared<Impl::Server>();
        server->connector = connector;
        servers.emplace(connector.name, server);
        if (!connector.enabled) {
            continue;
        }
        if (!Valid(connector)) {
            server->status = {.phase = Status::Phase::Failed, .message = "The server name or URL is not valid."};
            continue;
        }
        server->status = {.phase = Status::Phase::Connecting};
        impl->connect(server);
    }

    impl->enabled = enabled;
    impl->applied = connectors;
    ++impl->revision;
}

void AgentConnectors::signIn(const std::string& name) {
    std::lock_guard lock(impl->mutex);
    const auto found = impl->servers.find(name);
    if (found == impl->servers.end() || found->second->status.phase != Status::Phase::SignIn) {
        return;
    }

    const auto server = found->second;
    ++server->attempt;
    server->retry.reset();
    server->signInCancel = std::make_shared<std::atomic<bool>>(false);
    impl->update(server, {
        .phase = Status::Phase::Authorizing,
        .message = "Finish signing in with your browser.",
    });
    impl->launch([impl = impl.get(), server, auth = impl->credentials(server->connector), challenge = server->challenge,
                  stop = server->signInCancel] {
        const auto open = [impl](const std::string& url) {
            std::lock_guard lock(impl->mutex);
            impl->links.push_back(url);
        };
        const auto cancelled = [cancel = server->cancel, stop] {
            return cancel->load() || stop->load();
        };
        std::string error;
        if (auth->authorize(challenge, open, cancelled, error) == Result::SUCCESS) {
            impl->attach(server);
            return;
        }

        std::lock_guard lock(impl->mutex);
        if (impl->current(server)) {
            impl->update(server, {
                .phase = Status::Phase::SignIn,
                .signedIn = auth->signedIn(),
                .message = error,
            });
        }
    });
}

void AgentConnectors::cancelSignIn(const std::string& name) {
    std::lock_guard lock(impl->mutex);
    const auto found = impl->servers.find(name);
    if (found != impl->servers.end() && found->second->signInCancel) {
        found->second->signInCancel->store(true);
    }
}

void AgentConnectors::signOut(const Connector& connector) {
    store(connector, {});
}

void AgentConnectors::store(const Connector& connector, const std::string& token) {
    std::lock_guard lock(impl->mutex);
    impl->retire(connector.credentialId);
    if (const auto server = impl->find(connector); server && server->connector.enabled) {
        ++server->attempt;
        server->retry.reset();
        server->client.reset();
        server->tools.clear();
        impl->update(server, {.phase = Status::Phase::Connecting});
    }
    impl->launch([impl = impl.get(), connector, token] {
        const bool stored = Auth(impl->vault, connector).store(token) == Result::SUCCESS;
        if (!stored) {
            impl->report(jst::fmt::format("Can't update the keychain entry of MCP server '{}'.", connector.name));
        }

        std::shared_ptr<Impl::Server> server;
        {
            std::lock_guard lock(impl->mutex);
            impl->retire(connector.credentialId);
            if (stored) {
                impl->broken.erase(connector.credentialId);
            } else {
                impl->broken.insert(connector.credentialId);
            }
            server = impl->find(connector);
        }
        if (server) {
            impl->attach(server);
        }
    });
}

void AgentConnectors::forget(const Connector& connector) {
    std::lock_guard lock(impl->mutex);
    impl->retire(connector.credentialId);
    impl->launch([impl = impl.get(), connector] {
        std::string entry;
        const bool stored = impl->vault.read(connector.credentialId, entry) == Result::SUCCESS;
        if (Auth(impl->vault, connector).store({}) != Result::SUCCESS && stored) {
            impl->report(jst::fmt::format("Can't remove the keychain entry of MCP server '{}'.", connector.name));
        }
    });
}

void AgentConnectors::shutdown() {
    std::vector<Impl::Worker> workers;
    {
        std::lock_guard lock(impl->mutex);
        impl->stopped = true;
        for (auto& [name, server] : impl->servers) {
            server->cancel->store(true);
        }
        workers = std::move(impl->workers);
    }
    for (auto& worker : workers) {
        worker.thread.join();
    }
}

U64 AgentConnectors::revision() const {
    std::lock_guard lock(impl->mutex);
    return impl->revision;
}

std::map<std::string, AgentConnectors::Status> AgentConnectors::statuses() const {
    std::lock_guard lock(impl->mutex);
    std::map<std::string, Status> statuses;
    for (const auto& [name, server] : impl->servers) {
        statuses.emplace(name, server->status);
    }
    return statuses;
}

std::vector<Agent::Provider::Function> AgentConnectors::functions() const {
    std::lock_guard lock(impl->mutex);
    std::vector<Agent::Provider::Function> functions;
    for (auto& entry : impl->catalog()) {
        functions.push_back(std::move(entry.function));
    }
    return functions;
}

std::vector<std::string> AgentConnectors::takeLinks() {
    std::lock_guard lock(impl->mutex);
    return std::exchange(impl->links, {});
}

std::vector<std::string> AgentConnectors::takeErrors() {
    std::lock_guard lock(impl->mutex);
    return std::exchange(impl->errors, {});
}

Agent::Session::ToolExecutor AgentConnectors::route(Agent::Session::ToolExecutor fallback) const {
    std::map<std::string, std::pair<std::shared_ptr<Impl::Server>, std::string>> table;
    {
        std::lock_guard lock(impl->mutex);
        for (auto& entry : impl->catalog()) {
            table.emplace(entry.function.name, std::pair(entry.server, entry.tool));
        }
        impl->refresh();
    }
    if (table.empty()) {
        return fallback;
    }

    return [impl = impl, table = std::move(table), fallback = std::move(fallback)](
               const std::string& name, const std::string& args, const Agent::Cancellation& cancelled) {
        const auto found = table.find(name);
        if (found == table.end()) {
            return fallback(name, args, cancelled);
        }
        const auto& [server, tool] = found->second;
        return impl->invoke(server, tool, args, cancelled);
    };
}

bool AgentConnectors::Valid(const Connector& connector) {
    return !Text::IsBlank(connector.name) && AgentEndpoint::Parse(connector.url).has_value();
}

}  // namespace Jetstream
