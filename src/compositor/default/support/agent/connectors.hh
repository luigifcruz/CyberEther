#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_CONNECTORS_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_CONNECTORS_HH

#include "../../model/state.hh"

#include "jetstream/agent/provider.hh"
#include "jetstream/agent/session.hh"
#include "jetstream/settings.hh"
#include "jetstream/types.hh"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace Jetstream {

class AgentConnectors {
 public:
    using Connector = Settings::Intelligence::Connector;
    using Status = DefaultCompositorState::AgentState::ConnectorStatus;

    struct Vault {
        std::function<Result(const std::string&, std::string&)> read;
        std::function<Result(const std::string&, const std::string&)> write;
        std::function<Result(const std::string&)> erase;

        static Vault Keychain();
    };

    class Auth;
    class Client;

    explicit AgentConnectors(Vault vault);
    ~AgentConnectors();

    AgentConnectors(const AgentConnectors&) = delete;
    AgentConnectors& operator=(const AgentConnectors&) = delete;

    void sync(const std::vector<Connector>& connectors, bool enabled);
    void signIn(const std::string& name);
    void cancelSignIn(const std::string& name);
    void signOut(const Connector& connector);
    void store(const Connector& connector, const std::string& token);
    void forget(const Connector& connector);
    void shutdown();

    U64 revision() const;
    std::map<std::string, Status> statuses() const;
    std::vector<Agent::Provider::Function> functions() const;
    std::vector<std::string> takeLinks();
    std::vector<std::string> takeErrors();
    Agent::Session::ToolExecutor route(Agent::Session::ToolExecutor fallback) const;

    static bool Valid(const Connector& connector);

 private:
    struct Impl;
    std::shared_ptr<Impl> impl;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_CONNECTORS_HH
