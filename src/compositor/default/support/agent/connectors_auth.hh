#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_CONNECTORS_AUTH_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_CONNECTORS_AUTH_HH

#include "connectors.hh"

#include "jetstream/agent/provider.hh"

#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <string>

namespace Jetstream {

class AgentConnectors::Auth {
 public:
    using Opener = std::function<void(const std::string& url)>;
    using Reporter = std::function<void(const std::string& message)>;

    struct Session {
        std::string clientId;
        std::string clientSecret;
        std::string tokenEndpoint;
        std::string resource;
        std::string scope;
        std::string accessToken;
        std::string refreshToken;
        I64 expiresAt = 0;
    };

    struct Credential {
        std::string token;
        std::optional<Session> session;
    };

    enum class Renewal {
        Done,
        Rejected,
        Unavailable,
    };

    Auth(Vault vault, Connector connector, Reporter report = {});

    void load(const Agent::Cancellation& cancelled);
    void retire();
    std::optional<std::string> header(const Agent::Cancellation& cancelled);
    Renewal renew(const Agent::Cancellation& cancelled);
    bool signedIn() const;
    bool missing() const;

    Result store(const std::string& token);
    Result authorize(const std::string& challenge, const Opener& open, const Agent::Cancellation& cancelled,
                     std::string& error);

    static std::string Parameter(const std::string& challenge, const std::string& name);

 private:
    void assign(Credential next);
    Result save();
    Renewal refresh(const Agent::Cancellation& cancelled);

    Vault vault;
    Connector connector;
    Reporter report;
    mutable std::mutex mutex;
    std::atomic<bool> retired{false};
    std::atomic<bool> active{false};
    bool loaded = false;
    Credential credential;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_CONNECTORS_AUTH_HH
