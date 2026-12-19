#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_CONNECTORS_CLIENT_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_CONNECTORS_CLIENT_HH

#include "connectors.hh"
#include "endpoint.hh"

#include "jetstream/agent/provider.hh"
#include "jetstream/platform.hh"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream {

class AgentConnectors::Client {
 public:
    struct Failure {
        enum class Kind {
            None,
            Unauthorized,
            Expired,
            Rejected,
            Protocol,
            Connection,
            Unavailable,
            Cancelled,
        };

        Kind kind = Kind::None;
        std::string message;
        std::string challenge;
        I32 status = 0;
        I64 code = 0;
        std::vector<std::string> supported;

        bool mayHaveApplied() const;

        explicit operator bool() const {
            return kind != Kind::None;
        }
    };

    struct Reply {
        nlohmann::json result;
        Failure failure;
        std::string session;
    };

    struct Tool {
        std::string name;
        std::string description;
        std::string schema;
    };

    struct Catalog {
        std::vector<Tool> tools;
        std::chrono::milliseconds lifetime{0};
    };

    Client(AgentEndpoint endpoint, std::shared_ptr<Auth> auth);

    Failure connect(const Agent::Cancellation& cancelled);
    Failure list(Catalog& catalog, const Agent::Cancellation& cancelled);
    Reply call(const std::string& tool, const nlohmann::json& arguments, const Agent::Cancellation& cancelled);

    static Agent::Tools::Output Convert(const nlohmann::json& result);

 private:
    static constexpr U64 kRequestTimeoutSeconds = 30;

    struct Link {
        std::string version;
        std::string session;

        bool modern() const;
    };

    struct Request {
        std::string method;
        nlohmann::json params = nlohmann::json::object();
        Platform::Http::Headers headers;
        U64 timeoutSeconds = kRequestTimeoutSeconds;
        bool notification = false;
    };

    struct Mirror {
        std::vector<std::string> path;
        std::string header;
    };

    Failure initialize(Link& link, const Agent::Cancellation& cancelled);
    Reply request(const Request& request, const Agent::Cancellation& cancelled);
    Reply send(const Link& link, const Request& request, const Agent::Cancellation& cancelled);
    Reply post(const Link& link, const Request& request, const Agent::Cancellation& cancelled);
    Reply post(const AgentEndpoint& target, U64 redirects, const Link& link, const Request& request,
               const Agent::Cancellation& cancelled);
    Platform::Http::Headers headers(const Link& link, const Request& request, const std::string& authorization) const;
    Platform::Http::Headers mirror(const std::string& tool, const nlohmann::json& arguments);
    Link current();

    static std::optional<std::string> Annotations(const nlohmann::json& schema, std::vector<Mirror>& mirrors);
    static std::optional<nlohmann::json> Match(const nlohmann::json& message, U64 id);

    AgentEndpoint endpoint;
    std::shared_ptr<Auth> auth;
    std::mutex mutex;
    Link link;
    std::map<std::string, std::vector<Mirror>> mirrors;
    std::atomic<U64> next{1};
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_CONNECTORS_CLIENT_HH
