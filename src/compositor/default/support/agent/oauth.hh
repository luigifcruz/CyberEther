#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_OAUTH_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_OAUTH_HH

#include "jetstream/agent/provider.hh"
#include "jetstream/config.hh"
#include "jetstream/platform.hh"
#include "jetstream/types.hh"

#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace Jetstream {

class AgentOAuth {
 public:
    using Fields = std::vector<std::pair<std::string, std::string>>;
    using Params = std::map<std::string, std::string>;

    class Callback {
     public:
        struct Config {
            std::string path;
            std::string state;
            U16 preferredPort = 0;
        };

        Result start(const Config& config);
        std::optional<Params> wait(std::chrono::seconds timeout, const Agent::Cancellation& cancelled);

        const std::string& redirectUri() const;

     private:
        struct Impl;

        static Platform::Http::Server::Response Serve(Impl& impl, const Platform::Http::Server::Request& request);

        std::shared_ptr<Impl> impl;
        std::string uri;
        Platform::Http::Server server;
    };

    static bool Available();
    static I64 Now();
    static std::string RandomToken(U64 size);
    static std::string Challenge(const std::string& verifier);
    static std::string FormBody(const Fields& fields);
    static Params ParseQuery(const std::string& query);
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_OAUTH_HH
