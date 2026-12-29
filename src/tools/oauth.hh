#ifndef JETSTREAM_TOOLS_OAUTH_HH
#define JETSTREAM_TOOLS_OAUTH_HH

#include "jetstream/config.hh"
#include "jetstream/platform.hh"
#include "jetstream/types.hh"

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace Jetstream {

class JETSTREAM_API OAuth {
 public:
    using Fields = std::vector<std::pair<std::string, std::string>>;
    using Params = std::map<std::string, std::string>;

    struct Authorization {
        std::string verifier;
        std::string state;
        std::string challenge;
    };

    class JETSTREAM_API Callback {
     public:
        struct Config {
            std::string path;
            std::string state;
            U16 preferredPort = 0;
        };

        Result start(const Config& config);
        std::optional<Params> wait(std::chrono::seconds timeout, const std::function<bool()>& cancelled);

        const std::string& redirectUri() const;

     private:
        struct Impl;

        static Platform::Http::Server::Response Serve(Impl& impl, const Platform::Http::Server::Request& request);

        std::shared_ptr<Impl> impl;
        std::string uri;
        Platform::Http::Server server;
    };

    struct JETSTREAM_API Reply {
        I32 status = 0;
        nlohmann::json body;
        std::string error;
        std::string description;
        std::string retryAfter;
        std::string transport;

        bool ok() const;
        std::string message(const std::string& context) const;
    };

    static std::optional<Authorization> CreateAuthorization();
    static Reply ParseReply(const Platform::Http::Client::Response& response);
    static Reply Send(const Platform::Http::Client::Request& request);
    static std::optional<I64> TimestampField(const nlohmann::json& object, const char* name);
    static bool OptionalTimestampField(const nlohmann::json& object, const char* name, std::optional<I64>& value);
    static bool OptionalLifetimeField(const nlohmann::json& object, const char* name, std::optional<I64>& value);
    static I64 ExpiresAt(I64 now, I64 lifetime);
    static std::string ErrorMessage(const std::string& context,
                                    I32 status,
                                    const std::string& error,
                                    const std::string& description,
                                    const std::string& transport);
    static bool VerifyState(const std::string& expected, const std::string& actual);
    static bool Available();
    static I64 Now();
    static std::string RandomToken(U64 size);
    static std::string Challenge(const std::string& verifier);
    static std::string FormBody(const Fields& fields);
    static Params ParseQuery(const std::string& query);
};

}  // namespace Jetstream

#endif  // JETSTREAM_TOOLS_OAUTH_HH
