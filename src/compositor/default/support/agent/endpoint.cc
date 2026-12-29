#include "endpoint.hh"

#include "jetstream/logger.hh"

#include "tools/http.hh"
#include "tools/text.hh"

#include <utility>

namespace Jetstream {

bool AgentEndpoint::secure() const {
    return origin.starts_with("https://") || Loopback(origin);
}

std::optional<AgentEndpoint> AgentEndpoint::follow(const std::string& location) const {
    if (location.starts_with("/") && !location.starts_with("//")) {
        return Parse(origin + location);
    }
    return Parse(location);
}

std::string AgentEndpoint::explain(const Platform::Http::Error& error) const {
    using Kind = Platform::Http::Error::Kind;

    switch (error.kind) {
        case Kind::Timeout:
            return jst::fmt::format("The request to {} timed out.", origin);
        case Kind::Cancelled:
            return jst::fmt::format("The request to {} was cancelled.", origin);
        default:
            return Text::Sentence(jst::fmt::format("The request to {} failed: {}", origin, error.message));
    }
}

std::optional<AgentEndpoint> AgentEndpoint::Parse(const std::string& url) {
    auto parsed = Http::ParseUrl(Text::TrimBlank(url), Http::OriginCase::Lower);
    if (!parsed) {
        return std::nullopt;
    }
    return AgentEndpoint{.origin = std::move(parsed->origin), .path = std::move(parsed->path)};
}

bool AgentEndpoint::Loopback(const std::string& url) {
    const auto scheme = url.find("://");
    if (scheme == std::string::npos) {
        return false;
    }

    std::string host = url.substr(scheme + 3);
    if (host.starts_with("[")) {
        host = host.substr(0, host.find(']') + 1);
    } else {
        host = host.substr(0, host.find_first_of(":/"));
    }

    return host == "localhost" || host == "127.0.0.1" || host == "[::1]";
}

}  // namespace Jetstream
