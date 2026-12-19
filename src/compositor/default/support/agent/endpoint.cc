#include "endpoint.hh"

#include "jetstream/logger.hh"

#include "tools/text.hh"

#include <algorithm>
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
    const auto trimmed = Text::TrimBlank(url);
    const auto scheme = trimmed.find("://");
    if (scheme == std::string::npos) {
        return std::nullopt;
    }

    const auto protocol = Text::ToLower(trimmed.substr(0, scheme));
    if (protocol != "http" && protocol != "https") {
        return std::nullopt;
    }

    const bool unsafe = std::any_of(trimmed.begin(), trimmed.end(), [](const unsigned char c) {
        return c <= ' ' || c == 0x7f || c == '\\';
    });
    const auto rest = trimmed.substr(scheme + 3, trimmed.find('#') - scheme - 3);
    const auto split = rest.find_first_of("/?");
    const auto authority = rest.substr(0, split);
    if (unsafe || authority.empty() || authority.front() == ':' || authority.find('@') != std::string::npos) {
        return std::nullopt;
    }

    std::string path = split == std::string::npos ? "/" : rest.substr(split);
    if (path.front() == '?') {
        path = "/" + path;
    }
    return AgentEndpoint{.origin = protocol + "://" + Text::ToLower(authority), .path = std::move(path)};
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
