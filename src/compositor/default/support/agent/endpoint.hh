#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_ENDPOINT_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_ENDPOINT_HH

#include "jetstream/platform.hh"

#include <optional>
#include <string>

namespace Jetstream {

struct AgentEndpoint {
    std::string origin;
    std::string path;

    bool secure() const;
    std::optional<AgentEndpoint> follow(const std::string& location) const;
    std::string explain(const Platform::Http::Error& error) const;

    static std::optional<AgentEndpoint> Parse(const std::string& url);
    static bool Loopback(const std::string& url);
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_ENDPOINT_HH
