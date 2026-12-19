#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_SCHEDULE_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_SCHEDULE_HH

#include "jetstream/agent/tools.hh"

#include <chrono>
#include <functional>
#include <string>
#include <vector>

namespace Jetstream {

struct DefaultCompositorState;
struct DefaultCompositorCallbacks;

class AgentSchedule {
 public:
    using Clock = std::chrono::steady_clock;
    using Submit = std::function<bool(const std::string&)>;

    static constexpr U64 MaxPrompts = 8;

    AgentSchedule(DefaultCompositorState& state, const DefaultCompositorCallbacks& callbacks);

    static bool Handles(const std::string& name);
    static std::vector<Agent::Tools::Definition> Definitions();
    static U64 DueIn(Clock::time_point due, Clock::time_point now);

    Agent::Tools::Output execute(const std::string& name, const std::string& args, Clock::time_point now) const;
    void poll(Clock::time_point now, const Submit& submit) const;

 private:
    DefaultCompositorState& state;
    const DefaultCompositorCallbacks& callbacks;

    Agent::Tools::Output schedule(const std::string& args, Clock::time_point now) const;
    Agent::Tools::Output list(Clock::time_point now) const;
    Agent::Tools::Output cancel(const std::string& args) const;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_SUPPORT_AGENT_SCHEDULE_HH
