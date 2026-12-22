#ifndef JETSTREAM_AGENT_SUPPORT_BASE_HH
#define JETSTREAM_AGENT_SUPPORT_BASE_HH

#include "jetstream/agent/provider.hh"

#include <chrono>

namespace Jetstream::Agent::Detail {

class Cancellable {
 public:
    static bool Wait(std::chrono::milliseconds delay, const Cancellation& cancelled);
};

}  // namespace Jetstream::Agent::Detail

#endif  // JETSTREAM_AGENT_SUPPORT_BASE_HH
