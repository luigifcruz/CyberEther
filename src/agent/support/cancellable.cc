#include "base.hh"

#include <algorithm>
#include <thread>

namespace Jetstream::Agent::Detail {

bool Cancellable::Wait(std::chrono::milliseconds delay, const Cancellation& cancelled) {
    const auto deadline = std::chrono::steady_clock::now() + delay;
    const auto step = std::chrono::steady_clock::duration(std::chrono::milliseconds(20));

    while (!cancelled || !cancelled()) {
        const auto remaining = deadline - std::chrono::steady_clock::now();
        if (remaining <= remaining.zero()) {
            return true;
        }
        std::this_thread::sleep_for(std::min(remaining, step));
    }

    return false;
}

}  // namespace Jetstream::Agent::Detail
