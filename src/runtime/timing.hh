#ifndef JETSTREAM_RUNTIME_TIMING_HH
#define JETSTREAM_RUNTIME_TIMING_HH

#include <atomic>
#include <mutex>

#include "jetstream/runtime.hh"

namespace Jetstream {

struct Runtime::TimingControl {
    std::atomic<U64> session = 0;
    std::mutex mutex;
    U64 requests = 0;
};

struct Runtime::TimingRequest {
    explicit TimingRequest(const std::shared_ptr<TimingControl>& control) : control(control) {
        std::lock_guard lock(control->mutex);
        if (++control->requests == 1) {
            static std::atomic<U64> sessions{0};
            control->session.store(++sessions, std::memory_order_release);
        }
    }

    ~TimingRequest() {
        std::lock_guard lock(control->mutex);
        if (--control->requests == 0) {
            control->session.store(0, std::memory_order_release);
        }
    }

    TimingRequest(const TimingRequest&) = delete;
    TimingRequest& operator=(const TimingRequest&) = delete;

 private:
    std::shared_ptr<TimingControl> control;
};

}  // namespace Jetstream

#endif  // JETSTREAM_RUNTIME_TIMING_HH
