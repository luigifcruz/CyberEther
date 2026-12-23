#ifndef JETSTREAM_TOOLS_THROUGHPUT_HH
#define JETSTREAM_TOOLS_THROUGHPUT_HH

#include <atomic>
#include <chrono>

#include <jetstream/tools/snapshot.hh>
#include <jetstream/types.hh>

namespace Jetstream::Tools {

class ThroughputMeter {
 public:
    using Clock = std::chrono::steady_clock;

    static constexpr F64 MeasurementPeriodSeconds = 0.10;
    static constexpr F64 SmoothingAlpha = 0.3;
    static constexpr auto IdleTimeout = std::chrono::seconds(1);

    void reset(const Clock::time_point now = Clock::now()) {
        rate.publish(0.0f);
        bytes = 0;
        lastMeasurement = now;
        lastUpdateNs.store(0, std::memory_order_release);
    }

    void update(const U64 deltaBytes, const Clock::time_point now = Clock::now()) {
        const I64 previousUpdateNs = lastUpdateNs.load(std::memory_order_relaxed);
        if (previousUpdateNs != 0) {
            const auto previousUpdate = Clock::time_point(Clock::duration(previousUpdateNs));
            if (now - previousUpdate >= IdleTimeout) {
                rate.publish(0.0f);
                bytes = 0;
                if (deltaBytes == 0) {
                    lastMeasurement = now;
                }
            }
        }

        bytes += deltaBytes;

        const F64 elapsed = std::chrono::duration<F64>(now - lastMeasurement).count();
        if (elapsed >= MeasurementPeriodSeconds) {
            const F64 instant = static_cast<F64>(bytes) / 1e6 / elapsed;
            const F64 smoothed = SmoothingAlpha * instant + (1.0 - SmoothingAlpha) * rate.get();
            rate.publish(static_cast<F32>(smoothed));

            bytes = 0;
            lastMeasurement = now;
        }

        lastUpdateNs.store(now.time_since_epoch().count(), std::memory_order_release);
    }

    F32 get(const Clock::time_point now = Clock::now()) const {
        const I64 updatedNs = lastUpdateNs.load(std::memory_order_acquire);
        if (updatedNs == 0) {
            return 0.0f;
        }
        const auto updated = Clock::time_point(Clock::duration(updatedNs));
        if (now - updated >= IdleTimeout) {
            return 0.0f;
        }
        return rate.get();
    }

 private:
    U64 bytes = 0;
    Clock::time_point lastMeasurement{};
    Snapshot<F32> rate{0.0f};
    std::atomic<I64> lastUpdateNs{0};
};

}  // namespace Jetstream::Tools

#endif  // JETSTREAM_TOOLS_THROUGHPUT_HH
