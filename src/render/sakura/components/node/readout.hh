#ifndef JETSTREAM_RENDER_SAKURA_NODE_READOUT_HH
#define JETSTREAM_RENDER_SAKURA_NODE_READOUT_HH

#include <jetstream/types.hh>

#include <cmath>
#include <limits>
#include <optional>
#include <string>

namespace Jetstream::Sakura {

constexpr F64 kMaxDurationSeconds = 1e14;
constexpr U64 kBytesPerKiB = 1024;
constexpr U64 kBytesPerMiB = 1024 * 1024;
constexpr U64 kBytesPerGiB = 1024 * 1024 * 1024;
constexpr U64 kTenthsPerSecond = 10;
constexpr U64 kSecondsPerMinute = 60;
constexpr U64 kMinutesPerHour = 60;

inline std::string FormatBytes(const U64 bytes) {
    if (bytes < kBytesPerKiB) {
        return jst::fmt::format("{} B", bytes);
    }
    if (bytes < kBytesPerMiB) {
        return jst::fmt::format("{} KiB", bytes / kBytesPerKiB);
    }
    if (bytes < kBytesPerGiB) {
        return jst::fmt::format("{} MiB", bytes / kBytesPerMiB);
    }
    return jst::fmt::format("{} GiB", bytes / kBytesPerGiB);
}

inline std::optional<std::string> FormatDuration(const F64 durationSeconds) {
    if (!std::isfinite(durationSeconds) || durationSeconds < 0.0 || durationSeconds > kMaxDurationSeconds) {
        return std::nullopt;
    }
    const F64 tenthsFloat = std::round(durationSeconds * static_cast<F64>(kTenthsPerSecond));
    if (!std::isfinite(tenthsFloat) || tenthsFloat < 0.0 ||
        tenthsFloat >= static_cast<F64>(std::numeric_limits<U64>::max())) {
        return std::nullopt;
    }
    const U64 totalTenths = static_cast<U64>(tenthsFloat);
    const U64 tenths = totalTenths % kTenthsPerSecond;
    const U64 totalSeconds = totalTenths / kTenthsPerSecond;
    const U64 seconds = totalSeconds % kSecondsPerMinute;
    const U64 totalMinutes = totalSeconds / kSecondsPerMinute;
    const U64 minutes = totalMinutes % kMinutesPerHour;
    const U64 hours = totalMinutes / kMinutesPerHour;
    if (hours > 0) {
        return jst::fmt::format("{}:{:02}:{:02}", hours, minutes, seconds);
    }
    return jst::fmt::format("{}:{:02}.{}", minutes, seconds, tenths);
}

}  // namespace Jetstream::Sakura

#endif  // JETSTREAM_RENDER_SAKURA_NODE_READOUT_HH
