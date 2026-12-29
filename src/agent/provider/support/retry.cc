#include "base.hh"

#include "tools/http.hh"

#include <algorithm>
#include <random>

namespace Jetstream::Agent::Detail {

std::optional<std::chrono::milliseconds> Retry::Delay(const Provider::Error& failure, U32 attempt, U32 maxRetries,
                                                      std::chrono::system_clock::time_point now) {
    using Kind = Provider::Error::Kind;

    const bool retryable = failure.kind == Kind::RateLimit ||
                           failure.kind == Kind::Server ||
                           failure.kind == Kind::Timeout ||
                           failure.kind == Kind::Connection;
    if (attempt >= maxRetries || !retryable) {
        return std::nullopt;
    }

    if (const auto delay = Http::RetryAfter(failure.retryAfter, now)) {
        if (*delay > MaxAfter) {
            return std::nullopt;
        }
        return delay;
    }

    const U64 backoff = std::min<U64>(1000ULL << std::min<U32>(attempt, 5), 30000);
    static thread_local std::mt19937 random(std::random_device{}());
    std::uniform_int_distribution<U64> jitter(backoff * 3 / 4, backoff);
    return std::chrono::milliseconds(jitter(random));
}

}  // namespace Jetstream::Agent::Detail
