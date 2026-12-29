#ifndef JETSTREAM_TOOLS_HTTP_HH
#define JETSTREAM_TOOLS_HTTP_HH

#include "jetstream/types.hh"

#include <chrono>
#include <optional>
#include <string>
#include <string_view>

namespace Jetstream::Http {

struct Url {
    std::string origin;
    std::string path;
};

enum class OriginCase {
    Preserve,
    Lower,
};

inline constexpr bool IsUnreserved(U8 ch) {
    return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
           (ch >= '0' && ch <= '9') || ch == '-' || ch == '.' ||
           ch == '_' || ch == '~';
}

JETSTREAM_API std::optional<Url> ParseUrl(std::string_view url, OriginCase originCase = OriginCase::Preserve);
JETSTREAM_API std::optional<std::chrono::milliseconds> RetryAfter(
    std::string_view value,
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now());

}  // namespace Jetstream::Http

#endif  // JETSTREAM_TOOLS_HTTP_HH
