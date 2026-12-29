#include "http.hh"

#include "text.hh"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <tuple>
#include <utility>

#if defined(JST_OS_WINDOWS)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#endif

namespace Jetstream::Http {

namespace {

constexpr U8 kAsciiDelete = 0x7f;
constexpr I32 kHoursPerDay = 24;
constexpr I32 kMinutesPerHour = 60;
constexpr I32 kSecondsPerMinute = 60;
constexpr I32 kSecondsPerHour = kMinutesPerHour * kSecondsPerMinute;
constexpr I64 kSecondsPerDay = static_cast<I64>(kHoursPerDay) * kSecondsPerHour;
constexpr I64 kYearsPerCentury = 100;
constexpr I64 kRollingYearPivot = 50;
constexpr I64 kEpochYear = 1970;
constexpr I64 kGregorianCycleYears = 400;
constexpr I64 kGregorianCycleDays = 146097;
constexpr U64 kOneDigitWidth = 1;
constexpr U64 kTwoDigitWidth = 2;
constexpr U64 kFourDigitWidth = 4;
constexpr U64 kMaxDelaySeconds = static_cast<U64>(
    std::chrono::duration_cast<std::chrono::seconds>(std::chrono::milliseconds::max()).count());

constexpr std::array<std::string_view, 7> kShortWeekdays{
    "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat",
};
constexpr std::array<std::string_view, 7> kLongWeekdays{
    "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
};
constexpr std::array<std::string_view, 12> kMonths{
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
};

struct ParsedDate {
    I32 year = 0;
    U32 month = 0;
    U32 day = 0;
    I32 hour = 0;
    I32 minute = 0;
    I32 second = 0;
    bool twoDigitYear = false;
};

bool IsHexDigit(char ch) {
    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
}

bool ValidRegName(std::string_view host) {
    if (host.empty()) {
        return false;
    }
    for (U64 index = 0; index < host.size(); ++index) {
        const char ch = host[index];
        if (ch == '%') {
            if (index + 2 >= host.size() || !IsHexDigit(host[index + 1]) || !IsHexDigit(host[index + 2])) {
                return false;
            }
            index += 2;
            continue;
        }
        const bool unreserved = IsUnreserved(static_cast<U8>(ch));
        const bool subDelim = ch == '!' || ch == '$' || ch == '&' || ch == '\'' ||
                              ch == '(' || ch == ')' || ch == '*' || ch == '+' ||
                              ch == ',' || ch == ';' || ch == '=';
        if (!unreserved && !subDelim) {
            return false;
        }
    }
    return true;
}

bool ValidAuthority(std::string_view authority) {
    if (authority.empty() || authority.find('@') != std::string_view::npos ||
        std::any_of(authority.begin(), authority.end(), [](U8 ch) { return ch >= kAsciiDelete; })) {
        return false;
    }

    if (authority.front() == '[') {
        const auto close = authority.find(']');
        if (close == std::string_view::npos) {
            return false;
        }
        const std::string address(authority.substr(1, close - 1));
        in6_addr buffer{};
        if (inet_pton(AF_INET6, address.c_str(), &buffer) != 1) {
            return false;
        }
        authority.remove_prefix(close + 1);
    } else {
        const auto host = authority.substr(0, authority.find(':'));
        if (!ValidRegName(host)) {
            return false;
        }
        authority.remove_prefix(host.size());
    }

    if (authority.empty()) {
        return true;
    }
    if (authority.front() != ':') {
        return false;
    }
    U16 port = 0;
    const auto end = authority.data() + authority.size();
    const auto parsed = std::from_chars(authority.data() + 1, end, port);
    return parsed.ec == std::errc{} && parsed.ptr == end && port != 0;
}

bool ConsumePrefix(std::string_view& input, std::string_view prefix) {
    if (!input.starts_with(prefix)) {
        return false;
    }
    input.remove_prefix(prefix.size());
    return true;
}

template<std::size_t N>
bool ConsumeWord(std::string_view& input, const std::array<std::string_view, N>& words) {
    for (const auto word : words) {
        if (ConsumePrefix(input, word)) {
            return true;
        }
    }
    return false;
}

bool ParseFixedDigits(std::string_view& input, U64 count, I32& value) {
    if (input.size() < count) {
        return false;
    }
    I32 parsed = 0;
    for (U64 index = 0; index < count; ++index) {
        const char ch = input[index];
        if (ch < '0' || ch > '9') {
            return false;
        }
        parsed = parsed * 10 + (ch - '0');
    }
    input.remove_prefix(count);
    value = parsed;
    return true;
}

bool ParseMonth(std::string_view& input, U32& month) {
    for (U64 index = 0; index < kMonths.size(); ++index) {
        if (ConsumePrefix(input, kMonths[index])) {
            month = static_cast<U32>(index + 1);
            return true;
        }
    }
    return false;
}

bool ParseTime(std::string_view& input, I32& hour, I32& minute, I32& second) {
    return ParseFixedDigits(input, kTwoDigitWidth, hour) &&
           ConsumePrefix(input, ":") &&
           ParseFixedDigits(input, kTwoDigitWidth, minute) &&
           ConsumePrefix(input, ":") &&
           ParseFixedDigits(input, kTwoDigitWidth, second);
}

std::optional<ParsedDate> ParseImfFixdate(std::string_view input) {
    ParsedDate parsed;
    I32 day = 0;
    if (!ConsumeWord(input, kShortWeekdays) || !ConsumePrefix(input, ", ") ||
        !ParseFixedDigits(input, kTwoDigitWidth, day) || !ConsumePrefix(input, " ") ||
        !ParseMonth(input, parsed.month) || !ConsumePrefix(input, " ") ||
        !ParseFixedDigits(input, kFourDigitWidth, parsed.year) || !ConsumePrefix(input, " ") ||
        !ParseTime(input, parsed.hour, parsed.minute, parsed.second) ||
        !ConsumePrefix(input, " GMT") || !input.empty()) {
        return std::nullopt;
    }
    parsed.day = static_cast<U32>(day);
    return parsed;
}

std::optional<ParsedDate> ParseRfc850Date(std::string_view input) {
    ParsedDate parsed;
    I32 day = 0;
    if (!ConsumeWord(input, kLongWeekdays) || !ConsumePrefix(input, ", ") ||
        !ParseFixedDigits(input, kTwoDigitWidth, day) || !ConsumePrefix(input, "-") ||
        !ParseMonth(input, parsed.month) || !ConsumePrefix(input, "-") ||
        !ParseFixedDigits(input, kTwoDigitWidth, parsed.year) || !ConsumePrefix(input, " ") ||
        !ParseTime(input, parsed.hour, parsed.minute, parsed.second) ||
        !ConsumePrefix(input, " GMT") || !input.empty()) {
        return std::nullopt;
    }
    parsed.day = static_cast<U32>(day);
    parsed.twoDigitYear = true;
    return parsed;
}

std::optional<ParsedDate> ParseAsctimeDate(std::string_view input) {
    ParsedDate parsed;
    I32 day = 0;
    if (!ConsumeWord(input, kShortWeekdays) || !ConsumePrefix(input, " ") ||
        !ParseMonth(input, parsed.month) || !ConsumePrefix(input, " ")) {
        return std::nullopt;
    }
    const bool parsedDay = ConsumePrefix(input, " ") ? ParseFixedDigits(input, kOneDigitWidth, day)
                                                     : ParseFixedDigits(input, kTwoDigitWidth, day);
    if (!parsedDay || !ConsumePrefix(input, " ") ||
        !ParseTime(input, parsed.hour, parsed.minute, parsed.second) ||
        !ConsumePrefix(input, " ") || !ParseFixedDigits(input, kFourDigitWidth, parsed.year) || !input.empty()) {
        return std::nullopt;
    }
    parsed.day = static_cast<U32>(day);
    return parsed;
}

std::optional<ParsedDate> ParseHttpDate(std::string_view value) {
    if (const auto parsed = ParseImfFixdate(value)) {
        return parsed;
    }
    if (const auto parsed = ParseRfc850Date(value)) {
        return parsed;
    }
    return ParseAsctimeDate(value);
}

}  // namespace

std::optional<Url> ParseUrl(std::string_view url, OriginCase originCase) {
    if (std::any_of(url.begin(), url.end(), [](U8 ch) { return ch <= ' ' || ch == kAsciiDelete || ch == '\\'; })) {
        return std::nullopt;
    }

    url = url.substr(0, url.find('#'));
    const auto schemeEnd = url.find("://");
    if (schemeEnd == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string scheme = Text::ToLower(std::string(url.substr(0, schemeEnd)));
    if (scheme != "http" && scheme != "https") {
        return std::nullopt;
    }

    const auto start = schemeEnd + 3;
    const auto split = url.find_first_of("/?", start);
    std::string authority(url.substr(start, split == std::string_view::npos ? split : split - start));
    if (originCase == OriginCase::Lower) {
        authority = Text::ToLower(std::move(authority));
    }
    if (!ValidAuthority(authority)) {
        return std::nullopt;
    }

    std::string path(split == std::string_view::npos ? std::string_view{} : url.substr(split));
    if (path.empty() || path.front() == '?') {
        path.insert(path.begin(), '/');
    }
    return Url{.origin = scheme + "://" + std::move(authority), .path = std::move(path)};
}

std::optional<std::chrono::milliseconds> RetryAfter(std::string_view value,
                                                    std::chrono::system_clock::time_point now) {
    using namespace std::chrono;

    const auto first = value.find_first_not_of(" \t");
    if (first == std::string_view::npos) {
        return std::nullopt;
    }
    value = value.substr(first, value.find_last_not_of(" \t") - first + 1);

    U64 delay = 0;
    const auto end = value.data() + value.size();
    const auto parsedDelay = std::from_chars(value.data(), end, delay);
    if (parsedDelay.ptr == end) {
        if (parsedDelay.ec == std::errc::result_out_of_range || delay > kMaxDelaySeconds) {
            return milliseconds::max();
        }
        return seconds(delay);
    }

    auto parsed = ParseHttpDate(value);
    if (!parsed) {
        return std::nullopt;
    }
    if (parsed->hour >= kHoursPerDay || parsed->minute >= kMinutesPerHour ||
        parsed->second > kSecondsPerMinute) {
        return std::nullopt;
    }

    I64 resolvedYear = parsed->year;
    if (parsed->twoDigitYear) {
        const auto nowSecondsSinceEpoch = floor<seconds>(now).time_since_epoch();
        const auto nowDaysSinceEpoch = floor<days>(nowSecondsSinceEpoch);
        const I64 rawDays = nowDaysSinceEpoch.count();
        I64 cycles = rawDays / kGregorianCycleDays;
        I64 remainderDays = rawDays % kGregorianCycleDays;
        if (remainderDays < 0) {
            remainderDays += kGregorianCycleDays;
            --cycles;
        }
        const year_month_day shiftedNowDate{sys_days{days{remainderDays}}};
        const I64 nowYear = static_cast<I64>(static_cast<I32>(shiftedNowDate.year())) +
                            cycles * kGregorianCycleYears;
        const I32 nowSecondsOfDay = static_cast<I32>(
            (nowSecondsSinceEpoch - duration_cast<seconds>(nowDaysSinceEpoch)).count());
        const I32 parsedSecondsOfDay = parsed->hour * kSecondsPerHour +
                                       parsed->minute * kSecondsPerMinute +
                                       parsed->second;

        I64 century = (nowYear / kYearsPerCentury) * kYearsPerCentury;
        if (nowYear < 0 && (nowYear % kYearsPerCentury) != 0) {
            century -= kYearsPerCentury;
        }
        resolvedYear = century + parsed->year;
        if (resolvedYear > nowYear + kRollingYearPivot) {
            resolvedYear -= kYearsPerCentury;
        } else if (resolvedYear < nowYear - (kRollingYearPivot - 1)) {
            resolvedYear += kYearsPerCentury;
        }
        if (resolvedYear == nowYear + kRollingYearPivot) {
            const auto parsedKey = std::tuple(parsed->month, parsed->day, parsedSecondsOfDay);
            const auto nowKey = std::tuple(static_cast<U32>(shiftedNowDate.month()),
                                           static_cast<U32>(shiftedNowDate.day()),
                                           nowSecondsOfDay);
            if (parsedKey > nowKey) {
                resolvedYear -= kYearsPerCentury;
            }
        }
    }

    const I64 yearsSinceEpoch = resolvedYear - kEpochYear;
    I64 targetCycles = yearsSinceEpoch / kGregorianCycleYears;
    I64 shiftedTargetYear = yearsSinceEpoch % kGregorianCycleYears;
    if (shiftedTargetYear < 0) {
        shiftedTargetYear += kGregorianCycleYears;
        --targetCycles;
    }
    const year_month_day shiftedTargetDate{
        year{static_cast<I32>(kEpochYear + shiftedTargetYear)},
        month{parsed->month},
        day{parsed->day},
    };
    if (!shiftedTargetDate.ok()) {
        return std::nullopt;
    }

    const I64 targetDays = sys_days{shiftedTargetDate}.time_since_epoch().count() +
                           targetCycles * kGregorianCycleDays;
    const I64 targetSeconds = targetDays * kSecondsPerDay +
                              static_cast<I64>(parsed->hour) * kSecondsPerHour +
                              static_cast<I64>(parsed->minute) * kSecondsPerMinute +
                              static_cast<I64>(parsed->second);
    const auto nowMillis = floor<milliseconds>(now).time_since_epoch();
    const auto nowSeconds = floor<seconds>(nowMillis);
    const auto subsecond = nowMillis - nowSeconds;
    if (targetSeconds <= nowSeconds.count()) {
        return milliseconds::zero();
    }
    const U64 deltaSeconds = static_cast<U64>(targetSeconds) - static_cast<U64>(nowSeconds.count());
    if (deltaSeconds > kMaxDelaySeconds) {
        return milliseconds::max();
    }
    return duration_cast<milliseconds>(seconds(static_cast<I64>(deltaSeconds))) - subsecond;
}

}  // namespace Jetstream::Http
