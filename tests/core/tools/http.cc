#include <catch2/catch_test_macros.hpp>

#include <chrono>

#include "tools/http.hh"

using namespace Jetstream;

namespace {

constexpr I32 kMaxRfc850FutureDays = 50 * 366;

}  // namespace

TEST_CASE("HTTP requests normalize schemes, keep the origin and query, and omit the fragment", "[core][tools][http]") {
    const auto query = Http::ParseUrl("https://Example.test:65535?key=A%2FB#part");
    REQUIRE(query);
    CHECK(query->origin == "https://Example.test:65535");
    CHECK(query->path == "/?key=A%2FB");

    const auto mixedScheme = Http::ParseUrl("HTTPS://Example.test/Path?name=Bob#part");
    REQUIRE(mixedScheme);
    CHECK(mixedScheme->origin == "https://Example.test");
    CHECK(mixedScheme->path == "/Path?name=Bob");

    const auto root = Http::ParseUrl("http://[::1]:80#part");
    REQUIRE(root);
    CHECK(root->origin == "http://[::1]:80");
    CHECK(root->path == "/");

    const auto normalized = Http::ParseUrl("HTTPS://Example.test/Path?name=Bob#part", Http::OriginCase::Lower);
    REQUIRE(normalized);
    CHECK(normalized->origin == "https://example.test");
    CHECK(normalized->path == "/Path?name=Bob");
}

TEST_CASE("HTTP endpoints reject malformed authorities, ports and unsafe characters", "[core][tools][http]") {
    for (const auto* url : {"", "example.test", "file:///tmp", "https:///path", "http://:80",
                            "http://user@example.test", "https://example.test:", "http://localhost:0",
                            "http://localhost:+80", "http://localhost:65536", "http://localhost:80:90",
                            "http://localhost:80a", "http://::1", "http://[::1", "http://[:::]",
                            "http://[::1]a", "http://[::1]:", "http://localhost]", "http://a\\b",
                            "https://a|b/", "https://a\"b/", "https://%zz/", "https://%2/",
                            "https://example.test/a b", "https://example.test/\r\n"}) {
        CAPTURE(url);
        CHECK_FALSE(Http::ParseUrl(url));
    }
}

TEST_CASE("HTTP retry delays parse all date formats, handle boundaries, and saturate on overflow",
          "[core][tools][http]") {
    using namespace std::chrono;

    const auto now = sys_days(year{2026}/10/1) + 12h + 125ms + 500us;
    CHECK(Http::RetryAfter(" 120\t", now) == 120s);
    CHECK(Http::RetryAfter("Thu, 01 Oct 2026 12:00:05 GMT", now) == 4875ms);
    CHECK(Http::RetryAfter("Thursday, 01-Oct-26 12:00:05 GMT", now) == 4875ms);
    CHECK(Http::RetryAfter("Thu Oct  1 12:00:05 2026", now) == 4875ms);
    CHECK(Http::RetryAfter("Thu, 01 Oct 2026 12:00:00 GMT", now) == 0ms);
    CHECK(Http::RetryAfter("9223372036854776", now) == milliseconds::max());
    CHECK(Http::RetryAfter("18446744073709551616", now) == milliseconds::max());

    const auto farFuture = Http::RetryAfter("Fri, 31 Dec 9999 00:00:00 GMT", now);
    REQUIRE(farFuture);
    CHECK(*farFuture == duration_cast<milliseconds>(
        duration_cast<seconds>(sys_days(year{9999}/12/31).time_since_epoch()) -
        floor<seconds>(now).time_since_epoch()) - 125ms);

    const auto rollingFuture = Http::RetryAfter("Wednesday, 01-Jan-70 00:00:00 GMT", now);
    REQUIRE(rollingFuture);
    CHECK(*rollingFuture == duration_cast<milliseconds>(
        duration_cast<seconds>(sys_days(year{2070}/1/1).time_since_epoch()) -
        floor<seconds>(now).time_since_epoch()) - 125ms);
    CHECK(Http::RetryAfter("Thursday, 01-Oct-76 12:00:00 GMT", now) > 0ms);
    CHECK(Http::RetryAfter("Thursday, 01-Oct-76 12:00:01 GMT", now) == 0ms);
    CHECK(Http::RetryAfter("Saturday, 01-Jan-77 00:00:00 GMT", now) == 0ms);
    const auto firstMinDelay = Http::RetryAfter("Thursday, 01-Oct-26 12:00:05 GMT", system_clock::time_point::min());
    const auto secondMinDelay = Http::RetryAfter("Thursday, 01-Oct-76 12:00:05 GMT", system_clock::time_point::min());
    REQUIRE(firstMinDelay);
    REQUIRE(secondMinDelay);
    CHECK(*firstMinDelay <= days(kMaxRfc850FutureDays));
    CHECK(*secondMinDelay <= days(kMaxRfc850FutureDays));
    CHECK((*firstMinDelay > 0ms) != (*secondMinDelay > 0ms));

    for (const auto* invalid : {"120s", "Thu, 01 Oct 2026 12:00:05", "Thu, 01 Oct 2026 12:00:05 UTC",
                                "Thu, 01 Oct 2026", "Thursday, 01-Oct-26 12:00:05",
                                "Thu, 01 Oct 2026 12:00:05 GMT trailing",
                                "Thu, 31 Sep 2026 12:00:05 GMT"}) {
        CAPTURE(invalid);
        CHECK_FALSE(Http::RetryAfter(invalid, now));
    }
}
