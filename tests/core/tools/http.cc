#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <future>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tools/base64.hh"
#include "tools/http.hh"
#include "tools/oauth.hh"
#include "tools/qr.hh"

using namespace Jetstream;

namespace {

constexpr I32 kMaxRfc850FutureDays = 50 * 366;
constexpr U64 kMaxQrBinaryBytes = 2953;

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

TEST_CASE("Base64 and Base64URL reject non-ASCII bytes and invalid alphabets", "[core][tools][base64]") {
    const std::vector<U8> payload{0xFB, 0xFF, 0xFE, 0x00, 0x01};
    const auto encoded = Base64::UrlEncode(payload.data(), payload.size());
    CHECK(encoded.find('+') == std::string::npos);
    CHECK(encoded.find('/') == std::string::npos);
    CHECK(encoded.find('=') == std::string::npos);
    CHECK(Base64::UrlDecode(encoded) == payload);
    CHECK(Base64::UrlDecode(encoded + "=") == payload);

    CHECK(Base64::Decode(std::string("\x80\x81\x82\x83", 4)).empty());
    CHECK(Base64::Decode(std::string("AA\xFF=", 4)).empty());
    CHECK(Base64::UrlDecode(std::string("\x80\x81\x82\x83", 4)).empty());
    CHECK(Base64::UrlDecode("+/==").empty());
    CHECK(Base64::UrlDecode("A").empty());
    CHECK(Base64::UrlDecode("A=AA").empty());
    CHECK(Base64::UrlDecode("AA===").empty());
}

TEST_CASE("OAuth timestamps and reply parsing handle bounds and error payloads", "[core][tools][oauth]") {
    const nlohmann::json payload = {
        {"signed", -42},
        {"negativeFloat", -0.5},
        {"unsigned", 3600U},
        {"float", 123.75},
        {"null", nullptr},
        {"tooBigUnsigned", std::numeric_limits<U64>::max()},
        {"tooBigFloat", 1e30},
        {"text", "3600"},
    };
    CHECK(OAuth::TimestampField(payload, "signed") == -42);
    CHECK(OAuth::TimestampField(payload, "unsigned") == 3600);
    CHECK(OAuth::TimestampField(payload, "float") == 123);
    CHECK_FALSE(OAuth::TimestampField(payload, "tooBigUnsigned").has_value());
    CHECK_FALSE(OAuth::TimestampField(payload, "tooBigFloat").has_value());
    CHECK_FALSE(OAuth::TimestampField(payload, "text").has_value());
    CHECK_FALSE(OAuth::TimestampField(payload, "missing").has_value());

    std::optional<I64> optionalTimestamp = 99;
    CHECK(OAuth::OptionalTimestampField(payload, "missing", optionalTimestamp));
    CHECK_FALSE(optionalTimestamp.has_value());
    optionalTimestamp = 99;
    CHECK(OAuth::OptionalTimestampField(payload, "null", optionalTimestamp));
    CHECK_FALSE(optionalTimestamp.has_value());
    CHECK(OAuth::OptionalTimestampField(payload, "unsigned", optionalTimestamp));
    CHECK(optionalTimestamp == 3600);
    CHECK_FALSE(OAuth::OptionalTimestampField(payload, "tooBigFloat", optionalTimestamp));
    CHECK(optionalTimestamp == 3600);
    CHECK_FALSE(OAuth::OptionalTimestampField(payload, "text", optionalTimestamp));
    CHECK(optionalTimestamp == 3600);

    std::optional<I64> optionalLifetime = 99;
    CHECK(OAuth::OptionalLifetimeField(payload, "missing", optionalLifetime));
    CHECK_FALSE(optionalLifetime.has_value());
    optionalLifetime = 99;
    CHECK(OAuth::OptionalLifetimeField(payload, "null", optionalLifetime));
    CHECK_FALSE(optionalLifetime.has_value());
    CHECK(OAuth::OptionalLifetimeField(payload, "float", optionalLifetime));
    CHECK(optionalLifetime == 123);
    CHECK_FALSE(OAuth::OptionalLifetimeField(payload, "signed", optionalLifetime));
    CHECK(optionalLifetime == 123);
    CHECK_FALSE(OAuth::OptionalLifetimeField(payload, "negativeFloat", optionalLifetime));
    CHECK(optionalLifetime == 123);
    CHECK_FALSE(OAuth::OptionalLifetimeField(payload, "tooBigFloat", optionalLifetime));
    CHECK(optionalLifetime == 123);

    CHECK(OAuth::ExpiresAt(std::numeric_limits<I64>::max() - 10, 100) == std::numeric_limits<I64>::max());
    CHECK(OAuth::ExpiresAt(std::numeric_limits<I64>::min() + 10, -100) == std::numeric_limits<I64>::min());

    Platform::Http::Client::Response response;
    response.status = 400;
    response.body = R"({"error":{"code":"invalid_grant","message":"Expired token."}})";
    const auto parsed = OAuth::ParseReply(response);
    CHECK_FALSE(parsed.ok());
    CHECK(parsed.error == "invalid_grant");
    CHECK(parsed.description == "Expired token.");
    CHECK(parsed.message("Refresh failed") == "Refresh failed: Expired token (HTTP 400).");
}

TEST_CASE("OAuth callback rejects incomplete replies and distinguishes cancellation from errors",
          "[core][tools][oauth]") {
    if (!OAuth::Available()) {
        SKIP("OAuth is unavailable in this build.");
    }

    const auto fetch = [](const std::string& fullUrl) {
        const auto parsed = Http::ParseUrl(fullUrl);
        REQUIRE(parsed);
        Platform::Http::Client::Request request;
        request.method = "GET";
        request.host = parsed->origin;
        request.path = parsed->path;
        request.timeoutSeconds = 5;
        return Platform::Http::Client::Send(request);
    };

    SECTION("Incomplete callback does not consume state and empty error is normalized") {
        OAuth::Callback callback;
        REQUIRE(callback.start({.path = "/callback", .state = "expected-state"}) == Result::SUCCESS);

        auto waiter = std::async(std::launch::async, [&] {
            return callback.wait(std::chrono::seconds(5), {});
        });

        const auto missingCode = fetch(callback.redirectUri() + "?state=expected-state");
        CHECK(missingCode.status == 400);

        const auto ok = fetch(callback.redirectUri() + "?state=expected-state&code=abc&error=");
        CHECK(ok.status == 200);
        CHECK(ok.body.find("Sign-in Response Received") != std::string::npos);

        const auto params = waiter.get();
        REQUIRE(params);
        CHECK(params->at("code") == "abc");
        CHECK_FALSE(params->contains("error"));
    }

    SECTION("Non-cancellation OAuth errors use neutral confirmation copy") {
        OAuth::Callback callback;
        REQUIRE(callback.start({.path = "/callback", .state = "error-state"}) == Result::SUCCESS);

        auto waiter = std::async(std::launch::async, [&] {
            return callback.wait(std::chrono::seconds(5), {});
        });

        const auto response = fetch(callback.redirectUri() + "?state=error-state&error=server_error");
        CHECK(response.status == 200);
        CHECK(response.body.find("Sign-in Response Received") != std::string::npos);
        CHECK(response.body.find("Sign-in Cancelled") == std::string::npos);

        const auto params = waiter.get();
        REQUIRE(params);
        CHECK(params->at("error") == "server_error");
    }

    SECTION("Access denied OAuth error shows cancellation copy") {
        OAuth::Callback callback;
        REQUIRE(callback.start({.path = "/callback", .state = "cancel-state"}) == Result::SUCCESS);

        auto waiter = std::async(std::launch::async, [&] {
            return callback.wait(std::chrono::seconds(5), {});
        });

        const auto response = fetch(callback.redirectUri() + "?state=cancel-state&error=access_denied");
        CHECK(response.status == 200);
        CHECK(response.body.find("Sign-in Cancelled") != std::string::npos);

        const auto params = waiter.get();
        REQUIRE(params);
        CHECK(params->at("error") == "access_denied");
    }
}

TEST_CASE("QR encoding handles embedded NUL bytes and rejects invalid terminal dimensions", "[core][tools][qr]") {
    Qr qr;
    qr.encode("");
    CHECK(qr.width == 0);
    CHECK(qr.data.empty());
    CHECK(qr.format({.title = "Title", .hint = "Hint"}).empty());

    qr.encode("abc");
    REQUIRE(qr.width > 0);
    const auto prefixData = qr.data;
    const I32 prefixWidth = qr.width;
    CHECK(prefixData.size() == static_cast<U64>(prefixWidth) * static_cast<U64>(prefixWidth));

    qr.encode(std::string("abc\0def", 7));
    REQUIRE(qr.width > 0);
    CHECK(qr.data != prefixData);

    qr.encode(std::string(kMaxQrBinaryBytes, 'a'));
    CHECK(qr.width > 0);
    CHECK(qr.data.size() == static_cast<U64>(qr.width) * static_cast<U64>(qr.width));

    qr.encode(std::string(kMaxQrBinaryBytes + 1, 'a'));
    CHECK(qr.width == 0);
    CHECK(qr.data.empty());

    qr.encode("abc");
    REQUIRE(qr.width > 0);
    CHECK_FALSE(qr.format({.title = "Title", .hint = "Hint", .border = 2}).empty());
    CHECK(qr.format({.title = "Title", .hint = "Hint", .border = -1}).empty());
    CHECK(qr.format({.title = "Title", .hint = "Hint", .border = std::numeric_limits<I32>::max()}).empty());
}
