#include "oauth.hh"

#include "tools/base64.hh"
#include "tools/http.hh"
#include "tools/json.hh"

#if defined(JETSTREAM_OAUTH_AVAILABLE)
#include <openssl/crypto.h>
#include <openssl/rand.h>
#include <openssl/sha.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <string_view>
#include <utility>

namespace Jetstream {

namespace {

constexpr const char* kCallbackHost = "127.0.0.1";
constexpr U64 kMaxCallbackBytes = 4096;
constexpr U64 kVerifierBytes = 48;
constexpr U64 kStateBytes = 24;
constexpr I32 kHttpOk = 200;
constexpr I32 kHttpSuccessEnd = 300;
constexpr I32 kHttpBadRequest = 400;
constexpr I32 kHttpNotFound = 404;
constexpr F64 kMinI64AsF64 = -9223372036854775808.0;
constexpr F64 kMaxI64ExclusiveAsF64 = 9223372036854775808.0;
constexpr auto kPollInterval = std::chrono::milliseconds(200);

std::string PercentEncode(std::string_view value) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(value.size());
    for (const U8 character : value) {
        if (Http::IsUnreserved(character)) {
            out += static_cast<char>(character);
            continue;
        }
        out += '%';
        out += kHex[character >> 4];
        out += kHex[character & 0x0F];
    }
    return out;
}

std::string PercentDecode(std::string_view value) {
    const auto hex = [](char character) -> I32 {
        if (character >= '0' && character <= '9') {
            return character - '0';
        }
        if (character >= 'a' && character <= 'f') {
            return character - 'a' + 10;
        }
        if (character >= 'A' && character <= 'F') {
            return character - 'A' + 10;
        }
        return -1;
    };

    std::string out;
    out.reserve(value.size());
    for (U64 index = 0; index < value.size(); ++index) {
        const char character = value[index];
        if (character == '+') {
            out += ' ';
            continue;
        }
        if (character == '%' && index + 2 < value.size()) {
            const I32 high = hex(value[index + 1]);
            const I32 low = hex(value[index + 2]);
            if (high >= 0 && low >= 0) {
                out += static_cast<char>((high << 4) | low);
                index += 2;
                continue;
            }
        }
        out += character;
    }
    return out;
}

Platform::Http::Server::Response Page(I32 status,
                                      const std::string& title,
                                      const std::string& message) {
    return {
        .status = status,
        .contentType = "text/html; charset=utf-8",
        .body = "<!doctype html><html><head><meta charset=\"utf-8\"><title>" + title +
                "</title><style>body{font-family:system-ui,sans-serif;background:#0b0d12;color:#e6e8ee;"
                "display:flex;align-items:center;justify-content:center;height:100vh;margin:0}"
                "main{text-align:center;max-width:28rem;padding:1rem}h1{font-size:1.25rem}"
                "p{color:#9aa3b2}</style></head><body><main><h1>" + title + "</h1><p>" + message +
                "</p></main></body></html>",
    };
}

std::optional<I64> ParseNumber(const nlohmann::json& field, bool allowNegative) {
    if (field.is_number_unsigned()) {
        const auto value = field.get<U64>();
        if (!std::in_range<I64>(value)) {
            return std::nullopt;
        }
        return static_cast<I64>(value);
    }
    if (field.is_number_integer()) {
        const auto value = field.get<I64>();
        if (!allowNegative && value < 0) {
            return std::nullopt;
        }
        return value;
    }
    if (field.is_number_float()) {
        const auto value = field.get<F64>();
        const F64 minValue = allowNegative ? kMinI64AsF64 : 0.0;
        if (!std::isfinite(value) || value < minValue || value >= kMaxI64ExclusiveAsF64) {
            return std::nullopt;
        }
        return static_cast<I64>(value);
    }
    return std::nullopt;
}

bool ReadOptionalNumber(const nlohmann::json& object, const char* name, std::optional<I64>& value, bool allowNegative) {
    if (!object.is_object()) {
        return false;
    }
    const auto found = object.find(name);
    if (found == object.end() || found->is_null()) {
        value = std::nullopt;
        return true;
    }
    const auto parsed = ParseNumber(*found, allowNegative);
    if (!parsed) {
        return false;
    }
    value = *parsed;
    return true;
}

}  // namespace

struct OAuth::Callback::Impl {
    Config config;
    std::mutex mutex;
    std::condition_variable ready;
    std::optional<Params> params;
};

Result OAuth::Callback::start(const Config& config) {
    uri.clear();
    impl = std::make_shared<Impl>();
    impl->config = config;

    const auto handler = [impl = impl](const Platform::Http::Server::Request& request) {
        return Serve(*impl, request);
    };
    const auto listen = [&](U16 port) {
        return server.start({
            .address = kCallbackHost,
            .port = port,
            .maxBodyBytes = kMaxCallbackBytes,
            .handler = handler,
        });
    };
    if ((config.preferredPort == 0 || listen(config.preferredPort) != Result::SUCCESS) &&
        listen(0) != Result::SUCCESS) {
        impl.reset();
        return Result::ERROR;
    }
    uri = jst::fmt::format("http://{}:{}{}", kCallbackHost, server.port(), config.path);

    return Result::SUCCESS;
}

std::optional<OAuth::Params> OAuth::Callback::wait(std::chrono::seconds timeout,
                                                   const std::function<bool()>& cancelled) {
    if (!impl) {
        return std::nullopt;
    }
    std::optional<Params> params;
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::unique_lock lock(impl->mutex);
        while (!impl->params && std::chrono::steady_clock::now() < deadline) {
            if (cancelled && cancelled()) {
                break;
            }
            impl->ready.wait_until(lock, std::min(deadline, std::chrono::steady_clock::now() + kPollInterval));
        }
        params = impl->params;
    }
    server.stop();

    return params;
}

const std::string& OAuth::Callback::redirectUri() const {
    return uri;
}

Platform::Http::Server::Response OAuth::Callback::Serve(Impl& impl,
                                                        const Platform::Http::Server::Request& request) {
    if (request.method != "GET" || request.path != impl.config.path) {
        return Page(kHttpNotFound, "Not Found", "This address is only used to finish signing in to CyberEther.");
    }

    auto params = ParseQuery(request.query);
    const auto state = params.find("state");
    std::lock_guard lock(impl.mutex);
    if (impl.params || state == params.end() || !VerifyState(impl.config.state, state->second)) {
        return Page(kHttpBadRequest, "Sign-in Not Recognized", "Start the sign-in again from CyberEther.");
    }

    const auto error = params.find("error");
    const bool denied = error != params.end() && !error->second.empty();
    const auto code = params.find("code");
    const bool hasCode = code != params.end() && !code->second.empty();
    if (!denied && !hasCode) {
        return Page(kHttpBadRequest, "Sign-in Incomplete", "Start the sign-in again from CyberEther.");
    }
    if (!denied && error != params.end()) {
        params.erase(error);
    }
    const bool cancelled = denied && error->second == "access_denied";

    impl.params = std::move(params);
    impl.ready.notify_all();
    if (cancelled) {
        return Page(kHttpOk, "Sign-in Cancelled", "You can close this tab and return to CyberEther.");
    }
    return Page(kHttpOk, "Sign-in Response Received", "You can close this tab and return to CyberEther.");
}

std::string OAuth::ErrorMessage(const std::string& context,
                                I32 status,
                                const std::string& error,
                                const std::string& description,
                                const std::string& transport) {
    if (!transport.empty()) {
        return context + ": " + transport + ".";
    }
    std::string detail = !description.empty() ? description : error;
    if (detail.empty()) {
        return jst::fmt::format("{} (HTTP {}).", context, status);
    }
    if (detail.ends_with('.')) {
        detail.pop_back();
    }
    return jst::fmt::format("{}: {} (HTTP {}).", context, detail, status);
}

bool OAuth::Reply::ok() const {
    return transport.empty() && status >= kHttpOk && status < kHttpSuccessEnd;
}

std::string OAuth::Reply::message(const std::string& context) const {
    return ErrorMessage(context, status, error, description, transport);
}

OAuth::Reply OAuth::ParseReply(const Platform::Http::Client::Response& response) {
    Reply reply;
    reply.status = response.status;
    reply.retryAfter = response.header("Retry-After");
    if (response.error) {
        reply.transport = response.error.message.empty() ? "Network request failed" : response.error.message;
        return reply;
    }

    reply.body = nlohmann::json::parse(response.body, nullptr, false);
    const auto error = reply.body.find("error");
    if (error != reply.body.end() && error->is_object()) {
        reply.error = Value::StringField(*error, "code");
        reply.description = Value::StringField(*error, "message");
    } else {
        reply.error = Value::StringField(reply.body, "error");
    }
    if (reply.description.empty()) {
        reply.description = Value::StringField(reply.body, "error_description");
    }
    return reply;
}

OAuth::Reply OAuth::Send(const Platform::Http::Client::Request& request) {
    return ParseReply(Platform::Http::Client::Send(request));
}

std::optional<I64> OAuth::TimestampField(const nlohmann::json& object, const char* name) {
    if (!object.is_object()) {
        return std::nullopt;
    }
    const auto found = object.find(name);
    if (found == object.end()) {
        return std::nullopt;
    }
    return ParseNumber(*found, true);
}

bool OAuth::OptionalTimestampField(const nlohmann::json& object, const char* name, std::optional<I64>& value) {
    return ReadOptionalNumber(object, name, value, true);
}

bool OAuth::OptionalLifetimeField(const nlohmann::json& object, const char* name, std::optional<I64>& value) {
    return ReadOptionalNumber(object, name, value, false);
}

I64 OAuth::ExpiresAt(I64 now, I64 lifetime) {
    if (lifetime > 0 && now > std::numeric_limits<I64>::max() - lifetime) {
        return std::numeric_limits<I64>::max();
    }
    if (lifetime < 0 && now < std::numeric_limits<I64>::min() - lifetime) {
        return std::numeric_limits<I64>::min();
    }
    return now + lifetime;
}

std::optional<OAuth::Authorization> OAuth::CreateAuthorization() {
    Authorization authorization{
        .verifier = RandomToken(kVerifierBytes),
        .state = RandomToken(kStateBytes),
    };
    if (authorization.verifier.empty() || authorization.state.empty()) {
        return std::nullopt;
    }
    authorization.challenge = Challenge(authorization.verifier);
    if (authorization.challenge.empty()) {
        return std::nullopt;
    }
    return authorization;
}

I64 OAuth::Now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string OAuth::FormBody(const Fields& fields) {
    std::string body;
    for (const auto& [name, value] : fields) {
        if (!body.empty()) {
            body += '&';
        }
        body += PercentEncode(name) + "=" + PercentEncode(value);
    }
    return body;
}

OAuth::Params OAuth::ParseQuery(const std::string& query) {
    Params params;
    U64 start = 0;
    while (start <= query.size()) {
        auto end = query.find('&', start);
        if (end == std::string::npos) {
            end = query.size();
        }
        const auto pair = std::string_view(query).substr(start, end - start);
        if (!pair.empty()) {
            const auto equals = pair.find('=');
            const auto name = PercentDecode(pair.substr(0, equals));
            const auto value = equals == std::string_view::npos ? std::string{}
                                                                : PercentDecode(pair.substr(equals + 1));
            params.try_emplace(name, value);
        }
        start = end + 1;
    }
    return params;
}

#if defined(JETSTREAM_OAUTH_AVAILABLE)

bool OAuth::Available() {
    return true;
}

bool OAuth::VerifyState(const std::string& expected, const std::string& actual) {
    return !expected.empty() && expected.size() == actual.size() &&
           CRYPTO_memcmp(expected.data(), actual.data(), expected.size()) == 0;
}

std::string OAuth::RandomToken(U64 size) {
    if (!size || size > static_cast<U64>(std::numeric_limits<int>::max())) {
        return {};
    }
    std::vector<U8> bytes(size);
    if (RAND_bytes(bytes.data(), static_cast<int>(bytes.size())) != 1) {
        return {};
    }
    return Base64::UrlEncode(bytes.data(), bytes.size());
}

std::string OAuth::Challenge(const std::string& verifier) {
    std::array<U8, SHA256_DIGEST_LENGTH> digest{};
    if (!SHA256(reinterpret_cast<const U8*>(verifier.data()), verifier.size(), digest.data())) {
        return {};
    }
    return Base64::UrlEncode(digest.data(), digest.size());
}

#else

bool OAuth::Available() {
    return false;
}

bool OAuth::VerifyState(const std::string&, const std::string&) {
    return false;
}

std::string OAuth::RandomToken(U64) {
    return {};
}

std::string OAuth::Challenge(const std::string&) {
    return {};
}

#endif

}  // namespace Jetstream
