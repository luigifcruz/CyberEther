#include "oauth.hh"

#include "tools/base64.hh"

#if defined(JETSTREAM_AGENT_OAUTH_AVAILABLE)
#include <openssl/rand.h>
#include <openssl/sha.h>
#endif

#include <array>
#include <condition_variable>
#include <mutex>
#include <string_view>

namespace Jetstream {

namespace {

constexpr const char* kCallbackHost = "127.0.0.1";
constexpr U64 kMaxCallbackBytes = 4096;
constexpr auto kPollInterval = std::chrono::milliseconds(200);

std::string PercentEncode(std::string_view value) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(value.size());
    for (const unsigned char character : value) {
        const bool unreserved = (character >= 'A' && character <= 'Z') || (character >= 'a' && character <= 'z') ||
                                (character >= '0' && character <= '9') || character == '-' || character == '.' ||
                                character == '_' || character == '~';
        if (unreserved) {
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

#if defined(JETSTREAM_AGENT_OAUTH_AVAILABLE)

std::string Base64Url(const U8* data, U64 size) {
    auto encoded = Base64::Encode(data, size);
    for (auto& character : encoded) {
        if (character == '+') {
            character = '-';
        } else if (character == '/') {
            character = '_';
        }
    }
    while (!encoded.empty() && encoded.back() == '=') {
        encoded.pop_back();
    }
    return encoded;
}

#endif

std::string Html(const std::string& title, const std::string& message) {
    return "<!doctype html><html><head><meta charset=\"utf-8\"><title>" + title +
           "</title><style>body{font-family:system-ui,sans-serif;background:#0b0d12;color:#e6e8ee;"
           "display:flex;align-items:center;justify-content:center;height:100vh;margin:0}"
           "main{text-align:center;max-width:28rem;padding:1rem}h1{font-size:1.25rem}"
           "p{color:#9aa3b2}</style></head><body><main><h1>" + title + "</h1><p>" + message +
           "</p></main></body></html>";
}

Platform::Http::Server::Response Page(I32 status, const std::string& title, const std::string& message) {
    return {
        .status = status,
        .contentType = "text/html; charset=utf-8",
        .body = Html(title, message),
    };
}

}  // namespace

struct AgentOAuth::Callback::Impl {
    Config config;
    std::mutex mutex;
    std::condition_variable ready;
    std::optional<Params> params;
};

Result AgentOAuth::Callback::start(const Config& config) {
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
        return Result::ERROR;
    }
    uri = jst::fmt::format("http://{}:{}{}", kCallbackHost, server.port(), config.path);

    return Result::SUCCESS;
}

std::optional<AgentOAuth::Params> AgentOAuth::Callback::wait(std::chrono::seconds timeout,
                                                             const Agent::Cancellation& cancelled) {
    std::optional<Params> params;
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::unique_lock lock(impl->mutex);
        while (!impl->params && !(cancelled && cancelled()) && std::chrono::steady_clock::now() < deadline) {
            impl->ready.wait_for(lock, kPollInterval);
        }
        params = impl->params;
    }
    server.stop();

    return params;
}

const std::string& AgentOAuth::Callback::redirectUri() const {
    return uri;
}

Platform::Http::Server::Response AgentOAuth::Callback::Serve(Impl& impl,
                                                             const Platform::Http::Server::Request& request) {
    if (request.method != "GET" || request.path != impl.config.path) {
        return Page(404, "Not Found", "This address is only used to finish signing in to CyberEther.");
    }

    auto params = ParseQuery(request.query);
    std::lock_guard lock(impl.mutex);
    if (impl.params || params["state"] != impl.config.state) {
        return Page(400, "Sign-in Not Recognized", "Start the sign-in again from CyberEther.");
    }

    const bool denied = params.contains("error");
    impl.params = std::move(params);
    impl.ready.notify_all();
    if (denied) {
        return Page(200, "Sign-in Cancelled", "You can close this tab and return to CyberEther.");
    }
    return Page(200, "Signed In", "You can close this tab and return to CyberEther.");
}

I64 AgentOAuth::Now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string AgentOAuth::FormBody(const Fields& fields) {
    std::string body;
    for (const auto& [name, value] : fields) {
        if (!body.empty()) {
            body += '&';
        }
        body += PercentEncode(name) + "=" + PercentEncode(value);
    }
    return body;
}

AgentOAuth::Params AgentOAuth::ParseQuery(const std::string& query) {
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

#if defined(JETSTREAM_AGENT_OAUTH_AVAILABLE)

bool AgentOAuth::Available() {
    return true;
}

std::string AgentOAuth::RandomToken(U64 size) {
    std::vector<U8> bytes(size);
    if (RAND_bytes(bytes.data(), static_cast<int>(bytes.size())) != 1) {
        return {};
    }
    return Base64Url(bytes.data(), bytes.size());
}

std::string AgentOAuth::Challenge(const std::string& verifier) {
    std::array<U8, SHA256_DIGEST_LENGTH> digest{};
    SHA256(reinterpret_cast<const unsigned char*>(verifier.data()), verifier.size(), digest.data());
    return Base64Url(digest.data(), digest.size());
}

#else

bool AgentOAuth::Available() {
    return false;
}

std::string AgentOAuth::RandomToken(U64) {
    return {};
}

std::string AgentOAuth::Challenge(const std::string&) {
    return {};
}

#endif

}  // namespace Jetstream
