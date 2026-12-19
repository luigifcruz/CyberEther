#include "connectors_auth.hh"
#include "endpoint.hh"
#include "oauth.hh"

#include "jetstream/logger.hh"
#include "jetstream/platform.hh"

#include "tools/json.hh"
#include "tools/text.hh"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <iterator>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

namespace Jetstream {

namespace {

using Json = nlohmann::json;

constexpr U64 kRequestTimeoutSeconds = 15;
constexpr auto kSignInTimeout = std::chrono::minutes(5);
constexpr I64 kRefreshMargin = 60;
constexpr U64 kMaxCredentialBytes = 2560;
constexpr const char* kCallbackPath = "/callback";
constexpr const char* kInvalidMessage = "The server names a sign-in address that is not valid.";
constexpr const char* kInsecureMessage =
    "The server does not support a secure OAuth sign-in. Use a token instead.";

struct Server {
    std::string issuer;
    std::string authorization;
    std::string token;
    std::string registration;
    std::string scope;
    std::string resource;
    bool identifies = false;
};

struct Answer {
    std::optional<Json> body;
    std::string error;
    I32 status = 0;
};

std::mutex& VaultMutex() {
    static std::mutex mutex;
    return mutex;
}

bool Secure(const std::string& url) {
    const auto endpoint = AgentEndpoint::Parse(url);
    return endpoint && endpoint->secure();
}

Answer Fetch(const std::string& url, const std::string& contentType, const std::string& body,
             const Agent::Cancellation& cancelled) {
    const auto endpoint = AgentEndpoint::Parse(url);
    if (!endpoint || !endpoint->secure()) {
        return {.error = jst::fmt::format("The address '{}' is not {}.", url, endpoint ? "secure" : "valid")};
    }

    Platform::Http::Headers headers = {{"Accept", "application/json"}, {"User-Agent", "CyberEther"}};
    if (!contentType.empty()) {
        headers.emplace_back("Content-Type", contentType);
    }
    const bool posts = !body.empty();
    const auto response = Platform::Http::Client::Send({
        .method = posts ? "POST" : "GET",
        .host = endpoint->origin,
        .path = endpoint->path,
        .headers = std::move(headers),
        .body = body,
        .timeoutSeconds = kRequestTimeoutSeconds,
        .cancelled = cancelled,
        .followRedirects = !posts,
    });

    const auto parsed = Json::parse(response.body, nullptr, false);
    if (!response.error && response.status >= 200 && response.status < 300 && parsed.is_object()) {
        return {.body = parsed, .status = response.status};
    }

    auto error = Value::StringField(parsed, "error_description");
    if (error.empty()) {
        error = Value::StringField(parsed, "error");
    }
    if (error.empty()) {
        error = response.error ? endpoint->explain(response.error)
                               : jst::fmt::format("{} answered with HTTP {}.", endpoint->origin, response.status);
    }
    return {.error = Text::Sentence(error), .status = response.error ? 0 : response.status};
}

Answer Submit(const std::string& url, const AgentOAuth::Fields& fields, const Agent::Cancellation& cancelled) {
    AgentOAuth::Fields present;
    std::copy_if(fields.begin(), fields.end(), std::back_inserter(present), [](const auto& field) {
        return !field.second.empty();
    });
    return Fetch(url, "application/x-www-form-urlencoded", AgentOAuth::FormBody(present), cancelled);
}

bool Lists(const Json& metadata, const char* name, std::string_view value) {
    const auto found = metadata.find(name);
    return found != metadata.end() && found->is_array() &&
           std::find(found->begin(), found->end(), value) != found->end();
}

std::string MergeScopes(const std::string& first, const std::string& second) {
    std::vector<std::string> scopes;
    std::istringstream stream(first + " " + second);
    std::string scope;
    while (stream >> scope) {
        if (std::find(scopes.begin(), scopes.end(), scope) == scopes.end()) {
            scopes.push_back(scope);
        }
    }
    return Text::Join(scopes, " ");
}

std::string BarePath(const std::string& path) {
    auto bare = path.substr(0, path.find('?'));
    while (!bare.empty() && bare.back() == '/') {
        bare.pop_back();
    }
    return bare;
}

bool Covers(const std::string& resource, const AgentEndpoint& endpoint) {
    const auto parsed = AgentEndpoint::Parse(resource);
    if (!parsed || parsed->origin != endpoint.origin) {
        return false;
    }
    const auto parent = BarePath(parsed->path);
    const auto path = BarePath(endpoint.path);
    return path == parent || path.starts_with(parent + "/");
}

std::optional<Server> Discover(const AgentEndpoint& endpoint, const std::string& challenge,
                               const Agent::Cancellation& cancelled, std::string& error) {
    const auto path = BarePath(endpoint.path);
    std::vector<std::string> resources;
    if (const auto named = AgentConnectors::Auth::Parameter(challenge, "resource_metadata"); !named.empty()) {
        resources.push_back(named);
    }
    if (!path.empty()) {
        resources.push_back(endpoint.origin + "/.well-known/oauth-protected-resource" + path);
    }
    resources.push_back(endpoint.origin + "/.well-known/oauth-protected-resource");

    Server server{
        .issuer = endpoint.origin,
        .scope = AgentConnectors::Auth::Parameter(challenge, "scope"),
        .resource = endpoint.origin + path,
    };
    bool advertised = false;
    for (const auto& candidate : resources) {
        const auto metadata = Fetch(candidate, "", "", cancelled).body;
        if (!metadata) {
            continue;
        }
        const auto issuers = metadata->find("authorization_servers");
        if (issuers != metadata->end() && issuers->is_array() && !issuers->empty() && issuers->front().is_string()) {
            server.issuer = issuers->front().get<std::string>();
            advertised = true;
        }
        if (server.scope.empty()) {
            server.scope = Text::Join(Value::StringList(*metadata, "scopes_supported"), " ");
        }
        if (const auto resource = Value::StringField(*metadata, "resource"); Covers(resource, endpoint)) {
            server.resource = resource;
        }
        break;
    }

    const auto authority = AgentEndpoint::Parse(server.issuer);
    if (!authority) {
        error = kInvalidMessage;
        return std::nullopt;
    }
    const auto issuerPath = BarePath(authority->path);
    std::vector<std::string> documents = {
        authority->origin + "/.well-known/oauth-authorization-server" + issuerPath,
        authority->origin + "/.well-known/openid-configuration" + issuerPath,
    };
    if (!issuerPath.empty()) {
        documents.push_back(authority->origin + issuerPath + "/.well-known/openid-configuration");
    }

    for (const auto& document : documents) {
        const auto metadata = Fetch(document, "", "", cancelled).body;
        if (!metadata) {
            continue;
        }
        const auto issuer = Value::StringField(*metadata, "issuer");
        const bool rooted = !advertised && issuer == server.issuer + "/";
        if (issuer != server.issuer && !rooted) {
            continue;
        }
        if (!Lists(*metadata, "code_challenge_methods_supported", "S256")) {
            error = kInsecureMessage;
            return std::nullopt;
        }
        const auto identifies = metadata->find("authorization_response_iss_parameter_supported");
        server.identifies = identifies != metadata->end() && *identifies == true;
        server.issuer = issuer;
        server.authorization = Value::StringField(*metadata, "authorization_endpoint");
        server.token = Value::StringField(*metadata, "token_endpoint");
        server.registration = Value::StringField(*metadata, "registration_endpoint");
        if (!server.scope.empty() && Lists(*metadata, "scopes_supported", "offline_access")) {
            server.scope = MergeScopes(server.scope, "offline_access");
        }
        break;
    }

    if (server.authorization.empty() || server.token.empty()) {
        error = "Can't find how to sign in to this server. Try again or use a token instead.";
        return std::nullopt;
    }
    for (const auto& address : {server.authorization, server.token, server.registration}) {
        if (!address.empty() && !AgentEndpoint::Parse(address)) {
            error = kInvalidMessage;
            return std::nullopt;
        }
    }
    if (!Secure(server.authorization) || !Secure(server.token)) {
        error = kInsecureMessage;
        return std::nullopt;
    }
    return server;
}

bool Apply(const Json& reply, AgentConnectors::Auth::Session& session, std::string& error) {
    const auto access = Value::StringField(reply, "access_token");
    if (access.empty()) {
        error = "The server sent no access token.";
        return false;
    }
    session.accessToken = access;
    if (const auto refresh = Value::StringField(reply, "refresh_token"); !refresh.empty()) {
        session.refreshToken = refresh;
    }
    if (const auto scope = Value::StringField(reply, "scope"); !scope.empty()) {
        session.scope = scope;
    }
    const auto expires = reply.find("expires_in");
    session.expiresAt = expires != reply.end() && expires->is_number() ? AgentOAuth::Now() + expires->get<I64>() : 0;
    return true;
}

}  // namespace

AgentConnectors::Auth::Auth(Vault vault, Connector connector, Reporter report)
    : vault(std::move(vault)), connector(std::move(connector)), report(std::move(report)) {}

void AgentConnectors::Auth::load(const Agent::Cancellation& cancelled) {
    std::lock_guard lock(mutex);
    if (loaded) {
        return;
    }

    std::string stored;
    {
        std::lock_guard vaultLock(VaultMutex());
        if (connector.credentialId.empty() || (cancelled && cancelled())) {
            return;
        }
        if (vault.read(connector.credentialId, stored) != Result::SUCCESS) {
            if (connector.token) {
                JST_WARN("[AGENT] Can't read the stored token for MCP server '{}'.", connector.name);
            }
            return;
        }
    }
    loaded = true;
    const auto json = Json::parse(stored, nullptr, false);
    if (Value::StringField(json, "url") != connector.url) {
        return;
    }

    Credential next{.token = Value::StringField(json, "token")};
    const auto session = json.find("session");
    if (session == json.end() || !session->is_object()) {
        assign(std::move(next));
        return;
    }
    const auto expires = session->find("expiresAt");
    next.session = Session{
        .clientId = Value::StringField(*session, "clientId"),
        .clientSecret = Value::StringField(*session, "clientSecret"),
        .tokenEndpoint = Value::StringField(*session, "tokenEndpoint"),
        .resource = Value::StringField(*session, "resource"),
        .scope = Value::StringField(*session, "scope"),
        .accessToken = Value::StringField(*session, "accessToken"),
        .refreshToken = Value::StringField(*session, "refreshToken"),
        .expiresAt = expires != session->end() && expires->is_number() ? expires->get<I64>() : 0,
    };
    assign(std::move(next));
}

void AgentConnectors::Auth::retire() {
    retired.store(true);
}

std::optional<std::string> AgentConnectors::Auth::header(const Agent::Cancellation& cancelled) {
    std::lock_guard lock(mutex);
    if (retired.load()) {
        return std::nullopt;
    }
    if (connector.token) {
        return credential.token.empty() ? std::string{} : "Bearer " + credential.token;
    }
    if (!credential.session) {
        return std::string{};
    }

    const auto now = AgentOAuth::Now();
    const auto expiresAt = credential.session->expiresAt;
    const bool expired = credential.session->accessToken.empty() || (expiresAt > 0 && now >= expiresAt);
    const bool expiring = expired || (expiresAt > 0 && now + kRefreshMargin >= expiresAt);
    const auto renewal = expiring ? refresh(cancelled) : Renewal::Done;
    if (expired && renewal == Renewal::Unavailable) {
        return std::nullopt;
    }
    if (expired && renewal == Renewal::Rejected) {
        return std::string{};
    }
    return "Bearer " + credential.session->accessToken;
}

AgentConnectors::Auth::Renewal AgentConnectors::Auth::renew(const Agent::Cancellation& cancelled) {
    std::lock_guard lock(mutex);
    return connector.token ? Renewal::Rejected : refresh(cancelled);
}

bool AgentConnectors::Auth::signedIn() const {
    return active.load();
}

bool AgentConnectors::Auth::missing() const {
    std::lock_guard lock(mutex);
    return connector.token && credential.token.empty();
}

Result AgentConnectors::Auth::store(const std::string& token) {
    std::lock_guard lock(mutex);
    assign({.token = token});
    loaded = true;
    return save();
}

void AgentConnectors::Auth::assign(Credential next) {
    credential = std::move(next);
    active.store(credential.session.has_value());
}

Result AgentConnectors::Auth::save() {
    std::lock_guard vaultLock(VaultMutex());
    if (connector.credentialId.empty() || retired.load()) {
        return Result::ERROR;
    }
    if (credential.token.empty() && !credential.session) {
        return vault.erase(connector.credentialId);
    }

    Json json = {{"url", connector.url}};
    if (!credential.token.empty()) {
        json["token"] = credential.token;
    }
    if (credential.session) {
        const auto& session = *credential.session;
        json["session"] = {
            {"clientId", session.clientId},
            {"clientSecret", session.clientSecret},
            {"tokenEndpoint", session.tokenEndpoint},
            {"resource", session.resource},
            {"scope", session.scope},
            {"accessToken", session.accessToken},
            {"refreshToken", session.refreshToken},
            {"expiresAt", session.expiresAt},
        };
    }
    if (credential.session && !credential.session->refreshToken.empty() && json.dump().size() > kMaxCredentialBytes) {
        json["session"]["accessToken"] = "";
    }
    return vault.write(connector.credentialId, json.dump());
}

AgentConnectors::Auth::Renewal AgentConnectors::Auth::refresh(const Agent::Cancellation& cancelled) {
    if (retired.load() || !credential.session || credential.session->refreshToken.empty()) {
        return Renewal::Rejected;
    }
    if (cancelled && cancelled()) {
        return Renewal::Unavailable;
    }

    auto session = *credential.session;
    auto answer = Submit(session.tokenEndpoint, {
        {"grant_type", "refresh_token"},
        {"refresh_token", session.refreshToken},
        {"client_id", session.clientId},
        {"client_secret", session.clientSecret},
        {"resource", session.resource},
    }, {});
    if (!answer.body || !Apply(*answer.body, session, answer.error)) {
        JST_WARN("[AGENT] Can't refresh the sign-in for MCP server '{}': {}", connector.name, answer.error);
        const bool busy = answer.status == 408 || answer.status == 429;
        return answer.status == 0 || answer.status >= 500 || busy ? Renewal::Unavailable : Renewal::Rejected;
    }

    credential.session = std::move(session);
    if (save() != Result::SUCCESS && !retired.load() && report) {
        report(jst::fmt::format("Can't store the refreshed sign-in of MCP server '{}'. "
                                "You may need to sign in again after a restart.",
                                connector.name));
    }
    return Renewal::Done;
}

Result AgentConnectors::Auth::authorize(const std::string& challenge, const Opener& open,
                                        const Agent::Cancellation& cancelled, std::string& error) {
    const auto fail = [&](std::string message) {
        error = cancelled && cancelled() ? "Sign-in cancelled." : std::move(message);
        JST_WARN("[AGENT] Sign-in to MCP server '{}' failed: {}", connector.name, error);
        return Result::ERROR;
    };

    const auto endpoint = AgentEndpoint::Parse(connector.url);
    if (!endpoint || !endpoint->secure()) {
        return fail("Sign-in needs an https URL.");
    }

    load(cancelled);
    std::string granted;
    {
        std::lock_guard lock(mutex);
        granted = credential.session ? credential.session->scope : std::string{};
    }

    std::string detail;
    const auto server = Discover(*endpoint, challenge, cancelled, detail);
    if (!server) {
        return fail(detail);
    }
    if (!server->registration.empty() && !Secure(server->registration)) {
        return fail("The server registers apps at an address that is not secure. Use a token instead.");
    }
    if (server->registration.empty()) {
        return fail("The server does not let apps register for sign-in. Use a token instead.");
    }

    const auto verifier = AgentOAuth::RandomToken(48);
    const auto state = AgentOAuth::RandomToken(24);
    if (verifier.empty() || state.empty()) {
        return fail("Can't generate a secure sign-in request.");
    }

    AgentOAuth::Callback callback;
    if (callback.start({.path = kCallbackPath, .state = state}) != Result::SUCCESS) {
        return fail("Can't listen for the sign-in response on this computer.");
    }

    Session session{
        .tokenEndpoint = server->token,
        .resource = server->resource,
        .scope = server->scope.empty() ? std::string{} : MergeScopes(granted, server->scope),
    };
    Json registration = {
        {"client_name", "CyberEther"},
        {"application_type", "native"},
        {"redirect_uris", Json::array({callback.redirectUri()})},
        {"grant_types", Json::array({"authorization_code", "refresh_token"})},
        {"response_types", Json::array({"code"})},
        {"token_endpoint_auth_method", "none"},
    };
    if (!session.scope.empty()) {
        registration["scope"] = session.scope;
    }
    const auto answer = Fetch(server->registration, "application/json", registration.dump(), cancelled);
    const auto& client = answer.body;
    detail = answer.error;
    if (client) {
        session.clientId = Value::StringField(*client, "client_id");
        session.clientSecret = Value::StringField(*client, "client_secret");
    }
    if (client && session.clientId.empty()) {
        detail = "It sent no client ID.";
    }
    if (session.clientId.empty()) {
        return fail("The server did not register CyberEther. " + detail);
    }

    AgentOAuth::Fields query = {
        {"response_type", "code"},
        {"client_id", session.clientId},
        {"redirect_uri", callback.redirectUri()},
        {"code_challenge", AgentOAuth::Challenge(verifier)},
        {"code_challenge_method", "S256"},
        {"state", state},
        {"resource", session.resource},
    };
    if (!session.scope.empty()) {
        query.emplace_back("scope", session.scope);
    }
    const auto separator = server->authorization.find('?') == std::string::npos ? "?" : "&";
    open(server->authorization + separator + AgentOAuth::FormBody(query));

    auto params = callback.wait(kSignInTimeout, cancelled);
    if (!params) {
        return fail("Sign-in timed out. Try again.");
    }
    if (!params->contains("iss") && server->identifies) {
        return fail("The sign-in reply did not say which server it came from.");
    }
    if (params->contains("iss") && (*params)["iss"] != server->issuer) {
        return fail("The sign-in reply came from a different server.");
    }
    if (params->contains("error")) {
        const auto description = (*params)["error_description"];
        if (!description.empty()) {
            return fail(Text::Sentence(description));
        }
        if ((*params)["error"] == "access_denied") {
            return fail("The sign-in was declined.");
        }
        return fail("The server rejected the sign-in (" + (*params)["error"] + ").");
    }
    if ((*params)["code"].empty()) {
        return fail("The server did not return an authorization code.");
    }

    auto tokens = Submit(server->token, {
        {"grant_type", "authorization_code"},
        {"code", (*params)["code"]},
        {"redirect_uri", callback.redirectUri()},
        {"client_id", session.clientId},
        {"client_secret", session.clientSecret},
        {"code_verifier", verifier},
        {"resource", session.resource},
    }, cancelled);
    if (!tokens.body || !Apply(*tokens.body, session, tokens.error)) {
        return fail("Can't finish signing in. " + tokens.error);
    }

    std::lock_guard lock(mutex);
    auto previous = credential;
    assign({.session = std::move(session)});
    loaded = true;
    if (save() != Result::SUCCESS) {
        assign(std::move(previous));
        return fail("Can't store the sign-in in the system keychain.");
    }

    return Result::SUCCESS;
}

std::string AgentConnectors::Auth::Parameter(const std::string& challenge, const std::string& name) {
    const auto lower = Text::ToLower(challenge);
    for (auto position = lower.find(name); position != std::string::npos;
         position = lower.find(name, position + name.size())) {
        const bool starts = position == 0 || lower[position - 1] == ' ' || lower[position - 1] == ',';
        auto cursor = challenge.find_first_not_of(' ', position + name.size());
        if (!starts || cursor == std::string::npos || challenge[cursor] != '=') {
            continue;
        }
        cursor = challenge.find_first_not_of(' ', cursor + 1);
        if (cursor == std::string::npos) {
            return {};
        }
        const bool quoted = challenge[cursor] == '"';
        cursor += quoted ? 1 : 0;
        const auto end = quoted ? challenge.find('"', cursor) : challenge.find_first_of(", ", cursor);
        return challenge.substr(cursor, end == std::string::npos ? end : end - cursor);
    }
    return {};
}

}  // namespace Jetstream
