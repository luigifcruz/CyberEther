#include "connectors_client.hh"
#include "connectors_auth.hh"

#include "jetstream/config.hh"
#include "jetstream/logger.hh"

#include "tools/base64.hh"
#include "tools/json.hh"
#include "tools/text.hh"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <set>
#include <string_view>
#include <thread>
#include <utility>

namespace Jetstream {

namespace {

using Json = nlohmann::json;
using Client = AgentConnectors::Client;
using Failure = Client::Failure;

constexpr U64 kMaxResponseBytes = 16 * 1024 * 1024;
constexpr U64 kCallTimeoutSeconds = 300;
constexpr U64 kMaxRedirects = 3;
constexpr U64 kMaxListPages = 64;
constexpr U64 kMaxLifetimeMilliseconds = 24 * 60 * 60 * 1000;
constexpr U64 kMaxInputRounds = 10;
constexpr auto kInputRetryDelay = std::chrono::milliseconds(50);
constexpr auto kMaxInputRetryDelay = std::chrono::milliseconds(250);
constexpr F64 kMaxHeaderInteger = 9007199254740991.0;
constexpr I64 kMethodNotFound = -32601;
constexpr I64 kInvalidParams = -32602;
constexpr I64 kHeaderMismatch = -32020;
constexpr I64 kMissingCapability = -32021;
constexpr I64 kUnsupportedVersion = -32022;
constexpr const char* kModernVersion = "2026-07-28";
constexpr const char* kUnsupportedMessage = "The server uses an MCP version this client does not support.";
constexpr const char* kUnavailableMessage = "Can't refresh the sign-in for this server right now.";
constexpr const char* kHeaderAnnotation = "x-mcp-header";
constexpr std::array<std::string_view, 3> kLegacyVersions = {
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
};
constexpr std::array<std::string_view, 11> kSubschemas = {
    "items",
    "contains",
    "unevaluatedItems",
    "additionalProperties",
    "propertyNames",
    "unevaluatedProperties",
    "not",
    "if",
    "then",
    "else",
    "contentSchema",
};
constexpr std::array<std::string_view, 8> kSubschemaGroups = {
    "allOf",
    "anyOf",
    "oneOf",
    "prefixItems",
    "patternProperties",
    "dependentSchemas",
    "$defs",
    "definitions",
};

template<class Values>
bool Contains(const Values& values, std::string_view value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

bool Legacy(const std::vector<std::string>& versions) {
    return std::any_of(versions.begin(), versions.end(), [](const std::string& version) {
        return Contains(kLegacyVersions, version);
    });
}

std::string Header(const Platform::Http::Headers& headers, std::string_view name) {
    return Platform::Http::Client::Response{.headers = headers}.header(name);
}

std::string EncodeHeader(const std::string& value) {
    const bool printable = std::all_of(value.begin(), value.end(), [](const unsigned char c) {
        return c >= 0x20 && c < 0x7f;
    });
    const bool padded = !value.empty() && (value.front() == ' ' || value.back() == ' ');
    const bool encoded = value.starts_with("=?base64?") && value.ends_with("?=");
    if (printable && !padded && !encoded) {
        return value;
    }
    return "=?base64?" + Base64::Encode(reinterpret_cast<const U8*>(value.data()), value.size()) + "?=";
}

std::optional<std::string> HeaderValue(const Json& value) {
    if (value.is_string()) {
        return value.get<std::string>();
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? "true" : "false";
    }
    if (!value.is_number()) {
        return std::nullopt;
    }
    const auto number = value.get<F64>();
    if (std::abs(number) > kMaxHeaderInteger || std::trunc(number) != number) {
        return std::nullopt;
    }
    return jst::fmt::format("{}", static_cast<I64>(number));
}

bool HeaderToken(const std::string& value) {
    return !value.empty() && std::all_of(value.begin(), value.end(), [](const unsigned char c) {
        return (c < 0x80 && std::isalnum(c)) || std::string_view("!#$%&'*+-.^_`|~").find(static_cast<char>(c)) !=
                                                    std::string_view::npos;
    });
}

Failure Describe(const Json& error, I32 status) {
    Failure failure{
        .kind = Failure::Kind::Rejected,
        .message = Text::Sentence(Value::StringField(error, "message")),
        .status = status,
    };
    if (failure.message.empty()) {
        failure.message = "The server returned an error.";
    }
    if (error.is_object() && error.contains("code") && error["code"].is_number_integer()) {
        failure.code = error["code"].get<I64>();
    }
    if (error.is_object() && error.contains("data")) {
        failure.supported = Value::StringList(error["data"], "supported");
    }
    return failure;
}

Failure Rejection(I32 status, const std::string& body) {
    const auto parsed = Json::parse(body, nullptr, false);
    auto failure = parsed.is_object() && parsed.contains("error")
                       ? Describe(parsed["error"], status)
                       : Failure{
                             .kind = Failure::Kind::Rejected,
                             .message = jst::fmt::format("The server answered with HTTP {}.", status),
                             .status = status,
                         };
    if (status >= 500) {
        failure.kind = Failure::Kind::Connection;
    }
    return failure;
}

bool Outdated(const Failure& failure, bool modern) {
    if (failure.kind == Failure::Kind::Expired || failure.code == kUnsupportedVersion) {
        return true;
    }
    const bool refused = failure.status == 400 || failure.status == 404 || failure.status == 405;
    if (failure.kind != Failure::Kind::Rejected || !refused) {
        return false;
    }
    const bool malformed = failure.code == kHeaderMismatch || failure.code == kInvalidParams;
    const bool understood = malformed || failure.code == kMissingCapability || failure.code == kMethodNotFound;
    return modern ? !understood : malformed;
}

Json Schema(const Json& tool) {
    const auto found = tool.find("inputSchema");
    Json schema = found != tool.end() && found->is_object() ? *found : Json::object();
    schema["type"] = "object";
    if (!schema.contains("properties") || !schema["properties"].is_object()) {
        schema["properties"] = Json::object();
    }
    return schema;
}

bool Repeats(const Json& structured, const std::vector<std::string>& texts) {
    const bool wrapped = structured.is_object() && structured.size() == 1 && structured.contains("result");
    const auto& value = wrapped ? structured["result"] : structured;
    const auto same = [](const Json& expected, const std::string& text) {
        if (expected.is_string()) {
            return expected.get<std::string>() == text;
        }
        const auto parsed = Json::parse(text, nullptr, false);
        return !parsed.is_discarded() && parsed == expected;
    };

    const auto joined = Text::Join(texts, "\n");
    if (texts.empty() || same(structured, joined) || same(value, joined)) {
        return !texts.empty();
    }
    return value.is_array() && value.size() == texts.size() &&
           std::equal(value.begin(), value.end(), texts.begin(), same);
}

class EventReader {
 public:
    std::vector<std::string> append(std::string_view bytes) {
        std::vector<std::string> events;
        for (const char c : bytes) {
            if (c == '\n') {
                endLine(events);
            } else if (c != '\r') {
                line.push_back(c);
            }
        }
        return events;
    }

    std::vector<std::string> finish() {
        std::vector<std::string> events;
        endLine(events);
        line.clear();
        endLine(events);
        return events;
    }

    U64 size() const {
        return line.size() + data.size();
    }

 private:
    void endLine(std::vector<std::string>& events) {
        if (line.empty()) {
            if (!data.empty()) {
                events.push_back(std::exchange(data, {}));
            }
            return;
        }
        std::string_view text(line);
        if (text.starts_with("data:")) {
            text.remove_prefix(text.starts_with("data: ") ? 6 : 5);
            if (!data.empty()) {
                data.push_back('\n');
            }
            data.append(text);
        }
        line.clear();
    }

    std::string line;
    std::string data;
};

}  // namespace

bool AgentConnectors::Client::Failure::mayHaveApplied() const {
    return kind == Kind::Connection || kind == Kind::Cancelled || kind == Kind::Protocol;
}

AgentConnectors::Client::Client(AgentEndpoint endpoint, std::shared_ptr<Auth> auth)
    : endpoint(std::move(endpoint)), auth(std::move(auth)) {}

bool AgentConnectors::Client::Link::modern() const {
    return version == kModernVersion;
}

AgentConnectors::Client::Failure AgentConnectors::Client::connect(const Agent::Cancellation& cancelled) {
    Link next{.version = kModernVersion};
    const auto probe = send(next, {.method = "server/discover"}, cancelled);
    const auto& failure = probe.failure;

    const bool unreachable = failure.kind == Failure::Kind::Unavailable ||
                             (failure.kind == Failure::Kind::Connection && failure.status == 0);
    if (unreachable || failure.kind == Failure::Kind::Unauthorized || failure.kind == Failure::Kind::Cancelled ||
        failure.code == kHeaderMismatch || failure.code == kMissingCapability) {
        return failure;
    }

    const auto versions = failure ? failure.supported : Value::StringList(probe.result, "supportedVersions");
    if (failure || !Contains(versions, kModernVersion)) {
        if (!versions.empty() && !Legacy(versions) && !Contains(versions, kModernVersion)) {
            return {Failure::Kind::Protocol, kUnsupportedMessage};
        }
        if (auto rejected = initialize(next, cancelled)) {
            return rejected;
        }
    }

    std::lock_guard lock(mutex);
    link = std::move(next);
    return {};
}

AgentConnectors::Client::Failure AgentConnectors::Client::initialize(Link& link,
                                                                     const Agent::Cancellation& cancelled) {
    link = {};
    const auto reply = send(link, {
        .method = "initialize",
        .params = {
            {"protocolVersion", kLegacyVersions.front()},
            {"capabilities", Json::object()},
            {"clientInfo", {{"name", "CyberEther"}, {"version", JETSTREAM_VERSION_STR}}},
        },
    }, cancelled);
    if (reply.failure) {
        return reply.failure;
    }

    link.version = Value::StringField(reply.result, "protocolVersion");
    link.session = reply.session;
    if (link.version.empty()) {
        return {Failure::Kind::Protocol, "The server did not say which MCP version it uses."};
    }
    if (!Contains(kLegacyVersions, link.version)) {
        return {Failure::Kind::Protocol, kUnsupportedMessage};
    }
    return post(link, {.method = "notifications/initialized", .notification = true}, cancelled).failure;
}

AgentConnectors::Client::Failure AgentConnectors::Client::list(Catalog& catalog,
                                                               const Agent::Cancellation& cancelled) {
    catalog = {};
    std::map<std::string, std::vector<Mirror>> found;
    std::optional<std::string> cursor;
    for (U64 page = 0; page < kMaxListPages; ++page) {
        Request listing{.method = "tools/list"};
        if (cursor) {
            listing.params["cursor"] = *cursor;
        }
        const auto reply = request(listing, cancelled);
        if (reply.failure) {
            return reply.failure;
        }

        const auto listed = reply.result.find("tools");
        if (listed == reply.result.end() || !listed->is_array()) {
            return {Failure::Kind::Protocol, "The server sent an invalid tool list."};
        }
        for (const auto& tool : *listed) {
            const auto name = Value::StringField(tool, "name");
            if (name.empty()) {
                continue;
            }
            const auto schema = Schema(tool);
            std::vector<Mirror> annotated;
            if (const auto invalid = Annotations(schema, annotated)) {
                if (current().modern()) {
                    JST_WARN("[AGENT] Ignoring the MCP tool '{}': {}", name, *invalid);
                    continue;
                }
                annotated.clear();
            }
            found[name] = std::move(annotated);
            catalog.tools.push_back({
                .name = name,
                .description = Value::StringField(tool, "description"),
                .schema = schema.dump(),
            });
        }

        const auto lifetime = reply.result.find("ttlMs");
        const bool known = lifetime != reply.result.end() && lifetime->is_number_unsigned();
        const auto fresh = std::chrono::milliseconds(
            known ? std::min<U64>(lifetime->get<U64>(), kMaxLifetimeMilliseconds) : 0);
        catalog.lifetime = page == 0 ? fresh : std::min(catalog.lifetime, fresh);

        const auto following = reply.result.find("nextCursor");
        if (following == reply.result.end() || !following->is_string()) {
            std::lock_guard lock(mutex);
            mirrors = std::move(found);
            return {};
        }
        cursor = following->get<std::string>();
    }

    return {Failure::Kind::Protocol, "The tool list of this server has too many pages."};
}

AgentConnectors::Client::Reply AgentConnectors::Client::call(const std::string& tool, const Json& arguments,
                                                             const Agent::Cancellation& cancelled) {
    Request calling{
        .method = "tools/call",
        .params = {{"name", tool}, {"arguments", arguments}},
        .timeoutSeconds = kCallTimeoutSeconds,
    };
    auto delay = kInputRetryDelay;
    bool relisted = false;
    for (U64 round = 0; round < kMaxInputRounds; ++round) {
        calling.headers = mirror(tool, arguments);
        auto reply = request(calling, cancelled);
        if (reply.failure.code == kHeaderMismatch && !relisted) {
            relisted = true;
            Catalog catalog;
            if (list(catalog, cancelled)) {
                return reply;
            }
            continue;
        }
        if (reply.failure || Value::StringField(reply.result, "resultType") != "input_required") {
            return reply;
        }

        const auto inputs = reply.result.find("inputRequests");
        if (inputs != reply.result.end() && !inputs->empty()) {
            return {{}, {Failure::Kind::Rejected, "The tool asked for input that CyberEther can't provide."}};
        }
        const auto state = reply.result.find("requestState");
        if (state == reply.result.end() || !state->is_string()) {
            return {{}, {Failure::Kind::Protocol, "The server sent an invalid reply."}};
        }
        calling.params["requestState"] = *state;
        std::this_thread::sleep_for(delay);
        delay = std::min(delay * 2, kMaxInputRetryDelay);
    }

    return {{}, {Failure::Kind::Protocol, "The tool did not finish after several attempts."}};
}

Agent::Tools::Output AgentConnectors::Client::Convert(const Json& result) {
    Agent::Tools::Output output;
    std::vector<std::string> texts;
    const auto append = [&](const std::string& text) {
        output.content += (output.content.empty() ? "" : "\n") + text;
    };

    const auto content = result.find("content");
    if (content != result.end() && content->is_array()) {
        for (const auto& item : *content) {
            const auto type = Value::StringField(item, "type");
            if (type == "text") {
                texts.push_back(Value::StringField(item, "text"));
                append(texts.back());
            } else if (type == "image") {
                const auto mime = Value::StringField(item, "mimeType");
                output.images.push_back("data:" + (mime.empty() ? "image/png" : mime) + ";base64," +
                                        Value::StringField(item, "data"));
            } else if (type == "resource_link") {
                append("Resource " + Value::StringField(item, "name") + " at " + Value::StringField(item, "uri"));
            } else if (type == "resource" && item.contains("resource")) {
                const auto& resource = item["resource"];
                const bool textual = resource.is_object() && resource.contains("text");
                const bool binary = resource.is_object() && resource.contains("blob");
                append(textual ? Value::StringField(resource, "text")
                               : (binary ? "Binary resource at " : "Resource at ") +
                                     Value::StringField(resource, "uri"));
            } else if (!type.empty()) {
                append("Content of type " + type + " was omitted.");
            }
        }
    }

    const auto structured = result.find("structuredContent");
    if (structured != result.end() && !structured->is_null() && !Repeats(*structured, texts)) {
        append(structured->dump());
    }
    if (output.content.empty() && output.images.empty()) {
        output.content = "The tool returned no content.";
    }
    const auto failed = result.find("isError");
    output.error = failed != result.end() && failed->is_boolean() && failed->get<bool>();
    return output;
}

AgentConnectors::Client::Reply AgentConnectors::Client::request(const Request& request,
                                                                const Agent::Cancellation& cancelled) {
    const auto used = current();
    auto reply = send(used, request, cancelled);
    if (!Outdated(reply.failure, used.modern())) {
        return reply;
    }
    if (auto failure = connect(cancelled)) {
        return {{}, std::move(failure)};
    }
    return send(current(), request, cancelled);
}

AgentConnectors::Client::Reply AgentConnectors::Client::send(const Link& link, const Request& request,
                                                             const Agent::Cancellation& cancelled) {
    auto reply = post(link, request, cancelled);
    if (reply.failure.status == 401) {
        const auto renewal = auth->renew(cancelled);
        if (renewal == Auth::Renewal::Unavailable) {
            return {{}, {Failure::Kind::Unavailable, kUnavailableMessage}};
        }
        if (renewal == Auth::Renewal::Done) {
            reply = post(link, request, cancelled);
        }
    }
    if (reply.failure) {
        return reply;
    }

    if (reply.result.contains("error")) {
        return {{}, Describe(reply.result["error"], 200)};
    }
    const auto result = reply.result.find("result");
    if (result == reply.result.end() || !result->is_object()) {
        return {{}, {Failure::Kind::Protocol, "The server sent an invalid reply."}};
    }
    const auto type = result->find("resultType");
    if (link.modern() && type != result->end() && *type != "complete" &&
        !(*type == "input_required" && request.method == "tools/call")) {
        return {{}, {Failure::Kind::Protocol, "The server sent a kind of result this client does not support."}};
    }
    return {*result, {}, reply.session};
}

AgentConnectors::Client::Reply AgentConnectors::Client::post(const Link& link, const Request& request,
                                                             const Agent::Cancellation& cancelled) {
    return post(endpoint, 0, link, request, cancelled);
}

AgentConnectors::Client::Reply AgentConnectors::Client::post(const AgentEndpoint& target, U64 redirects,
                                                             const Link& link, const Request& request,
                                                             const Agent::Cancellation& cancelled) {
    const auto authorization = auth->header(cancelled);
    if (!authorization) {
        return {{}, {Failure::Kind::Unavailable, kUnavailableMessage}};
    }

    const U64 id = next.fetch_add(1);
    Json message = {{"jsonrpc", "2.0"}, {"method", request.method}, {"params", request.params}};
    if (!request.notification) {
        message["id"] = id;
    }
    if (link.modern()) {
        message["params"]["_meta"] = {
            {"io.modelcontextprotocol/protocolVersion", link.version},
            {"io.modelcontextprotocol/clientInfo", {{"name", "CyberEther"}, {"version", JETSTREAM_VERSION_STR}}},
            {"io.modelcontextprotocol/clientCapabilities", Json::object()},
        };
    }

    I32 status = 0;
    Platform::Http::Headers received;
    bool stream = false;
    bool oversized = false;
    std::string body;
    EventReader reader;
    std::optional<Json> matched;

    const auto read = [&](const std::string& text) {
        const auto parsed = Json::parse(text, nullptr, false);
        if (!request.notification && !matched && !parsed.is_discarded()) {
            matched = Match(parsed, id);
        }
    };

    const auto response = Platform::Http::Client::Send({
        .method = "POST",
        .host = target.origin,
        .path = target.path,
        .headers = headers(link, request, *authorization),
        .body = message.dump(),
        .timeoutSeconds = request.timeoutSeconds,
        .onResponse = [&](I32 code, const Platform::Http::Headers& head) {
            status = code;
            received = head;
            stream = Text::ToLower(Header(head, "Content-Type")).find("text/event-stream") != std::string::npos;
            return true;
        },
        .onData = [&](std::string_view data) {
            if (stream) {
                for (const auto& event : reader.append(data)) {
                    read(event);
                }
            } else {
                body.append(data);
            }
            oversized = !matched && body.size() + reader.size() > kMaxResponseBytes;
            return !matched && !oversized;
        },
        .cancelled = cancelled,
        .followRedirects = false,
    });

    const bool accepted = status >= 200 && status < 300;
    const auto session = Header(received, "Mcp-Session-Id");
    if (matched && accepted) {
        return {std::move(*matched), {}, session};
    }
    if (oversized) {
        return {{}, {Failure::Kind::Protocol, "The server sent a reply that is too large."}};
    }
    if (response.error && !matched) {
        const bool stopped = response.error.kind == Platform::Http::Error::Kind::Cancelled;
        return {{}, {
            .kind = stopped ? Failure::Kind::Cancelled : Failure::Kind::Connection,
            .message = target.explain(response.error),
        }};
    }

    if (const auto location = Header(received, "Location"); status >= 300 && status < 400 && !location.empty()) {
        const auto following = target.follow(location);
        if (following && following->origin == target.origin && redirects < kMaxRedirects) {
            return post(*following, redirects + 1, link, request, cancelled);
        }
        return {{}, {
            .kind = Failure::Kind::Rejected,
            .message = jst::fmt::format("The server redirected the request to {}. If that is the right server, "
                                        "use its address instead.",
                                        following ? following->origin : location),
            .status = status,
        }};
    }

    const auto challenge = Header(received, "WWW-Authenticate");
    if (status == 401 || (status == 403 && !challenge.empty())) {
        return {{}, {
            .kind = Failure::Kind::Unauthorized,
            .message = status == 401 ? "The server needs authorization."
                                     : "The server needs more permission for this request.",
            .challenge = challenge,
            .status = status,
        }};
    }
    if (status == 404 && !link.session.empty()) {
        return {{}, {.kind = Failure::Kind::Expired, .message = "The server closed the session.", .status = status}};
    }
    if (!accepted) {
        return {{}, Rejection(status, matched ? matched->dump() : body)};
    }
    if (request.notification) {
        return {};
    }

    if (stream) {
        for (const auto& event : reader.finish()) {
            read(event);
        }
    } else {
        read(body);
    }
    if (!matched) {
        return {{}, {Failure::Kind::Protocol, "The server sent no valid answer to the request."}};
    }
    return {std::move(*matched), {}, session};
}

Platform::Http::Headers AgentConnectors::Client::headers(const Link& link, const Request& request,
                                                         const std::string& authorization) const {
    Platform::Http::Headers headers = {
        {"Content-Type", "application/json"},
        {"Accept", "application/json, text/event-stream"},
        {"User-Agent", "CyberEther"},
    };
    if (!link.version.empty()) {
        headers.emplace_back("MCP-Protocol-Version", link.version);
    }
    if (!link.session.empty()) {
        headers.emplace_back("Mcp-Session-Id", link.session);
    }
    if (link.modern()) {
        headers.emplace_back("Mcp-Method", request.method);
        if (const auto name = Value::StringField(request.params, "name"); !name.empty()) {
            headers.emplace_back("Mcp-Name", EncodeHeader(name));
        }
        headers.insert(headers.end(), request.headers.begin(), request.headers.end());
    }
    if (!authorization.empty()) {
        headers.emplace_back("Authorization", authorization);
    }
    return headers;
}

Platform::Http::Headers AgentConnectors::Client::mirror(const std::string& tool, const Json& arguments) {
    std::lock_guard lock(mutex);
    Platform::Http::Headers headers;
    const auto found = mirrors.find(tool);
    if (found == mirrors.end()) {
        return headers;
    }
    for (const auto& [path, header] : found->second) {
        const auto* value = &arguments;
        for (const auto& key : path) {
            const auto member = value->is_object() ? value->find(key) : value->end();
            value = member != value->end() ? &*member : nullptr;
            if (!value) {
                break;
            }
        }
        if (const auto text = value ? HeaderValue(*value) : std::nullopt) {
            headers.emplace_back("Mcp-Param-" + header, EncodeHeader(*text));
        }
    }
    return headers;
}

AgentConnectors::Client::Link AgentConnectors::Client::current() {
    std::lock_guard lock(mutex);
    return link;
}

std::optional<std::string> AgentConnectors::Client::Annotations(const Json& schema, std::vector<Mirror>& mirrors) {
    struct Position {
        const Json* schema;
        bool reachable;
        std::vector<std::string> path;
    };

    std::set<std::string> taken;
    std::vector<Position> pending = {{&schema, true, {}}};
    while (!pending.empty()) {
        const auto position = std::move(pending.back());
        pending.pop_back();
        if (!position.schema->is_object()) {
            continue;
        }

        for (const auto& [key, value] : position.schema->items()) {
            if (key == kHeaderAnnotation) {
                const auto header = value.is_string() ? value.get<std::string>() : std::string{};
                const auto type = Value::StringField(*position.schema, "type");
                if (!position.reachable || position.path.empty()) {
                    return "a header annotation is outside its plain properties.";
                }
                if (!HeaderToken(header)) {
                    return "a header annotation is not a valid header name.";
                }
                if (type != "string" && type != "integer" && type != "boolean") {
                    return "a header annotation is on a parameter that is not a string, integer, or boolean.";
                }
                if (!taken.insert(Text::ToLower(header)).second) {
                    return "two header annotations use the same name.";
                }
                mirrors.push_back({position.path, header});
            } else if (key == "properties" && value.is_object()) {
                for (const auto& [name, property] : value.items()) {
                    auto path = position.path;
                    path.push_back(name);
                    pending.push_back({&property, position.reachable, std::move(path)});
                }
            } else if (Contains(kSubschemas, key)) {
                pending.push_back({&value, false, {}});
            } else if (Contains(kSubschemaGroups, key) && value.is_structured()) {
                for (const auto& item : value) {
                    pending.push_back({&item, false, {}});
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<Json> AgentConnectors::Client::Match(const Json& message, U64 id) {
    if (message.is_array()) {
        for (const auto& item : message) {
            if (auto found = item.is_object() ? Match(item, id) : std::nullopt) {
                return found;
            }
        }
        return std::nullopt;
    }
    const bool reply = message.is_object() && message.contains("id") && message["id"].is_number_unsigned() &&
                       message["id"].get<U64>() == id && (message.contains("result") || message.contains("error"));
    return reply ? std::optional<Json>(message) : std::nullopt;
}

}  // namespace Jetstream
