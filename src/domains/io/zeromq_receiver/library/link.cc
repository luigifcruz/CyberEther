#include "link.hh"

#include <cstring>

#include <nlohmann/json.hpp>
#include <zmq.h>

#include <jetstream/memory/types.hh>

#include "tools/attribute_json.hh"

namespace Jetstream::ZeroMq {

namespace {

constexpr const char* kMonitorEndpoint = "inproc://monitor";
constexpr int kReconnectMilliseconds = 500;
constexpr int kHeartbeatMilliseconds = 1000;
constexpr int kHeartbeatTimeoutMilliseconds = 5000;
constexpr int kHandshakeMilliseconds = 5000;
constexpr I64 kMaxMessageBytes = 256LL * 1024 * 1024;
constexpr int kHeaderVersion = 1;

template<typename T>
bool SetOption(void* socket, const int option, const T& value) {
    return zmq_setsockopt(socket, option, &value, sizeof(value)) == 0;
}

std::string LastError() {
    return zmq_strerror(zmq_errno());
}

}  // namespace

Link::Link() = default;

Link::~Link() {
    close();
}

Result Link::open(const Config& config, std::string& error) {
    close();

    address = "tcp://";
    address += config.address.find(':') != std::string::npos ? "[" + config.address + "]" : config.address;
    address += ":" + std::to_string(config.port);

    context = zmq_ctx_new();
    if (!context) {
        error = LastError();
        return Result::ERROR;
    }

    handle = zmq_socket(context, config.type);
    if (!handle) {
        error = LastError();
        close();
        return Result::ERROR;
    }

    const int zero = 0;
    const int one = 1;
    if (!SetOption(handle, ZMQ_LINGER, zero) ||
        !SetOption(handle, ZMQ_SNDHWM, config.highWaterMark) ||
        !SetOption(handle, ZMQ_RCVHWM, config.highWaterMark) ||
        !SetOption(handle, ZMQ_IPV6, one) ||
        !SetOption(handle, ZMQ_RECONNECT_IVL, kReconnectMilliseconds) ||
        !SetOption(handle, ZMQ_RECONNECT_IVL_MAX, kReconnectMilliseconds) ||
        !SetOption(handle, ZMQ_HEARTBEAT_IVL, kHeartbeatMilliseconds) ||
        !SetOption(handle, ZMQ_HEARTBEAT_TIMEOUT, kHeartbeatTimeoutMilliseconds) ||
        !SetOption(handle, ZMQ_HANDSHAKE_IVL, kHandshakeMilliseconds) ||
        !SetOption(handle, ZMQ_TCP_KEEPALIVE, one) ||
        !SetOption(handle, ZMQ_MAXMSGSIZE, kMaxMessageBytes)) {
        error = LastError();
        close();
        return Result::ERROR;
    }

    if (config.type == ZMQ_PUSH && !SetOption(handle, ZMQ_IMMEDIATE, one)) {
        error = LastError();
        close();
        return Result::ERROR;
    }

    if (config.type == ZMQ_SUB && zmq_setsockopt(handle, ZMQ_SUBSCRIBE, "", 0) != 0) {
        error = LastError();
        close();
        return Result::ERROR;
    }

    const int watched = ZMQ_EVENT_CONNECTED | ZMQ_EVENT_ACCEPTED | ZMQ_EVENT_DISCONNECTED |
                        ZMQ_EVENT_HANDSHAKE_SUCCEEDED | ZMQ_EVENT_HANDSHAKE_FAILED_PROTOCOL;
    if (zmq_socket_monitor(handle, kMonitorEndpoint, watched) != 0) {
        error = LastError();
        close();
        return Result::ERROR;
    }

    events = zmq_socket(context, ZMQ_PAIR);
    if (!events || !SetOption(events, ZMQ_LINGER, zero) || zmq_connect(events, kMonitorEndpoint) != 0) {
        error = LastError();
        close();
        return Result::ERROR;
    }

    const int attached = config.role == Role::Bind ? zmq_bind(handle, address.c_str())
                                                   : zmq_connect(handle, address.c_str());
    if (attached != 0) {
        error = LastError();
        close();
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

void Link::close() {
    if (handle) {
        zmq_socket_monitor(handle, nullptr, 0);
    }
    if (events) {
        zmq_close(events);
        events = nullptr;
    }
    if (handle) {
        zmq_close(handle);
        handle = nullptr;
    }
    if (context) {
        zmq_ctx_term(context);
        context = nullptr;
    }
    handshakes = 0;
    connections.clear();
    peerCount = 0;
    handshakeFailed = false;
    connected = false;
    disconnected = false;
}

void* Link::socket() const {
    return handle;
}

void* Link::monitor() const {
    return events;
}

const std::string& Link::endpoint() const {
    return address;
}

void Link::readEvents() {
    if (!events) {
        return;
    }

    while (true) {
        zmq_msg_t frame;
        zmq_msg_init(&frame);
        if (zmq_msg_recv(&frame, events, ZMQ_DONTWAIT) < 0) {
            zmq_msg_close(&frame);
            return;
        }

        U16 event = 0;
        U32 value = 0;
        if (zmq_msg_size(&frame) >= 6) {
            const auto* bytes = static_cast<const U8*>(zmq_msg_data(&frame));
            std::memcpy(&event, bytes, sizeof(event));
            std::memcpy(&value, bytes + sizeof(event), sizeof(value));
        }
        bool more = zmq_msg_more(&frame) != 0;
        zmq_msg_close(&frame);

        while (more) {
            zmq_msg_init(&frame);
            more = zmq_msg_recv(&frame, events, ZMQ_DONTWAIT) >= 0 && zmq_msg_more(&frame) != 0;
            zmq_msg_close(&frame);
        }

        if (event == ZMQ_EVENT_CONNECTED || event == ZMQ_EVENT_ACCEPTED) {
            if (connections.empty()) {
                connected = true;
            }
            connections[value] = handshakes;
        } else if (event == ZMQ_EVENT_HANDSHAKE_SUCCEEDED) {
            handshakes += 1;
        } else if (event == ZMQ_EVENT_DISCONNECTED) {
            const auto connection = connections.find(value);
            if (connection != connections.end()) {
                if (connection->second == handshakes) {
                    handshakeFailed = true;
                }
                connections.erase(connection);
                if (connections.empty()) {
                    disconnected = true;
                }
            }
        } else if (event == ZMQ_EVENT_HANDSHAKE_FAILED_PROTOCOL) {
            handshakeFailed = true;
        }
        peerCount = connections.size();
    }
}

U64 Link::peers() const {
    return peerCount;
}

bool Link::takeHandshakeFailure() {
    return handshakeFailed.exchange(false);
}

bool Link::takeConnected() {
    return connected.exchange(false);
}

bool Link::takeDisconnected() {
    return disconnected.exchange(false);
}

std::string Header::Encode(const Tensor& tensor, const std::string& stream, const U64 sequence) {
    nlohmann::json attributes = nlohmann::json::object();
    for (const auto& key : tensor.attributeKeys()) {
        nlohmann::json entry;
        if (Value::AttributeJson::ValidUtf8(key) &&
            Value::EncodeAttribute(tensor.attribute(key), entry) == Result::SUCCESS) {
            attributes[key] = std::move(entry);
        }
    }

    nlohmann::json shape = nlohmann::json::array();
    for (const auto dimension : tensor.shape()) {
        shape.push_back(dimension);
    }

    const nlohmann::json header = {
        {"cyberether", kHeaderVersion},
        {"stream", stream},
        {"sequence", sequence},
        {"dtype", std::string(DataTypeToName(tensor.dtype()))},
        {"shape", std::move(shape)},
        {"attributes", std::move(attributes)},
    };
    return header.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

bool Header::Decode(const void* data, const U64 size, Content& content) {
    const auto* text = static_cast<const char*>(data);
    if (size < 2 || text[0] != '{') {
        return false;
    }

    const auto json = nlohmann::json::parse(text, text + size, nullptr, false);
    if (json.is_discarded() || !json.is_object() || !json.contains("cyberether") ||
        !json["cyberether"].is_number_integer() || json["cyberether"].get<I64>() != kHeaderVersion) {
        return false;
    }

    content = {};
    if (json.contains("dtype") && json["dtype"].is_string()) {
        content.dtype = json["dtype"].get<std::string>();
    }
    if (json.contains("stream") && json["stream"].is_string()) {
        content.stream = json["stream"].get<std::string>();
    }
    if (json.contains("sequence") && json["sequence"].is_number_unsigned()) {
        content.sequence = json["sequence"].get<U64>();
    }
    if (json.contains("shape") && json["shape"].is_array()) {
        for (const auto& dimension : json["shape"]) {
            if (dimension.is_number_unsigned()) {
                content.shape.push_back(dimension.get<U64>());
            }
        }
    }
    if (json.contains("attributes") && json["attributes"].is_object()) {
        content.signature = json["attributes"].dump();
        for (const auto& [key, entry] : json["attributes"].items()) {
            std::any value;
            if (Value::DecodeAttribute(entry, value)) {
                content.attributes.push_back({key, std::move(value)});
            }
        }
    }
    return true;
}

}  // namespace Jetstream::ZeroMq
