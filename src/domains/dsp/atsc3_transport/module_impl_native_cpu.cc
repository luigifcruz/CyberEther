#include <jetstream/memory/attributes.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/circular_buffer.hh>

#include <libxml/parser.h>
#include <libxml/tree.h>
#include <zlib.h>

#include <algorithm>
#include <any>
#include <array>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tools/text.hh"
#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kLengthBytes = 4;
constexpr U64 kIpv4MinimumHeaderBytes = 20;
constexpr U8 kUdpProtocol = 17;
constexpr U16 kFragmentMask = 0x3FFF;
constexpr U64 kUdpHeaderBytes = 8;
constexpr U64 kRouteProtocol = 1;
constexpr U64 kLinearService = 1;
constexpr U64 kLctHeaderBytes = 16;
constexpr U64 kStartOffsetBytes = 4;
constexpr U8 kLctVersion = 1;
constexpr U8 kSourcePacket = 2;
constexpr U8 kWideObjectFields = 1;
constexpr U8 kCloseObject = 0x01;
constexpr U8 kExtensionFti = 64;
constexpr U8 kExtensionTransferLength = 67;
constexpr U8 kExtensionShortTransferLength = 194;
constexpr U8 kFixedExtension = 128;
constexpr U64 kMaximumObjectBytes = 16777216;
constexpr U64 kMaximumBufferedBytes = 67108864;
constexpr U64 kMaximumObjects = 64;
constexpr U64 kCompletedObjects = 256;
constexpr U64 kQueueBytes = 33554432;
constexpr U64 kMaximumXmlBytes = 1048576;
constexpr U64 kMaximumMimeDepth = 4;
constexpr U64 kBoxNameOffset = 4;
constexpr U64 kBoxHeaderBytes = 8;
constexpr U64 kInflateChunkBytes = 4096;
constexpr int kGzipWindowBits = 16 + MAX_WBITS;
constexpr U8 kGzipFirstByte = 0x1F;
constexpr U8 kGzipSecondByte = 0x8B;
constexpr U64 kIpv4Octets = 4;
constexpr U64 kMaximumOctet = 255;
constexpr U64 kMaximumPort = 0xFFFF;
constexpr U64 kMaximumTsi = 0xFFFFFFFF;
constexpr int kXmlOptions = XML_PARSE_NONET | XML_PARSE_NOERROR | XML_PARSE_NOWARNING | XML_PARSE_NOBLANKS;
constexpr std::string_view kHeaderEnd = "\r\n\r\n";
constexpr std::string_view kLineEnd = "\r\n";
constexpr std::string_view kFoldStart = " \t";
constexpr std::string_view kContentTypeField = "content-type:";
constexpr std::string_view kMultipartType = "multipart/";
constexpr std::string_view kBoundaryName = "boundary";
constexpr std::string_view kDelimiterPrefix = "--";

U64 ReadBig(const U8* data, const U64 bytes) {
    U64 value = 0;
    for (U64 index = 0; index < bytes; ++index) {
        value = (value << 8) | data[index];
    }

    return value;
}

using XmlDocument = std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)>;

bool ReadText(const std::vector<U8>& data, std::string& text) {
    if (data.size() < 2 || data[0] != kGzipFirstByte || data[1] != kGzipSecondByte) {
        if (data.size() > kMaximumXmlBytes) {
            return false;
        }
        text.assign(data.begin(), data.end());
        return true;
    }

    z_stream stream{};
    stream.next_in = const_cast<Bytef*>(data.data());
    stream.avail_in = static_cast<uInt>(data.size());
    if (inflateInit2(&stream, kGzipWindowBits) != Z_OK) {
        return false;
    }

    std::array<char, kInflateChunkBytes> chunk;
    int status = Z_OK;
    while (status == Z_OK && text.size() <= kMaximumXmlBytes) {
        stream.next_out = reinterpret_cast<Bytef*>(chunk.data());
        stream.avail_out = static_cast<uInt>(chunk.size());
        status = inflate(&stream, Z_NO_FLUSH);
        text.append(chunk.data(), chunk.size() - stream.avail_out);
    }
    inflateEnd(&stream);

    return status == Z_STREAM_END;
}

XmlDocument ParseXml(const std::string_view text) {
    return XmlDocument(xmlReadMemory(text.data(), static_cast<int>(text.size()), nullptr, nullptr, kXmlOptions),
                       xmlFreeDoc);
}

std::string_view XmlName(const xmlNode* node) {
    return reinterpret_cast<const char*>(node->name);
}

std::string XmlAttribute(const xmlNode* node, const char* key) {
    xmlChar* value = xmlGetProp(node, reinterpret_cast<const xmlChar*>(key));
    std::string text = value ? reinterpret_cast<const char*>(value) : "";
    xmlFree(value);

    return text;
}

U64 XmlNumber(const xmlNode* node, const char* key) {
    U64 value = 0;
    return Atsc3TransportImpl::ParseNumber(XmlAttribute(node, key), value) ? value : 0;
}

U32 XmlAddress(const xmlNode* node, const char* key) {
    const std::string value = XmlAttribute(node, key);
    std::string_view text = value;
    U32 address = 0;
    for (U64 octet = 0; octet < kIpv4Octets; ++octet) {
        const auto dot = text.find('.');
        U64 number = 0;
        if ((octet + 1 < kIpv4Octets) == (dot == std::string_view::npos) ||
            !Atsc3TransportImpl::ParseNumber(text.substr(0, dot), number) || number > kMaximumOctet) {
            return 0;
        }
        address = (address << 8) | static_cast<U32>(number);
        text = (dot == std::string_view::npos) ? std::string_view() : text.substr(dot + 1);
    }

    return address;
}

std::vector<const xmlNode*> XmlChildren(const xmlNode* node, const std::string_view name) {
    std::vector<const xmlNode*> children;
    for (const xmlNode* child = node ? node->children : nullptr; child != nullptr; child = child->next) {
        if (child->type == XML_ELEMENT_NODE && XmlName(child) == name) {
            children.push_back(child);
        }
    }

    return children;
}

const xmlNode* XmlChild(const xmlNode* node, const std::string_view name) {
    const auto children = XmlChildren(node, name);
    return children.empty() ? nullptr : children.front();
}

bool StartsWithIgnoringCase(const std::string_view text, const std::string_view prefix) {
    return Text::ToLower(std::string(text.substr(0, prefix.size()))) == prefix;
}

std::string HeaderField(const std::string_view headers, const std::string_view name) {
    U64 lineStart = 0;
    while (lineStart < headers.size()) {
        std::string field;
        bool folded = true;
        while (folded) {
            const U64 lineEnd = std::min<U64>(headers.find(kLineEnd, lineStart), headers.size());
            field += headers.substr(lineStart, lineEnd - lineStart);
            lineStart = std::min<U64>(lineEnd + kLineEnd.size(), headers.size());
            folded = lineStart < headers.size() && kFoldStart.find(headers[lineStart]) != std::string_view::npos;
        }
        if (StartsWithIgnoringCase(field, name)) {
            return Text::TrimBlank(field.substr(name.size()));
        }
    }

    return {};
}

std::string MultipartBoundary(const std::string_view headers) {
    const std::string contentType = HeaderField(headers, kContentTypeField);
    if (!StartsWithIgnoringCase(contentType, kMultipartType)) {
        return {};
    }

    U64 position = std::min<U64>(contentType.find(';'), contentType.size());
    while (position < contentType.size()) {
        const U64 nameStart = position + 1;
        const U64 nameEnd = std::min<U64>(contentType.find_first_of("=;", nameStart), contentType.size());
        const std::string name = Text::TrimBlank(contentType.substr(nameStart, nameEnd - nameStart));
        position = nameEnd;
        if (nameEnd == contentType.size() || contentType[nameEnd] == ';') {
            continue;
        }

        std::string value;
        position = std::min<U64>(contentType.find_first_not_of(Text::kBlankCharacters, nameEnd + 1),
                                 contentType.size());
        if (position < contentType.size() && contentType[position] == '"') {
            for (++position; position < contentType.size() && contentType[position] != '"'; ++position) {
                if (contentType[position] == '\\' && position + 1 < contentType.size()) {
                    ++position;
                }
                value += contentType[position];
            }
            if (position == contentType.size()) {
                return {};
            }
        } else {
            const U64 valueEnd = std::min<U64>(contentType.find_first_of("; \t\r\n", position), contentType.size());
            value = contentType.substr(position, valueEnd - position);
            position = valueEnd;
        }
        if (Text::ToLower(name) == kBoundaryName) {
            return value;
        }
        position = std::min<U64>(contentType.find(';', position), contentType.size());
    }

    return {};
}

struct MimeDelimiter {
    U64 start = 0;
    U64 end = 0;
    bool closing = false;
};

std::optional<MimeDelimiter> FindDelimiter(const std::string_view text, const std::string& delimiter, const U64 from) {
    for (U64 start = text.find(delimiter, from); start != std::string_view::npos;
         start = text.find(delimiter, start + 1)) {
        U64 end = start + delimiter.size();
        const bool closing = text.substr(end, kDelimiterPrefix.size()) == kDelimiterPrefix;
        if (closing) {
            end += kDelimiterPrefix.size();
        }
        end = std::min<U64>(text.find_first_not_of(kFoldStart, end), text.size());

        const bool startsLine = start == 0 || text.substr(0, start).ends_with(kLineEnd);
        const bool endsLine = end == text.size() || text.substr(end).starts_with(kLineEnd);
        if (startsLine && endsLine) {
            return MimeDelimiter{start, std::min<U64>(end + kLineEnd.size(), text.size()), closing};
        }
    }

    return std::nullopt;
}

void CollectMimeBodies(const std::string_view text, const U64 depth, std::vector<std::string_view>& bodies) {
    const auto headerEnd = text.find(kHeaderEnd);
    const std::string boundary = (headerEnd == std::string_view::npos || depth >= kMaximumMimeDepth)
                                     ? std::string()
                                     : MultipartBoundary(text.substr(0, headerEnd));
    if (boundary.empty()) {
        bodies.push_back(text);
        return;
    }
    const std::string delimiter = std::string(kDelimiterPrefix) + boundary;

    auto current = FindDelimiter(text, delimiter, headerEnd);
    while (current && !current->closing) {
        const auto next = FindDelimiter(text, delimiter, current->end);
        if (!next) {
            break;
        }

        std::string_view part = text.substr(current->end, next->start - current->end);
        current = next;
        if (part.ends_with(kLineEnd)) {
            part.remove_suffix(kLineEnd.size());
        }
        const auto partHeaderEnd = part.find(kHeaderEnd);
        if (partHeaderEnd == std::string_view::npos) {
            continue;
        }
        if (!MultipartBoundary(part.substr(0, partHeaderEnd)).empty()) {
            CollectMimeBodies(part, depth + 1, bodies);
        } else {
            bodies.push_back(part.substr(partHeaderEnd + kHeaderEnd.size()));
        }
    }
}

std::vector<std::string_view> MimeBodies(const std::string_view text) {
    std::vector<std::string_view> bodies;
    CollectMimeBodies(text, 0, bodies);

    return bodies;
}

struct SltService {
    U64 serviceId = 0;
    U64 majorChannel = 0;
    U64 minorChannel = 0;
    U64 category = 0;
    bool hidden = false;
    bool encrypted = false;
    std::string shortName;
    U64 protocol = 0;
    U32 sourceAddress = 0;
    U32 destinationAddress = 0;
    U16 destinationPort = 0;

    bool operator==(const SltService&) const = default;
};

SltService ReadService(const Parser::Map& entry) {
    SltService service;
    service.serviceId = Parser::Get<U64>(entry, "serviceId");
    service.majorChannel = Parser::Get<U64>(entry, "majorChannel");
    service.minorChannel = Parser::Get<U64>(entry, "minorChannel");
    service.category = Parser::Get<U64>(entry, "category");
    service.hidden = Parser::Get<bool>(entry, "hidden");
    service.encrypted = Parser::Get<bool>(entry, "protected");
    service.shortName = Parser::Get<std::string>(entry, "name");
    service.protocol = Parser::Get<U64>(entry, "protocol");
    service.sourceAddress = static_cast<U32>(Parser::Get<U64>(entry, "sourceAddress"));
    service.destinationAddress = static_cast<U32>(Parser::Get<U64>(entry, "destinationAddress"));
    service.destinationPort = static_cast<U16>(Parser::Get<U64>(entry, "destinationPort"));

    return service;
}

struct RouteSession {
    U32 sourceAddress = 0;
    U32 destinationAddress = 0;
    U16 destinationPort = 0;
    U32 tsi = 0;

    bool operator==(const RouteSession&) const = default;

    bool matches(const U32 source, const U32 destination, const U16 port) const {
        return destination == destinationAddress && port == destinationPort &&
               (sourceAddress == 0 || source == sourceAddress);
    }
};

struct RouteObject {
    std::map<U64, std::vector<U8>> fragments;
    std::optional<U64> transferLength;
    U64 contiguousBytes = 0;
    U64 bufferedBytes = 0;
    U64 lastTouch = 0;
};

using ObjectKey = std::pair<U32, U32>;

}  // namespace

struct Atsc3TransportImplNativeCpu : public Atsc3TransportImpl,
                                     public NativeCpuRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result hasPendingCompute() override;
    Result computeSubmit() override;

 private:
    Result readServices();
    void handleDatagram(const U8* datagram, U64 length);
    void selectService();
    void resetSession();
    void handleRoute(U32 source, U32 destination, U16 port, const U8* payload, U64 length);
    void evictOldestObject();
    void parseServiceSignaling(std::vector<U8>&& object);
    void handleVideoObject(U32 toi, std::vector<U8>&& object);

    std::optional<U64> serviceListVersion;
    std::vector<SltService> services;
    std::optional<SltService> service;
    std::vector<U8> lastSignaling;
    std::optional<RouteSession> video;
    std::map<ObjectKey, RouteObject> objects;
    U64 bufferedBytes = 0;
    U64 touchCount = 0;
    std::set<ObjectKey> completed;
    std::deque<ObjectKey> completedOrder;
    std::vector<U8> initSegment;
    bool initSent = false;
    std::optional<U32> lastToi;
    Tools::CircularBuffer<U8> queue;
    U64 totalSegments = 0;
    U64 totalDropped = 0;
};

Result Atsc3TransportImplNativeCpu::validate() {
    JST_CHECK(Atsc3TransportImpl::validate());

    if (inputs().contains("packets")) {
        const Tensor& tensor = inputs().at("packets").tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != DataType::U8) {
            JST_ERROR("[MODULE_ATSC3_TRANSPORT_NATIVE_CPU] Unsupported 'packets' data type: {}.", tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc3TransportImplNativeCpu::create() {
    JST_CHECK(Atsc3TransportImpl::create());

    serviceListVersion.reset();
    services.clear();
    service.reset();
    queue = Tools::CircularBuffer<U8>(kQueueBytes, Tools::CircularBufferOverflowPolicy::Reject);
    resetSession();
    totalSegments = 0;
    totalDropped = 0;
    selectedService.publish(std::string("None"));

    return Result::SUCCESS;
}

void Atsc3TransportImplNativeCpu::resetSession() {
    lastSignaling.clear();
    video.reset();
    objects.clear();
    bufferedBytes = 0;
    completed.clear();
    completedOrder.clear();
    initSegment.clear();
    initSent = false;
    lastToi.reset();
    (void)queue.clear();
}

void Atsc3TransportImplNativeCpu::handleDatagram(const U8* datagram, const U64 length) {
    if (length < kIpv4MinimumHeaderBytes || datagram[9] != kUdpProtocol ||
        (ReadBig(datagram + 6, 2) & kFragmentMask) != 0) {
        return;
    }

    const U64 headerBytes = static_cast<U64>(datagram[0] & 0x0F) * 4;
    if (length < headerBytes + kUdpHeaderBytes) {
        return;
    }
    const U64 udpBytes = ReadBig(datagram + headerBytes + 4, 2);
    if (udpBytes < kUdpHeaderBytes || headerBytes + udpBytes > length) {
        return;
    }

    const U32 source = static_cast<U32>(ReadBig(datagram + 12, 4));
    const U32 destination = static_cast<U32>(ReadBig(datagram + 16, 4));
    const U16 port = static_cast<U16>(ReadBig(datagram + headerBytes + 2, 2));
    const U8* payload = datagram + headerBytes + kUdpHeaderBytes;
    const U64 payloadBytes = udpBytes - kUdpHeaderBytes;
    handleRoute(source, destination, port, payload, payloadBytes);
}

Result Atsc3TransportImplNativeCpu::readServices() {
    std::any value;
    JST_CHECK(ReadAttribute(packets, "serviceList", value));
    if (!value.has_value() || value.type() != typeid(Parser::Map)) {
        return Result::SUCCESS;
    }

    const auto& list = std::any_cast<const Parser::Map&>(value);
    const U64 version = Parser::Get<U64>(list, "version");
    if (serviceListVersion == version) {
        return Result::SUCCESS;
    }
    serviceListVersion = version;

    services.clear();
    for (const auto& entry : Parser::Get<Parser::Sequence>(list, "services")) {
        if (entry.type() == typeid(Parser::Map)) {
            services.push_back(ReadService(std::any_cast<const Parser::Map&>(entry)));
        }
    }
    selectService();

    return Result::SUCCESS;
}

void Atsc3TransportImplNativeCpu::selectService() {
    std::optional<SltService> chosen;
    for (const auto& candidate : services) {
        if (chosen || candidate.protocol != kRouteProtocol || candidate.destinationAddress == 0 ||
            candidate.destinationPort == 0) {
            continue;
        }

        if (selector.automatic) {
            if (candidate.category == kLinearService && !candidate.hidden && !candidate.encrypted) {
                chosen = candidate;
            }
        } else if (selector.byChannel) {
            if (candidate.majorChannel == selector.majorChannel &&
                candidate.minorChannel == selector.minorChannel) {
                chosen = candidate;
            }
        } else if (candidate.serviceId == selector.serviceId) {
            chosen = candidate;
        }
    }

    if (chosen == service) {
        return;
    }

    const bool sameSession = chosen && service && chosen->serviceId == service->serviceId &&
                             chosen->protocol == service->protocol &&
                             chosen->sourceAddress == service->sourceAddress &&
                             chosen->destinationAddress == service->destinationAddress &&
                             chosen->destinationPort == service->destinationPort;
    service = chosen;
    if (!sameSession) {
        resetSession();
    }
    selectedService.publish(service ? jst::fmt::format("{}.{} {}", service->majorChannel, service->minorChannel,
                                                       service->shortName)
                                    : std::string("None"));
}

void Atsc3TransportImplNativeCpu::handleRoute(const U32 source,
                                              const U32 destination,
                                              const U16 port,
                                              const U8* payload,
                                              const U64 length) {
    if (!service || length < kLctHeaderBytes + kStartOffsetBytes) {
        return;
    }

    const U8 first = payload[0];
    const U8 second = payload[1];
    if ((first >> 4) != kLctVersion || ((first >> 2) & 0x03) != 0 || (first & 0x03) != kSourcePacket ||
        (second >> 7) != 1 || ((second >> 5) & 0x03) != kWideObjectFields || ((second >> 4) & 0x01) != 0) {
        return;
    }

    const U64 headerBytes = static_cast<U64>(payload[2]) * 4;
    if (headerBytes < kLctHeaderBytes || headerBytes + kStartOffsetBytes > length) {
        return;
    }

    const U32 tsi = static_cast<U32>(ReadBig(payload + 8, 4));
    const U32 toi = static_cast<U32>(ReadBig(payload + 12, 4));
    const RouteSession signaling = {service->sourceAddress, service->destinationAddress, service->destinationPort, 0};
    const bool isSignaling = tsi == 0 && signaling.matches(source, destination, port);
    const bool isVideo = video && tsi == video->tsi && video->matches(source, destination, port);
    if (!isSignaling && !isVideo) {
        return;
    }

    std::optional<U64> transferLength;
    for (U64 offset = kLctHeaderBytes; offset < headerBytes;) {
        const U8 type = payload[offset];
        U64 extensionBytes = 4;
        if (type < kFixedExtension) {
            if (offset + 2 > headerBytes) {
                return;
            }
            extensionBytes = static_cast<U64>(payload[offset + 1]) * 4;
        }
        if (extensionBytes == 0 || offset + extensionBytes > headerBytes) {
            return;
        }
        if ((type == kExtensionFti && extensionBytes >= 16) || (type == kExtensionTransferLength && extensionBytes >= 8)) {
            transferLength = ReadBig(payload + offset + 2, 6);
        } else if (type == kExtensionShortTransferLength) {
            transferLength = ReadBig(payload + offset + 1, 3);
        }
        offset += extensionBytes;
    }

    const U64 start = ReadBig(payload + headerBytes, kStartOffsetBytes);
    const U8* data = payload + headerBytes + kStartOffsetBytes;
    const U64 dataBytes = length - headerBytes - kStartOffsetBytes;
    if ((dataBytes == 0 && !transferLength && (second & kCloseObject) == 0) ||
        start + dataBytes > kMaximumObjectBytes ||
        transferLength.value_or(0) > kMaximumObjectBytes) {
        return;
    }

    const ObjectKey key = {tsi, toi};
    if (completed.contains(key)) {
        return;
    }
    while (!objects.contains(key) && objects.size() >= kMaximumObjects) {
        evictOldestObject();
    }
    while (!objects.empty() && bufferedBytes + dataBytes > kMaximumBufferedBytes) {
        evictOldestObject();
    }

    RouteObject& object = objects[key];
    if (dataBytes > 0) {
        auto& fragment = object.fragments[start];
        if (fragment.size() < dataBytes) {
            object.bufferedBytes += dataBytes - fragment.size();
            bufferedBytes += dataBytes - fragment.size();
            fragment.assign(data, data + dataBytes);
        }
    }
    object.lastTouch = ++touchCount;
    if (transferLength) {
        object.transferLength = transferLength;
    } else if ((second & kCloseObject) != 0 && !object.transferLength) {
        object.transferLength = start + dataBytes;
    }
    for (auto next = object.fragments.find(start);
         start <= object.contiguousBytes && next != object.fragments.end() && next->first <= object.contiguousBytes;
         ++next) {
        object.contiguousBytes = std::max(object.contiguousBytes, next->first + next->second.size());
    }
    if (!object.transferLength || object.contiguousBytes < *object.transferLength) {
        return;
    }

    std::vector<U8> assembled;
    assembled.reserve(object.contiguousBytes);
    for (const auto& [offset, bytes] : object.fragments) {
        if (offset > assembled.size()) {
            break;
        }
        if (offset + bytes.size() > assembled.size()) {
            assembled.insert(assembled.end(), bytes.begin() + static_cast<I64>(assembled.size() - offset), bytes.end());
        }
    }
    assembled.resize(*object.transferLength);
    bufferedBytes -= object.bufferedBytes;
    objects.erase(key);

    if (isSignaling) {
        parseServiceSignaling(std::move(assembled));
        return;
    }

    completed.insert(key);
    completedOrder.push_back(key);
    if (completedOrder.size() > kCompletedObjects) {
        completed.erase(completedOrder.front());
        completedOrder.pop_front();
    }
    handleVideoObject(toi, std::move(assembled));
}

void Atsc3TransportImplNativeCpu::evictOldestObject() {
    const auto oldest = std::min_element(objects.begin(), objects.end(), [](const auto& a, const auto& b) {
        return a.second.lastTouch < b.second.lastTouch;
    });
    bufferedBytes -= oldest->second.bufferedBytes;
    objects.erase(oldest);
}

void Atsc3TransportImplNativeCpu::parseServiceSignaling(std::vector<U8>&& object) {
    if (object == lastSignaling) {
        return;
    }

    std::string text;
    if (!ReadText(object, text)) {
        return;
    }

    bool found = false;
    std::optional<RouteSession> session;
    for (const auto body : MimeBodies(text)) {
        const XmlDocument document = ParseXml(body);
        const xmlNode* root = document ? xmlDocGetRootElement(document.get()) : nullptr;
        if (root == nullptr || XmlName(root) != "S-TSID") {
            continue;
        }

        found = true;
        for (const xmlNode* group : XmlChildren(root, "RS")) {
            const U32 sourceAddress = XmlAddress(group, "sIpAddr");
            const U32 destinationAddress = XmlAddress(group, "dIpAddr");
            const U64 port = XmlNumber(group, "dPort");
            RouteSession candidate;
            candidate.sourceAddress = (sourceAddress != 0) ? sourceAddress : service->sourceAddress;
            candidate.destinationAddress = (destinationAddress != 0) ? destinationAddress : service->destinationAddress;
            candidate.destinationPort = (port != 0 && port <= kMaximumPort) ? static_cast<U16>(port)
                                                                           : service->destinationPort;
            for (const xmlNode* layer : XmlChildren(group, "LS")) {
                const U64 tsi = XmlNumber(layer, "tsi");
                const xmlNode* media = XmlChild(XmlChild(XmlChild(layer, "SrcFlow"), "ContentInfo"), "MediaInfo");
                if (!session && tsi != 0 && tsi <= kMaximumTsi && media != nullptr &&
                    XmlAttribute(media, "contentType") == "video") {
                    candidate.tsi = static_cast<U32>(tsi);
                    session = candidate;
                }
            }
        }
    }
    if (!found) {
        return;
    }

    lastSignaling = std::move(object);
    if (session == video) {
        return;
    }

    video = session;
    std::erase_if(objects, [this](const auto& entry) {
        if (entry.first.first == 0) {
            return false;
        }
        bufferedBytes -= entry.second.bufferedBytes;
        return true;
    });
    completed.clear();
    completedOrder.clear();
    initSegment.clear();
    initSent = false;
    lastToi.reset();
}

void Atsc3TransportImplNativeCpu::handleVideoObject(const U32 toi, std::vector<U8>&& object) {
    if (object.size() < kBoxHeaderBytes) {
        return;
    }

    const std::string_view box(reinterpret_cast<const char*>(object.data()) + kBoxNameOffset, 4);
    if (box == "ftyp") {
        if (object != initSegment) {
            initSegment = std::move(object);
            initSent = false;
            lastToi.reset();
        }
        return;
    }
    const bool mediaBox = box == "styp" || box == "moof" || box == "sidx" || box == "emsg" || box == "prft";
    if (!mediaBox || initSegment.empty() || (lastToi && toi <= *lastToi)) {
        return;
    }

    const U64 needed = object.size() + (initSent ? 0 : initSegment.size());
    if (needed > queue.capacity() - queue.size()) {
        ++totalDropped;
        return;
    }
    if (!initSent) {
        (void)queue.push(initSegment.data(), initSegment.size());
        initSent = true;
    }
    (void)queue.push(object.data(), object.size());
    lastToi = toi;
    ++totalSegments;
}

Result Atsc3TransportImplNativeCpu::hasPendingCompute() {
    return queue.size() > 0 ? Result::SUCCESS : Result::TIMEOUT;
}

Result Atsc3TransportImplNativeCpu::computeSubmit() {
    if (bufferHasInput()) {
        JST_CHECK(readServices());

        const U8* input = packets.data<U8>();
        const U64 inputBytes = packets.size();
        U64 offset = 0;
        while (offset + kLengthBytes <= inputBytes) {
            U64 length = 0;
            for (U64 index = 0; index < kLengthBytes; ++index) {
                length |= static_cast<U64>(input[offset + index]) << (8 * index);
            }
            offset += kLengthBytes;
            if (length == 0 || length > inputBytes - offset) {
                break;
            }
            handleDatagram(input + offset, length);
            offset += length;
        }
    }

    const U64 byteCount = std::min(queue.size(), chunkBytes);
    if (byteCount > 0) {
        JST_CHECK(queue.pop(stream.data<U8>(), byteCount));
    }
    state->byteCount.store(byteCount, std::memory_order_relaxed);
    segments.publish(totalSegments);
    droppedSegments.publish(totalDropped);

    return byteCount > 0 ? Result::SUCCESS : Result::SKIP;
}

JST_REGISTER_MODULE(Atsc3TransportImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
