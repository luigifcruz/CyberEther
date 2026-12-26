#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/memory/attributes.hh>

#include <libxml/parser.h>
#include <libxml/tree.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U8 kModeBit = 0x80;
constexpr U8 kShortPointerMask = 0x7F;
constexpr U64 kShortPointerBits = 7;
constexpr U64 kNoPacketStart = 8191;
constexpr U64 kShortHeaderBytes = 1;
constexpr U64 kLongHeaderBytes = 2;
constexpr U8 kExtensionFieldMask = 0x03;
constexpr U8 kShortExtension = 1;
constexpr U8 kExtensionLengthMask = 0x1F;
constexpr U64 kExtensionLengthBits = 5;
constexpr U8 kIpv4Packet = 0;
constexpr U8 kSignalingPacket = 4;
constexpr U64 kSignalingHeaderBytes = 5;
constexpr U64 kHeaderExtensionBytes = 3;
constexpr U64 kIpv4Version = 4;
constexpr U64 kIpv4MinimumHeaderBytes = 20;
constexpr U64 kMaximumPendingBytes = 131072;
constexpr U8 kUdpProtocol = 17;
constexpr U16 kFragmentMask = 0x3FFF;
constexpr U64 kUdpHeaderBytes = 8;
constexpr U32 kLlsAddress = 0xE000173C;
constexpr U16 kLlsPort = 4937;
constexpr U64 kLlsHeaderBytes = 4;
constexpr U8 kReservedTable = 0;
constexpr U8 kSltTable = 1;
constexpr U8 kSignedMultiTable = 254;
constexpr U64 kSignedTableEntryHeaderBytes = 4;
constexpr U64 kSignatureLengthBytes = 2;
constexpr U64 kMaximumXmlBytes = 1048576;
constexpr U64 kMaximumPort = 0xFFFF;
constexpr U64 kInflateChunkBytes = 4096;
constexpr int kGzipWindowBits = 16 + MAX_WBITS;
constexpr U8 kGzipFirstByte = 0x1F;
constexpr U8 kGzipSecondByte = 0x8B;
constexpr U64 kIpv4Octets = 4;
constexpr U64 kMaximumOctet = 255;
constexpr int kXmlOptions = XML_PARSE_NONET | XML_PARSE_NOERROR | XML_PARSE_NOWARNING | XML_PARSE_NOBLANKS;

struct BasebandHeader {
    U64 pointer = 0;
    U64 bytes = 0;
};

struct SltService {
    U64 serviceId = 0;
    U64 majorChannel = 0;
    U64 minorChannel = 0;
    U64 category = 0;
    bool hidden = false;
    bool encrypted = false;
    std::string name;
    U64 protocol = 0;
    U64 sourceAddress = 0;
    U64 destinationAddress = 0;
    U64 destinationPort = 0;
};

struct SltGroup {
    std::vector<U8> table;
    std::vector<SltService> services;
};

struct LayerState {
    std::vector<U8> pending;
    std::optional<U64> plpId;
    std::optional<U64> restartCount;
    std::string bsid;
    std::map<U8, SltGroup> sltGroups;
    U8 sltGroupCount = 0;
};

using XmlDocument = std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)>;

bool ParseDecimal(const std::string_view text, U64& value) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return !text.empty() && error == std::errc() && end == text.data() + text.size();
}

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

std::string XmlTrimmed(const xmlNode* node, const char* key) {
    const std::string text = XmlAttribute(node, key);
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    std::string trimmed = text.substr(first, last - first + 1);
    if (!trimmed.empty() && trimmed.front() == '+') {
        trimmed.erase(0, 1);
    }
    return trimmed;
}

U64 XmlNumber(const xmlNode* node, const char* key) {
    U64 value = 0;
    return ParseDecimal(XmlTrimmed(node, key), value) ? value : 0;
}

bool XmlBoolean(const xmlNode* node, const char* key) {
    const std::string value = XmlTrimmed(node, key);
    return value == "true" || value == "1";
}

U32 XmlAddress(const xmlNode* node, const char* key) {
    const std::string value = XmlAttribute(node, key);
    std::string_view text = value;
    U32 address = 0;
    for (U64 octet = 0; octet < kIpv4Octets; ++octet) {
        const auto dot = text.find('.');
        U64 number = 0;
        if ((octet + 1 < kIpv4Octets) == (dot == std::string_view::npos) ||
            !ParseDecimal(text.substr(0, dot), number) || number > kMaximumOctet) {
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

U64 ReadBig(const U8* data, const U64 bytes) {
    U64 value = 0;
    for (U64 index = 0; index < bytes; ++index) {
        value = (value << 8) | data[index];
    }

    return value;
}

bool Ipv4HeaderValid(const U8* packet, const U64 length) {
    if (length < kIpv4MinimumHeaderBytes || (packet[0] >> 4) != kIpv4Version) {
        return false;
    }

    const U64 headerBytes = static_cast<U64>(packet[0] & 0x0F) * 4;
    const U64 totalLength = (static_cast<U64>(packet[2]) << 8) | packet[3];
    if (headerBytes < kIpv4MinimumHeaderBytes || headerBytes > length || totalLength != length) {
        return false;
    }

    U32 sum = 0;
    for (U64 index = 0; index < headerBytes; index += 2) {
        sum += (static_cast<U32>(packet[index]) << 8) | packet[index + 1];
    }
    while (sum >> 16) {
        sum = (sum & 0xFFFFu) + (sum >> 16);
    }

    return sum == 0xFFFFu;
}

std::optional<BasebandHeader> ReadBasebandHeader(const U8* packet, const U64 length) {
    if (length <= kShortHeaderBytes) {
        return std::nullopt;
    }

    BasebandHeader header{packet[0] & static_cast<U64>(kShortPointerMask), kShortHeaderBytes};
    if ((packet[0] & kModeBit) == 0) {
        return header;
    }

    header.pointer |= static_cast<U64>(packet[1] >> 2) << kShortPointerBits;
    header.bytes = kLongHeaderBytes;
    const U8 extensionField = packet[1] & kExtensionFieldMask;
    if (extensionField != 0) {
        const U64 lengthBytes = (extensionField == kShortExtension) ? 1 : 2;
        if (header.bytes + lengthBytes > length) {
            return std::nullopt;
        }
        U64 extensionBytes = packet[header.bytes] & kExtensionLengthMask;
        if (extensionField != kShortExtension) {
            extensionBytes |= static_cast<U64>(packet[header.bytes + 1]) << kExtensionLengthBits;
        }
        header.bytes += lengthBytes + extensionBytes;
    }
    if (header.bytes >= length) {
        return std::nullopt;
    }

    return header;
}

}  // namespace

struct Atsc3AlpImplNativeCpu : public Atsc3AlpImpl,
                               public NativeCpuRuntimeContext,
                               public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    void scan(const U8* data, U64 length, bool keepRemainder, LayerState& layer);
    Result processFrames(const Tensor& framePayload,
                         const Tensor& frameValid,
                         U64 frameRowCount,
                         U64 frameRowBytes,
                         const std::string& plpKey,
                         LayerState& layer);
    void emit(const U8* datagram, U64 length, LayerState& layer);
    void inspectLls(const U8* datagram, U64 length, LayerState& layer);
    void parseSlt(U8 group, U8 groupCount, std::vector<U8>&& table, LayerState& layer);
    void publishServices();

    LayerState selectedLayer;
    LayerState coreLayer;
    std::vector<U8> joined;
    U8* output = nullptr;
    U64 written = 0;
    U64 frameDatagrams = 0;
    U64 totalAlpPackets = 0;
    U64 totalDatagrams = 0;
    U64 totalSkipped = 0;
    U64 serviceListVersion = 0;
};

Result Atsc3AlpImplNativeCpu::validate() {
    JST_CHECK(Atsc3AlpImpl::validate());

    for (const char* key : {"payload", "valid", "corePayload", "coreValid"}) {
        if (!inputs().contains(key)) {
            continue;
        }
        const Tensor& tensor = inputs().at(key).tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != DataType::U8) {
            JST_ERROR("[MODULE_ATSC3_ALP_NATIVE_CPU] Unsupported '{}' data type: {}.", key, tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc3AlpImplNativeCpu::create() {
    JST_CHECK(Atsc3AlpImpl::create());

    selectedLayer = {};
    coreLayer = {};
    totalAlpPackets = 0;
    totalDatagrams = 0;
    totalSkipped = 0;
    serviceListVersion = 0;

    return Result::SUCCESS;
}

void Atsc3AlpImplNativeCpu::inspectLls(const U8* datagram, const U64 length, LayerState& layer) {
    if (datagram[9] != kUdpProtocol || (ReadBig(datagram + 6, 2) & kFragmentMask) != 0) {
        return;
    }

    const U64 headerBytes = static_cast<U64>(datagram[0] & 0x0F) * 4;
    if (length < headerBytes + kUdpHeaderBytes ||
        ReadBig(datagram + 16, 4) != kLlsAddress ||
        ReadBig(datagram + headerBytes + 2, 2) != kLlsPort) {
        return;
    }
    const U64 udpBytes = ReadBig(datagram + headerBytes + 4, 2);
    if (udpBytes < kUdpHeaderBytes + kLlsHeaderBytes || headerBytes + udpBytes > length) {
        return;
    }

    const U8* payload = datagram + headerBytes + kUdpHeaderBytes;
    const U64 payloadBytes = udpBytes - kUdpHeaderBytes;
    const U8 group = payload[1];
    const U8 groupCount = static_cast<U8>(payload[2] + 1);
    const auto handleSlt = [&](const U8* tableData, const U64 tableBytes) {
        std::vector<U8> table(tableData, tableData + tableBytes);
        const auto known = layer.sltGroups.find(group);
        if (known != layer.sltGroups.end() && known->second.table == table && groupCount == layer.sltGroupCount) {
            return;
        }
        parseSlt(group, groupCount, std::move(table), layer);
    };

    if (payload[0] == kSltTable) {
        handleSlt(payload + kLlsHeaderBytes, payloadBytes - kLlsHeaderBytes);
        return;
    }

    if (payload[0] != kSignedMultiTable || payloadBytes <= kLlsHeaderBytes) {
        return;
    }

    const U8 tableCount = payload[kLlsHeaderBytes];
    std::vector<std::pair<U64, U64>> sltTables;
    U64 offset = kLlsHeaderBytes + 1;
    for (U8 index = 0; index < tableCount; ++index) {
        if (offset + kSignedTableEntryHeaderBytes > payloadBytes) {
            return;
        }
        const U8 tableId = payload[offset];
        const U64 tableBytes = ReadBig(payload + offset + 2, 2);
        offset += kSignedTableEntryHeaderBytes;
        if (tableId == kReservedTable || tableId == kSignedMultiTable || offset + tableBytes > payloadBytes) {
            return;
        }
        if (tableId == kSltTable) {
            sltTables.emplace_back(offset, tableBytes);
        }
        offset += tableBytes;
    }

    if (offset + kSignatureLengthBytes >= payloadBytes ||
        offset + kSignatureLengthBytes + ReadBig(payload + offset, kSignatureLengthBytes) != payloadBytes) {
        return;
    }
    for (const auto& [tableOffset, tableBytes] : sltTables) {
        handleSlt(payload + tableOffset, tableBytes);
    }
}

void Atsc3AlpImplNativeCpu::parseSlt(const U8 group,
                                     const U8 groupCount,
                                     std::vector<U8>&& table,
                                     LayerState& layer) {
    std::string xml;
    if (!ReadText(table, xml)) {
        return;
    }

    const XmlDocument document = ParseXml(xml);
    const xmlNode* root = document ? xmlDocGetRootElement(document.get()) : nullptr;
    if (root == nullptr || XmlName(root) != "SLT") {
        return;
    }

    const std::string tableBsid = XmlAttribute(root, "bsid");
    std::vector<SltService> services;
    for (const xmlNode* element : XmlChildren(root, "Service")) {
        SltService entry;
        entry.serviceId = XmlNumber(element, "serviceId");
        entry.majorChannel = XmlNumber(element, "majorChannelNo");
        entry.minorChannel = XmlNumber(element, "minorChannelNo");
        entry.category = XmlNumber(element, "serviceCategory");
        entry.hidden = XmlBoolean(element, "hidden");
        entry.encrypted = XmlBoolean(element, "protected");
        entry.name = XmlAttribute(element, "shortServiceName");
        if (const xmlNode* signaling = XmlChild(element, "BroadcastSvcSignaling")) {
            entry.protocol = XmlNumber(signaling, "slsProtocol");
            entry.sourceAddress = XmlAddress(signaling, "slsSourceIpAddress");
            entry.destinationAddress = XmlAddress(signaling, "slsDestinationIpAddress");
            const U64 port = XmlNumber(signaling, "slsDestinationUdpPort");
            entry.destinationPort = (port <= kMaximumPort) ? port : 0;
        }
        services.push_back(std::move(entry));
    }

    if (tableBsid != layer.bsid || groupCount != layer.sltGroupCount) {
        layer.sltGroups.clear();
        layer.bsid = tableBsid;
        layer.sltGroupCount = groupCount;
    }
    layer.sltGroups[group] = {std::move(table), std::move(services)};
    publishServices();
}

void Atsc3AlpImplNativeCpu::publishServices() {
    const std::vector<std::string> columns = {"Service", "Channel", "Name", "Protected"};
    std::vector<std::vector<std::string>> rows;
    Parser::Sequence entries;
    std::vector<const SltGroup*> groups;
    for (const LayerState* layer : {&coreLayer, &selectedLayer}) {
        for (const auto& [group, entry] : layer->sltGroups) {
            const bool repeated = std::any_of(groups.begin(), groups.end(), [&entry = entry](const SltGroup* other) {
                return other->table == entry.table;
            });
            if (!repeated) {
                groups.push_back(&entry);
            }
        }
    }
    for (const SltGroup* group : groups) {
        for (const auto& service : group->services) {
            rows.push_back({jst::fmt::format("{}", service.serviceId),
                            (service.majorChannel > 0)
                                ? jst::fmt::format("{}.{}", service.majorChannel, service.minorChannel)
                                : std::string("-"),
                            service.name.empty() ? std::string("-") : service.name,
                            service.encrypted ? std::string("Yes") : std::string("No")});
            entries.emplace_back(Parser::Map{
                {"serviceId", service.serviceId},
                {"majorChannel", service.majorChannel},
                {"minorChannel", service.minorChannel},
                {"category", service.category},
                {"hidden", service.hidden},
                {"protected", service.encrypted},
                {"name", service.name},
                {"protocol", service.protocol},
                {"sourceAddress", service.sourceAddress},
                {"destinationAddress", service.destinationAddress},
                {"destinationPort", service.destinationPort},
            });
        }
    }

    Parser::Map table;
    (void)Parser::Serialize(table, "columns", columns);
    (void)Parser::Serialize(table, "rows", rows);
    serviceTable.publish(std::move(table));
    state->serviceList.publish(Parser::Map{
        {"version", ++serviceListVersion},
        {"bsid", coreLayer.bsid.empty() ? selectedLayer.bsid : coreLayer.bsid},
        {"services", std::move(entries)},
    });
}

void Atsc3AlpImplNativeCpu::emit(const U8* datagram, const U64 length, LayerState& layer) {
    inspectLls(datagram, length, layer);

    if (written + kLengthBytes + length + kLengthBytes > packets.size()) {
        ++totalSkipped;
        return;
    }

    for (U64 index = 0; index < kLengthBytes; ++index) {
        output[written + index] = static_cast<U8>((length >> (8 * index)) & 0xFF);
    }
    std::copy_n(datagram, length, output + written + kLengthBytes);
    written += kLengthBytes + length;
    ++frameDatagrams;
    ++totalDatagrams;
}

void Atsc3AlpImplNativeCpu::scan(const U8* data,
                                 const U64 length,
                                 const bool keepRemainder,
                                 LayerState& layer) {
    U64 offset = 0;
    std::vector<U8> remainder;
    while (offset + 2 <= length) {
        const U8 first = data[offset];
        const U8 type = first >> 5;
        const bool configuration = ((first >> 4) & 1u) != 0;
        const bool headerMode = ((first >> 3) & 1u) != 0;
        U64 payloadBytes = (static_cast<U64>(first & 0x07) << 8) | data[offset + 1];
        U64 headerBytes = 2;
        if (configuration) {
            ++totalSkipped;
            layer.pending.clear();
            return;
        }

        bool extension = false;
        if (headerMode) {
            if (offset + headerBytes >= length) {
                break;
            }
            const U8 additional = data[offset + headerBytes];
            payloadBytes |= static_cast<U64>(additional >> 3) << 11;
            headerBytes += 1 + ((additional >> 1) & 1u);
            extension = (additional & 1u) != 0;
        }
        if (type == kSignalingPacket) {
            headerBytes += kSignalingHeaderBytes;
        }
        if (extension) {
            if (offset + headerBytes + 2 > length) {
                break;
            }
            headerBytes += kHeaderExtensionBytes + data[offset + headerBytes + 1];
        }
        if (payloadBytes == 0) {
            ++totalSkipped;
            layer.pending.clear();
            return;
        }
        if (offset + headerBytes + payloadBytes > length) {
            break;
        }

        ++totalAlpPackets;
        const U8* body = data + offset + headerBytes;
        if (type == kIpv4Packet) {
            if (Ipv4HeaderValid(body, payloadBytes)) {
                emit(body, payloadBytes, layer);
            } else {
                ++totalSkipped;
            }
        }
        offset += headerBytes + payloadBytes;
    }

    if (keepRemainder && length - offset <= kMaximumPendingBytes) {
        remainder.assign(data + offset, data + length);
    }
    layer.pending = std::move(remainder);
}

Result Atsc3AlpImplNativeCpu::processFrames(const Tensor& framePayload,
                                            const Tensor& frameValid,
                                            const U64 frameRowCount,
                                            const U64 frameRowBytes,
                                            const std::string& plpKey,
                                            LayerState& layer) {
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(framePayload, "packetCount", packetCount));
    const U64 rows = std::min(packetCount.value_or(frameRowCount), frameRowCount);

    std::optional<U64> plpId;
    JST_CHECK(ReadAttribute(framePayload, plpKey, plpId));
    if (plpId != layer.plpId) {
        const bool hadServices = !layer.sltGroups.empty();
        layer = {};
        layer.plpId = plpId;
        if (hadServices) {
            publishServices();
        }
    }

    std::optional<U64> restartCount;
    JST_CHECK(ReadAttribute(framePayload, "restartCount", restartCount));
    if (restartCount != layer.restartCount) {
        layer.pending.clear();
        layer.restartCount = restartCount;
    }

    const U8* rowsData = framePayload.data<U8>();
    const U8* flags = frameValid.data<U8>();

    for (U64 row = 0; row < rows; ++row) {
        if (flags[row] == 0) {
            layer.pending.clear();
            continue;
        }

        const U8* packet = rowsData + row * frameRowBytes;
        const std::optional<BasebandHeader> header = ReadBasebandHeader(packet, frameRowBytes);
        if (!header) {
            layer.pending.clear();
            continue;
        }

        const U64 pointer = header->pointer;
        const U8* body = packet + header->bytes;
        const U64 bodyBytes = frameRowBytes - header->bytes;
        if (pointer == kNoPacketStart) {
            if (!layer.pending.empty()) {
                joined = layer.pending;
                joined.insert(joined.end(), body, body + bodyBytes);
                scan(joined.data(), joined.size(), true, layer);
            }
            continue;
        }
        if (pointer > bodyBytes) {
            layer.pending.clear();
            continue;
        }

        if (!layer.pending.empty()) {
            joined = layer.pending;
            joined.insert(joined.end(), body, body + pointer);
            scan(joined.data(), joined.size(), false, layer);
        }
        scan(body + pointer, bodyBytes - pointer, true, layer);
    }

    return Result::SUCCESS;
}

Result Atsc3AlpImplNativeCpu::computeSubmit() {
    output = packets.data<U8>();
    written = 0;
    frameDatagrams = 0;

    if (hasCore) {
        JST_CHECK(processFrames(corePayload, coreValid, coreRowCount, coreRowBytes, "corePlpId", coreLayer));
    }
    JST_CHECK(processFrames(payload, valid, rowCount, rowBytes, "plpId", selectedLayer));

    for (U64 index = 0; index < kLengthBytes; ++index) {
        output[written + index] = 0;
    }
    state->datagramCount.store(frameDatagrams, std::memory_order_relaxed);
    alpPackets.publish(totalAlpPackets);
    datagrams.publish(totalDatagrams);
    skippedPackets.publish(totalSkipped);

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(Atsc3AlpImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
