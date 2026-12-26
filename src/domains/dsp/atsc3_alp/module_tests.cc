#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/atsc3_alp/module.hh"
#include "jetstream/parser.hh"

using namespace Jetstream;

namespace {

constexpr U64 kRowBytes = 400;
constexpr U64 kRows = 4;
constexpr U64 kLengthBytes = 4;
constexpr U64 kNoPacketStart = 8191;
constexpr U8 kIpv4Type = 0;
constexpr U8 kSignalingType = 4;
constexpr U64 kShortPointerLimit = 128;
constexpr U64 kShortExtensionLimit = 32;
constexpr U32 kLlsAddress = 0xE000173C;
constexpr U16 kLlsPort = 4937;
constexpr U32 kSourceAddress = 0xAC10C801;
constexpr U32 kKronAddress = 0xEF150401;
constexpr U16 kSignalingPort = 8000;
constexpr U64 kSignatureBytes = 16;

const std::string kSlt =
    "<SLT bsid=\"376\"><Service serviceId=\"1377\" majorChannelNo=\"2\" minorChannelNo=\"1\" "
    "serviceCategory=\"1\" protected=\"true\" shortServiceName=\"KTVU-HD\"/>"
    "<Service serviceId=\"1376\" majorChannelNo=\"4\" minorChannelNo=\"1\" serviceCategory=\"1\" "
    "shortServiceName=\"KRON&amp;TV\"><!-- <Service serviceId=\"9\"/> -->"
    "<BroadcastSvcSignaling slsProtocol=\"1\" slsDestinationIpAddress=\"239.21.4.1\" "
    "slsDestinationUdpPort=\"8000\" slsSourceIpAddress=\"172.16.200.1\"/></Service></SLT>";

std::vector<U8> MakeDatagram(const U64 length, const U8 marker, const bool validChecksum) {
    std::vector<U8> datagram(length, marker);
    datagram[0] = 0x45;
    datagram[1] = 0;
    datagram[2] = static_cast<U8>(length >> 8);
    datagram[3] = static_cast<U8>(length & 0xFF);
    datagram[10] = 0;
    datagram[11] = 0;
    U32 sum = 0;
    for (U64 index = 0; index < 20; index += 2) {
        sum += (static_cast<U32>(datagram[index]) << 8) | datagram[index + 1];
    }
    while (sum >> 16) {
        sum = (sum & 0xFFFFu) + (sum >> 16);
    }
    const U16 checksum = static_cast<U16>(~sum ^ (validChecksum ? 0 : 1));
    datagram[10] = static_cast<U8>(checksum >> 8);
    datagram[11] = static_cast<U8>(checksum & 0xFF);

    return datagram;
}

void PushBig(std::vector<U8>& data, const U64 value, const U64 bytes) {
    for (U64 index = bytes; index > 0; --index) {
        data.push_back(static_cast<U8>(value >> (8 * (index - 1))));
    }
}

std::vector<U8> MakeLlsDatagram(const std::vector<U8>& payload) {
    const U64 length = 28 + payload.size();
    std::vector<U8> datagram = {0x45, 0, static_cast<U8>(length >> 8), static_cast<U8>(length), 0, 0, 0, 0, 64, 17, 0, 0};
    PushBig(datagram, kSourceAddress, 4);
    PushBig(datagram, kLlsAddress, 4);
    U32 sum = 0;
    for (U64 index = 0; index < 20; index += 2) {
        sum += (static_cast<U32>(datagram[index]) << 8) | datagram[index + 1];
    }
    while (sum >> 16) {
        sum = (sum & 0xFFFFu) + (sum >> 16);
    }
    datagram[10] = static_cast<U8>(~sum >> 8);
    datagram[11] = static_cast<U8>(~sum);
    PushBig(datagram, 5000, 2);
    PushBig(datagram, kLlsPort, 2);
    PushBig(datagram, 8 + payload.size(), 2);
    PushBig(datagram, 0, 2);
    datagram.insert(datagram.end(), payload.begin(), payload.end());

    return datagram;
}

std::vector<U8> MakeLls(const std::string& xml, const U8 group = 0, const U8 groupCount = 1) {
    std::vector<U8> payload = {1, group, static_cast<U8>(groupCount - 1), 1};
    payload.insert(payload.end(), xml.begin(), xml.end());

    return MakeLlsDatagram(payload);
}

std::vector<U8> MakeSignedMultiTable(const std::string& xml) {
    const std::string systemTime = "<SystemTime currentUtcOffset=\"37\"/>";
    std::vector<U8> payload = {254, 0, 0, 1, 2};
    payload.push_back(3);
    payload.push_back(1);
    PushBig(payload, systemTime.size(), 2);
    payload.insert(payload.end(), systemTime.begin(), systemTime.end());
    payload.push_back(1);
    payload.push_back(1);
    PushBig(payload, xml.size(), 2);
    payload.insert(payload.end(), xml.begin(), xml.end());
    PushBig(payload, kSignatureBytes, 2);
    payload.insert(payload.end(), kSignatureBytes, 0xA5);

    return payload;
}

std::vector<U8> MakeAlp(const U8 type, const std::vector<U8>& body, const bool extendedHeader) {
    std::vector<U8> packet;
    const U64 length = body.size();
    if (!extendedHeader) {
        packet.push_back(static_cast<U8>((type << 5) | ((length >> 8) & 0x07)));
        packet.push_back(static_cast<U8>(length & 0xFF));
    } else {
        packet.push_back(static_cast<U8>((type << 5) | 0x08 | ((length >> 8) & 0x07)));
        packet.push_back(static_cast<U8>(length & 0xFF));
        packet.push_back(static_cast<U8>(((length >> 11) << 3) | 0x01));
        packet.push_back(0x05);
        packet.push_back(1);
        packet.push_back(0xAA);
        packet.push_back(0xBB);
    }
    if (type == kSignalingType) {
        packet.insert(packet.end(), 5, 0);
    }
    packet.insert(packet.end(), body.begin(), body.end());

    return packet;
}

std::vector<U8> MakeBaseband(const U64 pointer, const std::vector<U8>& body) {
    std::vector<U8> packet;
    if (body.size() == kRowBytes - 1 && pointer < kShortPointerLimit) {
        packet.push_back(static_cast<U8>(pointer));
    } else {
        const U64 padding = kRowBytes - 2 - body.size();
        const bool shortExtension = padding > 0 && padding <= kShortExtensionLimit;
        const U8 extensionField = (padding == 0) ? 0 : (shortExtension ? 1 : 2);
        packet.push_back(static_cast<U8>(0x80 | (pointer & 0x7F)));
        packet.push_back(static_cast<U8>(((pointer >> 7) << 2) | extensionField));
        if (shortExtension) {
            packet.push_back(static_cast<U8>(padding - 1));
            packet.insert(packet.end(), padding - 1, 0);
        } else if (padding > 0) {
            const U64 extension = padding - 2;
            packet.push_back(static_cast<U8>(extension & 0x1F));
            packet.push_back(static_cast<U8>(extension >> 5));
            packet.insert(packet.end(), extension, 0);
        }
    }
    packet.insert(packet.end(), body.begin(), body.end());
    REQUIRE(packet.size() == kRowBytes);

    return packet;
}

struct AlpRun {
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;
};

AlpRun RunAlp(const Registry::ModuleRegistration& impl,
              Tensor& payload,
              Tensor& valid,
              Tensor* corePayload = nullptr,
              Tensor* coreValid = nullptr) {
    TensorMap inputs;
    inputs["payload"].requested("test", "payload");
    inputs["payload"].tensor = payload;
    inputs["valid"].requested("test", "valid");
    inputs["valid"].tensor = valid;
    if (corePayload != nullptr) {
        inputs["corePayload"].requested("test", "corePayload");
        inputs["corePayload"].tensor = *corePayload;
        inputs["coreValid"].requested("test", "coreValid");
        inputs["coreValid"].tensor = *coreValid;
    }

    AlpRun run;
    REQUIRE(Registry::BuildModule("atsc3_alp", impl.device, impl.runtime, impl.provider, run.module) ==
            Result::SUCCESS);
    REQUIRE(run.module->create("test", Modules::Atsc3Alp{}, inputs) == Result::SUCCESS);

    run.runtime = std::make_unique<Runtime>("test", impl.device, impl.runtime);
    REQUIRE(run.runtime->create({{"test", run.module}}) == Result::SUCCESS);
    std::unordered_set<std::string> skippedModules;
    std::unordered_set<std::string> stalledModules;
    std::unordered_set<std::string> failedModules;
    REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
    REQUIRE(failedModules.empty());

    return run;
}

std::vector<std::vector<U8>> SplitBaseband(const std::vector<U8>& stream) {
    std::vector<std::vector<U8>> rows;
    for (U64 offset = 0; offset < stream.size();) {
        const U64 remaining = stream.size() - offset;
        const U64 rowBody = std::min(remaining, (offset == 0) ? kRowBytes - 1 : kRowBytes - 2);
        const auto begin = stream.begin() + static_cast<std::ptrdiff_t>(offset);
        const U64 pointer = (offset == 0) ? 0 : ((rowBody == remaining) ? remaining : kNoPacketStart);
        rows.push_back(MakeBaseband(pointer, std::vector<U8>(begin, begin + static_cast<std::ptrdiff_t>(rowBody))));
        offset += rowBody;
    }

    return rows;
}

void FillRows(const std::vector<std::vector<U8>>& rows, Tensor& payload, Tensor& valid) {
    REQUIRE(payload.create(DeviceType::CPU, DataType::U8, {rows.size(), kRowBytes}) == Result::SUCCESS);
    REQUIRE(valid.create(DeviceType::CPU, DataType::U8, {rows.size()}) == Result::SUCCESS);
    for (U64 row = 0; row < rows.size(); ++row) {
        std::copy(rows[row].begin(), rows[row].end(), payload.data<U8>() + row * kRowBytes);
        valid.at<U8>(row) = 1;
    }
}

std::vector<std::vector<U8>> ReadDatagrams(const Tensor& packets) {
    std::vector<std::vector<U8>> datagrams;
    U64 offset = 0;
    while (true) {
        U64 length = 0;
        for (U64 index = 0; index < kLengthBytes; ++index) {
            length |= static_cast<U64>(packets.at<U8>(offset + index)) << (8 * index);
        }
        if (length == 0) {
            break;
        }
        std::vector<U8> datagram(length);
        for (U64 index = 0; index < length; ++index) {
            datagram[index] = packets.at<U8>(offset + kLengthBytes + index);
        }
        datagrams.push_back(datagram);
        offset += kLengthBytes + length;
    }

    return datagrams;
}

}  // namespace

TEST_CASE("Atsc3Alp - Datagrams are extracted across baseband packets", "[modules][atsc3_alp][datagrams]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto first = MakeDatagram(60, 0x11, true);
            const auto spanning = MakeDatagram(800, 0x22, true);
            const auto extended = MakeDatagram(40, 0x33, true);
            const auto corrupted = MakeDatagram(255, 0x44, false);
            const auto last = MakeDatagram(25, 0x55, true);

            std::vector<U8> stream;
            for (const auto& packet : {MakeAlp(kIpv4Type, first, false), MakeAlp(kSignalingType, std::vector<U8>(10, 7), false),
                                       MakeAlp(kIpv4Type, spanning, false)}) {
                stream.insert(stream.end(), packet.begin(), packet.end());
            }
            const auto spanningStart = stream.size() - spanning.size() - 2;

            const auto tail = MakeAlp(kIpv4Type, extended, true);
            const auto bad = MakeAlp(kIpv4Type, corrupted, false);
            const auto closing = MakeAlp(kIpv4Type, last, false);

            const U64 firstBody = kRowBytes - 1;
            const std::vector<U8> rowZero(stream.begin(), stream.begin() + static_cast<std::ptrdiff_t>(firstBody));
            const std::vector<U8> rest(stream.begin() + static_cast<std::ptrdiff_t>(firstBody), stream.end());
            REQUIRE(spanningStart < firstBody);

            const U64 middleBody = kRowBytes - 2;
            const std::vector<U8> rowOne(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(middleBody));
            std::vector<U8> rowTwo(rest.begin() + static_cast<std::ptrdiff_t>(middleBody), rest.end());
            const U64 pointer = rowTwo.size();
            rowTwo.insert(rowTwo.end(), tail.begin(), tail.end());
            rowTwo.insert(rowTwo.end(), bad.begin(), bad.end());

            Tensor payload;
            REQUIRE(payload.create(DeviceType::CPU, DataType::U8, {kRows, kRowBytes}) == Result::SUCCESS);
            const std::vector<std::vector<U8>> rows = {
                MakeBaseband(0, rowZero),
                MakeBaseband(kNoPacketStart, rowOne),
                MakeBaseband(pointer, rowTwo),
                MakeBaseband(0, closing),
            };
            for (U64 row = 0; row < kRows; ++row) {
                std::copy(rows[row].begin(), rows[row].end(), payload.data<U8>() + row * kRowBytes);
            }
            Tensor valid;
            REQUIRE(valid.create(DeviceType::CPU, DataType::U8, {kRows}) == Result::SUCCESS);
            for (U64 row = 0; row < kRows; ++row) {
                valid.at<U8>(row) = 1;
            }

            const AlpRun run = RunAlp(impl, payload, valid);
            const Tensor& packets = run.module->outputs().at("packets").tensor;
            const auto datagrams = ReadDatagrams(packets);

            REQUIRE(datagrams.size() == 4);
            REQUIRE(datagrams[0] == first);
            REQUIRE(datagrams[1] == spanning);
            REQUIRE(datagrams[2] == extended);
            REQUIRE(datagrams[3] == last);
            REQUIRE(std::any_cast<U64>(packets.attribute("datagramCount")) == 4);

            U64 alpPackets = 0;
            U64 skipped = 0;
            REQUIRE(run.module->readout("alpPackets", alpPackets) == Result::SUCCESS);
            REQUIRE(run.module->readout("skippedPackets", skipped) == Result::SUCCESS);
            REQUIRE(alpPackets == 6);
            REQUIRE(skipped == 1);
        }
    }
}

TEST_CASE("Atsc3Alp - A failed baseband packet drops the datagram it splits", "[modules][atsc3_alp][datagrams]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto spanning = MakeDatagram(600, 0x22, true);
            const auto next = MakeDatagram(25, 0x66, true);
            const auto packet = MakeAlp(kIpv4Type, spanning, false);

            const U64 firstBody = kRowBytes - 1;
            Tensor payload;
            REQUIRE(payload.create(DeviceType::CPU, DataType::U8, {3, kRowBytes}) == Result::SUCCESS);
            const std::vector<U8> head(packet.begin(), packet.begin() + static_cast<std::ptrdiff_t>(firstBody));
            std::vector<U8> remainder(packet.begin() + static_cast<std::ptrdiff_t>(firstBody), packet.end());
            const U64 pointer = remainder.size();
            const auto closing = MakeAlp(kIpv4Type, next, false);
            remainder.insert(remainder.end(), closing.begin(), closing.end());
            const std::vector<std::vector<U8>> rows = {
                MakeBaseband(0, head),
                MakeBaseband(0, std::vector<U8>(10, 0xFF)),
                MakeBaseband(pointer, remainder),
            };
            for (U64 row = 0; row < rows.size(); ++row) {
                std::copy(rows[row].begin(), rows[row].end(), payload.data<U8>() + row * kRowBytes);
            }
            Tensor valid;
            REQUIRE(valid.create(DeviceType::CPU, DataType::U8, {3}) == Result::SUCCESS);
            valid.at<U8>(0) = 1;
            valid.at<U8>(1) = 0;
            valid.at<U8>(2) = 1;

            const AlpRun run = RunAlp(impl, payload, valid);
            const auto datagrams = ReadDatagrams(run.module->outputs().at("packets").tensor);

            REQUIRE(datagrams.size() == 1);
            REQUIRE(datagrams[0] == next);
        }
    }
}

TEST_CASE("Atsc3Alp - The service list table is published", "[modules][atsc3_alp][services]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto lls = MakeLls(kSlt);
            const auto packet = MakeAlp(kIpv4Type, lls, false);
            const U64 firstBody = kRowBytes - 1;
            REQUIRE(packet.size() > firstBody);
            const std::vector<U8> head(packet.begin(), packet.begin() + static_cast<std::ptrdiff_t>(firstBody));
            const std::vector<U8> rest(packet.begin() + static_cast<std::ptrdiff_t>(firstBody), packet.end());

            Tensor payload;
            REQUIRE(payload.create(DeviceType::CPU, DataType::U8, {2, kRowBytes}) == Result::SUCCESS);
            const std::vector<std::vector<U8>> rows = {MakeBaseband(0, head), MakeBaseband(rest.size(), rest)};
            for (U64 row = 0; row < rows.size(); ++row) {
                std::copy(rows[row].begin(), rows[row].end(), payload.data<U8>() + row * kRowBytes);
            }
            Tensor valid;
            REQUIRE(valid.create(DeviceType::CPU, DataType::U8, {2}) == Result::SUCCESS);
            valid.at<U8>(0) = 1;
            valid.at<U8>(1) = 1;

            const AlpRun run = RunAlp(impl, payload, valid);
            const Tensor& packets = run.module->outputs().at("packets").tensor;
            REQUIRE(ReadDatagrams(packets) == std::vector<std::vector<U8>>{lls});

            Parser::Map table;
            REQUIRE(run.module->readout("serviceTable", table) == Result::SUCCESS);
            std::vector<std::vector<std::string>> tableRows;
            REQUIRE(Parser::Deserialize(table, "rows", tableRows) == Result::SUCCESS);
            REQUIRE(tableRows == std::vector<std::vector<std::string>>{{"1377", "2.1", "KTVU-HD", "Yes"},
                                                                       {"1376", "4.1", "KRON&TV", "No"}});

            const auto list = std::any_cast<Parser::Map>(packets.attribute("serviceList"));
            REQUIRE(Parser::Get<U64>(list, "version") == 1);
            REQUIRE(Parser::Get<std::string>(list, "bsid") == "376");
            const auto services = Parser::Get<Parser::Sequence>(list, "services");
            REQUIRE(services.size() == 2);
            const auto ktvu = std::any_cast<Parser::Map>(services[0]);
            REQUIRE(Parser::Get<bool>(ktvu, "protected"));
            REQUIRE(Parser::Get<U64>(ktvu, "destinationAddress") == 0);
            const auto kron = std::any_cast<Parser::Map>(services[1]);
            REQUIRE(Parser::Get<U64>(kron, "serviceId") == 1376);
            REQUIRE(Parser::Get<U64>(kron, "majorChannel") == 4);
            REQUIRE(Parser::Get<U64>(kron, "minorChannel") == 1);
            REQUIRE(Parser::Get<U64>(kron, "category") == 1);
            REQUIRE_FALSE(Parser::Get<bool>(kron, "hidden"));
            REQUIRE_FALSE(Parser::Get<bool>(kron, "protected"));
            REQUIRE(Parser::Get<std::string>(kron, "name") == "KRON&TV");
            REQUIRE(Parser::Get<U64>(kron, "protocol") == 1);
            REQUIRE(Parser::Get<U64>(kron, "sourceAddress") == kSourceAddress);
            REQUIRE(Parser::Get<U64>(kron, "destinationAddress") == kKronAddress);
            REQUIRE(Parser::Get<U64>(kron, "destinationPort") == kSignalingPort);
        }
    }
}

TEST_CASE("Atsc3Alp - Signed multi-table service list is published", "[modules][atsc3_alp][services]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto lls = MakeLlsDatagram(MakeSignedMultiTable(kSlt));
            Tensor payload;
            Tensor valid;
            FillRows(SplitBaseband(MakeAlp(kIpv4Type, lls, false)), payload, valid);

            const AlpRun run = RunAlp(impl, payload, valid);
            const Tensor& packets = run.module->outputs().at("packets").tensor;
            REQUIRE(ReadDatagrams(packets) == std::vector<std::vector<U8>>{lls});

            Parser::Map table;
            REQUIRE(run.module->readout("serviceTable", table) == Result::SUCCESS);
            std::vector<std::vector<std::string>> tableRows;
            REQUIRE(Parser::Deserialize(table, "rows", tableRows) == Result::SUCCESS);
            REQUIRE(tableRows == std::vector<std::vector<std::string>>{{"1377", "2.1", "KTVU-HD", "Yes"},
                                                                       {"1376", "4.1", "KRON&TV", "No"}});

            const auto list = std::any_cast<Parser::Map>(packets.attribute("serviceList"));
            REQUIRE(Parser::Get<U64>(list, "version") == 1);
            REQUIRE(Parser::Get<std::string>(list, "bsid") == "376");
            REQUIRE(Parser::Get<Parser::Sequence>(list, "services").size() == 2);
        }
    }
}

TEST_CASE("Atsc3Alp - Malformed signed tables publish nothing", "[modules][atsc3_alp][services]") {
    const std::vector<U8> complete = MakeSignedMultiTable(kSlt);

    std::vector<U8> missingEntry = complete;
    missingEntry[4] = 3;
    std::vector<U8> missingSignature(complete.begin(),
                                     complete.end() - static_cast<std::ptrdiff_t>(kSignatureBytes + 2));
    std::vector<U8> shortSignature(complete.begin(), complete.end() - 1);
    std::vector<U8> trailingBytes = complete;
    trailingBytes.insert(trailingBytes.end(), 3, 0);
    std::vector<U8> emptySignature = missingSignature;
    emptySignature.insert(emptySignature.end(), 2, 0);
    std::vector<U8> nestedTable = complete;
    nestedTable[5] = 254;
    std::vector<U8> reservedTable = complete;
    reservedTable[5] = 0;

    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        for (const auto& table : {missingEntry, missingSignature, shortSignature, trailingBytes, emptySignature,
                                  nestedTable, reservedTable}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Bytes: " << table.size() << " Tables: " << static_cast<U64>(table[4])
                            << " First: " << static_cast<U64>(table[5])) {
                Tensor payload;
                Tensor valid;
                FillRows(SplitBaseband(MakeAlp(kIpv4Type, MakeLlsDatagram(table), false)), payload, valid);

                const AlpRun run = RunAlp(impl, payload, valid);
                const Tensor& packets = run.module->outputs().at("packets").tensor;
                REQUIRE(ReadDatagrams(packets).size() == 1);
                REQUIRE(std::any_cast<Parser::Map>(packets.attribute("serviceList")).empty());
            }
        }
    }
}

TEST_CASE("Atsc3Alp - Rows shorter than their header are dropped", "[modules][atsc3_alp][datagrams]") {
    const std::vector<std::vector<U8>> rows = {{0x80}, {0x80, 0x01}, {0x80, 0x02}, {0x80, 0x02, 0x00}, {0x80, 0x01, 0x1F}};

    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        for (const auto& row : rows) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Bytes: " << row.size() << " Extension: " << static_cast<U64>(row.back())) {
                Tensor payload;
                REQUIRE(payload.create(DeviceType::CPU, DataType::U8, {1, row.size()}) == Result::SUCCESS);
                std::copy(row.begin(), row.end(), payload.data<U8>());
                Tensor valid;
                REQUIRE(valid.create(DeviceType::CPU, DataType::U8, {1}) == Result::SUCCESS);
                valid.at<U8>(0) = 1;

                const AlpRun run = RunAlp(impl, payload, valid, &payload, &valid);
                REQUIRE(ReadDatagrams(run.module->outputs().at("packets").tensor).empty());
            }
        }
    }
}

TEST_CASE("Atsc3Alp - Both layers can finish a large datagram in one frame", "[modules][atsc3_alp][ldm]") {
    constexpr U64 kLargeDatagram = 40000;
    const auto coreDatagram = MakeDatagram(kLargeDatagram, 0x31, true);
    const auto enhancedDatagram = MakeDatagram(kLargeDatagram, 0x42, true);
    const auto coreRows = SplitBaseband(MakeAlp(kIpv4Type, coreDatagram, true));
    const auto enhancedRows = SplitBaseband(MakeAlp(kIpv4Type, enhancedDatagram, true));
    REQUIRE(coreRows.size() == enhancedRows.size());

    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor payload;
            Tensor valid;
            FillRows({enhancedRows.front()}, payload, valid);
            Tensor corePayload;
            Tensor coreValid;
            FillRows({coreRows.front()}, corePayload, coreValid);

            const AlpRun run = RunAlp(impl, payload, valid, &corePayload, &coreValid);
            for (U64 row = 1; row < coreRows.size(); ++row) {
                std::copy(enhancedRows[row].begin(), enhancedRows[row].end(), payload.data<U8>());
                std::copy(coreRows[row].begin(), coreRows[row].end(), corePayload.data<U8>());
                std::unordered_set<std::string> skippedModules;
                std::unordered_set<std::string> stalledModules;
                std::unordered_set<std::string> failedModules;
                REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
            }

            REQUIRE(ReadDatagrams(run.module->outputs().at("packets").tensor) ==
                    std::vector<std::vector<U8>>{coreDatagram, enhancedDatagram});
        }
    }
}

TEST_CASE("Atsc3Alp - A restarted stream drops the datagram it interrupts", "[modules][atsc3_alp][datagrams]") {
    const auto interrupted = MakeDatagram(500, 0x31, true);
    const auto next = MakeDatagram(40, 0x42, true);
    const auto rows = SplitBaseband(MakeAlp(kIpv4Type, interrupted, false));
    REQUIRE(rows.size() == 2);
    const U64 continuationBytes = interrupted.size() + 2 - (kRowBytes - 1);
    std::vector<U8> foreign(continuationBytes, 0x77);
    const auto following = MakeAlp(kIpv4Type, next, false);
    foreign.insert(foreign.end(), following.begin(), following.end());

    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor payload;
            Tensor valid;
            FillRows({rows.front()}, payload, valid);
            U64 restartCount = 1;
            REQUIRE(payload.setDerivedAttribute("restartCount", [&restartCount]() -> std::any {
                return restartCount;
            }) == Result::SUCCESS);

            const AlpRun run = RunAlp(impl, payload, valid);
            restartCount = 2;
            const auto continued = MakeBaseband(continuationBytes, foreign);
            std::copy(continued.begin(), continued.end(), payload.data<U8>());
            std::unordered_set<std::string> skippedModules;
            std::unordered_set<std::string> stalledModules;
            std::unordered_set<std::string> failedModules;
            REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);

            REQUIRE(ReadDatagrams(run.module->outputs().at("packets").tensor) == std::vector<std::vector<U8>>{next});
        }
    }
}

TEST_CASE("Atsc3Alp - Each layer keeps its own service list groups", "[modules][atsc3_alp][ldm][services]") {
    const auto makeSlt = [](const std::string& serviceId) {
        return "<SLT bsid=\"376\"><Service serviceId=\"" + serviceId + "\" majorChannelNo=\"4\" minorChannelNo=\"" +
               serviceId + "\" serviceCategory=\"1\"/></SLT>";
    };
    const auto coreRows = SplitBaseband(MakeAlp(kIpv4Type, MakeLls(makeSlt("1")), false));
    const std::vector<std::vector<U8>> enhancedLls = {MakeLls(makeSlt("2"), 0, 2), MakeLls(makeSlt("3"), 1, 2)};
    std::vector<std::vector<U8>> enhancedRows;
    for (const auto& lls : enhancedLls) {
        for (const auto& row : SplitBaseband(MakeAlp(kIpv4Type, lls, false))) {
            enhancedRows.push_back(row);
        }
    }

    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor payload;
            Tensor valid;
            FillRows(enhancedRows, payload, valid);
            Tensor corePayload;
            Tensor coreValid;
            FillRows(coreRows, corePayload, coreValid);

            const AlpRun run = RunAlp(impl, payload, valid, &corePayload, &coreValid);
            std::unordered_set<std::string> skippedModules;
            std::unordered_set<std::string> stalledModules;
            std::unordered_set<std::string> failedModules;
            REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);

            Parser::Map table;
            REQUIRE(run.module->readout("serviceTable", table) == Result::SUCCESS);
            std::vector<std::vector<std::string>> tableRows;
            REQUIRE(Parser::Deserialize(table, "rows", tableRows) == Result::SUCCESS);
            REQUIRE(tableRows == std::vector<std::vector<std::string>>{{"1", "4.1", "-", "No"},
                                                                       {"2", "4.2", "-", "No"},
                                                                       {"3", "4.3", "-", "No"}});
            const auto list = std::any_cast<Parser::Map>(
                run.module->outputs().at("packets").tensor.attribute("serviceList"));
            REQUIRE(Parser::Get<U64>(list, "version") == 3);

            const AlpRun repeated = RunAlp(impl, corePayload, coreValid, &corePayload, &coreValid);
            REQUIRE(repeated.module->readout("serviceTable", table) == Result::SUCCESS);
            REQUIRE(Parser::Deserialize(table, "rows", tableRows) == Result::SUCCESS);
            REQUIRE(tableRows.size() == 1);
        }
    }
}

TEST_CASE("Atsc3Alp - Another pipe starts with an empty service list", "[modules][atsc3_alp][services]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor payload;
            Tensor valid;
            FillRows(SplitBaseband(MakeAlp(kIpv4Type, MakeLls(kSlt), false)), payload, valid);
            U64 plpId = 1;
            U64 packetCount = payload.shape(0);
            REQUIRE(payload.setDerivedAttribute("plpId", [&plpId]() -> std::any {
                return plpId;
            }) == Result::SUCCESS);
            REQUIRE(payload.setDerivedAttribute("packetCount", [&packetCount]() -> std::any {
                return packetCount;
            }) == Result::SUCCESS);

            const AlpRun run = RunAlp(impl, payload, valid);
            const auto serviceCount = [&run]() {
                Parser::Map table;
                REQUIRE(run.module->readout("serviceTable", table) == Result::SUCCESS);
                std::vector<std::vector<std::string>> tableRows;
                REQUIRE(Parser::Deserialize(table, "rows", tableRows) == Result::SUCCESS);
                return tableRows.size();
            };
            REQUIRE(serviceCount() == 2);

            plpId = 2;
            packetCount = 0;
            std::unordered_set<std::string> skippedModules;
            std::unordered_set<std::string> stalledModules;
            std::unordered_set<std::string> failedModules;
            REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
            REQUIRE(serviceCount() == 0);
        }
    }
}

TEST_CASE("Atsc3Alp - Validation rejects invalid shapes", "[modules][atsc3_alp][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto reject = [&](Tensor& payload,
                                    Tensor& valid,
                                    Tensor* corePayload = nullptr,
                                    Tensor* coreValid = nullptr) {
                TensorMap inputs;
                inputs["payload"].requested("test", "payload");
                inputs["payload"].tensor = payload;
                inputs["valid"].requested("test", "valid");
                inputs["valid"].tensor = valid;
                if (corePayload != nullptr) {
                    inputs["corePayload"].requested("test", "corePayload");
                    inputs["corePayload"].tensor = *corePayload;
                }
                if (coreValid != nullptr) {
                    inputs["coreValid"].requested("test", "coreValid");
                    inputs["coreValid"].tensor = *coreValid;
                }

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("atsc3_alp", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("test", Modules::Atsc3Alp{}, inputs) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            };

            Tensor flat;
            REQUIRE(flat.create(DeviceType::CPU, DataType::U8, {kRowBytes}) == Result::SUCCESS);
            Tensor oneFlag;
            REQUIRE(oneFlag.create(DeviceType::CPU, DataType::U8, {1}) == Result::SUCCESS);
            reject(flat, oneFlag);

            Tensor rows;
            REQUIRE(rows.create(DeviceType::CPU, DataType::U8, {kRows, kRowBytes}) == Result::SUCCESS);
            reject(rows, oneFlag);

            Tensor floats;
            REQUIRE(floats.create(DeviceType::CPU, DataType::F32, {kRows, kRowBytes}) == Result::SUCCESS);
            Tensor flags;
            REQUIRE(flags.create(DeviceType::CPU, DataType::U8, {kRows}) == Result::SUCCESS);
            reject(floats, flags);

            reject(rows, flags, &rows);
            reject(rows, flags, nullptr, &flags);
            reject(rows, flags, &flat, &oneFlag);
            reject(rows, flags, &rows, &oneFlag);
            reject(rows, flags, &floats, &flags);
        }
    }
}

TEST_CASE("Atsc3Alp - Core layer populates services alongside enhancement datagrams",
          "[modules][atsc3_alp][ldm]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto lls = MakeLls(kSlt);
            const auto enhancedDatagram = MakeDatagram(80, 0x77, true);

            Tensor corePayload;
            Tensor coreValid;
            FillRows(SplitBaseband(MakeAlp(kIpv4Type, lls, false)), corePayload, coreValid);
            Tensor payload;
            Tensor valid;
            FillRows(SplitBaseband(MakeAlp(kIpv4Type, enhancedDatagram, false)), payload, valid);

            const AlpRun run = RunAlp(impl, payload, valid, &corePayload, &coreValid);
            const Tensor& packets = run.module->outputs().at("packets").tensor;
            const auto datagrams = ReadDatagrams(packets);
            REQUIRE(datagrams == std::vector<std::vector<U8>>{lls, enhancedDatagram});

            Parser::Map table;
            REQUIRE(run.module->readout("serviceTable", table) == Result::SUCCESS);
            std::vector<std::vector<std::string>> tableRows;
            REQUIRE(Parser::Deserialize(table, "rows", tableRows) == Result::SUCCESS);
            REQUIRE(tableRows.size() == 2);
        }
    }
}
