#include <catch2/catch_test_macros.hpp>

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

std::vector<U8> MakeLls(const std::string& xml) {
    std::vector<U8> payload = {1, 0, 0, 1};
    payload.insert(payload.end(), xml.begin(), xml.end());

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

AlpRun RunAlp(const Registry::ModuleRegistration& impl, Tensor& payload, Tensor& valid) {
    TensorMap inputs;
    inputs["payload"].requested("test", "payload");
    inputs["payload"].tensor = payload;
    inputs["valid"].requested("test", "valid");
    inputs["valid"].tensor = valid;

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

TEST_CASE("Atsc3Alp - Validation rejects invalid shapes", "[modules][atsc3_alp][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_alp")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto reject = [&impl](Tensor& payload, Tensor& valid) {
                TensorMap inputs;
                inputs["payload"].requested("test", "payload");
                inputs["payload"].tensor = payload;
                inputs["valid"].requested("test", "valid");
                inputs["valid"].tensor = valid;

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
        }
    }
}
