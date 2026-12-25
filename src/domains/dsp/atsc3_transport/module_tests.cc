#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/atsc3_transport/module.hh"
#include "jetstream/parser.hh"

using namespace Jetstream;

namespace {

constexpr U64 kPacketBytes = 16384;
constexpr U32 kSourceAddress = 0xAC10C801;
constexpr U32 kClearAddress = 0xEF150401;
constexpr U32 kProtectedAddress = 0xEF150201;
constexpr U32 kHiddenAddress = 0xEF150301;
constexpr U16 kSignalingPort = 8000;
constexpr U32 kVideoTsi = 100;
constexpr U32 kAudioTsi = 200;
constexpr U8 kTransferLengthExtension = 67;

const std::string kServiceSignaling =
    "Content-Type: multipart/related; boundary=\"b\"\r\n\r\n--b\r\n"
    "Content-Type: application/route-s-tsid+xml\r\n\r\n"
    "<?xml version=\"1.0\"?><S-TSID xmlns=\"tag:atsc.org,2016:XMLSchemas/ATSC3/Delivery/S-TSID/1.0/\">"
    "<RS><LS tsi=\"200\"><SrcFlow rt=\"true\"><ContentInfo><MediaInfo contentType=\"audio\"/></ContentInfo>"
    "</SrcFlow></LS><LS tsi=\"100\"><SrcFlow rt=\"true\"><ContentInfo>"
    "<MediaInfo contentType=\"video\" repId=\"v\"></MediaInfo></ContentInfo></SrcFlow></LS></RS>"
    "</S-TSID>\r\n--b--\r\n";

const std::string kSignedServiceSignaling =
    "MIME-Version: 1.0\r\n"
    "Content-Type: multipart/signed; protocol=\"application/pkcs7-signature\";\r\n"
    " micalg=sha-256; boundary=\"outer\"\r\n\r\n"
    "--outer\r\n" +
    kServiceSignaling +
    "\r\n--outer\r\n"
    "Content-Type: application/pkcs7-signature\r\n\r\n"
    "c2lnbmF0dXJl\r\n"
    "--outer--\r\n";

std::vector<U8> Bytes(const std::string& text) {
    return std::vector<U8>(text.begin(), text.end());
}

std::vector<U8> MakeBox(const std::string& type, const U8 marker, const U64 length) {
    std::vector<U8> box(length, marker);
    box[0] = static_cast<U8>(length >> 24);
    box[1] = static_cast<U8>(length >> 16);
    box[2] = static_cast<U8>(length >> 8);
    box[3] = static_cast<U8>(length);
    std::copy(type.begin(), type.end(), box.begin() + 4);

    return box;
}

void PushBig(std::vector<U8>& data, const U64 value, const U64 bytes) {
    for (U64 index = bytes; index > 0; --index) {
        data.push_back(static_cast<U8>(value >> (8 * (index - 1))));
    }
}

std::vector<U8> MakeDatagram(const U32 destination, const U16 port, const std::vector<U8>& payload) {
    const U64 length = 28 + payload.size();
    std::vector<U8> datagram = {0x45, 0, static_cast<U8>(length >> 8), static_cast<U8>(length), 0, 0, 0, 0, 64, 17, 0, 0};
    PushBig(datagram, kSourceAddress, 4);
    PushBig(datagram, destination, 4);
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
    PushBig(datagram, port, 2);
    PushBig(datagram, 8 + payload.size(), 2);
    PushBig(datagram, 0, 2);
    datagram.insert(datagram.end(), payload.begin(), payload.end());

    return datagram;
}

std::vector<U8> MakeRoute(const U32 tsi,
                          const U32 toi,
                          const std::vector<U8>& object,
                          const U64 start,
                          const U64 end,
                          const bool close,
                          const std::optional<U64> transferLength = std::nullopt) {
    std::vector<U8> packet = {0x12, static_cast<U8>(0xA0 | (close ? 1 : 0)),
                              static_cast<U8>(transferLength ? 6 : 4), 8};
    PushBig(packet, 0, 4);
    PushBig(packet, tsi, 4);
    PushBig(packet, toi, 4);
    if (transferLength) {
        packet.push_back(kTransferLengthExtension);
        packet.push_back(2);
        PushBig(packet, *transferLength, 6);
    }
    PushBig(packet, start, 4);
    packet.insert(packet.end(), object.begin() + static_cast<std::ptrdiff_t>(start),
                  object.begin() + static_cast<std::ptrdiff_t>(end));

    return packet;
}

std::vector<U8> MakeObject(const U32 address, const U32 tsi, const U32 toi, const std::vector<U8>& object) {
    return MakeDatagram(address, kSignalingPort, MakeRoute(tsi, toi, object, 0, object.size(), true));
}

Parser::Map MakeService(const U64 serviceId,
                        const U64 majorChannel,
                        const std::string& name,
                        const U64 category,
                        const bool hidden,
                        const bool encrypted,
                        const U32 address) {
    return Parser::Map{
        {"serviceId", serviceId},
        {"majorChannel", majorChannel},
        {"minorChannel", U64{1}},
        {"category", category},
        {"hidden", hidden},
        {"protected", encrypted},
        {"name", name},
        {"protocol", U64{address != 0 ? 1u : 0u}},
        {"sourceAddress", U64{address == kHiddenAddress ? 0u : kSourceAddress}},
        {"destinationAddress", U64{address}},
        {"destinationPort", U64{address != 0 ? kSignalingPort : 0u}},
    };
}

Parser::Map MakeServiceList() {
    return Parser::Map{
        {"version", U64{1}},
        {"bsid", std::string("376")},
        {"services", Parser::Sequence{
            MakeService(1377, 2, "KTVU-HD", 1, false, true, kProtectedAddress),
            MakeService(1383, 3, "TEST", 1, true, false, kHiddenAddress),
            MakeService(1376, 4, "KRON&TV", 1, false, false, kClearAddress),
            MakeService(1382, 0, "ESG", 4, false, false, 0),
        }},
    };
}

void WriteFrame(Tensor& packets, const std::vector<std::vector<U8>>& datagrams) {
    std::vector<U8> frame;
    for (const auto& datagram : datagrams) {
        for (U64 index = 0; index < 4; ++index) {
            frame.push_back(static_cast<U8>(datagram.size() >> (8 * index)));
        }
        frame.insert(frame.end(), datagram.begin(), datagram.end());
    }
    frame.resize(kPacketBytes, 0);
    std::copy(frame.begin(), frame.end(), packets.data<U8>());
}

struct TransportRun {
    Tensor packets;
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;

    TransportRun(const DeviceType device,
                 const RuntimeType runtimeType,
                 const std::string& provider,
                 const Modules::Atsc3Transport& config) {
        REQUIRE(packets.create(DeviceType::CPU, DataType::U8, {kPacketBytes}) == Result::SUCCESS);
        REQUIRE(packets.setAttribute("serviceList", MakeServiceList()) == Result::SUCCESS);
        WriteFrame(packets, {});

        TensorMap inputs;
        inputs["packets"].requested("test", "packets");
        inputs["packets"].tensor = packets;
        REQUIRE(Registry::BuildModule("atsc3_transport", device, runtimeType, provider, module) == Result::SUCCESS);
        REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);
        runtime = std::make_unique<Runtime>("test", device, runtimeType);
        REQUIRE(runtime->create({{"test", module}}) == Result::SUCCESS);
    }

    std::vector<U8> run(const std::vector<std::vector<U8>>& datagrams) {
        WriteFrame(packets, datagrams);
        std::unordered_set<std::string> skippedModules;
        std::unordered_set<std::string> stalledModules;
        std::unordered_set<std::string> failedModules;
        REQUIRE(runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
        REQUIRE(failedModules.empty());

        const Tensor& stream = module->outputs().at("stream").tensor;
        const U64 byteCount = std::any_cast<U64>(stream.attribute("byteCount"));
        return std::vector<U8>(stream.data<U8>(), stream.data<U8>() + byteCount);
    }

    template<typename T>
    T readout(const std::string& key) {
        T value{};
        REQUIRE(module->readout(key, value) == Result::SUCCESS);
        return value;
    }
};

std::vector<U8> Join(const std::vector<U8>& a, const std::vector<U8>& b) {
    std::vector<U8> joined = a;
    joined.insert(joined.end(), b.begin(), b.end());

    return joined;
}

}  // namespace

TEST_CASE("Atsc3Transport - Auto follows the first clear service to its video", "[modules][atsc3_transport][route]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_transport")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TransportRun run(impl.device, impl.runtime, impl.provider, Modules::Atsc3Transport{});

            const auto init = MakeBox("ftyp", 0x11, 40);
            const auto segment = MakeBox("styp", 0x22, 3000);
            const auto audio = MakeBox("ftyp", 0x33, 40);
            const auto foreign = MakeBox("ftyp", 0x44, 40);
            const auto output = run.run({
                MakeObject(kClearAddress, 0, 7, Bytes(kServiceSignaling)),
                MakeObject(kClearAddress, kAudioTsi, 1, audio),
                MakeObject(kProtectedAddress, kVideoTsi, 1, foreign),
                MakeObject(kClearAddress, kVideoTsi, 1, init),
                MakeDatagram(kClearAddress, kSignalingPort, MakeRoute(kVideoTsi, 2, segment, 1400, 3000, true)),
                MakeDatagram(kClearAddress, kSignalingPort, MakeRoute(kVideoTsi, 2, segment, 0, 1400, false, 3000)),
            });

            REQUIRE(output == Join(init, segment));
            REQUIRE(run.readout<std::string>("service") == "4.1 KRON&TV");
            REQUIRE(run.readout<U64>("segments") == 1);

            const auto next = MakeBox("moof", 0x55, 100);
            REQUIRE(run.run({MakeObject(kClearAddress, kVideoTsi, 3, next)}) == next);
            REQUIRE(run.run({}).empty());
        }
    }
}

TEST_CASE("Atsc3Transport - A channel or service ID picks the service", "[modules][atsc3_transport][route]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_transport")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (const std::string selector : {"2.1", "1377"}) {
                INFO(selector);
                Modules::Atsc3Transport config;
                config.service = selector;
                TransportRun run(impl.device, impl.runtime, impl.provider, config);

                const auto init = MakeBox("ftyp", 0x11, 40);
                const auto segment = MakeBox("moof", 0x22, 200);
                const auto output = run.run({
                        MakeObject(kProtectedAddress, 0, 7, Bytes(kServiceSignaling)),
                    MakeObject(kProtectedAddress, kVideoTsi, 1, init),
                    MakeObject(kClearAddress, kVideoTsi, 2, MakeBox("moof", 0x33, 200)),
                    MakeObject(kProtectedAddress, kVideoTsi, 2, segment),
                });

                REQUIRE(output == Join(init, segment));
                REQUIRE(run.readout<std::string>("service") == "2.1 KTVU-HD");
            }
        }
    }
}

TEST_CASE("Atsc3Transport - Segments wait for the init segment and keep their order",
          "[modules][atsc3_transport][route]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_transport")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::Atsc3Transport config;
            config.chunkBytes = 100;
            TransportRun run(impl.device, impl.runtime, impl.provider, config);

            const auto init = MakeBox("ftyp", 0x11, 40);
            const auto early = MakeBox("moof", 0x22, 60);
            const auto segment = MakeBox("moof", 0x33, 120);
            const auto older = MakeBox("moof", 0x44, 60);
            const auto output = run.run({
                MakeObject(kClearAddress, kVideoTsi, 4, early),
                MakeObject(kClearAddress, 0, 7, Bytes(kServiceSignaling)),
                MakeObject(kClearAddress, kVideoTsi, 5, early),
                MakeObject(kClearAddress, kVideoTsi, 1, init),
                MakeObject(kClearAddress, kVideoTsi, 6, segment),
                MakeObject(kClearAddress, kVideoTsi, 6, segment),
                MakeObject(kClearAddress, kVideoTsi, 3, older),
            });

            const auto expected = Join(init, segment);
            REQUIRE(output == std::vector<U8>(expected.begin(), expected.begin() + 100));
            REQUIRE(run.run({}) == std::vector<U8>(expected.begin() + 100, expected.end()));
            REQUIRE(run.readout<U64>("segments") == 1);
            REQUIRE(run.readout<U64>("droppedSegments") == 0);
        }
    }
}

TEST_CASE("Atsc3Transport - Signed multipart signaling resolves the video session",
          "[modules][atsc3_transport][route]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_transport")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TransportRun run(impl.device, impl.runtime, impl.provider, Modules::Atsc3Transport{});

            const auto init = MakeBox("ftyp", 0x11, 40);
            const auto segment = MakeBox("styp", 0x22, 160);
            const auto output = run.run({
                MakeObject(kClearAddress, 0, 9, Bytes(kSignedServiceSignaling)),
                MakeObject(kClearAddress, kVideoTsi, 1, init),
                MakeObject(kClearAddress, kVideoTsi, 2, segment),
            });

            REQUIRE(output == Join(init, segment));
            REQUIRE(run.readout<U64>("segments") == 1);
        }
    }
}

TEST_CASE("Atsc3Transport - Multipart headers and delimiters follow the MIME grammar",
          "[modules][atsc3_transport][route]") {
    const auto replace = [](std::string text, const std::string& from, const std::string& to) {
        const auto position = text.find(from);
        REQUIRE(position != std::string::npos);
        return text.replace(position, from.size(), to);
    };
    const std::string leafType = "Content-Type: application/route-s-tsid+xml";
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"boundary in another field", replace(kServiceSignaling, leafType,
                                              "Content-Location: stsid.xml?boundary=clip\r\n" + leafType)},
        {"boundary text in the body", replace(kSignedServiceSignaling, "repId=\"v\"", "repId=\"v--outer\"")},
        {"spaces around the separator", replace(kSignedServiceSignaling, "boundary=\"outer\"",
                                                "boundary = \"outer\"")},
        {"folded value", replace(kSignedServiceSignaling, "boundary=\"outer\"", "BOUNDARY=\r\n \"outer\"")},
        {"escaped value", replace(kSignedServiceSignaling, "boundary=\"outer\"", "boundary=\"ou\\ter\"")},
        {"token value", replace(kSignedServiceSignaling, "boundary=\"outer\"", "boundary=outer")},
        {"folded quoted value", replace(replace(replace(replace(kSignedServiceSignaling,
                                                                "boundary=\"outer\"", "boundary=\"ou\r\n ter\""),
                                                        "--outer\r\n", "--ou ter\r\n"),
                                                "--outer\r\n", "--ou ter\r\n"),
                                        "--outer--", "--ou ter--")},
        {"padded delimiter", replace(kSignedServiceSignaling, "--outer\r\n", "--outer \t\r\n")},
    };

    for (const auto& impl : Registry::ListAvailableModules("atsc3_transport")) {
        for (const auto& [label, signaling] : cases) {
            DYNAMIC_SECTION(label << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TransportRun run(impl.device, impl.runtime, impl.provider, Modules::Atsc3Transport{});

                const auto init = MakeBox("ftyp", 0x11, 40);
                const auto segment = MakeBox("styp", 0x22, 160);
                const auto output = run.run({
                    MakeObject(kClearAddress, 0, 9, Bytes(signaling)),
                    MakeObject(kClearAddress, kVideoTsi, 1, init),
                    MakeObject(kClearAddress, kVideoTsi, 2, segment),
                });

                REQUIRE(output == Join(init, segment));
            }
        }
    }
}

TEST_CASE("Atsc3Transport - Nothing leaves without a matching service", "[modules][atsc3_transport][route]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_transport")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::Atsc3Transport config;
            config.service = "9.1";
            TransportRun run(impl.device, impl.runtime, impl.provider, config);

            const auto output = run.run({
                MakeObject(kClearAddress, 0, 7, Bytes(kServiceSignaling)),
                MakeObject(kClearAddress, kVideoTsi, 1, MakeBox("ftyp", 0x11, 40)),
                MakeObject(kClearAddress, kVideoTsi, 2, MakeBox("moof", 0x22, 60)),
            });

            REQUIRE(output.empty());
            REQUIRE(run.readout<std::string>("service") == "None");
        }
    }
}

TEST_CASE("Atsc3Transport - Validation rejects invalid settings", "[modules][atsc3_transport][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_transport")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto reject = [&impl](const Modules::Atsc3Transport& config) {
                Tensor packets;
                REQUIRE(packets.create(DeviceType::CPU, DataType::U8, {kPacketBytes}) == Result::SUCCESS);
                TensorMap inputs;
                inputs["packets"].requested("test", "packets");
                inputs["packets"].tensor = packets;

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("atsc3_transport", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("test", config, inputs) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            };

            for (const std::string selector : {"", "abc", "4.x", "4.", ".1", "-1"}) {
                INFO(selector);
                Modules::Atsc3Transport config;
                config.service = selector;
                reject(config);
            }

            Modules::Atsc3Transport empty;
            empty.chunkBytes = 0;
            reject(empty);

            Modules::Atsc3Transport large;
            large.chunkBytes = 16777217;
            reject(large);
        }
    }
}
