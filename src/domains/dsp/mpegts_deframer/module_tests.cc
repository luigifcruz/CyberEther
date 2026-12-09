#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/mpegts_deframer/module.hh"

#include "module_impl.hh"

using namespace Jetstream;

namespace {

constexpr U64 kPacketBytes = 188;
constexpr U64 kUnsyncedPacketBytes = 187;
constexpr U8 kSyncByte = 0x47;
constexpr std::array<U8, 4> kNullPacketHeader = {0x47, 0x1F, 0xFF, 0x10};

using Packet = std::array<U8, kPacketBytes>;

Packet MakePacket(const U8 fill) {
    Packet packet;
    packet.fill(fill);
    packet[0] = kSyncByte;
    return packet;
}

void SealSection(Packet& packet, const U64 sectionStart) {
    const U64 sectionLength = 3 + (((static_cast<U64>(packet[sectionStart + 1]) & 0x0F) << 8) | packet[sectionStart + 2]);
    const U64 crcStart = sectionStart + sectionLength - 4;
    U32 crc = 0xFFFFFFFF;
    for (U64 index = sectionStart; index < crcStart; ++index) {
        crc ^= static_cast<U32>(packet[index]) << 24;
        for (U32 bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x80000000) ? ((crc << 1) ^ 0x04C11DB7) : (crc << 1);
        }
    }
    for (U64 byte = 0; byte < 4; ++byte) {
        packet[crcStart + byte] = static_cast<U8>(crc >> (24 - 8 * byte));
    }
}

Packet MakePatPacket() {
    Packet packet;
    packet.fill(0xFF);
    const std::vector<U8> bytes = {
        0x47, 0x40, 0x00, 0x10, 0x00,
        0x00, 0xB0, 0x11, 0x00, 0x01, 0xC1, 0x00, 0x00,
        0x00, 0x03, 0xE0, 0x30,
        0x00, 0x05, 0xE0, 0x50,
        0x00, 0x00, 0x00, 0x00,
    };
    std::copy(bytes.begin(), bytes.end(), packet.begin());
    SealSection(packet, 5);
    return packet;
}

Packet MakeTvctPacket() {
    Packet packet;
    packet.fill(0xFF);
    std::vector<U8> bytes = {
        0x47, 0x5F, 0xFB, 0x10, 0x00,
        0xC8, 0xF0, 0x2D, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01,
    };
    std::array<U8, 32> channel = {};
    const std::string name = "WXYZ";
    for (U64 index = 0; index < name.size(); ++index) {
        channel[2 * index + 1] = static_cast<U8>(name[index]);
    }
    channel[14] = 0xF0;
    channel[15] = 7 << 2;
    channel[16] = 1;
    channel[23] = 0x01;
    channel[24] = 0x00;
    channel[25] = 0x03;
    channel[30] = 0xFC;
    channel[31] = 0x00;
    bytes.insert(bytes.end(), channel.begin(), channel.end());
    bytes.insert(bytes.end(), {0xFC, 0x00, 0x00, 0x00, 0x00, 0x00});
    std::copy(bytes.begin(), bytes.end(), packet.begin());
    SealSection(packet, 5);
    return packet;
}

Tensor MakeRows(const std::vector<Packet>& packets, const U64 rowBytes) {
    Tensor rows;
    REQUIRE(rows.create(DeviceType::CPU, DataType::U8, {packets.size(), rowBytes}) == Result::SUCCESS);
    const U64 skip = kPacketBytes - rowBytes;
    for (U64 row = 0; row < packets.size(); ++row) {
        std::copy(packets[row].begin() + skip, packets[row].end(), rows.data<U8>() + row * rowBytes);
    }

    return rows;
}

Tensor MakeFlags(const std::vector<U8>& flags) {
    Tensor valid;
    REQUIRE(valid.create(DeviceType::CPU, DataType::U8, {flags.size()}) == Result::SUCCESS);
    std::copy(flags.begin(), flags.end(), valid.data<U8>());

    return valid;
}

void RequirePacket(const Tensor& stream, const U64 index, const Packet& expected) {
    for (U64 byte = 0; byte < kPacketBytes; ++byte) {
        REQUIRE(stream.at<U8>(index * kPacketBytes + byte) == expected[byte]);
    }
}

void RequireNullPacket(const Tensor& stream, const U64 index) {
    for (U64 byte = 0; byte < kNullPacketHeader.size(); ++byte) {
        REQUIRE(stream.at<U8>(index * kPacketBytes + byte) == kNullPacketHeader[byte]);
    }
}

void RequireMpegtsValidationError(const Modules::MpegtsDeframer& config,
                                  const Tensor& payload,
                                  const Tensor& valid) {
    TensorMap inputs;
    inputs["payload"].requested("test", "payload");
    inputs["payload"].tensor = payload;
    inputs["valid"].requested("test", "valid");
    inputs["valid"].tensor = valid;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("mpegts_deframer", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("MpegtsDeframer - Short rows get their sync byte back", "[modules][mpegts_deframer][sync]") {
    auto implementations = Registry::ListAvailableModules("mpegts_deframer");
    REQUIRE(!implementations.empty());

    const std::vector<Packet> packets = {MakePatPacket(), MakePacket(0xAA), MakePacket(0x5C)};
    Tensor payload = MakeRows(packets, kUnsyncedPacketBytes);
    Tensor valid = MakeFlags({1, 0, 1});

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("mpegts_deframer", impl.device, impl.runtime, impl.provider);

            Modules::MpegtsDeframer config;
            config.packetsPerTick = 4;
            ctx.setConfig(config);
            ctx.setInput("payload", payload);
            ctx.setInput("valid", valid);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& stream = ctx.output("stream");
            REQUIRE(stream.shape() == Shape{4 * kPacketBytes});
            RequirePacket(stream, 0, packets[0]);
            RequirePacket(stream, 1, packets[2]);
            RequireNullPacket(stream, 2);
            RequireNullPacket(stream, 3);
        }
    }
}

TEST_CASE("MpegtsDeframer - Full rows pass through", "[modules][mpegts_deframer][passthrough]") {
    auto implementations = Registry::ListAvailableModules("mpegts_deframer");
    REQUIRE(!implementations.empty());

    const std::vector<Packet> packets = {MakePacket(0x11), MakePacket(0x22)};
    Tensor payload = MakeRows(packets, kPacketBytes);
    Tensor valid = MakeFlags({1, 1});

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("mpegts_deframer", impl.device, impl.runtime, impl.provider);

            Modules::MpegtsDeframer config;
            config.packetsPerTick = 2;
            ctx.setConfig(config);
            ctx.setInput("payload", payload);
            ctx.setInput("valid", valid);

            REQUIRE(ctx.run() == Result::SUCCESS);

            RequirePacket(ctx.output("stream"), 0, packets[0]);
            RequirePacket(ctx.output("stream"), 1, packets[1]);
        }
    }
}

TEST_CASE("MpegtsDeframer - Packets beyond the tick wait for the next buffer", "[modules][mpegts_deframer][queue]") {
    auto implementations = Registry::ListAvailableModules("mpegts_deframer");
    REQUIRE(!implementations.empty());

    const std::vector<Packet> packets = {MakePacket(0x01), MakePacket(0x02), MakePacket(0x03)};
    Tensor payload = MakeRows(packets, kPacketBytes);
    Tensor valid = MakeFlags({1, 1, 1});

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("mpegts_deframer", impl.device, impl.runtime, impl.provider);

            Modules::MpegtsDeframer config;
            config.packetsPerTick = 2;
            ctx.setConfig(config);
            ctx.setInput("payload", payload);
            ctx.setInput("valid", valid);

            REQUIRE(ctx.start() == Result::SUCCESS);

            REQUIRE(ctx.compute() == Result::SUCCESS);
            RequirePacket(ctx.output("stream"), 0, packets[0]);
            RequirePacket(ctx.output("stream"), 1, packets[1]);

            REQUIRE(ctx.compute() == Result::SUCCESS);
            RequirePacket(ctx.output("stream"), 0, packets[2]);
            RequirePacket(ctx.output("stream"), 1, packets[0]);

            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }
}

TEST_CASE("MpegtsDeframer - Packet count attribute limits the rows", "[modules][mpegts_deframer][attributes]") {
    auto implementations = Registry::ListAvailableModules("mpegts_deframer");
    REQUIRE(!implementations.empty());

    const std::vector<Packet> packets = {MakePacket(0x01), MakePacket(0x02)};
    Tensor payload = MakeRows(packets, kPacketBytes);
    REQUIRE(payload.setAttribute("packetCount", U64{1}) == Result::SUCCESS);
    Tensor valid = MakeFlags({1, 1});

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("mpegts_deframer", impl.device, impl.runtime, impl.provider);

            Modules::MpegtsDeframer config;
            config.packetsPerTick = 2;
            ctx.setConfig(config);
            ctx.setInput("payload", payload);
            ctx.setInput("valid", valid);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& stream = ctx.output("stream");
            RequirePacket(stream, 0, packets[0]);
            RequireNullPacket(stream, 1);
            REQUIRE(!stream.hasAttribute("packetCount"));
        }
    }
}

TEST_CASE("MpegtsDeframer - Program tables fill the readouts", "[modules][mpegts_deframer][programs]") {
    auto implementations = Registry::ListAvailableModules("mpegts_deframer");
    REQUIRE(!implementations.empty());

    Tensor payload = MakeRows({MakePatPacket(), MakeTvctPacket(), MakePacket(0x33)}, kPacketBytes);
    Tensor valid = MakeFlags({1, 1, 0});

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TensorMap inputs;
            inputs["payload"].requested("test", "payload");
            inputs["payload"].tensor = payload;
            inputs["valid"].requested("test", "valid");
            inputs["valid"].tensor = valid;

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("mpegts_deframer", impl.device, impl.runtime,
                                          impl.provider, module) == Result::SUCCESS);
            REQUIRE(module->create("test", Modules::MpegtsDeframer{}, inputs) == Result::SUCCESS);

            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
            std::unordered_set<std::string> skippedModules;
            std::unordered_set<std::string> stalledModules;
            std::unordered_set<std::string> failedModules;
            REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);

            U64 totalPackets = 0;
            U64 validPackets = 0;
            U64 droppedPackets = 0;
            Parser::Map table;
            REQUIRE(module->readout("totalPackets", totalPackets) == Result::SUCCESS);
            REQUIRE(module->readout("validPackets", validPackets) == Result::SUCCESS);
            REQUIRE(module->readout("droppedPackets", droppedPackets) == Result::SUCCESS);
            REQUIRE(module->readout("programTable", table) == Result::SUCCESS);
            REQUIRE(totalPackets == 3);
            REQUIRE(validPackets == 2);
            REQUIRE(droppedPackets == 0);

            REQUIRE(Parser::Get<std::vector<std::string>>(table, "columns") ==
                    std::vector<std::string>{"Program", "Channel", "Name"});
            REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(table, "rows") ==
                    std::vector<std::vector<std::string>>{{"5", "-", "-"}, {"3", "7.1", "WXYZ"}});

            const Tensor& stream = module->outputs().at("stream").tensor;
            const auto list = std::any_cast<Parser::Map>(stream.attribute("programList"));
            REQUIRE(Parser::Get<U64>(list, "version") > 0);
            const auto programs = Parser::Get<Parser::Sequence>(list, "programs");
            REQUIRE(programs.size() == 2);
            const auto unnamed = std::any_cast<Parser::Map>(programs[0]);
            REQUIRE(Parser::Get<U64>(unnamed, "number") == 5);
            REQUIRE(Parser::Get<U64>(unnamed, "mapPid") == 0x50);
            const auto named = std::any_cast<Parser::Map>(programs[1]);
            REQUIRE(Parser::Get<U64>(named, "number") == 3);
            REQUIRE(Parser::Get<U64>(named, "mapPid") == 0x30);
            REQUIRE(Parser::Get<U64>(named, "majorChannel") == 7);
            REQUIRE(Parser::Get<U64>(named, "minorChannel") == 1);
            REQUIRE(Parser::Get<std::string>(named, "name") == "WXYZ");

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("MpegtsDeframer - Validation rejects invalid settings and shapes", "[modules][mpegts_deframer][validation]") {
    Tensor payload = MakeRows({MakePacket(0x01), MakePacket(0x02)}, kPacketBytes);
    Tensor valid = MakeFlags({1, 1});

    Modules::MpegtsDeframer zeroPackets;
    zeroPackets.packetsPerTick = 0;
    RequireMpegtsValidationError(zeroPackets, payload, valid);

    Tensor shortRows;
    REQUIRE(shortRows.create(DeviceType::CPU, DataType::U8, {2, kUnsyncedPacketBytes - 1}) == Result::SUCCESS);
    RequireMpegtsValidationError(Modules::MpegtsDeframer{}, shortRows, valid);

    Tensor flatPayload;
    REQUIRE(flatPayload.create(DeviceType::CPU, DataType::U8, {2 * kPacketBytes}) == Result::SUCCESS);
    RequireMpegtsValidationError(Modules::MpegtsDeframer{}, flatPayload, valid);

    Tensor extraFlags = MakeFlags({1, 1, 1});
    RequireMpegtsValidationError(Modules::MpegtsDeframer{}, payload, extraFlags);

    Tensor floatPayload;
    REQUIRE(floatPayload.create(DeviceType::CPU, DataType::F32, {2, kPacketBytes}) == Result::SUCCESS);
    RequireMpegtsValidationError(Modules::MpegtsDeframer{}, floatPayload, valid);
}
