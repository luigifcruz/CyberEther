#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/domains/dsp/mpegts_program/module.hh"
#include "jetstream/module_context.hh"
#include "jetstream/parser.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/scheduler_context.hh"
#include "jetstream/testing.hh"

using namespace Jetstream;

namespace {

constexpr U64 kPacketBytes = 188;
constexpr U16 kPatPid = 0x0000;
constexpr U16 kNamedMapPid = 0x0030;
constexpr U16 kUnnamedMapPid = 0x0050;
constexpr U16 kVideoPid = 0x0031;
constexpr U16 kNullPid = 0x1FFF;

using Packet = std::array<U8, kPacketBytes>;

Packet MakePacket(const U16 pid, const U8 marker) {
    Packet packet;
    packet.fill(marker);
    packet[0] = 0x47;
    packet[1] = static_cast<U8>(0x40 | (pid >> 8));
    packet[2] = static_cast<U8>(pid & 0xFF);
    packet[3] = 0x10;
    return packet;
}

U16 PidOf(const U8* packet) {
    return static_cast<U16>(((packet[1] & 0x1F) << 8) | packet[2]);
}

Parser::Map MakeProgramList() {
    return Parser::Map{
        {"version", U64{1}},
        {"programs", Parser::Sequence{
            Parser::Map{{"number", U64{5}}, {"mapPid", U64{kUnnamedMapPid}}, {"pcrPid", U64{kVideoPid}},
                        {"elementaryPids", std::vector<U64>{kVideoPid}}, {"majorChannel", U64{0}},
                        {"minorChannel", U64{0}}, {"name", std::string()}},
            Parser::Map{{"number", U64{3}}, {"mapPid", U64{kNamedMapPid}}, {"pcrPid", U64{kVideoPid}},
                        {"elementaryPids", std::vector<U64>{kVideoPid}}, {"majorChannel", U64{7}},
                        {"minorChannel", U64{1}}, {"name", std::string("WXYZ")}},
        }},
    };
}

struct ProgramRun {
    Tensor input;
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;

    ProgramRun(const Registry::ModuleRegistration& impl,
               const Modules::MpegtsProgram& config,
               const std::vector<Packet>& packets) {
        REQUIRE(input.create(DeviceType::CPU, DataType::U8, {packets.size() * kPacketBytes}) == Result::SUCCESS);
        for (U64 index = 0; index < packets.size(); ++index) {
            std::copy(packets[index].begin(), packets[index].end(), input.data<U8>() + index * kPacketBytes);
        }

        TensorMap inputs;
        inputs["stream"].requested("test", "stream");
        inputs["stream"].tensor = input;
        REQUIRE(Registry::BuildModule("mpegts_program", impl.device, impl.runtime, impl.provider, module) ==
                Result::SUCCESS);
        REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);
        runtime = std::make_unique<Runtime>("test", impl.device, impl.runtime);
        REQUIRE(runtime->create({{"test", module}}) == Result::SUCCESS);
    }

    std::vector<U16> run() {
        std::unordered_set<std::string> skippedModules;
        std::unordered_set<std::string> stalledModules;
        std::unordered_set<std::string> failedModules;
        REQUIRE(runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);

        const Tensor& output = module->outputs().at("stream").tensor;
        const U64 byteCount = std::any_cast<U64>(output.attribute("byteCount"));
        std::vector<U16> pids;
        for (U64 offset = 0; offset < byteCount; offset += kPacketBytes) {
            pids.push_back(PidOf(output.data<U8>() + offset));
        }
        return pids;
    }

    std::string service() {
        std::string value;
        REQUIRE(module->readout("service", value) == Result::SUCCESS);
        return value;
    }
};

const std::vector<Packet> kPackets = {
    MakePacket(kPatPid, 0x11),
    MakePacket(kNamedMapPid, 0x22),
    MakePacket(kUnnamedMapPid, 0x33),
    MakePacket(kVideoPid, 0x44),
};

}  // namespace

TEST_CASE("MpegtsProgram - Only the selected program's map table passes", "[modules][mpegts_program][select]") {
    for (const auto& impl : Registry::ListAvailableModules("mpegts_program")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (const std::string service : {"auto", "7.1", "3"}) {
                INFO(service);
                Modules::MpegtsProgram config;
                config.service = service;
                ProgramRun run(impl, config, kPackets);
                REQUIRE(run.input.setAttribute("programList", MakeProgramList()) == Result::SUCCESS);

                REQUIRE(run.run() == std::vector<U16>{kPatPid, kNamedMapPid, kNullPid, kVideoPid});
                REQUIRE(run.service() == "7.1 WXYZ");
            }

            Modules::MpegtsProgram unnamed;
            unnamed.service = "5";
            ProgramRun run(impl, unnamed, kPackets);
            REQUIRE(run.input.setAttribute("programList", MakeProgramList()) == Result::SUCCESS);
            REQUIRE(run.run() == std::vector<U16>{kPatPid, kNullPid, kUnnamedMapPid, kVideoPid});
            REQUIRE(run.service() == "Program 5");
        }
    }
}

TEST_CASE("MpegtsProgram - Only the association table passes before a program is chosen",
          "[modules][mpegts_program][select]") {
    for (const auto& impl : Registry::ListAvailableModules("mpegts_program")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            ProgramRun waiting(impl, Modules::MpegtsProgram{}, kPackets);
            REQUIRE(waiting.run() == std::vector<U16>{kPatPid, kNullPid, kNullPid, kNullPid});
            REQUIRE(waiting.service() == "None");

            Modules::MpegtsProgram missing;
            missing.service = "9.1";
            ProgramRun run(impl, missing, kPackets);
            REQUIRE(run.input.setAttribute("programList", MakeProgramList()) == Result::SUCCESS);
            REQUIRE(run.run() == std::vector<U16>{kPatPid, kNullPid, kNullPid, kNullPid});
            REQUIRE(run.service() == "None");
        }
    }
}

TEST_CASE("MpegtsProgram - The byte count limits the packets", "[modules][mpegts_program][attributes]") {
    for (const auto& impl : Registry::ListAvailableModules("mpegts_program")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            ProgramRun run(impl, Modules::MpegtsProgram{}, kPackets);
            REQUIRE(run.input.setAttribute("programList", MakeProgramList()) == Result::SUCCESS);
            REQUIRE(run.input.setAttribute("byteCount", U64{2 * kPacketBytes}) == Result::SUCCESS);
            REQUIRE(run.run() == std::vector<U16>{kPatPid, kNamedMapPid});
        }
    }
}

TEST_CASE("MpegtsProgram - Validation rejects invalid settings and shapes", "[modules][mpegts_program][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("mpegts_program")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto reject = [&impl](const Modules::MpegtsProgram& config, const U64 bytes, const DataType dtype) {
                Tensor stream;
                REQUIRE(stream.create(DeviceType::CPU, dtype, {bytes}) == Result::SUCCESS);
                TensorMap inputs;
                inputs["stream"].requested("test", "stream");
                inputs["stream"].tensor = stream;

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("mpegts_program", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("test", config, inputs) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            };

            for (const std::string service : {"", "abc", "7.x", "7.", ".1", "-1"}) {
                INFO(service);
                Modules::MpegtsProgram config;
                config.service = service;
                reject(config, kPacketBytes, DataType::U8);
            }

            reject(Modules::MpegtsProgram{}, kPacketBytes + 1, DataType::U8);
            reject(Modules::MpegtsProgram{}, kPacketBytes, DataType::F32);
        }
    }
}

TEST_CASE("MpegtsProgram - Empty ticks emit nothing", "[modules][mpegts_program][skip]") {
    for (const auto& impl : Registry::ListAvailableModules("mpegts_program")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            ProgramRun run(impl, Modules::MpegtsProgram{}, kPackets);
            REQUIRE((run.module->taint() & Module::Taint::BUFFERED) == Module::Taint::BUFFERED);
            REQUIRE(run.input.setAttribute("programList", MakeProgramList()) == Result::SUCCESS);

            REQUIRE(run.run() == std::vector<U16>{kPatPid, kNamedMapPid, kNullPid, kVideoPid});
            REQUIRE(run.module->context()->scheduler()->hasPendingCompute() == Result::TIMEOUT);

            REQUIRE(run.input.setAttribute("byteCount", U64{0}) == Result::SUCCESS);
            std::unordered_set<std::string> skippedModules;
            std::unordered_set<std::string> stalledModules;
            std::unordered_set<std::string> failedModules;
            REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
            REQUIRE(failedModules.empty());
            REQUIRE(skippedModules.contains("test"));
            REQUIRE(std::any_cast<U64>(run.module->outputs().at("stream").tensor.attribute("byteCount")) == 0);
            REQUIRE(run.module->context()->scheduler()->hasPendingCompute() == Result::TIMEOUT);

            REQUIRE(run.input.setAttribute("byteCount", U64{kPackets.size() * kPacketBytes}) == Result::SUCCESS);
            REQUIRE(run.run() == std::vector<U16>{kPatPid, kNamedMapPid, kNullPid, kVideoPid});
        }
    }
}
