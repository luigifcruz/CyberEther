#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/atsc1_derandomizer/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kPacketBytes = 187;
constexpr U64 kFieldPackets = 312;

std::vector<U8> MakeRandomizer(const U64 count) {
    std::vector<U8> sequence(count);
    U16 state = 0x018F;
    for (U8& value : sequence) {
        value = static_cast<U8>(((state & 0x0004) << 5) | ((state & 0x0008) << 3) |
                                ((state & 0x0010) << 1) | ((state & 0x0020) >> 1) |
                                ((state & 0x0200) >> 6) | ((state & 0x1000) >> 10) |
                                ((state & 0x2000) >> 12) | ((state & 0x8000) >> 15));
        state = (state & 1) ? static_cast<U16>(((state ^ 0xA638) >> 1) | 0x8000) : static_cast<U16>(state >> 1);
    }

    return sequence;
}

void RequireDerandomizerValidationError(const Tensor& payload, const Tensor& valid) {
    for (const auto& impl : Registry::ListAvailableModules("atsc1_derandomizer")) {
        TensorMap inputs;
        inputs["payload"].requested("test", "payload");
        inputs["payload"].tensor = payload;
        inputs["valid"].requested("test", "valid");
        inputs["valid"].tensor = valid;

        std::shared_ptr<Module> module;
        REQUIRE(Registry::BuildModule("atsc1_derandomizer", impl.device, impl.runtime, impl.provider, module) ==
                Result::SUCCESS);
        REQUIRE(module->create("test", Modules::Atsc1Derandomizer{}, inputs) == Result::ERROR);
        REQUIRE(module->state() == Module::State::ERRORED);
    }
}

}  // namespace

TEST_CASE("Atsc1Derandomizer - Removes the randomizer from the first field packet on",
          "[modules][atsc1_derandomizer]") {
    constexpr U64 kRows = 40;
    constexpr U64 kFieldStartRow = 12;
    const std::vector<U8> randomizer = MakeRandomizer(kFieldPackets * kPacketBytes);

    std::mt19937 generator(61);
    std::vector<std::array<U8, kPacketBytes>> messages(2 * kRows);
    std::vector<std::array<U8, kPacketBytes>> randomized(2 * kRows);
    for (U64 packet = 0; packet < messages.size(); ++packet) {
        const U64 fieldPacket = (packet + kFieldPackets - kFieldStartRow) % kFieldPackets;
        for (U64 index = 0; index < kPacketBytes; ++index) {
            messages[packet][index] = static_cast<U8>(generator());
            randomized[packet][index] = messages[packet][index] ^ randomizer[fieldPacket * kPacketBytes + index];
        }
    }

    for (const auto& impl : Registry::ListAvailableModules("atsc1_derandomizer")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor payloadInput;
            REQUIRE(payloadInput.create(DeviceType::CPU, DataType::U8, {kRows, kPacketBytes}) == Result::SUCCESS);
            Tensor validInput;
            REQUIRE(validInput.create(DeviceType::CPU, DataType::U8, {kRows}) == Result::SUCCESS);

            TensorMap inputs;
            inputs["payload"].requested("test", "payload");
            inputs["payload"].tensor = payloadInput;
            inputs["valid"].requested("test", "valid");
            inputs["valid"].tensor = validInput;

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("atsc1_derandomizer", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", Modules::Atsc1Derandomizer{}, inputs) == Result::SUCCESS);

            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
            const Tensor& payload = module->outputs().at("payload").tensor;
            const Tensor& valid = module->outputs().at("valid").tensor;

            for (U64 tick = 0; tick < 2; ++tick) {
                for (U64 row = 0; row < kRows; ++row) {
                    const auto& packet = randomized[tick * kRows + row];
                    std::copy(packet.begin(), packet.end(), payloadInput.data<U8>() + row * kPacketBytes);
                    validInput.data<U8>()[row] = (row == 30) ? 0 : 1;
                }
                REQUIRE(payloadInput.setAttribute("firstFieldPacket",
                                                  tick == 0 ? static_cast<I64>(kFieldStartRow) : I64{-1}) ==
                        Result::SUCCESS);

                std::unordered_set<std::string> skippedModules;
                std::unordered_set<std::string> stalledModules;
                std::unordered_set<std::string> failedModules;
                REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);

                for (U64 row = 0; row < kRows; ++row) {
                    const bool synced = tick > 0 || row >= kFieldStartRow;
                    REQUIRE(valid.at<U8>(row) == ((synced && row != 30) ? 1 : 0));
                    if (!synced) {
                        continue;
                    }
                    for (U64 index = 0; index < kPacketBytes; ++index) {
                        REQUIRE(payload.at<U8>(row, index) == messages[tick * kRows + row][index]);
                    }
                }
            }

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Atsc1Derandomizer - Validation rejects invalid shapes", "[modules][atsc1_derandomizer][validation]") {
    Tensor valid;
    REQUIRE(valid.create(DeviceType::CPU, DataType::U8, {4}) == Result::SUCCESS);

    Tensor shortRows;
    REQUIRE(shortRows.create(DeviceType::CPU, DataType::U8, {4, 186}) == Result::SUCCESS);
    RequireDerandomizerValidationError(shortRows, valid);

    Tensor flat;
    REQUIRE(flat.create(DeviceType::CPU, DataType::U8, {kPacketBytes}) == Result::SUCCESS);
    RequireDerandomizerValidationError(flat, valid);

    Tensor payload;
    REQUIRE(payload.create(DeviceType::CPU, DataType::U8, {4, kPacketBytes}) == Result::SUCCESS);
    Tensor shortValid;
    REQUIRE(shortValid.create(DeviceType::CPU, DataType::U8, {3}) == Result::SUCCESS);
    RequireDerandomizerValidationError(payload, shortValid);

    Tensor floats;
    REQUIRE(floats.create(DeviceType::CPU, DataType::F32, {4, kPacketBytes}) == Result::SUCCESS);
    RequireDerandomizerValidationError(floats, valid);
}
