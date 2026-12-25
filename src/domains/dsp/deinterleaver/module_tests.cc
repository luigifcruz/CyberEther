#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/deinterleaver/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kDabCarriers = 1536;
constexpr U64 kAtsc3PreambleCells = 23756;
constexpr std::array<U32, 8> kAtsc3FirstAddresses = {16383, 16319, 16318, 16062, 14014, 14010, 13994, 5866};
constexpr U32 kAtsc3LastAddress = 8063;
constexpr U64 kAtsc3AddressChecksum = 836341832;
constexpr U64 kChecksumBase = 31;
constexpr U64 kChecksumModulus = 1000000007;
constexpr U64 kAtsc1CodewordBytes = 207;
constexpr U64 kAtsc1Branches = 52;
constexpr U64 kAtsc1BranchUnit = 4;
constexpr U64 kTimeRows = 512;
constexpr U64 kTimeDepthCode = 0;
constexpr U64 kTimeBlockLength = 100;
constexpr U64 kTimeFrameCells = 40000;
constexpr U64 kTimeFrames = 12;
constexpr U64 kTimeStartRow = 137;
constexpr U64 kNoBlockStart = 0x7FFF;
constexpr U64 kBitCodewordBits = 64800;
constexpr U64 kBitInfoBits = 43200;
constexpr U64 kBitGroupBits = 360;
constexpr U64 kBitParitySteps = 60;
constexpr U64 kBitSymbolBits = 8;
constexpr U64 kBitBlockedBits = 63360;
constexpr std::array<U32, 180> kBitGroups = {
    45, 31, 67, 35, 159, 157, 177, 2, 44, 23, 73, 148, 163, 118, 176, 4, 14, 97, 142, 37,
    143, 149, 179, 3, 12, 32, 140, 42, 167, 166, 41, 126, 13, 30, 144, 57, 113, 147, 173, 6,
    52, 24, 39, 64, 80, 112, 104, 174, 11, 151, 71, 109, 162, 79, 171, 127, 46, 92, 38, 132,
    81, 120, 100, 1, 53, 88, 76, 60, 103, 139, 99, 125, 48, 93, 135, 161, 77, 110, 107, 121,
    18, 95, 69, 63, 83, 111, 170, 7, 16, 98, 141, 61, 86, 116, 172, 130, 49, 25, 40, 65,
    87, 108, 101, 5, 21, 89, 75, 43, 82, 146, 105, 128, 17, 29, 106, 34, 160, 155, 175, 124,
    15, 28, 134, 62, 119, 145, 72, 10, 58, 91, 74, 36, 68, 150, 8, 9, 54, 26, 137, 56,
    165, 115, 114, 0, 47, 27, 22, 20, 168, 154, 102, 123, 50, 94, 66, 33, 85, 59, 164, 131,
    51, 90, 70, 138, 84, 117, 178, 122, 19, 96, 156, 55, 78, 158, 169, 129, 133, 152, 136, 153,
};

std::vector<F32> InterleaveBits(const std::vector<F32>& codeword) {
    std::vector<F32> parity(codeword);
    for (U64 bit = 0; bit < kBitGroupBits; ++bit) {
        for (U64 step = 0; step < kBitParitySteps; ++step) {
            parity[kBitInfoBits + kBitGroupBits * step + bit] = codeword[kBitInfoBits + kBitParitySteps * bit + step];
        }
    }

    std::vector<F32> grouped(kBitCodewordBits);
    for (U64 group = 0; group < kBitGroups.size(); ++group) {
        for (U64 bit = 0; bit < kBitGroupBits; ++bit) {
            grouped[group * kBitGroupBits + bit] = parity[kBitGroups[group] * kBitGroupBits + bit];
        }
    }

    std::vector<F32> blocked(grouped);
    const U64 blockBits = kBitSymbolBits * kBitGroupBits;
    for (U64 block = 0; block < kBitBlockedBits / blockBits; ++block) {
        for (U64 column = 0; column < kBitGroupBits; ++column) {
            for (U64 row = 0; row < kBitSymbolBits; ++row) {
                blocked[block * blockBits + column * kBitSymbolBits + row] =
                    grouped[block * blockBits + row * kBitGroupBits + column];
            }
        }
    }

    return blocked;
}

struct TimeFrame {
    std::vector<F32> cells;
    U64 startRow = 0;
    U64 blockStart = 0;
};

std::vector<TimeFrame> InterleaveTime(const U64 rows, const U64 frames) {
    std::vector<TimeFrame> output(frames);
    for (U64 frame = 0; frame < frames; ++frame) {
        const U64 origin = frame * kTimeFrameCells;
        TimeFrame& current = output[frame];
        current.startRow = (kTimeStartRow + origin) % rows;
        current.blockStart = kNoBlockStart;
        current.cells.resize(kTimeFrameCells);
        for (U64 index = 0; index < kTimeFrameCells; ++index) {
            const U64 row = (rows == 1) ? 0 : (current.startRow + index) % rows;
            const I64 source = static_cast<I64>(origin + index) - static_cast<I64>(rows * row);
            current.cells[index] = (source < 0) ? -1.0f : static_cast<F32>(source + 1);
            const I64 local = static_cast<I64>(index) - static_cast<I64>(rows * row);
            if (current.blockStart == kNoBlockStart && local >= 0 && source % static_cast<I64>(kTimeBlockLength) == 0) {
                current.blockStart = index;
            }
        }
    }

    return output;
}

struct TimeRun {
    std::unique_ptr<TestContext> context;
    Tensor input;
};

TimeRun CreateTimeDeinterleaver(const Registry::ModuleRegistration& impl) {
    TimeRun run;
    REQUIRE(run.input.create(DeviceType::CPU, DataType::F32, {kTimeFrameCells}) == Result::SUCCESS);

    Modules::Deinterleaver config;
    config.mode = "atsc3_time";
    config.blockLength = kTimeBlockLength;
    run.context = std::make_unique<TestContext>("deinterleaver", impl.device, impl.runtime, impl.provider);
    run.context->setConfig(config);
    run.context->setInput("buffer", run.input);
    REQUIRE(run.context->start() == Result::SUCCESS);

    return run;
}

U64 FeedTimeFrame(TimeRun& run, const TimeFrame& frame, const U64 interleaving) {
    std::copy(frame.cells.begin(), frame.cells.end(), run.input.data<F32>());
    REQUIRE(run.input.setAttribute("cellCount", kTimeFrameCells) == Result::SUCCESS);
    REQUIRE(run.input.setAttribute("plpTimeInterleaving", interleaving) == Result::SUCCESS);
    REQUIRE(run.input.setAttribute("plpInterleaverDepth", kTimeDepthCode) == Result::SUCCESS);
    REQUIRE(run.input.setAttribute("plpInterleaverStartRow", frame.startRow) == Result::SUCCESS);
    REQUIRE(run.input.setAttribute("plpFecBlockStart", frame.blockStart) == Result::SUCCESS);

    REQUIRE(run.context->compute() == Result::SUCCESS);

    return std::any_cast<U64>(run.context->output("buffer").attribute("packetCount"));
}

void RequireOriginalBlock(const Tensor& output, const U64 row, const std::optional<U64> expectedBlock) {
    const F32 first = output.at<F32>(row, 0);
    REQUIRE(first >= 1.0f);
    const U64 start = static_cast<U64>(first) - 1;
    REQUIRE(start % kTimeBlockLength == 0);
    if (expectedBlock) {
        REQUIRE(start / kTimeBlockLength == *expectedBlock);
    }
    for (U64 cell = 0; cell < kTimeBlockLength; ++cell) {
        REQUIRE(output.at<F32>(row, cell) == static_cast<F32>(start + cell + 1));
    }
}

std::vector<std::vector<U8>> InterleaveAtsc1Packets(const std::vector<std::vector<U8>>& packets) {
    std::array<std::vector<U8>, kAtsc1Branches> branches;
    for (U64 branch = 0; branch < kAtsc1Branches; ++branch) {
        branches[branch].assign(branch * kAtsc1BranchUnit, 0);
    }

    U64 branch = 0;
    std::vector<std::vector<U8>> interleaved(packets.size(), std::vector<U8>(kAtsc1CodewordBytes));
    for (U64 packet = 0; packet < packets.size(); ++packet) {
        for (U64 byte = 0; byte < kAtsc1CodewordBytes; ++byte) {
            auto& delay = branches[branch];
            U8 value = packets[packet][byte];
            if (!delay.empty()) {
                delay.push_back(value);
                value = delay.front();
                delay.erase(delay.begin());
            }
            interleaved[packet][byte] = value;
            branch = (branch + 1) % kAtsc1Branches;
        }
    }

    return interleaved;
}

void RequireDeinterleaverValidationError(const Registry::ModuleRegistration& impl,
                                         const Modules::Deinterleaver& config,
                                         const Tensor& input) {
    TensorMap inputs;
    inputs["buffer"].requested("test", "buffer");
    inputs["buffer"].tensor = input;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("deinterleaver", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("Deinterleaver - DAB Mode I frequency table matches ETSI EN 300 401",
          "[modules][deinterleaver][dab]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("deinterleaver", impl.device, impl.runtime, impl.provider);

            Modules::Deinterleaver config;
            config.mode = "dab_mode1_freq";
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {2, kDabCarriers}) == Result::SUCCESS);
            for (U64 symbol = 0; symbol < 2; ++symbol) {
                for (U64 carrier = 0; carrier < kDabCarriers; ++carrier) {
                    input.at<CF32>(symbol, carrier) = CF32(static_cast<F32>(carrier), static_cast<F32>(symbol));
                }
            }
            ctx.setInput("buffer", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("buffer");
            REQUIRE(output.shape() == Shape{2, kDabCarriers});
            REQUIRE(output.at<CF32>(0, 0).real() == 255.0f);
            REQUIRE(output.at<CF32>(0, 1).real() == 754.0f);
            REQUIRE(output.at<CF32>(0, 2).real() == 1096.0f);
            REQUIRE(output.at<CF32>(0, 3).real() == 1459.0f);
            REQUIRE(output.at<CF32>(1, 0).real() == 255.0f);
            REQUIRE(output.at<CF32>(1, 0).imag() == 1.0f);
        }
    }
}

TEST_CASE("Deinterleaver - DAB permutation visits every carrier once in an offset view",
          "[modules][deinterleaver][dab]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("deinterleaver", impl.device, impl.runtime, impl.provider);

            Modules::Deinterleaver config;
            config.mode = "dab_mode1_freq";
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::F32, {2, kDabCarriers}) == Result::SUCCESS);
            for (U64 carrier = 0; carrier < kDabCarriers; ++carrier) {
                input.at<F32>(0, carrier) = 0.0f;
                input.at<F32>(1, carrier) = static_cast<F32>(carrier);
            }
            REQUIRE(input.slice({Token(1), Token()}) == Result::SUCCESS);
            REQUIRE(input.offset() == kDabCarriers);
            ctx.setInput("buffer", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("buffer");
            std::vector<bool> seen(kDabCarriers, false);
            for (U64 carrier = 0; carrier < kDabCarriers; ++carrier) {
                const U64 source = static_cast<U64>(output.at<F32>(carrier));
                REQUIRE(source < kDabCarriers);
                REQUIRE_FALSE(seen[source]);
                seen[source] = true;
            }
        }
    }
}

TEST_CASE("Deinterleaver - Passthrough keeps order and attributes",
          "[modules][deinterleaver][passthrough]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("deinterleaver", impl.device, impl.runtime, impl.provider);

            Modules::Deinterleaver config;
            config.mode = "passthrough";
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::F32, {3, 16}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleRate", F32{2.0e6f}) == Result::SUCCESS);
            for (U64 row = 0; row < 3; ++row) {
                for (U64 column = 0; column < 16; ++column) {
                    input.at<F32>(row, column) = static_cast<F32>(row * 16 + column);
                }
            }
            ctx.setInput("buffer", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("buffer");
            REQUIRE(output.shape() == Shape{3, 16});
            REQUIRE(std::any_cast<F32>(output.attribute("sampleRate")) == 2.0e6f);
            for (U64 row = 0; row < 3; ++row) {
                for (U64 column = 0; column < 16; ++column) {
                    REQUIRE(output.at<F32>(row, column) == static_cast<F32>(row * 16 + column));
                }
            }
        }
    }
}

TEST_CASE("Deinterleaver - Validation rejects invalid modes, ranks and lengths",
          "[modules][deinterleaver][validation]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor dabRow;
            REQUIRE(dabRow.create(DeviceType::CPU, DataType::CF32, {kDabCarriers}) == Result::SUCCESS);

            Modules::Deinterleaver invalidMode;
            invalidMode.mode = "dab_mode2_freq";
            RequireDeinterleaverValidationError(impl, invalidMode, dabRow);

            Modules::Deinterleaver dabConfig;
            Tensor shortRow;
            REQUIRE(shortRow.create(DeviceType::CPU, DataType::CF32, {1024}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, dabConfig, shortRow);

            Tensor rankThree;
            REQUIRE(rankThree.create(DeviceType::CPU, DataType::CF32, {2, 2, kDabCarriers}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, dabConfig, rankThree);

            Tensor wrongType;
            REQUIRE(wrongType.create(DeviceType::CPU, DataType::U8, {kDabCarriers}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, dabConfig, wrongType);

            Modules::Deinterleaver invalidInverse;
            invalidInverse.mode = "atsc3_time";
            invalidInverse.inverse = true;
            Tensor timeInput;
            REQUIRE(timeInput.create(DeviceType::CPU, DataType::F32, {kTimeFrameCells}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, invalidInverse, timeInput);
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 1 byte mode restores packet order across buffers",
          "[modules][deinterleaver][atsc1]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver", DeviceType::CPU);
    REQUIRE(!implementations.empty());

    constexpr U64 kRows = 60;
    std::mt19937 generator(5);
    std::vector<std::vector<U8>> packets(2 * kRows, std::vector<U8>(kAtsc1CodewordBytes));
    for (auto& packet : packets) {
        for (U8& byte : packet) {
            byte = static_cast<U8>(generator());
        }
    }
    const auto interleaved = InterleaveAtsc1Packets(packets);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor rows;
            REQUIRE(rows.create(DeviceType::CPU, DataType::U8, {kRows, kAtsc1CodewordBytes}) == Result::SUCCESS);

            TensorMap inputs;
            inputs["buffer"].requested("test", "buffer");
            inputs["buffer"].tensor = rows;

            Modules::Deinterleaver config;
            config.mode = "atsc1_byte";

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("deinterleaver", impl.device, impl.runtime,
                                          impl.provider, module) == Result::SUCCESS);
            REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);

            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
            const Tensor& output = module->outputs().at("buffer").tensor;

            U64 nextPacket = 0;
            for (U64 tick = 0; tick < 2; ++tick) {
                for (U64 row = 0; row < kRows; ++row) {
                    const auto& source = interleaved[tick * kRows + row];
                    std::copy(source.begin(), source.end(), rows.data<U8>() + row * kAtsc1CodewordBytes);
                }
                REQUIRE(rows.setAttribute("packetCount", kRows) == Result::SUCCESS);
                REQUIRE(rows.setAttribute("firstFieldPacket", tick == 0 ? I64{0} : I64{-1}) == Result::SUCCESS);

                std::unordered_set<std::string> skippedModules;
                std::unordered_set<std::string> stalledModules;
                std::unordered_set<std::string> failedModules;
                REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);

                const U64 packetCount = std::any_cast<U64>(output.attribute("packetCount"));
                REQUIRE(packetCount == (tick == 0 ? kRows - kAtsc1Branches : kRows));
                REQUIRE(std::any_cast<I64>(output.attribute("firstFieldPacket")) == (tick == 0 ? 0 : -1));
                for (U64 row = 0; row < packetCount; ++row) {
                    for (U64 byte = 0; byte < kAtsc1CodewordBytes; ++byte) {
                        REQUIRE(output.at<U8>(row, byte) == packets[nextPacket][byte]);
                    }
                    ++nextPacket;
                }
            }

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 1 byte mode validates rows and devices",
          "[modules][deinterleaver][atsc1][validation]") {
    Modules::Deinterleaver config;
    config.mode = "atsc1_byte";

    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor narrow;
            REQUIRE(narrow.create(DeviceType::CPU, DataType::U8, {4, kAtsc1CodewordBytes - 1}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, config, narrow);

            Tensor flat;
            REQUIRE(flat.create(DeviceType::CPU, DataType::U8, {kAtsc1CodewordBytes}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, config, flat);

            Modules::Deinterleaver bitConfig;
            bitConfig.mode = "atsc3_bit_64k_10_15_256qam";
            Tensor shortBits;
            REQUIRE(shortBits.create(DeviceType::CPU, DataType::F32, {kBitCodewordBits - 1}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, bitConfig, shortBits);

            Modules::Deinterleaver timeConfig;
            timeConfig.mode = "atsc3_time";
            Tensor timeRows;
            REQUIRE(timeRows.create(DeviceType::CPU, DataType::F32, {4, 1000}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, timeConfig, timeRows);

            Modules::Deinterleaver emptyBlocks = timeConfig;
            emptyBlocks.blockLength = 0;
            Tensor timeCells;
            REQUIRE(timeCells.create(DeviceType::CPU, DataType::F32, {1000}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, emptyBlocks, timeCells);

            Modules::Deinterleaver frequencyConfig;
            frequencyConfig.mode = "atsc3_frequency_32k";
            Tensor wideRow;
            REQUIRE(wideRow.create(DeviceType::CPU, DataType::CF32, {32769}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, frequencyConfig, wideRow);

            frequencyConfig.mode = "atsc3_frequency_16k";
            Tensor wideRow16k;
            REQUIRE(wideRow16k.create(DeviceType::CPU, DataType::CF32, {16385}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, frequencyConfig, wideRow16k);

            frequencyConfig.mode = "atsc3_frequency_8k";
            Tensor wideRow8k;
            REQUIRE(wideRow8k.create(DeviceType::CPU, DataType::CF32, {8193}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, frequencyConfig, wideRow8k);

            Tensor floats;
            REQUIRE(floats.create(DeviceType::CPU, DataType::F32, {4, kAtsc1CodewordBytes}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, config, floats);

            if (impl.device != DeviceType::CPU) {
                Tensor rows;
                REQUIRE(rows.create(DeviceType::CPU, DataType::U8, {4, kAtsc1CodewordBytes}) == Result::SUCCESS);
                RequireDeinterleaverValidationError(impl, config, rows);
            }
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 32K frequency table matches the reference addresses",
          "[modules][deinterleaver][atsc3]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver");
    REQUIRE(!implementations.empty());

    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::F32, {kAtsc3PreambleCells}) == Result::SUCCESS);
    for (U64 index = 0; index < kAtsc3PreambleCells; ++index) {
        input.at<F32>(index) = static_cast<F32>(index);
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("deinterleaver", impl.device, impl.runtime, impl.provider);

            Modules::Deinterleaver config;
            config.mode = "atsc3_frequency_32k";
            ctx.setConfig(config);
            ctx.setInput("buffer", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("buffer");
            for (U64 index = 0; index < kAtsc3FirstAddresses.size(); ++index) {
                REQUIRE(output.at<F32>(index) == static_cast<F32>(kAtsc3FirstAddresses[index]));
            }
            REQUIRE(output.at<F32>(kAtsc3PreambleCells - 1) == static_cast<F32>(kAtsc3LastAddress));

            std::vector<bool> seen(kAtsc3PreambleCells, false);
            U64 checksum = 0;
            for (U64 index = 0; index < kAtsc3PreambleCells; ++index) {
                const U64 address = static_cast<U64>(output.at<F32>(index));
                REQUIRE(address < kAtsc3PreambleCells);
                REQUIRE(!seen[address]);
                seen[address] = true;
                checksum = (checksum * kChecksumBase + address) % kChecksumModulus;
            }
            REQUIRE(checksum == kAtsc3AddressChecksum);
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 8K and 16K frequency tables match the reference addresses",
          "[modules][deinterleaver][atsc3]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver");
    REQUIRE(!implementations.empty());

    struct FrequencyCase {
        const char* mode;
        U64 cells;
        std::array<U32, 8> firstAddresses;
        U32 lastAddress;
        U64 checksum;
    };
    constexpr std::array<FrequencyCase, 2> kCases = {{
        {"atsc3_frequency_8k", 6097, {1455, 1176, 1453, 5786, 3593, 4774, 1451, 449}, 5142, 12342089},
        {"atsc3_frequency_16k", 12193, {9812, 1301, 10959, 11457, 7406, 3754, 10950, 9680}, 1794, 589646857},
    }};

    for (const auto& entry : kCases) {
        Tensor input;
        REQUIRE(input.create(DeviceType::CPU, DataType::F32, {entry.cells}) == Result::SUCCESS);
        for (U64 index = 0; index < entry.cells; ++index) {
            input.at<F32>(index) = static_cast<F32>(index);
        }

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION(entry.mode << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("deinterleaver", impl.device, impl.runtime, impl.provider);

                Modules::Deinterleaver config;
                config.mode = entry.mode;
                ctx.setConfig(config);
                ctx.setInput("buffer", input);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& output = ctx.output("buffer");
                REQUIRE(output.shape() == Shape{entry.cells});
                for (U64 index = 0; index < entry.firstAddresses.size(); ++index) {
                    REQUIRE(output.at<F32>(index) == static_cast<F32>(entry.firstAddresses[index]));
                }
                REQUIRE(output.at<F32>(entry.cells - 1) == static_cast<F32>(entry.lastAddress));

                std::vector<bool> seen(entry.cells, false);
                U64 checksum = 0;
                for (U64 index = 0; index < entry.cells; ++index) {
                    const U64 address = static_cast<U64>(output.at<F32>(index));
                    REQUIRE(address < entry.cells);
                    REQUIRE(!seen[address]);
                    seen[address] = true;
                    checksum = (checksum * kChecksumBase + address) % kChecksumModulus;
                }
                REQUIRE(checksum == entry.checksum);
            }
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 frequency modes follow the symbol layout",
          "[modules][deinterleaver][atsc3][symbols]") {
    struct SymbolCase {
        const char* mode;
        U64 boundaryCells;
        U64 symbolCells;
        U64 nullCells;
        U32 first;
        U32 second;
        U32 last;
        U64 checksum;
        U64 firstSymbol;
    };
    constexpr U64 kDistantPeriods = U64{1} << 40;
    constexpr std::array<SymbolCase, 4> kCases = {{
        {"atsc3_frequency_8k", 5000, 6000, 64, 4743, 1084, 23700, 188681732, 1},
        {"atsc3_frequency_16k", 10000, 12000, 129, 3056, 9431, 46077, 9422043, 1},
        {"atsc3_frequency_32k", 20000, 26000, 1106, 14923, 1844, 102674, 132451447, 1},
        {"atsc3_frequency_8k", 5000, 6000, 64, 4743, 1084, 23700, 188681732, 1 + 2 * 8191 * kDistantPeriods},
    }};

    for (const auto& entry : kCases) {
        const U64 inputCells = 2 * entry.boundaryCells + 3 * entry.symbolCells;
        Tensor input;
        REQUIRE(input.create(DeviceType::CPU, DataType::F32, {inputCells}) == Result::SUCCESS);
        for (U64 index = 0; index < inputCells; ++index) {
            input.at<F32>(index) = static_cast<F32>(index);
        }

        for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
            DYNAMIC_SECTION(entry.mode << " Symbol: " << entry.firstSymbol
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("deinterleaver", impl.device, impl.runtime, impl.provider);

                Modules::Deinterleaver config;
                config.mode = entry.mode;
                config.firstSymbol = entry.firstSymbol;
                config.symbolCells = {entry.boundaryCells, entry.symbolCells, entry.symbolCells, entry.symbolCells,
                                      entry.boundaryCells};
                config.symbolNullCells = {entry.nullCells, 0, 0, 0, entry.nullCells};
                ctx.setConfig(config);
                ctx.setInput("buffer", input);
                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& output = ctx.output("buffer");
                REQUIRE(output.shape() == Shape{inputCells - 2 * entry.nullCells});
                REQUIRE(output.at<F32>(0) == static_cast<F32>(entry.first));
                REQUIRE(output.at<F32>(1) == static_cast<F32>(entry.second));
                REQUIRE(output.at<F32>(output.size() - 1) == static_cast<F32>(entry.last));
                U64 checksum = 0;
                for (U64 index = 0; index < output.size(); ++index) {
                    checksum = (checksum * kChecksumBase + static_cast<U64>(output.at<F32>(index))) % kChecksumModulus;
                }
                REQUIRE(checksum == entry.checksum);
            }
        }
    }
}

TEST_CASE("Deinterleaver - Symbol layouts are validated", "[modules][deinterleaver][atsc3][symbols][validation]") {
    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::F32, {200}) == Result::SUCCESS);

    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::Deinterleaver valid;
            valid.mode = "atsc3_frequency_8k";
            valid.symbolCells = {100, 100};

            Modules::Deinterleaver wrongMode = valid;
            wrongMode.mode = "dab_mode1_freq";
            RequireDeinterleaverValidationError(impl, wrongMode, input);

            Modules::Deinterleaver inverted = valid;
            inverted.inverse = true;
            RequireDeinterleaverValidationError(impl, inverted, input);

            Modules::Deinterleaver wideSymbol = valid;
            wideSymbol.symbolCells = {8193};
            RequireDeinterleaverValidationError(impl, wideSymbol, input);

            Modules::Deinterleaver shortFrame = valid;
            shortFrame.symbolCells = {100, 99};
            RequireDeinterleaverValidationError(impl, shortFrame, input);

            Modules::Deinterleaver allNull = valid;
            allNull.symbolNullCells = {100, 0};
            RequireDeinterleaverValidationError(impl, allNull, input);

            Modules::Deinterleaver missingNull = valid;
            missingNull.symbolNullCells = {1};
            RequireDeinterleaverValidationError(impl, missingNull, input);

            Modules::Deinterleaver distantSymbol = valid;
            distantSymbol.firstSymbol = std::numeric_limits<U64>::max();
            RequireDeinterleaverValidationError(impl, distantSymbol, input);

            Modules::Deinterleaver nullOnly = valid;
            nullOnly.symbolCells.clear();
            nullOnly.symbolNullCells = {1};
            RequireDeinterleaverValidationError(impl, nullOnly, input);
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 time mode restores whole FEC blocks across frames",
          "[modules][deinterleaver][atsc3][time]") {
    const auto frames = InterleaveTime(kTimeRows, kTimeFrames);
    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TimeRun run = CreateTimeDeinterleaver(impl);

            std::optional<U64> nextBlock;
            U64 emitted = 0;
            for (const auto& frame : frames) {
                const U64 blocks = FeedTimeFrame(run, frame, 1);
                const Tensor& output = run.context->output("buffer");
                REQUIRE(output.shape() == Shape{kTimeFrameCells / kTimeBlockLength + 2, kTimeBlockLength});
                for (U64 row = 0; row < blocks; ++row) {
                    RequireOriginalBlock(output, row, nextBlock);
                    nextBlock = static_cast<U64>(output.at<F32>(row, 0)) / kTimeBlockLength + 1;
                    ++emitted;
                }
            }

            const U64 delayedCells = kTimeRows * (kTimeRows - 1);
            REQUIRE(emitted + 2 >= (kTimeFrames * kTimeFrameCells - delayedCells) / kTimeBlockLength);
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 time mode reports the enhanced layer block start",
          "[modules][deinterleaver][atsc3][time]") {
    const auto frames = InterleaveTime(kTimeRows, kTimeFrames);
    const auto enhancedStart = [](const TimeRun& run) {
        return std::any_cast<I64>(run.context->output("buffer").attribute("enhancedBlockStart"));
    };

    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TimeRun run = CreateTimeDeinterleaver(impl);
            FeedTimeFrame(run, frames[0], 1);
            REQUIRE(enhancedStart(run) == -1);

            TimeRun layered = CreateTimeDeinterleaver(impl);
            REQUIRE(layered.input.setAttribute("plpLayer", U64{1}) == Result::SUCCESS);
            for (U64 frame = 0; frame < 2; ++frame) {
                const U64 origin = frame * kTimeFrameCells;
                const U64 firstRowCell = (kTimeRows - frames[frame].startRow) % kTimeRows;
                TimeFrame enhanced = frames[frame];
                enhanced.blockStart = firstRowCell + kTimeRows;
                REQUIRE(layered.input.setAttribute("corePlpFecBlockStart", frames[frame].blockStart) ==
                        Result::SUCCESS);
                FeedTimeFrame(layered, enhanced, 1);
                REQUIRE(enhancedStart(layered) == static_cast<I64>(origin + firstRowCell + kTimeRows));
            }

            TimeFrame unsignaled = frames[2];
            unsignaled.blockStart = kTimeRows - 1 - unsignaled.startRow;
            REQUIRE(layered.input.setAttribute("corePlpFecBlockStart", frames[2].blockStart) == Result::SUCCESS);
            FeedTimeFrame(layered, unsignaled, 1);
            REQUIRE(enhancedStart(layered) == -1);
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 time mode starts over when the injection level changes",
          "[modules][deinterleaver][atsc3][time]") {
    constexpr U64 kSteadyFrames = 8;
    const auto frames = InterleaveTime(kTimeRows, kTimeFrames);
    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TimeRun run = CreateTimeDeinterleaver(impl);
            REQUIRE(run.input.setAttribute("plpLayer", U64{1}) == Result::SUCCESS);
            REQUIRE(run.input.setAttribute("plpLdmInjectionLevel", U64{21}) == Result::SUCCESS);
            const auto feed = [&](const U64 frame) {
                REQUIRE(run.input.setAttribute("corePlpFecBlockStart", frames[frame].blockStart) == Result::SUCCESS);
                return FeedTimeFrame(run, frames[frame], 1);
            };

            U64 steadyBlocks = 0;
            for (U64 frame = 0; frame < kSteadyFrames; ++frame) {
                steadyBlocks = feed(frame);
            }
            REQUIRE(steadyBlocks > 0);
            const auto restartCount = [&run]() {
                return std::any_cast<U64>(run.context->output("buffer").attribute("restartCount"));
            };
            const U64 steadyRestarts = restartCount();

            REQUIRE(run.input.setAttribute("plpLdmInjectionLevel", U64{11}) == Result::SUCCESS);
            REQUIRE(feed(kSteadyFrames) == 0);
            REQUIRE(restartCount() > steadyRestarts);
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 time mode starts over when its source is interrupted",
          "[modules][deinterleaver][atsc3][time]") {
    constexpr U64 kSteadyFrames = 8;
    const auto frames = InterleaveTime(kTimeRows, kTimeFrames);
    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        for (const std::string attribute : {"plpId", "restartCount", "cellCount"}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Attribute: " << attribute) {
                TimeRun run = CreateTimeDeinterleaver(impl);
                REQUIRE(run.input.setAttribute("plpId", U64{1}) == Result::SUCCESS);
                REQUIRE(run.input.setAttribute("restartCount", U64{0}) == Result::SUCCESS);
                U64 steadyBlocks = 0;
                for (U64 frame = 0; frame < kSteadyFrames; ++frame) {
                    steadyBlocks = FeedTimeFrame(run, frames[frame], 1);
                }
                REQUIRE(steadyBlocks > 0);

                if (attribute == "cellCount") {
                    REQUIRE(run.input.setAttribute("cellCount", U64{0}) == Result::SUCCESS);
                    REQUIRE(run.context->compute() == Result::SUCCESS);
                } else {
                    REQUIRE(run.input.setAttribute(attribute, U64{7}) == Result::SUCCESS);
                }
                REQUIRE(FeedTimeFrame(run, frames[kSteadyFrames], 1) == 0);
            }
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 time mode ignores block starts outside the signaled range",
          "[modules][deinterleaver][atsc3][time]") {
    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        for (const U64 interleaving : {U64{0}, U64{1}}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Interleaving: " << interleaving) {
                TimeRun run = CreateTimeDeinterleaver(impl);
                TimeFrame frame;
                frame.cells.assign(kTimeFrameCells, 9.0f);
                frame.startRow = 0;
                frame.blockStart = std::numeric_limits<U64>::max();
                REQUIRE(FeedTimeFrame(run, frame, interleaving) == 0);
                REQUIRE(std::any_cast<U64>(run.context->output("buffer").attribute("blockOrigin")) == 0);
            }
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 time mode without interleaving cuts blocks at the signaled start",
          "[modules][deinterleaver][atsc3][time]") {
    const auto frames = InterleaveTime(1, 3);
    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TimeRun run = CreateTimeDeinterleaver(impl);

            std::optional<U64> nextBlock = 0;
            for (const auto& frame : frames) {
                const U64 blocks = FeedTimeFrame(run, frame, 0);
                REQUIRE(blocks == kTimeFrameCells / kTimeBlockLength);
                for (U64 row = 0; row < blocks; ++row) {
                    RequireOriginalBlock(run.context->output("buffer"), row, nextBlock);
                    nextBlock = *nextBlock + 1;
                }
            }
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 time mode restarts cleanly after a missing frame",
          "[modules][deinterleaver][atsc3][time]") {
    const auto frames = InterleaveTime(kTimeRows, kTimeFrames);
    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TimeRun run = CreateTimeDeinterleaver(impl);

            U64 emitted = 0;
            for (U64 frame = 0; frame < frames.size(); ++frame) {
                if (frame == 3) {
                    continue;
                }
                const U64 blocks = FeedTimeFrame(run, frames[frame], 1);
                for (U64 row = 0; row < blocks; ++row) {
                    RequireOriginalBlock(run.context->output("buffer"), row, std::nullopt);
                    ++emitted;
                }
            }
            REQUIRE(emitted > 0);
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 64K 10/15 256-QAM bits undo the A/322 bit interleaver",
          "[modules][deinterleaver][atsc3][bits]") {
    std::vector<F32> codeword(kBitCodewordBits);
    for (U64 index = 0; index < kBitCodewordBits; ++index) {
        codeword[index] = static_cast<F32>(index);
    }
    const std::vector<F32> interleaved = InterleaveBits(codeword);

    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::F32, {2, kBitCodewordBits}) == Result::SUCCESS);
    std::copy(interleaved.begin(), interleaved.end(), input.data<F32>());
    std::copy(interleaved.begin(), interleaved.end(), input.data<F32>() + kBitCodewordBits);

    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("deinterleaver", impl.device, impl.runtime, impl.provider);

            Modules::Deinterleaver config;
            config.mode = "atsc3_bit_64k_10_15_256qam";
            ctx.setConfig(config);
            ctx.setInput("buffer", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("buffer");
            REQUIRE(output.shape() == Shape{2, kBitCodewordBits});
            for (U64 row = 0; row < 2; ++row) {
                for (U64 index = 0; index < kBitCodewordBits; ++index) {
                    REQUIRE(output.at<F32>(row, index) == static_cast<F32>(index));
                }
            }
        }
    }
}

TEST_CASE("Deinterleaver - DAB time mode returns each logical frame fifteen CIFs later",
          "[modules][deinterleaver][dab]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver", DeviceType::CPU);
    REQUIRE(!implementations.empty());

    constexpr U64 kCifBits = 55296;
    constexpr U64 kCifsPerFrame = 4;
    constexpr U64 kFrames = 8;
    constexpr U64 kLatency = 15;
    constexpr std::array<U64, 16> kDelays = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};

    const U64 cifCount = kFrames * kCifsPerFrame;
    std::mt19937 generator(9);
    std::uniform_real_distribution<F32> softBit(-1.0f, 1.0f);
    std::vector<std::vector<F32>> logical(cifCount, std::vector<F32>(kCifBits));
    for (auto& frame : logical) {
        for (F32& bit : frame) {
            bit = softBit(generator);
        }
    }
    std::vector<std::vector<F32>> sent(cifCount, std::vector<F32>(kCifBits, 0.0f));
    for (U64 cif = 0; cif < cifCount; ++cif) {
        for (U64 bit = 0; bit < kCifBits; ++bit) {
            const U64 delay = kDelays[bit % kDelays.size()];
            if (cif >= delay) {
                sent[cif][bit] = logical[cif - delay][bit];
            }
        }
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor cifs;
            REQUIRE(cifs.create(DeviceType::CPU, DataType::F32, {kCifsPerFrame, kCifBits}) == Result::SUCCESS);

            TensorMap inputs;
            inputs["buffer"].requested("test", "buffer");
            inputs["buffer"].tensor = cifs;

            Modules::Deinterleaver config;
            config.mode = "dab_time";

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("deinterleaver", impl.device, impl.runtime,
                                          impl.provider, module) == Result::SUCCESS);
            REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);

            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
            const Tensor& output = module->outputs().at("buffer").tensor;
            REQUIRE(output.shape() == Shape{kCifsPerFrame, kCifBits});

            U64 nextFrame = 0;
            for (U64 frame = 0; frame < kFrames; ++frame) {
                for (U64 row = 0; row < kCifsPerFrame; ++row) {
                    const auto& source = sent[frame * kCifsPerFrame + row];
                    std::copy(source.begin(), source.end(), cifs.data<F32>() + row * kCifBits);
                }

                std::unordered_set<std::string> skippedModules;
                std::unordered_set<std::string> stalledModules;
                std::unordered_set<std::string> failedModules;
                REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);

                const U64 seen = (frame + 1) * kCifsPerFrame;
                const U64 expected = (seen > kLatency) ? std::min(kCifsPerFrame, seen - kLatency) : 0;
                const U64 packetCount = std::any_cast<U64>(output.attribute("packetCount"));
                REQUIRE(packetCount == expected);
                for (U64 row = 0; row < packetCount; ++row) {
                    INFO("Logical frame " << nextFrame);
                    for (U64 bit = 0; bit < kCifBits; ++bit) {
                        if (output.at<F32>(row, bit) != logical[nextFrame][bit]) {
                            FAIL("Bit " << bit << " differs.");
                        }
                    }
                    ++nextFrame;
                }
            }
            REQUIRE(nextFrame == cifCount - kLatency);

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Deinterleaver - DAB time mode validates rows and devices", "[modules][deinterleaver][dab][validation]") {
    Modules::Deinterleaver config;
    config.mode = "dab_time";

    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor narrow;
            REQUIRE(narrow.create(DeviceType::CPU, DataType::F32, {4, 55295}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, config, narrow);

            Tensor flat;
            REQUIRE(flat.create(DeviceType::CPU, DataType::F32, {55296}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, config, flat);

            Tensor complexRows;
            REQUIRE(complexRows.create(DeviceType::CPU, DataType::CF32, {4, 55296}) == Result::SUCCESS);
            RequireDeinterleaverValidationError(impl, config, complexRows);

            if (impl.device != DeviceType::CPU) {
                Tensor rows;
                REQUIRE(rows.create(DeviceType::CPU, DataType::F32, {4, 55296}) == Result::SUCCESS);
                RequireDeinterleaverValidationError(impl, config, rows);
            }
        }
    }
}

TEST_CASE("Deinterleaver - ATSC 3 64K bit modes match the reference permutations",
          "[modules][deinterleaver][atsc3][bits]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver");
    REQUIRE(!implementations.empty());

    struct BitModeExpectation {
        const char* mode;
        U64 parityStart;
        U64 first;
        U64 parity;
        U64 last;
        U64 checksum;
    };
    constexpr std::array<BitModeExpectation, 14> kModes = {{
        {"atsc3_bit_64k_4_15_qpsk", 17280, 44640, 42481, 56878, 349878266},
        {"atsc3_bit_64k_6_15_64qam", 25920, 36723, 10802, 15119, 881815530},
        {"atsc3_bit_64k_10_15_qpsk", 43200, 0, 43200, 64799, 706379981},
        {"atsc3_bit_64k_10_15_16qam", 43200, 38881, 40322, 57598, 503942805},
        {"atsc3_bit_64k_10_15_64qam", 43200, 62644, 38883, 58319, 403628739},
        {"atsc3_bit_64k_2_15_256qam", 8640, 63360, 5762, 8637, 951416385},
        {"atsc3_bit_64k_3_15_256qam", 12960, 2, 31685, 40312, 551523382},
        {"atsc3_bit_64k_4_15_256qam", 17280, 2882, 23046, 46073, 470106065},
        {"atsc3_bit_64k_5_15_256qam", 21600, 8646, 14400, 17279, 329410666},
        {"atsc3_bit_64k_6_15_256qam", 25920, 2881, 60486, 64799, 329924768},
        {"atsc3_bit_64k_7_15_256qam", 30240, 2, 11520, 17277, 757095420},
        {"atsc3_bit_64k_8_15_256qam", 34560, 46080, 4, 48958, 391142287},
        {"atsc3_bit_64k_9_15_256qam", 38880, 14401, 28804, 64799, 774061992},
        {"atsc3_bit_64k_11_15_256qam", 47520, 40327, 28804, 54718, 497148136},
    }};

    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::F32, {kBitCodewordBits}) == Result::SUCCESS);
    for (U64 index = 0; index < kBitCodewordBits; ++index) {
        input.at<F32>(index) = static_cast<F32>(index);
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (const auto& expected : kModes) {
                INFO(expected.mode);
                TestContext ctx("deinterleaver", impl.device, impl.runtime, impl.provider);

                Modules::Deinterleaver config;
                config.mode = expected.mode;
                ctx.setConfig(config);
                ctx.setInput("buffer", input);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& output = ctx.output("buffer");
                REQUIRE(output.shape() == Shape{kBitCodewordBits});
                REQUIRE(output.at<F32>(0) == static_cast<F32>(expected.first));
                REQUIRE(output.at<F32>(expected.parityStart) == static_cast<F32>(expected.parity));
                REQUIRE(output.at<F32>(kBitCodewordBits - 1) == static_cast<F32>(expected.last));

                std::vector<bool> seen(kBitCodewordBits, false);
                U64 checksum = 0;
                for (U64 index = 0; index < kBitCodewordBits; ++index) {
                    const U64 address = static_cast<U64>(output.at<F32>(index));
                    REQUIRE(address < kBitCodewordBits);
                    REQUIRE(!seen[address]);
                    seen[address] = true;
                    checksum = (checksum * kChecksumBase + address) % kChecksumModulus;
                }
                REQUIRE(checksum == expected.checksum);
            }
        }
    }
}

TEST_CASE("Deinterleaver - Bit modes cover inputs above one Vulkan dispatch",
          "[modules][deinterleaver][atsc3][bits]") {
    constexpr U64 kRowCount = 260;
    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::U8, {kRowCount, kBitCodewordBits}) == Result::SUCCESS);
    for (U64 index = 0; index < input.size(); ++index) {
        input.data<U8>()[index] = static_cast<U8>((index * 31 + index / kBitCodewordBits) & 0xFF);
    }

    Modules::Deinterleaver config;
    config.mode = "atsc3_bit_64k_10_15_256qam";
    TestContext referenceCtx("deinterleaver", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    referenceCtx.setConfig(config);
    referenceCtx.setInput("buffer", input);
    REQUIRE(referenceCtx.run() == Result::SUCCESS);
    const Tensor reference = referenceCtx.output("buffer").clone();

    for (const auto& impl : Registry::ListAvailableModules("deinterleaver")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("deinterleaver", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("buffer", input);
            REQUIRE(ctx.run() == Result::SUCCESS);
            const U8* values = ctx.output("buffer").data<U8>();
            REQUIRE(std::equal(values, values + reference.size(), reference.data<U8>()));
        }
    }
}

TEST_CASE("Deinterleaver - Inverse bit mode and U8 inputs round-trip ATSC 3 bit permutations",
          "[modules][deinterleaver][atsc3][bits][inverse]") {
    auto implementations = Registry::ListAvailableModules("deinterleaver");
    REQUIRE(!implementations.empty());

    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::U8, {2, kBitCodewordBits}) == Result::SUCCESS);
    for (U64 row = 0; row < 2; ++row) {
        for (U64 index = 0; index < kBitCodewordBits; ++index) {
            input.at<U8>(row, index) = static_cast<U8>((index * 13 + row * 7) & 1u);
        }
    }

    for (const auto* mode : {"atsc3_bit_64k_4_15_qpsk", "atsc3_bit_64k_6_15_64qam"}) {
        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Mode: " << mode
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext forward("deinterleaver", impl.device, impl.runtime, impl.provider);
                Modules::Deinterleaver forwardConfig;
                forwardConfig.mode = mode;
                forwardConfig.inverse = true;
                forward.setConfig(forwardConfig);
                forward.setInput("buffer", input);
                REQUIRE(forward.run() == Result::SUCCESS);

                Tensor interleaved = forward.output("buffer").clone();
                REQUIRE(interleaved.shape() == Shape{2, kBitCodewordBits});
                REQUIRE(interleaved.dtype() == DataType::U8);

                TestContext backward("deinterleaver", impl.device, impl.runtime, impl.provider);
                Modules::Deinterleaver backwardConfig;
                backwardConfig.mode = mode;
                backward.setConfig(backwardConfig);
                backward.setInput("buffer", interleaved);
                REQUIRE(backward.run() == Result::SUCCESS);

                const Tensor& restored = backward.output("buffer");
                REQUIRE(restored.shape() == Shape{2, kBitCodewordBits});
                REQUIRE(restored.dtype() == DataType::U8);
                for (U64 row = 0; row < 2; ++row) {
                    for (U64 index = 0; index < kBitCodewordBits; ++index) {
                        REQUIRE(restored.at<U8>(row, index) == input.at<U8>(row, index));
                    }
                }
            }
        }
    }
}
