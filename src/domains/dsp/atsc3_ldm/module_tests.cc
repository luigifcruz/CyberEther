#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/memory/attributes.hh"
#include "jetstream/domains/dsp/atsc3_ldm/module.hh"

using namespace Jetstream;
using Catch::Matchers::WithinAbs;

namespace {

constexpr U64 kCoreBlockCells = 12;
constexpr U64 kEnhancedBlockCells = 4;
constexpr U64 kCoreRows = 2;
constexpr U64 kInjectionLevelSixDb = 11;
constexpr U64 kInjectionLevelHalfDb = 5;
constexpr F32 kTolerance = 1e-4f;

constexpr std::array<CF32, 4> kQpskPoints = {{
    {1.0f / std::numbers::sqrt2_v<F32>, 1.0f / std::numbers::sqrt2_v<F32>},
    {-1.0f / std::numbers::sqrt2_v<F32>, 1.0f / std::numbers::sqrt2_v<F32>},
    {1.0f / std::numbers::sqrt2_v<F32>, -1.0f / std::numbers::sqrt2_v<F32>},
    {-1.0f / std::numbers::sqrt2_v<F32>, -1.0f / std::numbers::sqrt2_v<F32>},
}};

constexpr std::array<CF32, 4> kNuc16Quadrant = {{
    {0.4487f, 1.1657f},
    {1.2080f, 0.5377f},
    {0.2213f, 0.4416f},
    {0.6186f, 0.2544f},
}};

void InjectionFactors(const U64 level, F32& alpha, F32& beta) {
    const F64 injectionDb = (level < 10) ? 0.5 * static_cast<F64>(level) : static_cast<F64>(level - 5);
    const F64 alphaValue = std::pow(10.0, -injectionDb / 20.0);
    alpha = static_cast<F32>(alphaValue);
    beta = static_cast<F32>(1.0 / std::sqrt(1.0 + alphaValue * alphaValue));
}

CF32 MapNuc16Point(const U64 symbol) {
    const CF32 quadrant = kNuc16Quadrant[symbol & 3u];
    const F32 realSign = ((symbol >> 2) & 1u) ? -1.0f : 1.0f;
    const F32 imagSign = ((symbol >> 3) & 1u) ? -1.0f : 1.0f;

    return {realSign * quadrant.real(), imagSign * quadrant.imag()};
}

void RequireLdmValidationError(const Registry::ModuleRegistration& impl,
                               const Modules::Atsc3Ldm& config,
                               Tensor& cells,
                               Tensor& coreBits,
                               Tensor* reliability) {
    TensorMap inputs;
    inputs["cells"].requested("test", "cells");
    inputs["cells"].tensor = cells;
    inputs["coreBits"].requested("test", "coreBits");
    inputs["coreBits"].tensor = coreBits;
    if (reliability != nullptr) {
        inputs["reliability"].requested("test", "reliability");
        inputs["reliability"].tensor = *reliability;
    }

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("atsc3_ldm", impl.device, impl.runtime, impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("Atsc3Ldm - Cancels core QPSK and aligns enhanced blocks and reliability across frames",
          "[modules][atsc3_ldm][cancel]") {
    const auto implementations = Registry::ListAvailableModules("atsc3_ldm");
    REQUIRE(!implementations.empty());

    F32 alpha = 0.0f;
    F32 beta = 0.0f;
    InjectionFactors(kInjectionLevelSixDb, alpha, beta);

    constexpr U64 kTotalCells = kCoreRows * kCoreBlockCells;
    constexpr U64 kBlockStart = 2;
    std::vector<CF32> expectedEnhanced(kTotalCells);
    std::vector<CF32> combinedCells(kTotalCells);
    std::vector<F32> expectedReliability(kTotalCells);
    std::vector<U8> coreBitValues(kTotalCells * 2);

    for (U64 index = 0; index < kTotalCells; ++index) {
        const U64 symbol = (index * 3 + 1) & 3u;
        coreBitValues[index * 2] = static_cast<U8>((symbol >> 1) & 1u);
        coreBitValues[index * 2 + 1] = static_cast<U8>(symbol & 1u);
        expectedEnhanced[index] = {
            static_cast<F32>((static_cast<I64>(index % 7) - 3)) * 0.25f,
            static_cast<F32>((static_cast<I64>((index * 5) % 7) - 3)) * 0.25f,
        };
        combinedCells[index] = beta * (kQpskPoints[symbol] + alpha * expectedEnhanced[index]);
        expectedReliability[index] = 0.25f + 0.1f * static_cast<F32>(index);
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor cells;
            REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {kCoreRows, kCoreBlockCells}) == Result::SUCCESS);
            std::copy(combinedCells.begin(), combinedCells.end(), cells.data<CF32>());

            Tensor bits;
            REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {kCoreRows, kCoreBlockCells * 2}) == Result::SUCCESS);
            std::copy(coreBitValues.begin(), coreBitValues.end(), bits.data<U8>());

            Tensor reliability;
            REQUIRE(reliability.create(DeviceType::CPU, DataType::F32, {kCoreRows, kCoreBlockCells}) ==
                    Result::SUCCESS);
            std::copy(expectedReliability.begin(), expectedReliability.end(), reliability.data<F32>());

            U64 packetCount = kCoreRows;
            U64 blockOrigin = 0;
            I64 enhancedBlockStart = kBlockStart;
            REQUIRE(cells.setDerivedAttribute("packetCount", [&packetCount]() -> std::any {
                return packetCount;
            }) == Result::SUCCESS);
            REQUIRE(cells.setDerivedAttribute("blockOrigin", [&blockOrigin]() -> std::any {
                return blockOrigin;
            }) == Result::SUCCESS);
            REQUIRE(cells.setDerivedAttribute("enhancedBlockStart", [&enhancedBlockStart]() -> std::any {
                return enhancedBlockStart;
            }) == Result::SUCCESS);
            REQUIRE(cells.setAttribute("plpLdmInjectionLevel", kInjectionLevelSixDb) == Result::SUCCESS);

            Modules::Atsc3Ldm config;
            config.coreConstellation = "atsc3_qpsk";
            config.enhancedBlockLength = kEnhancedBlockCells;

            TestContext ctx("atsc3_ldm", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("cells", cells);
            ctx.setInput("coreBits", bits);
            ctx.setInput("reliability", reliability);

            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);

            const Tensor& outputCells = ctx.output("cells");
            const Tensor& outputReliability = ctx.output("reliability");
            for (const std::string key : {"blockOrigin", "enhancedBlockStart"}) {
                REQUIRE(!outputCells.hasAttribute(key));
                REQUIRE(!outputReliability.hasAttribute(key));
            }
            std::optional<U64> emitted;
            REQUIRE(ReadAttribute(outputCells, "packetCount", emitted) == Result::SUCCESS);
            REQUIRE(emitted.has_value());
            REQUIRE(*emitted == (kTotalCells - kBlockStart) / kEnhancedBlockCells);

            const CF32* recovered = outputCells.data<CF32>();
            const F32* recoveredReliability = outputReliability.data<F32>();
            for (U64 index = 0; index < *emitted * kEnhancedBlockCells; ++index) {
                const CF32 expected = expectedEnhanced[kBlockStart + index];
                REQUIRE_THAT(recovered[index].real(), WithinAbs(expected.real(), kTolerance));
                REQUIRE_THAT(recovered[index].imag(), WithinAbs(expected.imag(), kTolerance));
                REQUIRE_THAT(recoveredReliability[index], WithinAbs(expectedReliability[kBlockStart + index], kTolerance));
            }

            blockOrigin = kTotalCells;
            enhancedBlockStart = kTotalCells + kBlockStart;
            REQUIRE(ctx.compute() == Result::SUCCESS);

            const Tensor& nextCells = ctx.output("cells");
            const Tensor& nextReliability = ctx.output("reliability");
            REQUIRE(ReadAttribute(nextCells, "packetCount", emitted) == Result::SUCCESS);
            REQUIRE(emitted.has_value());
            REQUIRE(*emitted == kTotalCells / kEnhancedBlockCells);

            recovered = nextCells.data<CF32>();
            recoveredReliability = nextReliability.data<F32>();
            for (U64 index = 0; index < kEnhancedBlockCells; ++index) {
                const U64 sourceIndex = (index < 2) ? (kTotalCells - 2 + index) : (index - 2);
                const CF32 expected = expectedEnhanced[sourceIndex];
                REQUIRE_THAT(recovered[index].real(), WithinAbs(expected.real(), kTolerance));
                REQUIRE_THAT(recovered[index].imag(), WithinAbs(expected.imag(), kTolerance));
                REQUIRE_THAT(recoveredReliability[index], WithinAbs(expectedReliability[sourceIndex], kTolerance));
            }
        }
    }
}

TEST_CASE("Atsc3Ldm - Cancels core 16-NUC without reliability input",
          "[modules][atsc3_ldm][cancel]") {
    const auto implementations = Registry::ListAvailableModules("atsc3_ldm");
    REQUIRE(!implementations.empty());

    F32 alpha = 0.0f;
    F32 beta = 0.0f;
    InjectionFactors(kInjectionLevelHalfDb, alpha, beta);

    constexpr U64 kTotalCells = kCoreRows * kCoreBlockCells;
    std::vector<CF32> expectedEnhanced(kTotalCells);
    std::vector<CF32> combinedCells(kTotalCells);
    std::vector<U8> coreBitValues(kTotalCells * 4);

    for (U64 index = 0; index < kTotalCells; ++index) {
        const U64 symbol = (index * 5 + 3) & 15u;
        for (U64 bit = 0; bit < 4; ++bit) {
            coreBitValues[index * 4 + bit] = static_cast<U8>((symbol >> (3 - bit)) & 1u);
        }
        expectedEnhanced[index] = {
            static_cast<F32>((static_cast<I64>(index % 5) - 2)) * 0.3f,
            static_cast<F32>((static_cast<I64>((index * 3) % 5) - 2)) * 0.3f,
        };
        combinedCells[index] = beta * (MapNuc16Point(symbol) + alpha * expectedEnhanced[index]);
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor cells;
            REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {kCoreRows, kCoreBlockCells}) == Result::SUCCESS);
            std::copy(combinedCells.begin(), combinedCells.end(), cells.data<CF32>());

            Tensor bits;
            REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {kCoreRows, kCoreBlockCells * 4}) == Result::SUCCESS);
            std::copy(coreBitValues.begin(), coreBitValues.end(), bits.data<U8>());

            REQUIRE(cells.setAttribute("packetCount", kCoreRows) == Result::SUCCESS);
            REQUIRE(cells.setAttribute("blockOrigin", U64{0}) == Result::SUCCESS);
            REQUIRE(cells.setAttribute("enhancedBlockStart", I64{0}) == Result::SUCCESS);
            REQUIRE(cells.setAttribute("plpLdmInjectionLevel", kInjectionLevelHalfDb) == Result::SUCCESS);

            Modules::Atsc3Ldm config;
            config.coreConstellation = "16nuc_10_15";
            config.enhancedBlockLength = kEnhancedBlockCells;

            TestContext ctx("atsc3_ldm", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("cells", cells);
            ctx.setInput("coreBits", bits);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& outputCells = ctx.output("cells");
            std::optional<U64> emitted;
            REQUIRE(ReadAttribute(outputCells, "packetCount", emitted) == Result::SUCCESS);
            REQUIRE(emitted.has_value());
            REQUIRE(*emitted == kTotalCells / kEnhancedBlockCells);

            const CF32* recovered = outputCells.data<CF32>();
            for (U64 index = 0; index < kTotalCells; ++index) {
                REQUIRE_THAT(recovered[index].real(), WithinAbs(expectedEnhanced[index].real(), kTolerance));
                REQUIRE_THAT(recovered[index].imag(), WithinAbs(expectedEnhanced[index].imag(), kTolerance));
            }
        }
    }
}

TEST_CASE("Atsc3Ldm - Accepts row slices with an offset", "[modules][atsc3_ldm][cancel][offset]") {
    const auto implementations = Registry::ListAvailableModules("atsc3_ldm");
    REQUIRE(!implementations.empty());

    F32 alpha = 0.0f;
    F32 beta = 0.0f;
    InjectionFactors(kInjectionLevelSixDb, alpha, beta);

    constexpr U64 kSkippedRows = 1;
    constexpr U64 kTotalRows = kSkippedRows + kCoreRows;
    constexpr U64 kTotalCells = kCoreRows * kCoreBlockCells;
    Tensor cells;
    REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {kTotalRows, kCoreBlockCells}) == Result::SUCCESS);
    Tensor bits;
    REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {kTotalRows, kCoreBlockCells * 2}) == Result::SUCCESS);
    Tensor reliability;
    REQUIRE(reliability.create(DeviceType::CPU, DataType::F32, {kTotalRows, kCoreBlockCells}) == Result::SUCCESS);

    std::vector<CF32> expectedEnhanced(kTotalRows * kCoreBlockCells);
    for (U64 index = 0; index < expectedEnhanced.size(); ++index) {
        const U64 symbol = (index * 7 + 2) & 3u;
        bits.data<U8>()[index * 2] = static_cast<U8>((symbol >> 1) & 1u);
        bits.data<U8>()[index * 2 + 1] = static_cast<U8>(symbol & 1u);
        expectedEnhanced[index] = {0.05f * static_cast<F32>(index), -0.03f * static_cast<F32>(index)};
        cells.data<CF32>()[index] = beta * (kQpskPoints[symbol] + alpha * expectedEnhanced[index]);
        reliability.data<F32>()[index] = 1.0f + static_cast<F32>(index);
    }
    REQUIRE(cells.setAttribute("enhancedBlockStart", I64{0}) == Result::SUCCESS);
    REQUIRE(cells.setAttribute("plpLdmInjectionLevel", kInjectionLevelSixDb) == Result::SUCCESS);

    const std::vector<Token> rows = {Token(kSkippedRows, kTotalRows), Token()};
    REQUIRE(cells.slice(rows) == Result::SUCCESS);
    REQUIRE(bits.slice(rows) == Result::SUCCESS);
    REQUIRE(reliability.slice(rows) == Result::SUCCESS);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::Atsc3Ldm config;
            config.coreConstellation = "atsc3_qpsk";
            config.enhancedBlockLength = kEnhancedBlockCells;

            TestContext ctx("atsc3_ldm", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("cells", cells);
            ctx.setInput("coreBits", bits);
            ctx.setInput("reliability", reliability);
            REQUIRE(ctx.run() == Result::SUCCESS);

            const CF32* recovered = ctx.output("cells").data<CF32>();
            const F32* recoveredReliability = ctx.output("reliability").data<F32>();
            for (U64 index = 0; index < kTotalCells; ++index) {
                const U64 source = kSkippedRows * kCoreBlockCells + index;
                REQUIRE_THAT(recovered[index].real(), WithinAbs(expectedEnhanced[source].real(), kTolerance));
                REQUIRE_THAT(recovered[index].imag(), WithinAbs(expectedEnhanced[source].imag(), kTolerance));
                REQUIRE_THAT(recoveredReliability[index], WithinAbs(1.0f + static_cast<F32>(source), kTolerance));
            }
        }
    }
}

TEST_CASE("Atsc3Ldm - Core frames without a whole enhanced block stay visible",
          "[modules][atsc3_ldm][carry]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_ldm")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor cells;
            REQUIRE(cells.create(impl.device, DataType::CF32, {1, kCoreBlockCells}) == Result::SUCCESS);
            Tensor bits;
            REQUIRE(bits.create(impl.device, DataType::U8, {1, kCoreBlockCells * 2}) == Result::SUCCESS);
            U64 packetCount = 1;
            U64 blockOrigin = 0;
            REQUIRE(cells.setDerivedAttribute("packetCount", [&packetCount]() -> std::any {
                return packetCount;
            }) == Result::SUCCESS);
            REQUIRE(cells.setDerivedAttribute("blockOrigin", [&blockOrigin]() -> std::any {
                return blockOrigin;
            }) == Result::SUCCESS);
            REQUIRE(cells.setAttribute("enhancedBlockStart", I64{1}) == Result::SUCCESS);
            REQUIRE(cells.setAttribute("plpLdmInjectionLevel", kInjectionLevelSixDb) == Result::SUCCESS);

            Modules::Atsc3Ldm config;
            config.coreConstellation = "atsc3_qpsk";
            config.enhancedBlockLength = kCoreBlockCells;

            TensorMap inputs;
            inputs["cells"].requested("test", "cells");
            inputs["cells"].tensor = cells;
            inputs["coreBits"].requested("test", "coreBits");
            inputs["coreBits"].tensor = bits;

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("atsc3_ldm", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);
            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);

            const auto requireFrame = [&](const bool skipped, const U64 expectedBlocks) {
                std::unordered_set<std::string> skippedModules;
                std::unordered_set<std::string> stalledModules;
                std::unordered_set<std::string> failedModules;
                REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
                REQUIRE(failedModules.empty());
                REQUIRE(skippedModules.contains("test") == skipped);
                std::optional<U64> emitted;
                REQUIRE(ReadAttribute(module->outputs().at("cells").tensor, "packetCount", emitted) ==
                        Result::SUCCESS);
                REQUIRE(emitted == expectedBlocks);
            };

            requireFrame(false, 0);

            blockOrigin = kCoreBlockCells;
            requireFrame(false, 1);

            packetCount = 0;
            requireFrame(true, 0);

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Atsc3Ldm - Frames without enhanced blocks clear the previous cells",
          "[modules][atsc3_ldm][carry]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_ldm")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor cells;
            REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {kCoreRows, kCoreBlockCells}) == Result::SUCCESS);
            std::fill_n(cells.data<CF32>(), cells.size(), CF32{2.0f, 2.0f});
            Tensor bits;
            REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {kCoreRows, kCoreBlockCells * 2}) == Result::SUCCESS);
            std::fill_n(bits.data<U8>(), bits.size(), U8{0});
            Tensor reliability;
            REQUIRE(reliability.create(DeviceType::CPU, DataType::F32, {kCoreRows, kCoreBlockCells}) ==
                    Result::SUCCESS);
            std::fill_n(reliability.data<F32>(), reliability.size(), 1.0f);
            U64 packetCount = kCoreRows;
            U64 blockOrigin = 0;
            U64 injectionLevel = kInjectionLevelSixDb;
            REQUIRE(cells.setDerivedAttribute("packetCount", [&packetCount]() -> std::any {
                return packetCount;
            }) == Result::SUCCESS);
            REQUIRE(cells.setDerivedAttribute("blockOrigin", [&blockOrigin]() -> std::any {
                return blockOrigin;
            }) == Result::SUCCESS);
            REQUIRE(cells.setDerivedAttribute("plpLdmInjectionLevel", [&injectionLevel]() -> std::any {
                return injectionLevel;
            }) == Result::SUCCESS);
            REQUIRE(cells.setAttribute("enhancedBlockStart", I64{0}) == Result::SUCCESS);

            Modules::Atsc3Ldm config;
            config.coreConstellation = "atsc3_qpsk";
            config.enhancedBlockLength = kCoreRows * kCoreBlockCells;

            TestContext ctx("atsc3_ldm", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("cells", cells);
            ctx.setInput("coreBits", bits);
            ctx.setInput("reliability", reliability);
            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(std::abs(ctx.output("cells").data<CF32>()[0]) > 0.0f);

            const auto requireCleared = [&]() {
                REQUIRE(ctx.compute() == Result::SUCCESS);
                const Tensor& output = ctx.output("cells");
                const Tensor& outputReliability = ctx.output("reliability");
                for (U64 index = 0; index < output.size(); ++index) {
                    REQUIRE(output.data<CF32>()[index] == CF32{0.0f, 0.0f});
                    REQUIRE(outputReliability.data<F32>()[index] == 0.0f);
                }
            };

            packetCount = 1;
            blockOrigin = kCoreRows * kCoreBlockCells;
            requireCleared();

            blockOrigin += kCoreBlockCells;
            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(std::abs(ctx.output("cells").data<CF32>()[0]) > 0.0f);

            injectionLevel = 31;
            requireCleared();
        }
    }
}

TEST_CASE("Atsc3Ldm - Alignment survives rejected frames and large origins",
          "[modules][atsc3_ldm][carry]") {
    struct AlignmentCase {
        const char* label;
        U64 rowCells;
        U64 enhancedCells;
        std::optional<U64> origin;
        std::vector<U64> levels;
        std::vector<U64> blocks;
        std::optional<U64> restartFrame;
    };
    const std::vector<AlignmentCase> cases = {
        {"rejected level", 2, 4, std::nullopt, {11, 31, 11, 11}, {0, 0, 0, 1}, std::nullopt},
        {"origin above the signed range", 6, 3, (U64{1} << 63) + 1, {11}, {2}, std::nullopt},
        {"origin at the end of the range", 6, 3, std::numeric_limits<U64>::max() - 2, {11}, {0}, std::nullopt},
        {"restart without an origin", 6, 4, std::nullopt, {11, 11, 11, 11, 11}, {1, 1, 2, 1, 2}, 1},
    };

    for (const auto& impl : Registry::ListAvailableModules("atsc3_ldm")) {
        for (const auto& entry : cases) {
            DYNAMIC_SECTION(entry.label << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                Tensor cells;
                REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {1, entry.rowCells}) == Result::SUCCESS);
                Tensor bits;
                REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {1, entry.rowCells * 2}) == Result::SUCCESS);
                U64 level = 0;
                REQUIRE(cells.setDerivedAttribute("plpLdmInjectionLevel", [&level]() -> std::any {
                    return level;
                }) == Result::SUCCESS);
                U64 inputRestarts = 0;
                REQUIRE(cells.setDerivedAttribute("restartCount", [&inputRestarts]() -> std::any {
                    return inputRestarts;
                }) == Result::SUCCESS);
                if (entry.origin) {
                    REQUIRE(cells.setAttribute("blockOrigin", *entry.origin) == Result::SUCCESS);
                }

                Modules::Atsc3Ldm config;
                config.coreConstellation = "atsc3_qpsk";
                config.enhancedBlockLength = entry.enhancedCells;
                TestContext ctx("atsc3_ldm", impl.device, impl.runtime, impl.provider);
                ctx.setConfig(config);
                ctx.setInput("cells", cells);
                ctx.setInput("coreBits", bits);
                level = entry.levels.front();
                REQUIRE(ctx.start() == Result::SUCCESS);

                std::optional<U64> restartCount;
                for (U64 frame = 0; frame < entry.levels.size(); ++frame) {
                    level = entry.levels[frame];
                    const bool restarts = entry.restartFrame == frame;
                    inputRestarts += restarts ? 1 : 0;
                    const std::optional<U64> previousRestartCount = restartCount;
                    REQUIRE(ctx.compute() == Result::SUCCESS);
                    std::optional<U64> emitted;
                    REQUIRE(ReadAttribute(ctx.output("cells"), "packetCount", emitted) == Result::SUCCESS);
                    REQUIRE(emitted == entry.blocks[frame]);
                    REQUIRE(ReadAttribute(ctx.output("cells"), "restartCount", restartCount) == Result::SUCCESS);
                    if (frame > 0) {
                        REQUIRE((restartCount != previousRestartCount) == (level == 31 || restarts));
                    }
                }
            }
        }
    }
}

TEST_CASE("Atsc3Ldm - Validation rejects invalid config and mismatched shapes",
          "[modules][atsc3_ldm][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_ldm")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor cells;
            REQUIRE(cells.create(impl.device, DataType::CF32, {kCoreRows, kCoreBlockCells}) == Result::SUCCESS);
            Tensor bits;
            REQUIRE(bits.create(impl.device, DataType::U8, {kCoreRows, kCoreBlockCells * 2}) == Result::SUCCESS);

            Modules::Atsc3Ldm badConstellation;
            badConstellation.coreConstellation = "256nuc";
            RequireLdmValidationError(impl, badConstellation, cells, bits, nullptr);

            Modules::Atsc3Ldm zeroBlock;
            zeroBlock.enhancedBlockLength = 0;
            RequireLdmValidationError(impl, zeroBlock, cells, bits, nullptr);

            Modules::Atsc3Ldm hugeBlock;
            hugeBlock.enhancedBlockLength = U64{1} << 60;
            RequireLdmValidationError(impl, hugeBlock, cells, bits, nullptr);

            Tensor wrongBits;
            REQUIRE(wrongBits.create(impl.device, DataType::U8, {kCoreRows, kCoreBlockCells}) == Result::SUCCESS);
            RequireLdmValidationError(impl, Modules::Atsc3Ldm{}, cells, wrongBits, nullptr);

            Tensor wrongReliability;
            REQUIRE(wrongReliability.create(impl.device, DataType::F32, {kCoreRows, kCoreBlockCells - 1}) ==
                    Result::SUCCESS);
            RequireLdmValidationError(impl, Modules::Atsc3Ldm{}, cells, bits, &wrongReliability);

            Tensor flatCells;
            REQUIRE(flatCells.create(impl.device, DataType::CF32, {kCoreBlockCells}) == Result::SUCCESS);
            RequireLdmValidationError(impl, Modules::Atsc3Ldm{}, flatCells, bits, nullptr);

            Tensor flatBits;
            REQUIRE(flatBits.create(impl.device, DataType::U8, {kCoreRows * kCoreBlockCells * 2}) == Result::SUCCESS);
            RequireLdmValidationError(impl, Modules::Atsc3Ldm{}, cells, flatBits, nullptr);

            Tensor realCells;
            REQUIRE(realCells.create(impl.device, DataType::F32, {kCoreRows, kCoreBlockCells}) == Result::SUCCESS);
            RequireLdmValidationError(impl, Modules::Atsc3Ldm{}, realCells, bits, nullptr);

            Tensor realBits;
            REQUIRE(realBits.create(impl.device, DataType::F32, {kCoreRows, kCoreBlockCells * 2}) == Result::SUCCESS);
            RequireLdmValidationError(impl, Modules::Atsc3Ldm{}, cells, realBits, nullptr);

            Tensor complexReliability;
            REQUIRE(complexReliability.create(impl.device, DataType::CF32, {kCoreRows, kCoreBlockCells}) ==
                    Result::SUCCESS);
            RequireLdmValidationError(impl, Modules::Atsc3Ldm{}, cells, bits, &complexReliability);
        }
    }
}
