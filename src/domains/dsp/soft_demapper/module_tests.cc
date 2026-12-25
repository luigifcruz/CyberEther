#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cmath>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/soft_demapper/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kBatches = 2;
constexpr U64 kCellsPerBatch = 512;

Tensor MakeCells() {
    Tensor cells;
    REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {kBatches, kCellsPerBatch}) == Result::SUCCESS);
    for (U64 index = 0; index < kBatches * kCellsPerBatch; ++index) {
        const F32 angle = static_cast<F32>(index) * 0.13f;
        cells.data<CF32>()[index] = {0.8f * std::cos(angle), 0.8f * std::sin(angle * 1.17f)};
    }

    return cells;
}

Tensor MakeReliability() {
    Tensor reliability;
    REQUIRE(reliability.create(DeviceType::CPU, DataType::F32, {kBatches, kCellsPerBatch}) == Result::SUCCESS);
    for (U64 index = 0; index < kBatches * kCellsPerBatch; ++index) {
        reliability.data<F32>()[index] = 0.5f + 0.4f * std::sin(static_cast<F32>(index) * 0.13f * 0.37f);
    }

    return reliability;
}

std::vector<F32> ComputeCpuReference(const Modules::SoftDemapper& config, Tensor& cells, Tensor& reliability) {
    TestContext ctx("soft_demapper", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    ctx.setConfig(config);
    ctx.setInput("cells", cells);
    ctx.setInput("reliability", reliability);
    REQUIRE(ctx.run() == Result::SUCCESS);

    const Tensor& llrs = ctx.output("llrs");
    return {llrs.data<F32>(), llrs.data<F32>() + llrs.size()};
}

void RequireSoftDemapperValidationError(const Registry::ModuleRegistration& impl,
                                        const Modules::SoftDemapper& config,
                                        const Tensor& cells) {
    TensorMap inputs;
    inputs["cells"].requested("test", "cells");
    inputs["cells"].tensor = cells;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("soft_demapper", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("SoftDemapper - 256-NUC matches the CPU reference", "[modules][soft_demapper][nuc256]") {
    auto implementations = Registry::ListAvailableModules("soft_demapper");
    REQUIRE(!implementations.empty());

    Tensor cells = MakeCells();
    Tensor reliability = MakeReliability();

    for (const bool exactLogMap : {false, true}) {
        Modules::SoftDemapper config;
        config.constellation = "256nuc";
        config.exactLogMap = exactLogMap;
        const std::vector<F32> reference = ComputeCpuReference(config, cells, reliability);

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Exact: " << exactLogMap
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("soft_demapper", impl.device, impl.runtime, impl.provider);
                ctx.setConfig(config);
                ctx.setInput("cells", cells);
                ctx.setInput("reliability", reliability);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& llrs = ctx.output("llrs");
                REQUIRE(llrs.shape() == Shape{kBatches, kCellsPerBatch * 8});
                for (U64 index = 0; index < llrs.size(); ++index) {
                    REQUIRE_THAT(llrs.data<F32>()[index], Catch::Matchers::WithinAbs(reference[index], 2e-3f));
                }
            }
        }
    }
}

TEST_CASE("SoftDemapper - QPSK signs follow the nearest constellation point",
          "[modules][soft_demapper][qpsk]") {
    auto implementations = Registry::ListAvailableModules("soft_demapper");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("soft_demapper", impl.device, impl.runtime, impl.provider);

            Modules::SoftDemapper config;
            config.constellation = "qpsk";
            config.noiseVariance = 1.0f;
            ctx.setConfig(config);

            Tensor cells;
            REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {4}) == Result::SUCCESS);
            cells.at<CF32>(0) = {0.7f, 0.7f};
            cells.at<CF32>(1) = {-0.7f, 0.7f};
            cells.at<CF32>(2) = {0.7f, -0.7f};
            cells.at<CF32>(3) = {-0.7f, -0.7f};
            ctx.setInput("cells", cells);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& llrs = ctx.output("llrs");
            REQUIRE(llrs.shape() == Shape{8});
            REQUIRE(llrs.at<F32>(0) < 0.0f);
            REQUIRE(llrs.at<F32>(1) < 0.0f);
            REQUIRE(llrs.at<F32>(2) > 0.0f);
            REQUIRE(llrs.at<F32>(3) < 0.0f);
            REQUIRE(llrs.at<F32>(4) < 0.0f);
            REQUIRE(llrs.at<F32>(5) > 0.0f);
            REQUIRE(llrs.at<F32>(6) > 0.0f);
            REQUIRE(llrs.at<F32>(7) > 0.0f);
        }
    }
}

TEST_CASE("SoftDemapper - Offset input views demap the viewed cells",
          "[modules][soft_demapper][offset]") {
    auto implementations = Registry::ListAvailableModules("soft_demapper");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("soft_demapper", impl.device, impl.runtime, impl.provider);

            Modules::SoftDemapper config;
            config.constellation = "qpsk";
            config.noiseVariance = 1.0f;
            ctx.setConfig(config);

            Tensor storage;
            REQUIRE(storage.create(DeviceType::CPU, DataType::CF32, {2, 2}) == Result::SUCCESS);
            storage.at<CF32>(0, 0) = {0.7f, 0.7f};
            storage.at<CF32>(0, 1) = {0.7f, 0.7f};
            storage.at<CF32>(1, 0) = {-0.7f, -0.7f};
            storage.at<CF32>(1, 1) = {-0.7f, -0.7f};

            Tensor cells = storage.clone();
            REQUIRE(cells.slice({Token(1), Token()}) == Result::SUCCESS);
            REQUIRE(cells.offset() != 0);
            ctx.setInput("cells", cells);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& llrs = ctx.output("llrs");
            REQUIRE(llrs.size() == 4);
            for (U64 index = 0; index < llrs.size(); ++index) {
                REQUIRE(llrs.data<F32>()[index] > 0.0f);
            }
        }
    }
}

TEST_CASE("SoftDemapper - Validation rejects invalid settings and shapes",
          "[modules][soft_demapper][validation]") {
    auto implementations = Registry::ListAvailableModules("soft_demapper");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor cells;
            REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {16}) == Result::SUCCESS);

            Modules::SoftDemapper unknownConstellation;
            unknownConstellation.constellation = "1024qam";
            RequireSoftDemapperValidationError(impl, unknownConstellation, cells);

            Modules::SoftDemapper zeroNoiseFactor;
            zeroNoiseFactor.noiseFactor = 0.0f;
            RequireSoftDemapperValidationError(impl, zeroNoiseFactor, cells);

            Modules::SoftDemapper negativeVariance;
            negativeVariance.noiseVariance = -1.0f;
            RequireSoftDemapperValidationError(impl, negativeVariance, cells);

            Modules::SoftDemapper zeroClip;
            zeroClip.llrClip = 0.0f;
            RequireSoftDemapperValidationError(impl, zeroClip, cells);

            Tensor realCells;
            REQUIRE(realCells.create(DeviceType::CPU, DataType::F32, {16}) == Result::SUCCESS);
            RequireSoftDemapperValidationError(impl, Modules::SoftDemapper{}, realCells);
        }
    }
}

TEST_CASE("SoftDemapper - ATSC 3 QPSK puts the first bit on the imaginary axis",
          "[modules][soft_demapper][qpsk]") {
    auto implementations = Registry::ListAvailableModules("soft_demapper");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("soft_demapper", impl.device, impl.runtime, impl.provider);

            Modules::SoftDemapper config;
            config.constellation = "atsc3_qpsk";
            config.noiseVariance = 1.0f;
            ctx.setConfig(config);

            Tensor cells;
            REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {4}) == Result::SUCCESS);
            cells.at<CF32>(0) = {0.7f, 0.7f};
            cells.at<CF32>(1) = {-0.7f, 0.7f};
            cells.at<CF32>(2) = {0.7f, -0.7f};
            cells.at<CF32>(3) = {-0.7f, -0.7f};
            ctx.setInput("cells", cells);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& llrs = ctx.output("llrs");
            REQUIRE(llrs.shape() == Shape{8});
            REQUIRE(llrs.at<F32>(0) > 0.0f);
            REQUIRE(llrs.at<F32>(1) > 0.0f);
            REQUIRE(llrs.at<F32>(2) > 0.0f);
            REQUIRE(llrs.at<F32>(3) < 0.0f);
            REQUIRE(llrs.at<F32>(4) < 0.0f);
            REQUIRE(llrs.at<F32>(5) > 0.0f);
            REQUIRE(llrs.at<F32>(6) < 0.0f);
            REQUIRE(llrs.at<F32>(7) < 0.0f);
        }
    }
}

TEST_CASE("SoftDemapper - DAB QPSK groups first bits ahead of second bits in each row",
          "[modules][soft_demapper][qpsk]") {
    auto implementations = Registry::ListAvailableModules("soft_demapper");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("soft_demapper", impl.device, impl.runtime, impl.provider);

            Modules::SoftDemapper config;
            config.constellation = "dab_qpsk";
            config.noiseVariance = 1.0f;
            ctx.setConfig(config);

            const std::vector<CF32> values = {{0.7f, 0.7f}, {0.7f, -0.7f}, {-0.7f, 0.7f},
                                              {-0.7f, -0.7f}, {0.7f, -0.7f}, {-0.7f, 0.7f}};
            Tensor cells;
            REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {2, 3}) == Result::SUCCESS);
            for (U64 index = 0; index < values.size(); ++index) {
                cells.at<CF32>(index / 3, index % 3) = values[index];
            }
            ctx.setInput("cells", cells);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& llrs = ctx.output("llrs");
            REQUIRE(llrs.shape() == Shape{2, 6});
            for (U64 row = 0; row < 2; ++row) {
                for (U64 cell = 0; cell < 3; ++cell) {
                    const CF32 value = values[row * 3 + cell];
                    INFO("Row " << row << " cell " << cell);
                    REQUIRE((llrs.at<F32>(row, cell) > 0.0f) == (value.real() > 0.0f));
                    REQUIRE((llrs.at<F32>(row, 3 + cell) > 0.0f) == (value.imag() > 0.0f));
                }
            }
        }
    }
}

TEST_CASE("SoftDemapper - ATSC 3 NUCs match the CPU reference and quadrant signs",
          "[modules][soft_demapper][nuc]") {
    auto implementations = Registry::ListAvailableModules("soft_demapper");
    REQUIRE(!implementations.empty());

    struct NucCase {
        const char* constellation;
        U64 bitsPerSymbol;
        CF32 firstPoint;
    };
    constexpr std::array<NucCase, 12> kNucCases = {{
        {"16nuc_10_15", 4, {0.4487f, 1.1657f}},
        {"64nuc_6_15", 6, {1.4521f, 0.3005f}},
        {"64nuc_10_15", 6, {0.1177f, 0.1729f}},
        {"256nuc_2_15", 8, {0.5553f, 1.1262f}},
        {"256nuc_3_15", 8, {0.5229f, 1.1810f}},
        {"256nuc_4_15", 8, {0.2975f, 1.0564f}},
        {"256nuc_5_15", 8, {0.1524f, 0.3087f}},
        {"256nuc_6_15", 8, {0.1430f, 0.3078f}},
        {"256nuc_7_15", 8, {0.1170f, 0.3003f}},
        {"256nuc_8_15", 8, {0.0995f, 0.2435f}},
        {"256nuc_9_15", 8, {0.0899f, 0.1337f}},
        {"256nuc_11_15", 8, {0.0593f, 0.2193f}},
    }};

    Tensor cells = MakeCells();
    Tensor reliability = MakeReliability();

    for (const auto& entry : kNucCases) {
        for (const bool exactLogMap : {false, true}) {
            Modules::SoftDemapper config;
            config.constellation = entry.constellation;
            config.exactLogMap = exactLogMap;
            const std::vector<F32> reference = ComputeCpuReference(config, cells, reliability);

            for (const auto& impl : implementations) {
                DYNAMIC_SECTION("Constellation: " << entry.constellation
                                << " Exact: " << exactLogMap
                                << " Device: " << impl.device
                                << " Runtime: " << impl.runtime
                                << " Provider: " << impl.provider) {
                    TestContext ctx("soft_demapper", impl.device, impl.runtime, impl.provider);
                    ctx.setConfig(config);
                    ctx.setInput("cells", cells);
                    ctx.setInput("reliability", reliability);

                    REQUIRE(ctx.run() == Result::SUCCESS);

                    const Tensor& llrs = ctx.output("llrs");
                    REQUIRE(llrs.shape() == Shape{kBatches, kCellsPerBatch * entry.bitsPerSymbol});
                    for (U64 index = 0; index < llrs.size(); ++index) {
                        REQUIRE_THAT(llrs.data<F32>()[index], Catch::Matchers::WithinAbs(reference[index], 2e-3f));
                    }

                    if (!exactLogMap) {
                        Tensor single;
                        REQUIRE(single.create(DeviceType::CPU, DataType::CF32, {1}) == Result::SUCCESS);
                        single.at<CF32>(0) = entry.firstPoint;

                        TestContext pointContext("soft_demapper", impl.device, impl.runtime, impl.provider);
                        Modules::SoftDemapper pointConfig;
                        pointConfig.constellation = entry.constellation;
                        pointConfig.noiseVariance = 1.0f;
                        pointContext.setConfig(pointConfig);
                        pointContext.setInput("cells", single);

                        REQUIRE(pointContext.run() == Result::SUCCESS);
                        const Tensor& pointLlrs = pointContext.output("llrs");
                        REQUIRE(pointLlrs.shape() == Shape{entry.bitsPerSymbol});
                        REQUIRE(pointLlrs.at<F32>(0) > 0.0f);
                        REQUIRE(pointLlrs.at<F32>(1) > 0.0f);
                        for (U64 bit = 2; bit < entry.bitsPerSymbol; ++bit) {
                            REQUIRE(pointLlrs.at<F32>(bit) >= 0.0f);
                        }
                    }
                }
            }
        }
    }
}
