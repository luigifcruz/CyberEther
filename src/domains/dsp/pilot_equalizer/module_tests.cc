#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <complex>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/memory/axis.hh"
#include "jetstream/domains/dsp/pilot_equalizer/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kSymbolCount = 4;
constexpr U64 kFftSize = 256;
constexpr U64 kActiveStart = 32;
constexpr U64 kCarrierCount = 192;
constexpr U64 kCorrectionFields = 4;
constexpr U32 kCarrierBits = 16;
constexpr F32 kTolerance = 1e-4f;

U32 CellEntry(const U64 symbol, const U64 carrier) {
    return static_cast<U32>((symbol << kCarrierBits) | carrier);
}

Tensor MakeChannel() {
    Tensor channel;
    REQUIRE(channel.create(DeviceType::CPU, DataType::CF32, {kCarrierCount}) == Result::SUCCESS);
    for (U64 carrier = 0; carrier < kCarrierCount; ++carrier) {
        const F32 position = static_cast<F32>(carrier);
        channel.at<CF32>(carrier) = {0.8f + 0.2f * std::cos(position * 0.05f), 0.3f * std::sin(position * 0.07f)};
    }

    return channel;
}

Tensor MakeSpectra() {
    Tensor spectra;
    REQUIRE(spectra.create(DeviceType::CPU, DataType::CF32, {kSymbolCount, kFftSize}) == Result::SUCCESS);
    for (U64 index = 0; index < spectra.size(); ++index) {
        const F32 position = static_cast<F32>(index);
        spectra.data<CF32>()[index] = {std::cos(position * 0.11f), std::sin(position * 0.17f)};
    }

    return spectra;
}

Tensor MakeFullCellMap() {
    Tensor cellMap;
    REQUIRE(cellMap.create(DeviceType::CPU, DataType::U32, {kSymbolCount * kCarrierCount}) == Result::SUCCESS);
    for (U64 symbol = 0; symbol < kSymbolCount; ++symbol) {
        for (U64 carrier = 0; carrier < kCarrierCount; ++carrier) {
            cellMap.at<U32>(symbol * kCarrierCount + carrier) = CellEntry(symbol, carrier);
        }
    }

    return cellMap;
}

Tensor MakeCorrection() {
    Tensor correction;
    REQUIRE(correction.create(DeviceType::CPU, DataType::F32, {kSymbolCount, kCorrectionFields}) == Result::SUCCESS);
    for (U64 symbol = 0; symbol < kSymbolCount; ++symbol) {
        const F32 step = static_cast<F32>(symbol);
        correction.at<F32>(symbol, 0) = 0.95f + 0.02f * step;
        correction.at<F32>(symbol, 1) = 0.1f * step;
        correction.at<F32>(symbol, 2) = -0.05f * step;
        correction.at<F32>(symbol, 3) = 1.05f;
    }

    return correction;
}

void ComputePilotEqualizerReference(const Tensor& spectra,
                                    const Tensor& channel,
                                    const Tensor& correction,
                                    std::vector<CF32>& cells,
                                    std::vector<F32>& reliability) {
    const F32 halfSpan = 0.5f * static_cast<F32>(kCarrierCount - 1);
    cells.resize(kSymbolCount * kCarrierCount);
    reliability.resize(kSymbolCount * kCarrierCount);
    for (U64 symbol = 0; symbol < kSymbolCount; ++symbol) {
        for (U64 carrier = 0; carrier < kCarrierCount; ++carrier) {
            const F32 position = (static_cast<F32>(carrier) - halfSpan) / static_cast<F32>(kCarrierCount);
            const F32 phase = correction.at<F32>(symbol, 1) + correction.at<F32>(symbol, 2) * position;
            const CF32 response = channel.at<CF32>(carrier);
            const CF32 divisor = response * std::polar(correction.at<F32>(symbol, 0), phase);
            cells[symbol * kCarrierCount + carrier] = spectra.at<CF32>(symbol, kActiveStart + carrier) / divisor;
            reliability[symbol * kCarrierCount + carrier] = std::norm(response) * correction.at<F32>(symbol, 3);
        }
    }
}

void RequireClose(const CF32 actual, const CF32 expected) {
    REQUIRE_THAT(actual.real(), Catch::Matchers::WithinAbs(expected.real(), kTolerance));
    REQUIRE_THAT(actual.imag(), Catch::Matchers::WithinAbs(expected.imag(), kTolerance));
}

Modules::PilotEqualizer MakeConfig() {
    Modules::PilotEqualizer config;
    config.activeStart = kActiveStart;
    config.carrierCount = kCarrierCount;
    return config;
}

void RequirePilotEqualizerValidationError(const Registry::ModuleRegistration& impl,
                                          const Modules::PilotEqualizer& config,
                                          const Tensor& spectra,
                                          const Tensor& channel,
                                          const Tensor& cellMap,
                                          const Tensor* correction) {
    TensorMap inputs;
    inputs["spectra"].requested("test", "spectra");
    inputs["spectra"].tensor = spectra;
    inputs["channel"].requested("test", "channel");
    inputs["channel"].tensor = channel;
    inputs["cellMap"].requested("test", "cellMap");
    inputs["cellMap"].tensor = cellMap;
    if (correction != nullptr) {
        inputs["symbolCorrection"].requested("test", "symbolCorrection");
        inputs["symbolCorrection"].tensor = *correction;
    }

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("pilot_equalizer", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("PilotEqualizer - Cells undo a known channel", "[modules][pilot_equalizer][channel]") {
    auto implementations = Registry::ListAvailableModules("pilot_equalizer");
    REQUIRE(!implementations.empty());

    Tensor channel = MakeChannel();
    Tensor cellMap = MakeFullCellMap();
    Tensor symbols = MakeSpectra();
    Tensor spectra = MakeSpectra();
    for (U64 symbol = 0; symbol < kSymbolCount; ++symbol) {
        for (U64 carrier = 0; carrier < kCarrierCount; ++carrier) {
            spectra.at<CF32>(symbol, kActiveStart + carrier) =
                symbols.at<CF32>(symbol, kActiveStart + carrier) * channel.at<CF32>(carrier);
        }
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("pilot_equalizer", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(MakeConfig());
            ctx.setInput("spectra", spectra);
            ctx.setInput("channel", channel);
            ctx.setInput("cellMap", cellMap);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& cells = ctx.output("cells");
            const Tensor& reliability = ctx.output("reliability");
            REQUIRE(cells.shape() == Shape{kSymbolCount * kCarrierCount});
            for (U64 symbol = 0; symbol < kSymbolCount; ++symbol) {
                for (U64 carrier = 0; carrier < kCarrierCount; ++carrier) {
                    const U64 cell = symbol * kCarrierCount + carrier;
                    RequireClose(cells.at<CF32>(cell), symbols.at<CF32>(symbol, kActiveStart + carrier));
                    REQUIRE_THAT(reliability.at<F32>(cell),
                                 Catch::Matchers::WithinAbs(std::norm(channel.at<CF32>(carrier)), kTolerance));
                }
            }
        }
    }
}

TEST_CASE("PilotEqualizer - Cells keep one sample axis from batched spectra", "[modules][pilot_equalizer][axes]") {
    auto implementations = Registry::ListAvailableModules("pilot_equalizer");
    REQUIRE(!implementations.empty());

    Tensor spectra = MakeSpectra();
    REQUIRE(SetSignalAxes(spectra, {.sample = Index{1}, .batch = Index{0}}) == Result::SUCCESS);
    Tensor channel = MakeChannel();
    Tensor cellMap = MakeFullCellMap();

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("pilot_equalizer", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(MakeConfig());
            ctx.setInput("spectra", spectra);
            ctx.setInput("channel", channel);
            ctx.setInput("cellMap", cellMap);

            REQUIRE(ctx.run() == Result::SUCCESS);

            SignalAxes axes;
            REQUIRE(ResolveSignalAxes(ctx.output("cells"), axes) == Result::SUCCESS);
            REQUIRE(axes.sample == Index{0});
            REQUIRE_FALSE(axes.batch.has_value());
        }
    }
}

TEST_CASE("PilotEqualizer - Symbol correction matches the reference", "[modules][pilot_equalizer][correction]") {
    auto implementations = Registry::ListAvailableModules("pilot_equalizer");
    REQUIRE(!implementations.empty());

    Tensor spectra = MakeSpectra();
    Tensor channel = MakeChannel();
    Tensor cellMap = MakeFullCellMap();
    Tensor correction = MakeCorrection();

    std::vector<CF32> expectedCells;
    std::vector<F32> expectedReliability;
    ComputePilotEqualizerReference(spectra, channel, correction, expectedCells, expectedReliability);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("pilot_equalizer", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(MakeConfig());
            ctx.setInput("spectra", spectra);
            ctx.setInput("channel", channel);
            ctx.setInput("cellMap", cellMap);
            ctx.setInput("symbolCorrection", correction);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& cells = ctx.output("cells");
            const Tensor& reliability = ctx.output("reliability");
            for (U64 cell = 0; cell < expectedCells.size(); ++cell) {
                RequireClose(cells.at<CF32>(cell), expectedCells[cell]);
                REQUIRE_THAT(reliability.at<F32>(cell), Catch::Matchers::WithinAbs(expectedReliability[cell], kTolerance));
            }
        }
    }
}

TEST_CASE("PilotEqualizer - Entries outside the grid give zeros", "[modules][pilot_equalizer][range]") {
    auto implementations = Registry::ListAvailableModules("pilot_equalizer");
    REQUIRE(!implementations.empty());

    Tensor spectra = MakeSpectra();
    Tensor channel = MakeChannel();
    Tensor cellMap;
    REQUIRE(cellMap.create(DeviceType::CPU, DataType::U32, {3}) == Result::SUCCESS);
    cellMap.at<U32>(0) = CellEntry(1, 5);
    cellMap.at<U32>(1) = CellEntry(kSymbolCount, 5);
    cellMap.at<U32>(2) = CellEntry(1, kCarrierCount);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("pilot_equalizer", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(MakeConfig());
            ctx.setInput("spectra", spectra);
            ctx.setInput("channel", channel);
            ctx.setInput("cellMap", cellMap);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& cells = ctx.output("cells");
            const Tensor& reliability = ctx.output("reliability");
            RequireClose(cells.at<CF32>(0), spectra.at<CF32>(1, kActiveStart + 5) / channel.at<CF32>(5));
            for (U64 cell = 1; cell < 3; ++cell) {
                REQUIRE(cells.at<CF32>(cell) == CF32{0.0f, 0.0f});
                REQUIRE(reliability.at<F32>(cell) == 0.0f);
            }
        }
    }
}

TEST_CASE("PilotEqualizer - Offset input views gather the viewed symbols", "[modules][pilot_equalizer][offset]") {
    auto implementations = Registry::ListAvailableModules("pilot_equalizer");
    REQUIRE(!implementations.empty());

    Tensor channel = MakeChannel();
    Tensor cellMap = MakeFullCellMap();
    Tensor spectra = MakeSpectra();

    Tensor storage;
    REQUIRE(storage.create(DeviceType::CPU, DataType::CF32, {kSymbolCount + 1, kFftSize}) == Result::SUCCESS);
    for (U64 index = 0; index < kFftSize; ++index) {
        storage.at<CF32>(0, index) = {0.0f, 0.0f};
    }
    for (U64 symbol = 0; symbol < kSymbolCount; ++symbol) {
        for (U64 index = 0; index < kFftSize; ++index) {
            storage.at<CF32>(symbol + 1, index) = spectra.at<CF32>(symbol, index);
        }
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("pilot_equalizer", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(MakeConfig());

            Tensor view = storage.clone();
            REQUIRE(view.slice({Token(U64{1}, kSymbolCount + 1), Token()}) == Result::SUCCESS);
            REQUIRE(view.offset() != 0);
            ctx.setInput("spectra", view);
            ctx.setInput("channel", channel);
            ctx.setInput("cellMap", cellMap);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& cells = ctx.output("cells");
            for (U64 symbol = 0; symbol < kSymbolCount; ++symbol) {
                const U64 carrier = 7;
                RequireClose(cells.at<CF32>(symbol * kCarrierCount + carrier),
                             spectra.at<CF32>(symbol, kActiveStart + carrier) / channel.at<CF32>(carrier));
            }
        }
    }
}

TEST_CASE("PilotEqualizer - Validation rejects invalid settings and shapes", "[modules][pilot_equalizer][validation]") {
    auto implementations = Registry::ListAvailableModules("pilot_equalizer");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor spectra = MakeSpectra();
            Tensor channel = MakeChannel();
            Tensor cellMap = MakeFullCellMap();

            Modules::PilotEqualizer pastWidth = MakeConfig();
            pastWidth.activeStart = kFftSize - kCarrierCount + 1;
            RequirePilotEqualizerValidationError(impl, pastWidth, spectra, channel, cellMap, nullptr);

            Modules::PilotEqualizer tooManyCarriers = MakeConfig();
            tooManyCarriers.carrierCount = kCarrierCount + 1;
            RequirePilotEqualizerValidationError(impl, tooManyCarriers, spectra, channel, cellMap, nullptr);

            Tensor flatSpectra;
            REQUIRE(flatSpectra.create(DeviceType::CPU, DataType::CF32, {kSymbolCount * kFftSize}) == Result::SUCCESS);
            RequirePilotEqualizerValidationError(impl, MakeConfig(), flatSpectra, channel, cellMap, nullptr);

            Tensor shortCorrection;
            REQUIRE(shortCorrection.create(DeviceType::CPU, DataType::F32, {kSymbolCount, 3}) == Result::SUCCESS);
            RequirePilotEqualizerValidationError(impl, MakeConfig(), spectra, channel, cellMap, &shortCorrection);

            Tensor realChannel;
            REQUIRE(realChannel.create(DeviceType::CPU, DataType::F32, {kCarrierCount}) == Result::SUCCESS);
            RequirePilotEqualizerValidationError(impl, MakeConfig(), spectra, realChannel, cellMap, nullptr);

            Tensor floatMap;
            REQUIRE(floatMap.create(DeviceType::CPU, DataType::F32, {kCarrierCount}) == Result::SUCCESS);
            RequirePilotEqualizerValidationError(impl, MakeConfig(), spectra, channel, floatMap, nullptr);
        }
    }
}
