#include <catch2/catch_test_macros.hpp>

#include <any>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/atsc3_channel_estimator/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kFftSize = 32768;
constexpr U64 kMaximumCarriers = 27649;
constexpr U64 kActiveStart = (kFftSize - kMaximumCarriers + 1) / 2;
constexpr U64 kCenterCarrier = (kMaximumCarriers - 1) / 2;
constexpr U64 kPreambleCarriers = 26113;
constexpr U64 kPreambleOffset = (kMaximumCarriers - kPreambleCarriers) / 2;
constexpr U64 kPayloadSymbols = 49;
constexpr U64 kRows = 1 + kPayloadSymbols;
constexpr U64 kCorrectionFields = 4;
constexpr U32 kCarrierBits = 16;
constexpr U32 kCarrierMask = (1u << kCarrierBits) - 1;
constexpr U64 kAdditionalPilot = 6924;
constexpr F64 kPreamblePilotAmplitude = 1.6982436524617444;
constexpr F64 kContinualPilotAmplitude = 2.6730444615211415;
constexpr std::array<F64, 3> kDelays = {0.0, 37.0, 150.0};
constexpr std::array<std::complex<F64>, 3> kTaps = {{{1.0, 0.0}, {0.22, 0.34}, {-0.08, -0.17}}};
constexpr F64 kPayloadErrorLimit = 0.02;
constexpr F64 kPreambleErrorLimit = 0.04;
constexpr F64 kCorrectionTolerance = 1e-3;
constexpr F64 kParityTolerance = 1e-5;
constexpr U32 kDataSeed = 322;

struct CellCounts {
    std::string label;
    Modules::Atsc3ChannelEstimator config;
    std::vector<U64> rows;
};

std::vector<U8> ReferenceSequence(const U64 count) {
    std::array<U8, 13> registers = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1};
    std::vector<U8> sequence(count);
    for (U8& bit : sequence) {
        bit = registers[12];
        const U8 feedback = registers[8] ^ registers[9] ^ registers[11] ^ registers[12];
        for (U64 index = 12; index > 0; --index) {
            registers[index] = registers[index - 1];
        }
        registers[0] = feedback;
    }

    return sequence;
}

Modules::Atsc3ChannelEstimator MakeLayout(const U64 fftSize,
                                          const U64 preambleSpacing,
                                          const std::string& pattern,
                                          const U64 reducedCarriers,
                                          const U64 payloadSymbols) {
    Modules::Atsc3ChannelEstimator config;
    config.fftSize = fftSize;
    config.preamblePilotSpacing = preambleSpacing;
    config.pilotPattern = pattern;
    config.reducedCarriers = reducedCarriers;
    config.payloadSymbols = payloadSymbols;

    return config;
}

std::vector<CellCounts> MakeCellCounts() {
    std::vector<CellCounts> cases;

    std::vector<U64> unitedStates = {23756, 25152};
    unitedStates.insert(unitedStates.end(), kPayloadSymbols - 2, 26303);
    unitedStates.push_back(25152);
    cases.push_back({"32K SP12_2", Modules::Atsc3ChannelEstimator{}, unitedStates});

    Modules::Atsc3ChannelEstimator boosted;
    boosted.payloadSymbols = 3;
    boosted.pilotBoost = 1;
    boosted.boundaryNullCells = 25152 - 23899;
    cases.push_back({"32K SP12_2 boost 1", boosted, {23756, 23899, 26303, 23899}});

    Modules::Atsc3ChannelEstimator noBoundary;
    noBoundary.payloadSymbols = 3;
    noBoundary.boundaryFirst = false;
    noBoundary.boundaryLast = false;
    cases.push_back({"32K SP12_2 without boundaries", noBoundary, {23756, 26303, 26303, 26303}});

    cases.push_back({"32K SP8_2 Cred 3", MakeLayout(32768, 8, "SP8_2", 3, 3), {22668, 23000, 24655, 23000}});
    cases.push_back({"16K SP6_2", MakeLayout(16384, 6, "SP6_2", 0, 4), {10790, 11424, 12575, 12575, 11424}});
    cases.push_back({"8K SP16_2 Cred 3", MakeLayout(8192, 4, "SP16_2", 3, 4), {4851, 6164, 6370, 6370, 6164}});

    Modules::Atsc3ChannelEstimator twoPreambles = MakeLayout(8192, 16, "SP32_2", 1, 4);
    twoPreambles.preambleSymbols = 2;
    twoPreambles.preambleReducedCarriers = 1;
    cases.push_back({"8K SP32_2 Cred 1 with two preamble symbols", twoPreambles,
                     {6075, 6342, 6555, 6661, 6661, 6555}});

    return cases;
}

std::complex<F64> ChannelAt(const U64 carrier) {
    const F64 signedCarrier = static_cast<F64>(carrier) - static_cast<F64>(kCenterCarrier);
    std::complex<F64> response = {0.0, 0.0};
    for (U64 tap = 0; tap < kTaps.size(); ++tap) {
        response += kTaps[tap] * std::polar(1.0, -2.0 * std::numbers::pi * signedCarrier * kDelays[tap] /
                                                     static_cast<F64>(kFftSize));
    }

    return response;
}

F64 Position(const U64 carrier) {
    return (static_cast<F64>(carrier) - 0.5 * static_cast<F64>(kMaximumCarriers - 1)) /
           static_cast<F64>(kMaximumCarriers);
}

std::array<F64, 3> SymbolDrift(const U64 symbol) {
    const F64 index = static_cast<F64>(symbol);
    return {1.0 + 0.004 * index, 0.05 * index - 1.0, 0.8 * std::sin(0.3 * index)};
}

std::complex<F64> DataCell(const U64 index) {
    static const std::vector<std::complex<F64>> cells = []() {
        std::mt19937 generator(kDataSeed);
        std::bernoulli_distribution sign;
        std::vector<std::complex<F64>> values(kRows * kMaximumCarriers);
        for (auto& value : values) {
            value = std::complex<F64>(sign(generator) ? 1.0 : -1.0, sign(generator) ? 1.0 : -1.0) / std::numbers::sqrt2;
        }

        return values;
    }();

    return cells[index];
}

bool IsPayloadPilot(const U64 symbol, const U64 carrier) {
    const bool boundary = symbol == 0 || symbol + 1 == kPayloadSymbols;
    if (carrier == 0 || carrier + 1 == kMaximumCarriers || carrier == kAdditionalPilot) {
        return true;
    }

    return boundary ? (carrier % 12 == 0) : (carrier % 24 == 12 * (symbol % 2));
}

Tensor MakeSpectra(const Tensor& preambleCellMap, const Tensor& payloadCellMap) {
    const auto reference = ReferenceSequence(kMaximumCarriers);

    std::vector<std::vector<bool>> data(kRows, std::vector<bool>(kMaximumCarriers, false));
    for (U64 index = 0; index < preambleCellMap.size(); ++index) {
        const U32 entry = preambleCellMap.at<U32>(index);
        data[entry >> kCarrierBits][entry & kCarrierMask] = true;
    }
    for (U64 index = 0; index < payloadCellMap.size(); ++index) {
        const U32 entry = payloadCellMap.at<U32>(index);
        data[entry >> kCarrierBits][entry & kCarrierMask] = true;
    }

    Tensor spectra;
    REQUIRE(spectra.create(DeviceType::CPU, DataType::CF32, {kRows, kFftSize}) == Result::SUCCESS);
    for (U64 index = 0; index < spectra.size(); ++index) {
        spectra.data<CF32>()[index] = {0.0f, 0.0f};
    }

    for (U64 row = 0; row < kRows; ++row) {
        const bool preamble = row == 0;
        const U64 first = preamble ? kPreambleOffset : 0;
        const U64 last = preamble ? kPreambleOffset + kPreambleCarriers : kMaximumCarriers;
        const auto drift = SymbolDrift(row);
        for (U64 carrier = first; carrier < last; ++carrier) {
            const U64 relative = carrier - first;
            std::complex<F64> value;
            if (data[row][carrier]) {
                value = DataCell(row * kMaximumCarriers + carrier);
            } else {
                F64 amplitude = kContinualPilotAmplitude;
                if (preamble && relative % 12 == 0) {
                    amplitude = kPreamblePilotAmplitude;
                }
                if (!preamble && IsPayloadPilot(row - 1, carrier)) {
                    amplitude = 1.0;
                }
                value = amplitude * (1.0 - 2.0 * static_cast<F64>(reference[relative]));
            }

            std::complex<F64> response = ChannelAt(carrier);
            if (!preamble) {
                response *= std::polar(drift[0], drift[1] + drift[2] * Position(carrier));
            }
            const auto bin = value * response;
            spectra.at<CF32>(row, kActiveStart + carrier) = {static_cast<F32>(bin.real()),
                                                             static_cast<F32>(bin.imag())};
        }
    }

    return spectra;
}

F64 EqualizationError(const Tensor& spectra,
                      const Tensor& channel,
                      const Tensor& cellMap,
                      const Tensor* correction) {
    F64 errorPower = 0.0;
    for (U64 index = 0; index < cellMap.size(); ++index) {
        const U32 entry = cellMap.at<U32>(index);
        const U64 row = entry >> kCarrierBits;
        const U64 carrier = entry & kCarrierMask;
        const CF32 bin = spectra.at<CF32>(row, kActiveStart + carrier);
        const CF32 response = channel.at<CF32>(carrier);
        std::complex<F64> divisor(response.real(), response.imag());
        if (correction != nullptr) {
            divisor *= std::polar(static_cast<F64>(correction->at<F32>(row, 0)),
                                  static_cast<F64>(correction->at<F32>(row, 1)) +
                                      static_cast<F64>(correction->at<F32>(row, 2)) * Position(carrier));
        }
        const auto cell = std::complex<F64>(bin.real(), bin.imag()) / divisor;
        errorPower += std::norm(cell - DataCell(row * kMaximumCarriers + carrier));
    }

    return std::sqrt(errorPower / static_cast<F64>(cellMap.size()));
}

F64 RelativeDifference(const Tensor& output, const std::vector<CF32>& reference) {
    F64 difference = 0.0;
    F64 power = 0.0;
    for (U64 index = 0; index < reference.size(); ++index) {
        const std::complex<F64> expected(reference[index].real(), reference[index].imag());
        const CF32 value = output.at<CF32>(index);
        difference += std::norm(std::complex<F64>(value.real(), value.imag()) - expected);
        power += std::norm(expected);
    }

    return std::sqrt(difference / power);
}

void RequireEstimatorValidationError(const Modules::Atsc3ChannelEstimator& config, const Tensor& spectra) {
    TensorMap inputs;
    inputs["spectra"].requested("test", "spectra");
    inputs["spectra"].tensor = spectra;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("atsc3_channel_estimator", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("Atsc3ChannelEstimator - Cell maps match the A/322 data cell tables",
          "[modules][atsc3_channel_estimator][layout]") {
    const auto cases = MakeCellCounts();
    auto implementations = Registry::ListAvailableModules("atsc3_channel_estimator");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (const auto& layout : cases) {
                INFO(layout.label);
                TestContext ctx("atsc3_channel_estimator", impl.device, impl.runtime, impl.provider);
                ctx.setConfig(layout.config);

                const U64 rows = layout.config.preambleSymbols + layout.config.payloadSymbols;
                Tensor spectra;
                REQUIRE(spectra.create(DeviceType::CPU, DataType::CF32, {rows, layout.config.fftSize}) ==
                        Result::SUCCESS);
                ctx.setInput("spectra", spectra);
                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& preambleCellMap = ctx.output("preambleCellMap");
                const Tensor& payloadCellMap = ctx.output("payloadCellMap");
                REQUIRE(ctx.output("symbolCorrection").shape() == Shape{rows, kCorrectionFields});

                std::vector<U64> counts(rows, 0);
                U32 previous = 0;
                for (const Tensor* cellMap : {&preambleCellMap, &payloadCellMap}) {
                    for (U64 index = 0; index < cellMap->size(); ++index) {
                        const U32 entry = cellMap->at<U32>(index);
                        REQUIRE((entry >> kCarrierBits) < rows);
                        REQUIRE((index == 0 || entry > previous));
                        ++counts[entry >> kCarrierBits];
                        previous = entry;
                    }
                }
                REQUIRE(counts == layout.rows);

                const auto symbolCells = std::any_cast<std::vector<U64>>(payloadCellMap.attribute("symbolCells"));
                const auto payloadRows = counts.begin() + static_cast<std::ptrdiff_t>(layout.config.preambleSymbols);
                REQUIRE(symbolCells == std::vector<U64>(payloadRows, counts.end()));
            }
        }
    }
}

TEST_CASE("Atsc3ChannelEstimator - Recovers a multipath channel with symbol drift",
          "[modules][atsc3_channel_estimator][channel]") {
    REQUIRE(ReferenceSequence(24) == std::vector<U8>{1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0,
                                                     0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0});

    auto implementations = Registry::ListAvailableModules("atsc3_channel_estimator");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext layoutCtx("atsc3_channel_estimator", impl.device, impl.runtime, impl.provider);
            layoutCtx.setConfig(Modules::Atsc3ChannelEstimator{});
            Tensor empty;
            REQUIRE(empty.create(DeviceType::CPU, DataType::CF32, {kRows, kFftSize}) == Result::SUCCESS);
            layoutCtx.setInput("spectra", empty);
            REQUIRE(layoutCtx.run() == Result::SUCCESS);
            Tensor spectra = MakeSpectra(layoutCtx.output("preambleCellMap"),
                                         layoutCtx.output("payloadCellMap"));

            TestContext ctx("atsc3_channel_estimator", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::Atsc3ChannelEstimator{});
            ctx.setInput("spectra", spectra);
            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& preambleChannel = ctx.output("preambleChannel");
            const Tensor& payloadChannel = ctx.output("payloadChannel");
            const Tensor& symbolCorrection = ctx.output("symbolCorrection");
            REQUIRE(preambleChannel.shape() == Shape{kMaximumCarriers});
            REQUIRE(payloadChannel.shape() == Shape{kMaximumCarriers});

            const F64 preambleError = EqualizationError(spectra, preambleChannel, ctx.output("preambleCellMap"),
                                                        nullptr);
            const F64 payloadError = EqualizationError(spectra, payloadChannel, ctx.output("payloadCellMap"),
                                                       &symbolCorrection);
            INFO("Preamble error " << preambleError << ", payload error " << payloadError);
            REQUIRE(preambleError < kPreambleErrorLimit);
            REQUIRE(payloadError < kPayloadErrorLimit);

            for (U64 row = 0; row < 2; ++row) {
                REQUIRE(symbolCorrection.at<F32>(row, 0) == 1.0f);
                REQUIRE(symbolCorrection.at<F32>(row, 1) == 0.0f);
                REQUIRE(symbolCorrection.at<F32>(row, 2) == 0.0f);
                REQUIRE(symbolCorrection.at<F32>(row, 3) == 1.0f);
            }

            const auto firstDrift = SymbolDrift(1);
            for (U64 row = 2; row < kRows; ++row) {
                INFO("Row " << row);
                const auto drift = SymbolDrift(row);
                const F64 phase = std::remainder(drift[1] - firstDrift[1], 2.0 * std::numbers::pi);
                REQUIRE(std::abs(symbolCorrection.at<F32>(row, 0) - drift[0] / firstDrift[0]) < kCorrectionTolerance);
                REQUIRE(std::abs(symbolCorrection.at<F32>(row, 1) - phase) < kCorrectionTolerance);
                REQUIRE(std::abs(symbolCorrection.at<F32>(row, 2) - (drift[2] - firstDrift[2])) < kCorrectionTolerance);
                REQUIRE(symbolCorrection.at<F32>(row, 3) == 1.0f);
            }
        }
    }
}

TEST_CASE("Atsc3ChannelEstimator - Every implementation matches the CPU estimate",
          "[modules][atsc3_channel_estimator][parity]") {
    TestContext layoutCtx("atsc3_channel_estimator", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    layoutCtx.setConfig(Modules::Atsc3ChannelEstimator{});
    Tensor empty;
    REQUIRE(empty.create(DeviceType::CPU, DataType::CF32, {kRows, kFftSize}) == Result::SUCCESS);
    layoutCtx.setInput("spectra", empty);
    REQUIRE(layoutCtx.run() == Result::SUCCESS);
    Tensor spectra = MakeSpectra(layoutCtx.output("preambleCellMap"), layoutCtx.output("payloadCellMap"));

    TestContext referenceCtx("atsc3_channel_estimator", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    referenceCtx.setConfig(Modules::Atsc3ChannelEstimator{});
    referenceCtx.setInput("spectra", spectra);
    REQUIRE(referenceCtx.run() == Result::SUCCESS);

    std::vector<CF32> preambleReference(kMaximumCarriers);
    std::vector<CF32> payloadReference(kMaximumCarriers);
    for (U64 carrier = 0; carrier < kMaximumCarriers; ++carrier) {
        preambleReference[carrier] = referenceCtx.output("preambleChannel").at<CF32>(carrier);
        payloadReference[carrier] = referenceCtx.output("payloadChannel").at<CF32>(carrier);
    }
    std::vector<F32> correctionReference(kRows * kCorrectionFields);
    for (U64 index = 0; index < correctionReference.size(); ++index) {
        correctionReference[index] = referenceCtx.output("symbolCorrection").at<F32>(index / kCorrectionFields,
                                                                                      index % kCorrectionFields);
    }
    const Tensor& preambleCellMap = layoutCtx.output("preambleCellMap");
    const Tensor& payloadCellMap = layoutCtx.output("payloadCellMap");

    for (const auto& impl : Registry::ListAvailableModules("atsc3_channel_estimator")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("atsc3_channel_estimator", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::Atsc3ChannelEstimator{});
            ctx.setInput("spectra", spectra);
            REQUIRE(ctx.run() == Result::SUCCESS);

            REQUIRE(RelativeDifference(ctx.output("preambleChannel"), preambleReference) < kParityTolerance);
            REQUIRE(RelativeDifference(ctx.output("payloadChannel"), payloadReference) < kParityTolerance);
            for (U64 index = 0; index < correctionReference.size(); ++index) {
                const F32 value = ctx.output("symbolCorrection").at<F32>(index / kCorrectionFields,
                                                                        index % kCorrectionFields);
                REQUIRE(std::abs(value - correctionReference[index]) < kParityTolerance);
            }

            const Tensor& outputPreambleCellMap = ctx.output("preambleCellMap");
            const Tensor& outputPayloadCellMap = ctx.output("payloadCellMap");
            REQUIRE(outputPreambleCellMap.size() == preambleCellMap.size());
            REQUIRE(outputPayloadCellMap.size() == payloadCellMap.size());
            for (U64 index = 0; index < preambleCellMap.size(); ++index) {
                REQUIRE(outputPreambleCellMap.at<U32>(index) == preambleCellMap.at<U32>(index));
            }
            for (U64 index = 0; index < payloadCellMap.size(); ++index) {
                REQUIRE(outputPayloadCellMap.at<U32>(index) == payloadCellMap.at<U32>(index));
            }
        }
    }
}

TEST_CASE("Atsc3ChannelEstimator - Validation rejects invalid layouts and shapes",
          "[modules][atsc3_channel_estimator][validation]") {
    Tensor spectra;
    REQUIRE(spectra.create(DeviceType::CPU, DataType::CF32, {kRows, kFftSize}) == Result::SUCCESS);

    Modules::Atsc3ChannelEstimator smallFft;
    smallFft.fftSize = 4096;
    RequireEstimatorValidationError(smallFft, spectra);

    Modules::Atsc3ChannelEstimator wideGuard;
    wideGuard.guardInterval = kFftSize;
    RequireEstimatorValidationError(wideGuard, spectra);

    Modules::Atsc3ChannelEstimator noPreamble;
    noPreamble.preambleSymbols = 0;
    RequireEstimatorValidationError(noPreamble, spectra);

    Modules::Atsc3ChannelEstimator noPayload;
    noPayload.payloadSymbols = 0;
    RequireEstimatorValidationError(noPayload, spectra);

    Modules::Atsc3ChannelEstimator oddSpacing;
    oddSpacing.preamblePilotSpacing = 4;
    RequireEstimatorValidationError(oddSpacing, spectra);

    Modules::Atsc3ChannelEstimator wideReduction;
    wideReduction.reducedCarriers = 5;
    RequireEstimatorValidationError(wideReduction, spectra);

    Modules::Atsc3ChannelEstimator widePreambleReduction;
    widePreambleReduction.preambleReducedCarriers = 5;
    RequireEstimatorValidationError(widePreambleReduction, spectra);

    Modules::Atsc3ChannelEstimator unknownPattern;
    unknownPattern.pilotPattern = "SP5_2";
    RequireEstimatorValidationError(unknownPattern, spectra);

    Modules::Atsc3ChannelEstimator fourSymbolPattern;
    fourSymbolPattern.pilotPattern = "SP12_4";
    RequireEstimatorValidationError(fourSymbolPattern, spectra);

    Modules::Atsc3ChannelEstimator strongBoost;
    strongBoost.pilotBoost = 5;
    RequireEstimatorValidationError(strongBoost, spectra);

    Modules::Atsc3ChannelEstimator nullWithoutBoundary;
    nullWithoutBoundary.boundaryFirst = false;
    nullWithoutBoundary.boundaryLast = false;
    nullWithoutBoundary.boundaryNullCells = 2;
    RequireEstimatorValidationError(nullWithoutBoundary, spectra);

    Modules::Atsc3ChannelEstimator allNull;
    allNull.boundaryNullCells = 25152;
    RequireEstimatorValidationError(allNull, spectra);

    Tensor shortFrame;
    REQUIRE(shortFrame.create(DeviceType::CPU, DataType::CF32, {kRows - 1, kFftSize}) == Result::SUCCESS);
    RequireEstimatorValidationError(Modules::Atsc3ChannelEstimator{}, shortFrame);

    Tensor realSpectra;
    REQUIRE(realSpectra.create(DeviceType::CPU, DataType::F32, {kRows, kFftSize}) == Result::SUCCESS);
    RequireEstimatorValidationError(Modules::Atsc3ChannelEstimator{}, realSpectra);
}
