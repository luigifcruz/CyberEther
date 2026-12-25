#include "module_impl.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string_view>

namespace Jetstream::Modules {

namespace {

constexpr U64 kFirstPreambleReducedCarriers = 4;
constexpr U64 kMaximumReducedCarriers = 4;
constexpr U64 kMaximumPilotBoost = 4;
constexpr U64 kMaximumRows = U64{1} << 16;
constexpr F64 kContinualPilotPower = 8.52;
constexpr U32 kReferenceSeed = 0x1B;
constexpr U32 kReferenceFeedbackBit = 12;

constexpr std::array<U32, 192> kCommonContinualPilots32k = {
    236, 316, 356, 412, 668, 716, 868, 1100, 1228, 1268, 1340, 1396,
    1876, 1916, 2140, 2236, 2548, 2644, 2716, 2860, 3004, 3164, 3236, 3436,
    3460, 3700, 3836, 4028, 4124, 4132, 4156, 4316, 4636, 5012, 5132, 5140,
    5332, 5372, 5500, 5524, 5788, 6004, 6020, 6092, 6428, 6452, 6500, 6740,
    7244, 7316, 7372, 7444, 7772, 7844, 7924, 8020, 8164, 8308, 8332, 8348,
    8788, 8804, 9116, 9140, 9292, 9412, 9436, 9604, 10076, 10204, 10340, 10348,
    10420, 10660, 10684, 10708, 11068, 11132, 11228, 11356, 11852, 11860, 11884, 12044,
    12116, 12164, 12268, 12316, 12700, 12772, 12820, 12988, 13300, 13340, 13564, 13780,
    13868, 14084, 14308, 14348, 14660, 14828, 14876, 14948, 15332, 15380, 15484, 15532,
    15604, 15764, 15788, 15796, 16292, 16420, 16516, 16580, 16940, 16964, 16988, 17228,
    17300, 17308, 17444, 17572, 18044, 18212, 18236, 18356, 18508, 18532, 18844, 18860,
    19300, 19316, 19340, 19484, 19628, 19724, 19804, 19876, 20204, 20276, 20332, 20404,
    20908, 21148, 21196, 21220, 21556, 21628, 21644, 21860, 22124, 22148, 22276, 22316,
    22508, 22516, 22636, 23012, 23332, 23492, 23516, 23524, 23620, 23812, 23948, 24188,
    24212, 24412, 24484, 24644, 24788, 24932, 25004, 25100, 25412, 25508, 25732, 25772,
    26252, 26308, 26380, 26420, 26548, 26780, 26932, 26980, 27236, 27292, 27332, 27412,
};

struct CarrierCount {
    U64 fftSize;
    U64 maximumCarriers;
    U64 reductionUnit;
};

constexpr std::array<CarrierCount, 3> kCarrierCounts = {{
    {8192, 6913, 96},
    {16384, 13825, 192},
    {32768, 27649, 384},
}};

struct PreamblePilotPower {
    U64 fftSize;
    U64 spacing;
    F64 power;
};

constexpr std::array<PreamblePilotPower, 19> kPreamblePilotPowers = {{
    {8192, 16, 5.30}, {8192, 8, 3.60}, {8192, 6, 2.90}, {8192, 4, 1.80}, {8192, 3, 0.90},
    {16384, 32, 6.80}, {16384, 16, 5.30}, {16384, 12, 4.60}, {16384, 8, 3.60}, {16384, 6, 2.90},
    {16384, 4, 2.10}, {16384, 3, 1.30},
    {32768, 32, 6.80}, {32768, 24, 6.20}, {32768, 16, 5.30}, {32768, 12, 4.60}, {32768, 8, 4.00},
    {32768, 6, 3.20}, {32768, 3, 1.30},
}};

struct AdditionalPilots {
    U32 carrier;
    bool oddReduction;
};

struct PilotPattern {
    std::string_view name;
    U64 spacing;
    U64 period;
    std::array<F64, kMaximumPilotBoost + 1> boostPower;
    AdditionalPilots fft32k;
    AdditionalPilots fft16k;
    AdditionalPilots fft8k;
};

constexpr std::array<PilotPattern, 8> kPilotPatterns = {{
    {"SP3_2", 3, 2, {0.0, 0.0, 1.4, 2.2, 2.9}, {6939, true}, {3471, true}, {1731, true}},
    {"SP4_2", 4, 2, {0.0, 0.6, 2.1, 3.0, 3.6}, {6932, true}, {3460, true}, {1732, true}},
    {"SP6_2", 6, 2, {0.0, 1.6, 3.1, 4.0, 4.6}, {6942, true}, {3462, true}, {1734, true}},
    {"SP8_2", 8, 2, {0.0, 2.2, 3.8, 4.6, 5.3}, {6920, true}, {3464, true}, {1736, true}},
    {"SP12_2", 12, 2, {0.0, 3.2, 4.7, 5.6, 6.2}, {6924, true}, {3468, true}, {1740, true}},
    {"SP16_2", 16, 2, {0.0, 3.8, 5.3, 6.2, 6.8}, {6928, true}, {3472, true}, {1744, true}},
    {"SP24_2", 24, 2, {0.0, 4.7, 6.2, 7.1, 7.7}, {6936, true}, {3480, true}, {1752, true}},
    {"SP32_2", 32, 2, {0.0, 5.4, 6.9, 7.7, 8.4}, {6944, true}, {3488, true}, {1696, false}},
}};

F64 Amplitude(const F64 power) {
    return std::pow(10.0, power / 20.0);
}

const CarrierCount* FindCarrierCount(const U64 fftSize) {
    for (const auto& entry : kCarrierCounts) {
        if (entry.fftSize == fftSize) {
            return &entry;
        }
    }

    return nullptr;
}

const PreamblePilotPower* FindPreamblePilotPower(const U64 fftSize, const U64 spacing) {
    for (const auto& entry : kPreamblePilotPowers) {
        if (entry.fftSize == fftSize && entry.spacing == spacing) {
            return &entry;
        }
    }

    return nullptr;
}

const PilotPattern* FindPilotPattern(const std::string& name) {
    for (const auto& entry : kPilotPatterns) {
        if (entry.name == name) {
            return &entry;
        }
    }

    return nullptr;
}

std::vector<U32> CommonContinualPilots(const U64 fftSize) {
    const U64 decimation = 32768 / fftSize;
    std::vector<U32> carriers;
    for (U64 index = 0; index < kCommonContinualPilots32k.size(); index += decimation) {
        carriers.push_back(static_cast<U32>((kCommonContinualPilots32k[index] + decimation - 1) / decimation));
    }

    return carriers;
}

std::optional<U32> AdditionalContinualPilot(const PilotPattern& pattern, const U64 fftSize, const U64 reducedCarriers) {
    const AdditionalPilots& pilots = (fftSize == 32768) ? pattern.fft32k : (fftSize == 16384) ? pattern.fft16k
                                                                                              : pattern.fft8k;
    if (!pilots.oddReduction && (reducedCarriers % 2) == 1) {
        return std::nullopt;
    }

    return pilots.carrier;
}

}  // namespace

Atsc3ChannelEstimatorImpl::SymbolPlan Atsc3ChannelEstimatorImpl::BuildSymbolPlan(const Layout& layout,
                                                                                  const U64 row) {
    enum class Cell : U8 { Data, Pilot, ContinualPilot };

    const bool preamble = row < layout.preambleSymbols;
    const U64 symbol = preamble ? row : row - layout.preambleSymbols;
    const U64 carriers = !preamble ? layout.payloadCarriers
                                   : (symbol == 0) ? layout.firstPreambleCarriers : layout.preambleCarriers;
    const U64 offset = (layout.maximumCarriers - carriers) / 2;
    const bool boundary = !preamble && ((symbol == 0 && layout.boundaryFirst) ||
                                        (symbol + 1 == layout.payloadSymbols && layout.boundaryLast));

    std::vector<Cell> cells(carriers, Cell::Data);
    for (U64 carrier = 0; carrier < carriers; ++carrier) {
        if (preamble) {
            if (carrier % layout.preamblePilotSpacing == 0) {
                cells[carrier] = Cell::Pilot;
            }
        } else if (boundary) {
            if (carrier % layout.pilotSpacing == 0) {
                cells[carrier] = Cell::Pilot;
            }
        } else if (carrier % (layout.pilotSpacing * layout.pilotPeriod) ==
                   layout.pilotSpacing * (symbol % layout.pilotPeriod)) {
            cells[carrier] = Cell::Pilot;
        }
    }

    if (!preamble) {
        cells.front() = Cell::Pilot;
        cells.back() = Cell::Pilot;
        if (layout.additionalContinualPilot && *layout.additionalContinualPilot < carriers) {
            cells[*layout.additionalContinualPilot] = Cell::Pilot;
        }
    }

    for (const U32 absolute : layout.commonContinualPilots) {
        if (absolute >= offset && absolute - offset < carriers) {
            cells[absolute - offset] = Cell::ContinualPilot;
        }
    }

    const F64 pilotAmplitude = preamble ? layout.preamblePilotAmplitude : layout.pilotAmplitude;
    const F64 continualAmplitude = Amplitude(kContinualPilotPower);

    SymbolPlan plan;
    U32 reference = kReferenceSeed;
    for (U64 carrier = 0; carrier < carriers; ++carrier) {
        const U32 bit = reference & 1u;
        const U32 feedback = (reference ^ (reference >> 1) ^ (reference >> 3) ^ (reference >> 4)) & 1u;
        reference = (reference >> 1) | (feedback << kReferenceFeedbackBit);

        const U32 absolute = static_cast<U32>(carrier + offset);
        if (cells[carrier] == Cell::Data) {
            plan.dataCarriers.push_back(absolute);
            continue;
        }

        const F64 amplitude = (cells[carrier] == Cell::ContinualPilot) ? continualAmplitude : pilotAmplitude;
        plan.pilotCarriers.push_back(absolute);
        plan.pilotAmplitudes.push_back(amplitude);
        plan.pilotValues.push_back(amplitude * (1.0 - 2.0 * static_cast<F64>(bit)));
    }

    if (boundary && layout.boundaryNullCells > 0) {
        const U64 lowNull = layout.boundaryNullCells / 2;
        const U64 highNull = layout.boundaryNullCells - lowNull;
        plan.dataCarriers.erase(plan.dataCarriers.end() - static_cast<std::ptrdiff_t>(highNull),
                                plan.dataCarriers.end());
        plan.dataCarriers.erase(plan.dataCarriers.begin(),
                                plan.dataCarriers.begin() + static_cast<std::ptrdiff_t>(lowNull));
    }

    return plan;
}

void Atsc3ChannelEstimatorImpl::writeCellMaps(U32* preambleEntries, U32* payloadEntries) const {
    for (U64 row = 0; row < layout.preambleSymbols; ++row) {
        for (const U32 carrier : plans[row].dataCarriers) {
            *preambleEntries++ = static_cast<U32>(row << kCarrierBits) | carrier;
        }
    }

    for (U64 row = layout.preambleSymbols; row < plans.size(); ++row) {
        for (const U32 carrier : plans[row].dataCarriers) {
            *payloadEntries++ = static_cast<U32>(row << kCarrierBits) | carrier;
        }
    }
}

Result Atsc3ChannelEstimatorImpl::validate() {
    validatedLayout = {};
    validatedPlans.clear();

    const auto& config = *candidate();

    const CarrierCount* carrierCount = FindCarrierCount(config.fftSize);
    if (carrierCount == nullptr) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] FFT size ({}) must be 8192, 16384 or 32768.", config.fftSize);
        return Result::ERROR;
    }

    if (config.guardInterval == 0 || config.guardInterval >= config.fftSize) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Guard interval ({}) must be above zero and below the FFT size.",
                  config.guardInterval);
        return Result::ERROR;
    }

    if (config.preambleSymbols == 0) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Preamble symbols cannot be zero.");
        return Result::ERROR;
    }

    if (config.payloadSymbols == 0) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Payload symbols cannot be zero.");
        return Result::ERROR;
    }

    if (config.preambleSymbols + config.payloadSymbols > kMaximumRows) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Preamble and payload symbols ({}) exceed {}.",
                  config.preambleSymbols + config.payloadSymbols, kMaximumRows);
        return Result::ERROR;
    }

    const PreamblePilotPower* preamblePower = FindPreamblePilotPower(config.fftSize, config.preamblePilotSpacing);
    if (preamblePower == nullptr) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Preamble pilot spacing ({}) is not defined for FFT size {}.",
                  config.preamblePilotSpacing, config.fftSize);
        return Result::ERROR;
    }

    if (config.preambleReducedCarriers > kMaximumReducedCarriers) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Preamble reduced carriers ({}) must be between 0 and {}.",
                  config.preambleReducedCarriers, kMaximumReducedCarriers);
        return Result::ERROR;
    }

    const PilotPattern* pattern = FindPilotPattern(config.pilotPattern);
    if (pattern == nullptr) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Unsupported pilot pattern '{}'.", config.pilotPattern);
        return Result::ERROR;
    }

    if (config.pilotBoost > kMaximumPilotBoost) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Pilot boost ({}) must be between 0 and {}.",
                  config.pilotBoost, kMaximumPilotBoost);
        return Result::ERROR;
    }

    if (config.reducedCarriers > kMaximumReducedCarriers) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Reduced carriers ({}) must be between 0 and {}.",
                  config.reducedCarriers, kMaximumReducedCarriers);
        return Result::ERROR;
    }

    if (!config.boundaryFirst && !config.boundaryLast && config.boundaryNullCells > 0) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Boundary null cells ({}) need a boundary symbol.",
                  config.boundaryNullCells);
        return Result::ERROR;
    }

    Layout candidateLayout;
    candidateLayout.fftSize = config.fftSize;
    candidateLayout.guardInterval = config.guardInterval;
    candidateLayout.maximumCarriers = carrierCount->maximumCarriers;
    candidateLayout.preambleSymbols = config.preambleSymbols;
    candidateLayout.firstPreambleCarriers = carrierCount->maximumCarriers -
                                            kFirstPreambleReducedCarriers * carrierCount->reductionUnit;
    candidateLayout.preambleCarriers = carrierCount->maximumCarriers -
                                       config.preambleReducedCarriers * carrierCount->reductionUnit;
    candidateLayout.preamblePilotSpacing = config.preamblePilotSpacing;
    candidateLayout.preamblePilotAmplitude = Amplitude(preamblePower->power);
    candidateLayout.payloadSymbols = config.payloadSymbols;
    candidateLayout.payloadCarriers = carrierCount->maximumCarriers - config.reducedCarriers * carrierCount->reductionUnit;
    candidateLayout.pilotSpacing = pattern->spacing;
    candidateLayout.pilotPeriod = pattern->period;
    candidateLayout.pilotAmplitude = Amplitude(pattern->boostPower[config.pilotBoost]);
    candidateLayout.boundaryFirst = config.boundaryFirst;
    candidateLayout.boundaryLast = config.boundaryLast;
    candidateLayout.commonContinualPilots = CommonContinualPilots(config.fftSize);
    candidateLayout.additionalContinualPilot = AdditionalContinualPilot(*pattern, config.fftSize,
                                                                        config.reducedCarriers);

    if (config.boundaryFirst || config.boundaryLast) {
        const U64 boundaryRow = config.preambleSymbols + (config.boundaryFirst ? 0 : config.payloadSymbols - 1);
        const U64 boundaryCells = BuildSymbolPlan(candidateLayout, boundaryRow).dataCarriers.size();
        if (config.boundaryNullCells >= boundaryCells) {
            JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Boundary null cells ({}) must be below the {} boundary "
                      "data cells.", config.boundaryNullCells, boundaryCells);
            return Result::ERROR;
        }
    }
    candidateLayout.boundaryNullCells = config.boundaryNullCells;

    if (inputs().contains("spectra")) {
        const Tensor& spectraTensor = inputs().at("spectra").tensor;
        if (spectraTensor.validShape() && spectraTensor.size() > 0) {
            const Shape expected = {config.preambleSymbols + config.payloadSymbols, config.fftSize};
            if (spectraTensor.shape() != expected) {
                JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR] Input 'spectra' shape {} must be {}.",
                          spectraTensor.shape(), expected);
                return Result::ERROR;
            }
        }
    }

    for (U64 row = 0; row < config.preambleSymbols + config.payloadSymbols; ++row) {
        validatedPlans.push_back(BuildSymbolPlan(candidateLayout, row));
    }

    validatedLayout = std::move(candidateLayout);

    return Result::SUCCESS;
}

Result Atsc3ChannelEstimatorImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("spectra"));
    JST_CHECK(defineInterfaceOutput("preambleChannel"));
    JST_CHECK(defineInterfaceOutput("preambleCellMap"));
    JST_CHECK(defineInterfaceOutput("payloadChannel"));
    JST_CHECK(defineInterfaceOutput("payloadCellMap"));
    JST_CHECK(defineInterfaceOutput("symbolCorrection"));

    return Result::SUCCESS;
}

Result Atsc3ChannelEstimatorImpl::create() {
    spectra = inputs().at("spectra").tensor;
    layout = validatedLayout;
    plans = validatedPlans;

    activeStart = (layout.fftSize - layout.maximumCarriers + 1) / 2;
    const U64 widestPreamble = std::max(layout.firstPreambleCarriers,
                                        layout.preambleSymbols > 1 ? layout.preambleCarriers : U64{0});
    preambleStart = (layout.maximumCarriers - widestPreamble) / 2;
    preambleEnd = preambleStart + widestPreamble;
    payloadStart = (layout.maximumCarriers - layout.payloadCarriers) / 2;
    payloadEnd = payloadStart + layout.payloadCarriers;

    const F64 guard = static_cast<F64>(layout.guardInterval);
    preambleWindowStart = -static_cast<I64>(std::llround(kPreambleWindowLead * guard));
    preambleWindowLength = static_cast<U64>(std::llround(kPreambleWindowSpan * guard));
    payloadWindowStart = -static_cast<I64>(std::llround(kPayloadWindowLead * guard));
    payloadWindowLength = static_cast<U64>(std::llround(kPayloadWindowSpan * guard));

    U64 preambleCells = 0;
    U64 payloadCells = 0;
    std::vector<U64> payloadSymbolCells;
    for (U64 row = 0; row < plans.size(); ++row) {
        if (row < layout.preambleSymbols) {
            preambleCells += plans[row].dataCarriers.size();
        } else {
            payloadCells += plans[row].dataCarriers.size();
            payloadSymbolCells.push_back(plans[row].dataCarriers.size());
        }
    }

    JST_CHECK(preambleChannel.create(device(), DataType::CF32, {layout.maximumCarriers}));
    outputs()["preambleChannel"].produced(name(), "preambleChannel", preambleChannel);

    Buffer::Config cellMapConfig{};
    cellMapConfig.residency = Residency::Shared;

    JST_CHECK(preambleCellMap.create(device(), DataType::U32, {preambleCells}, cellMapConfig));
    outputs()["preambleCellMap"].produced(name(), "preambleCellMap", preambleCellMap);

    JST_CHECK(payloadChannel.create(device(), DataType::CF32, {layout.maximumCarriers}));
    outputs()["payloadChannel"].produced(name(), "payloadChannel", payloadChannel);

    JST_CHECK(payloadCellMap.create(device(), DataType::U32, {payloadCells}, cellMapConfig));
    JST_CHECK(payloadCellMap.setAttribute("symbolCells", payloadSymbolCells));
    outputs()["payloadCellMap"].produced(name(), "payloadCellMap", payloadCellMap);

    JST_CHECK(symbolCorrection.create(device(), DataType::F32,
                                      {layout.preambleSymbols + layout.payloadSymbols, kCorrectionFields}));
    outputs()["symbolCorrection"].produced(name(), "symbolCorrection", symbolCorrection);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
