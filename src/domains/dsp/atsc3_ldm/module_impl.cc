#include "module_impl.hh"

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>

#include <jetstream/memory/attributes.hh>
#include <jetstream/memory/axis.hh>
#include <jetstream/tools/numeric.hh>

namespace Jetstream::Modules {

namespace {

constexpr U64 kMaximumInjectionLevel = 30;
constexpr U64 kHalfDbThreshold = 10;
constexpr U64 kWholeDbOffset = 5;
constexpr U64 kSpareEnhancedRows = 2;
constexpr U64 kMaximumOutputCells = std::numeric_limits<I64>::max() / sizeof(CF32);

constexpr std::array<CF32, 4> kAtsc3Qpsk = {{
    {1.0f, 1.0f}, {-1.0f, 1.0f}, {1.0f, -1.0f}, {-1.0f, -1.0f},
}};

constexpr std::array<CF32, 4> kNuc16Rate10Of15Quadrant = {{
    {0.4487f, 1.1657f}, {1.2080f, 0.5377f}, {0.2213f, 0.4416f}, {0.6186f, 0.2544f},
}};

bool CoreBitsPerCellOf(const std::string& constellation, U64& bitsPerCell) {
    if (constellation == "atsc3_qpsk") {
        bitsPerCell = 2;
        return true;
    }
    if (constellation == "16nuc_10_15") {
        bitsPerCell = 4;
        return true;
    }

    return false;
}

void InjectionScales(const U64 level, F32& cellScale, F32& coreScale) {
    const F64 injectionDb = (level < kHalfDbThreshold) ? 0.5 * static_cast<F64>(level)
                                                       : static_cast<F64>(level - kWholeDbOffset);
    const F64 alpha = std::pow(10.0, -injectionDb / 20.0);
    const F64 inverseAlpha = 1.0 / alpha;
    const F64 inverseBeta = std::sqrt(1.0 + alpha * alpha);
    cellScale = static_cast<F32>(inverseBeta * inverseAlpha);
    coreScale = static_cast<F32>(inverseAlpha);
}

}  // namespace

Result Atsc3LdmImpl::validate() {
    validatedCoreBitsPerCell = 0;
    validatedCoreRowCount = 0;
    validatedCoreBlockLength = 0;
    validatedEnhancedRowCount = 0;
    validatedOutputSize = 0;
    validatedReliability = inputs().contains("reliability");

    const auto& config = *candidate();

    if (!CoreBitsPerCellOf(config.coreConstellation, validatedCoreBitsPerCell)) {
        JST_ERROR("[MODULE_ATSC3_LDM] Unsupported core constellation '{}'.", config.coreConstellation);
        return Result::ERROR;
    }

    if (config.enhancedBlockLength == 0) {
        JST_ERROR("[MODULE_ATSC3_LDM] Enhanced block length cannot be zero.");
        return Result::ERROR;
    }

    if (!inputs().contains("cells")) {
        return Result::SUCCESS;
    }

    const Tensor& cellsTensor = inputs().at("cells").tensor;
    if (!cellsTensor.validShape() || cellsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (cellsTensor.rank() != 2) {
        JST_ERROR("[MODULE_ATSC3_LDM] Input 'cells' must have rank 2 ({}).", cellsTensor.rank());
        return Result::ERROR;
    }

    validatedCoreRowCount = cellsTensor.shape(0);
    validatedCoreBlockLength = cellsTensor.shape(1);
    validatedEnhancedRowCount = cellsTensor.size() / config.enhancedBlockLength + kSpareEnhancedRows;

    if (!detail::CheckedMultiply(validatedEnhancedRowCount, config.enhancedBlockLength, validatedOutputSize)) {
        JST_ERROR("[MODULE_ATSC3_LDM] Enhanced block length ({}) overflows the output size.",
                  config.enhancedBlockLength);
        return Result::ERROR;
    }

    if (validatedOutputSize > kMaximumOutputCells) {
        JST_ERROR("[MODULE_ATSC3_LDM] Enhanced block length ({}) needs {} output cells, more than {}.",
                  config.enhancedBlockLength, validatedOutputSize, kMaximumOutputCells);
        return Result::ERROR;
    }

    U64 coreRowBits = 0;
    if (!detail::CheckedMultiply(validatedCoreBlockLength, validatedCoreBitsPerCell, coreRowBits)) {
        JST_ERROR("[MODULE_ATSC3_LDM] Input 'cells' row length ({}) overflows the core bit count.",
                  validatedCoreBlockLength);
        return Result::ERROR;
    }

    if (inputs().contains("coreBits")) {
        const Tensor& bitsTensor = inputs().at("coreBits").tensor;
        if (bitsTensor.validShape() && bitsTensor.size() > 0) {
            if (bitsTensor.rank() != 2) {
                JST_ERROR("[MODULE_ATSC3_LDM] Input 'coreBits' must have rank 2 ({}).", bitsTensor.rank());
                return Result::ERROR;
            }
            const Shape expectedShape = {validatedCoreRowCount, coreRowBits};
            if (bitsTensor.shape() != expectedShape) {
                JST_ERROR("[MODULE_ATSC3_LDM] Input 'coreBits' shape {} must match {}.",
                          bitsTensor.shape(), expectedShape);
                return Result::ERROR;
            }
        }
    }

    if (inputs().contains("reliability")) {
        const Tensor& reliabilityTensor = inputs().at("reliability").tensor;
        if (reliabilityTensor.validShape() && reliabilityTensor.size() > 0 &&
            reliabilityTensor.shape() != cellsTensor.shape()) {
            JST_ERROR("[MODULE_ATSC3_LDM] Input 'reliability' shape {} must match 'cells' shape {}.",
                      reliabilityTensor.shape(), cellsTensor.shape());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc3LdmImpl::define() {
    JST_CHECK(defineInterfaceInput("cells"));
    JST_CHECK(defineInterfaceInput("coreBits"));
    if (inputs().contains("reliability")) {
        JST_CHECK(defineInterfaceInput("reliability"));
    }
    JST_CHECK(defineInterfaceOutput("cells"));
    if (inputs().contains("reliability")) {
        JST_CHECK(defineInterfaceOutput("reliability"));
    }

    return Result::SUCCESS;
}

Result Atsc3LdmImpl::create() {
    cells = inputs().at("cells").tensor;
    coreBits = inputs().at("coreBits").tensor;
    hasReliability = validatedReliability && inputs().at("reliability").tensor.size() > 0;
    if (hasReliability) {
        reliability = inputs().at("reliability").tensor;
    }
    coreBitsPerCell = validatedCoreBitsPerCell;
    coreRowCount = validatedCoreRowCount;
    coreBlockLength = validatedCoreBlockLength;
    enhancedRowCount = validatedEnhancedRowCount;

    JST_CHECK(constellationCpu.create(DeviceType::CPU, DataType::CF32, {U64{1} << coreBitsPerCell}));
    CF32* points = constellationCpu.data<CF32>();
    if (coreConstellation == "atsc3_qpsk") {
        for (U64 index = 0; index < kAtsc3Qpsk.size(); ++index) {
            points[index] = kAtsc3Qpsk[index] / std::numbers::sqrt2_v<F32>;
        }
    } else {
        const U64 quadrantPoints = kNuc16Rate10Of15Quadrant.size();
        for (U64 index = 0; index < quadrantPoints; ++index) {
            const CF32 point = kNuc16Rate10Of15Quadrant[index];
            points[index] = point;
            points[quadrantPoints + index] = {-point.real(), point.imag()};
            points[2 * quadrantPoints + index] = {point.real(), -point.imag()};
            points[3 * quadrantPoints + index] = {-point.real(), -point.imag()};
        }
    }

    output = Tensor();
    JST_CHECK(output.create(device(), DataType::CF32, {enhancedRowCount, enhancedBlockLength}));
    JST_CHECK(output.propagateAttributes(cells));
    JST_CHECK(output.removeAttribute("blockOrigin"));
    JST_CHECK(output.removeAttribute("enhancedBlockStart"));
    JST_CHECK(SetSignalAxes(output, {.sample = Index{1}, .batch = Index{0}}));

    state = std::make_shared<Atsc3LdmState>();
    JST_CHECK(output.setDerivedAttribute("packetCount", [state = state]() -> std::any {
        return state->packetCount.load(std::memory_order_relaxed);
    }));
    JST_CHECK(output.setDerivedAttribute("restartCount", [state = state]() -> std::any {
        return state->restartCount.load(std::memory_order_relaxed);
    }));
    outputs()["cells"].produced(name(), "cells", output);

    if (hasReliability) {
        outputReliability = Tensor();
        JST_CHECK(outputReliability.create(device(), DataType::F32, {enhancedRowCount, enhancedBlockLength}));
        JST_CHECK(outputReliability.propagateAttributes(output));
        outputs()["reliability"].produced(name(), "reliability", outputReliability);
    }

    resetAlignment();

    return Result::SUCCESS;
}

void Atsc3LdmImpl::resetAlignment() {
    state->restartCount.fetch_add(1, std::memory_order_relaxed);
    aligned = false;
    enhancedPhase = 0;
    expectedOrigin = 0;
    carryCount = 0;
}

Result Atsc3LdmImpl::planCancel(Atsc3LdmPlan& plan) {
    std::optional<U64> packetCount;
    std::optional<U64> blockOrigin;
    std::optional<U64> injectionLevel;
    std::optional<U64> restartCount;
    std::any blockStart;
    JST_CHECK(ReadAttribute(cells, "packetCount", packetCount));
    JST_CHECK(ReadAttribute(cells, "blockOrigin", blockOrigin));
    JST_CHECK(ReadAttribute(cells, "plpLdmInjectionLevel", injectionLevel));
    JST_CHECK(ReadAttribute(cells, "restartCount", restartCount));
    JST_CHECK(ReadAttribute(cells, "enhancedBlockStart", blockStart));
    if (blockStart.has_value() && blockStart.type() != typeid(I64)) {
        return AttributeTypeError("enhancedBlockStart", "I64", blockStart);
    }

    plan = {};
    state->packetCount.store(0, std::memory_order_relaxed);

    const U64 readyCore = std::min(packetCount.value_or(coreRowCount), coreRowCount);
    const U64 level = injectionLevel.value_or(0);
    plan.coreRows = readyCore;
    if (readyCore == 0) {
        return Result::SUCCESS;
    }

    if (restartCount != previousRestartCount) {
        resetAlignment();
    }
    previousRestartCount = restartCount;

    const U64 incomingOrigin = blockOrigin.value_or(expectedOrigin);
    const U64 incomingCells = readyCore * coreBlockLength;
    if (aligned && incomingOrigin != expectedOrigin) {
        resetAlignment();
    }

    U64 followingOrigin = 0;
    if (!detail::CheckedAdd(incomingOrigin, incomingCells, followingOrigin)) {
        resetAlignment();
        return Result::SUCCESS;
    }

    if (level > kMaximumInjectionLevel) {
        carryCount = 0;
        expectedOrigin = followingOrigin;
        state->restartCount.fetch_add(1, std::memory_order_relaxed);
        return Result::SUCCESS;
    }

    if (blockStart.has_value()) {
        const I64 signaledStart = std::any_cast<I64>(blockStart);
        if (signaledStart >= 0) {
            const U64 candidatePhase = static_cast<U64>(signaledStart) % enhancedBlockLength;
            if (aligned && candidatePhase != enhancedPhase) {
                resetAlignment();
            }
            if (!aligned) {
                enhancedPhase = candidatePhase;
                aligned = true;
            }
        }
    } else if (!aligned) {
        enhancedPhase = 0;
        aligned = true;
    }

    if (!aligned) {
        return Result::SUCCESS;
    }

    U64 skip = 0;
    if (carryCount == 0) {
        const U64 incomingPhase = incomingOrigin % enhancedBlockLength;
        skip = (incomingPhase <= enhancedPhase) ? enhancedPhase - incomingPhase
                                                : enhancedBlockLength - (incomingPhase - enhancedPhase);
    }

    expectedOrigin = followingOrigin;
    if (skip >= incomingCells) {
        return Result::SUCCESS;
    }

    const U64 usable = incomingCells - skip;
    const U64 total = carryCount + usable;
    const U64 ready = std::min(total / enhancedBlockLength, enhancedRowCount);
    const U64 consumed = ready * enhancedBlockLength;
    const U64 newCarry = (total >= consumed) ? (total - consumed) : 0;

    plan.incomingCells = incomingCells;
    plan.skip = skip;
    plan.oldCarry = carryCount;
    plan.ready = ready;
    plan.newCarry = std::min(newCarry, enhancedBlockLength);
    if (ready > 0) {
        plan.carryWriteOffset = 0;
        plan.carrySourceOffset = skip + consumed - carryCount;
        plan.carryCopyCount = plan.newCarry;
    } else {
        plan.carryWriteOffset = carryCount;
        plan.carrySourceOffset = skip;
        plan.carryCopyCount = usable;
    }
    InjectionScales(level, plan.cellScale, plan.coreScale);

    carryCount = plan.newCarry;
    state->packetCount.store(plan.ready, std::memory_order_relaxed);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
