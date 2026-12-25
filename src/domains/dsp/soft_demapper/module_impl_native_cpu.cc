#include <jetstream/memory/attributes.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kMaxBitsPerSymbol = 8;
constexpr U64 kMaxPoints = U64{1} << kMaxBitsPerSymbol;
constexpr F32 kMinimumMeanReliability = 1e-12f;
constexpr F32 kMinimumNoise = 1e-5f;
constexpr F32 kNegligibleMetric = -60.0f;
constexpr F32 kMinimumProbability = 1e-30f;
constexpr F32 kInfinity = std::numeric_limits<F32>::infinity();

F32 SquaredDistance(const CF32 a, const CF32 b) {
    const F32 real = a.real() - b.real();
    const F32 imag = a.imag() - b.imag();
    return real * real + imag * imag;
}

}  // namespace

struct SoftDemapperImplNativeCpu : public SoftDemapperImpl,
                                   public NativeCpuRuntimeContext,
                                   public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    void computeWeights(const F32* blockReliability);
    F32 estimateNoise(const CF32* blockCells) const;
    void demapMaxLog(CF32 cell, F32 inverseNoise, F32* cellLlrs) const;
    void demapExact(CF32 cell, F32 inverseNoise, F32* cellLlrs) const;

    std::vector<F32> weights;
};

Result SoftDemapperImplNativeCpu::validate() {
    JST_CHECK(SoftDemapperImpl::validate());

    if (!inputs().contains("cells")) {
        return Result::SUCCESS;
    }

    const Tensor& cellsTensor = inputs().at("cells").tensor;
    if (!cellsTensor.validShape() || cellsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (cellsTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER_NATIVE_CPU] Unsupported 'cells' data type: {}.",
                  cellsTensor.dtype());
        return Result::ERROR;
    }

    if (inputs().contains("reliability")) {
        const Tensor& reliabilityTensor = inputs().at("reliability").tensor;
        if (reliabilityTensor.size() > 0 && reliabilityTensor.dtype() != DataType::F32) {
            JST_ERROR("[MODULE_SOFT_DEMAPPER_NATIVE_CPU] Unsupported 'reliability' data type: {}.",
                      reliabilityTensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result SoftDemapperImplNativeCpu::create() {
    JST_CHECK(SoftDemapperImpl::create());

    weights.assign(cellsPerBlock, 1.0f);

    return Result::SUCCESS;
}

void SoftDemapperImplNativeCpu::computeWeights(const F32* blockReliability) {
    if (!blockReliability) {
        std::fill(weights.begin(), weights.end(), 1.0f);
        return;
    }

    F64 sum = 0.0;
    for (U64 cell = 0; cell < cellsPerBlock; ++cell) {
        sum += static_cast<F64>(blockReliability[cell]);
    }
    const F32 mean = std::max(static_cast<F32>(sum / static_cast<F64>(cellsPerBlock)),
                              kMinimumMeanReliability);

    for (U64 cell = 0; cell < cellsPerBlock; ++cell) {
        const F32 relative = std::max(blockReliability[cell] / mean, 0.0f);
        weights[cell] = std::pow(relative, reliabilityExponent);
    }
}

F32 SoftDemapperImplNativeCpu::estimateNoise(const CF32* blockCells) const {
    if (noiseVariance > 0.0f) {
        return noiseVariance;
    }

    const CF32* points = constellationCpu.data<CF32>();
    const U64 pointCount = constellationCpu.size();

    F64 weightedError = 0.0;
    for (U64 cell = 0; cell < cellsPerBlock; ++cell) {
        F32 nearest = kInfinity;
        for (U64 point = 0; point < pointCount; ++point) {
            nearest = std::min(nearest, SquaredDistance(blockCells[cell], points[point]));
        }
        if (std::isfinite(nearest)) {
            weightedError += static_cast<F64>(nearest * weights[cell]);
        }
    }

    return std::max(noiseFactor * static_cast<F32>(weightedError / static_cast<F64>(cellsPerBlock)),
                    kMinimumNoise);
}

void SoftDemapperImplNativeCpu::demapMaxLog(const CF32 cell, const F32 inverseNoise, F32* cellLlrs) const {
    const CF32* points = constellationCpu.data<CF32>();
    const U64 pointCount = constellationCpu.size();

    std::array<F32, kMaxBitsPerSymbol> nearestZero;
    std::array<F32, kMaxBitsPerSymbol> nearestOne;
    nearestZero.fill(kInfinity);
    nearestOne.fill(kInfinity);

    for (U64 point = 0; point < pointCount; ++point) {
        const F32 distance = SquaredDistance(cell, points[point]);
        for (U64 bit = 0; bit < bitsPerSymbol; ++bit) {
            const bool one = (point >> (bitsPerSymbol - 1 - bit)) & 1u;
            F32& nearest = one ? nearestOne[bit] : nearestZero[bit];
            nearest = std::min(nearest, distance);
        }
    }

    for (U64 bit = 0; bit < bitsPerSymbol; ++bit) {
        cellLlrs[bit] = std::clamp((nearestOne[bit] - nearestZero[bit]) * inverseNoise, -llrClip, llrClip);
    }
}

void SoftDemapperImplNativeCpu::demapExact(const CF32 cell, const F32 inverseNoise, F32* cellLlrs) const {
    const CF32* points = constellationCpu.data<CF32>();
    const U64 pointCount = constellationCpu.size();

    std::array<F32, kMaxPoints> metrics;
    F32 maxMetric = -kInfinity;
    for (U64 point = 0; point < pointCount; ++point) {
        metrics[point] = -SquaredDistance(cell, points[point]) * inverseNoise;
        maxMetric = std::max(maxMetric, metrics[point]);
    }

    std::array<F32, kMaxBitsPerSymbol> sumZero = {};
    std::array<F32, kMaxBitsPerSymbol> sumOne = {};
    for (U64 point = 0; point < pointCount; ++point) {
        const F32 delta = metrics[point] - maxMetric;
        if (delta < kNegligibleMetric) {
            continue;
        }
        const F32 probability = std::exp(delta);
        for (U64 bit = 0; bit < bitsPerSymbol; ++bit) {
            const bool one = (point >> (bitsPerSymbol - 1 - bit)) & 1u;
            (one ? sumOne[bit] : sumZero[bit]) += probability;
        }
    }

    for (U64 bit = 0; bit < bitsPerSymbol; ++bit) {
        const F32 llr = std::log(std::max(sumZero[bit], kMinimumProbability)) -
                        std::log(std::max(sumOne[bit], kMinimumProbability));
        cellLlrs[bit] = std::clamp(llr, -llrClip, llrClip);
    }
}

Result SoftDemapperImplNativeCpu::computeSubmit() {
    const CF32* allCells = cells.data<CF32>();
    const F32* allReliability = hasReliability ? reliability.data<F32>() : nullptr;
    F32* allLlrs = llrs.data<F32>();

    std::optional<U64> packetCount;
    if (cells.rank() == 2) {
        JST_CHECK(ReadAttribute(cells, "packetCount", packetCount));
    }
    const U64 activeCount = std::min(packetCount.value_or(batchCount), batchCount);
    for (U64 block = 0; block < activeCount; ++block) {
        const CF32* blockCells = allCells + block * cellsPerBlock;
        const F32* blockReliability = allReliability ? allReliability + block * cellsPerBlock : nullptr;
        F32* blockLlrs = allLlrs + block * cellsPerBlock * bitsPerSymbol;

        computeWeights(blockReliability);
        const F32 noise = estimateNoise(blockCells);

        for (U64 cell = 0; cell < cellsPerBlock; ++cell) {
            CF32 value = blockCells[cell];
            F32 inverseNoise = weights[cell] / noise;
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
                value = {};
                inverseNoise = 0.0f;
            }
            std::array<F32, kMaxBitsPerSymbol> cellLlrs;
            if (exactLogMap) {
                demapExact(value, inverseNoise, cellLlrs.data());
            } else {
                demapMaxLog(value, inverseNoise, cellLlrs.data());
            }
            for (U64 bit = 0; bit < bitsPerSymbol; ++bit) {
                blockLlrs[groupedBits ? bit * cellsPerBlock + cell : cell * bitsPerSymbol + bit] = cellLlrs[bit];
            }
        }
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(SoftDemapperImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
