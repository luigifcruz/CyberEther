#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/memory/attributes.hh>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <optional>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U32 kStateCount = 64;
constexpr U32 kNormalizationPeriod = 64;
constexpr U32 kMinimumClosedSteps = 32;
constexpr F32 kNegativeInfinity = -1e30f;
constexpr F32 kUnreachableMetric = -1e20f;

using Metrics = std::array<F32, kStateCount>;

U8 Parity(const U8 value) {
    return static_cast<U8>(std::popcount(value) & 1);
}

}  // namespace

struct ViterbiDecoderImplNativeCpu : public ViterbiDecoderImpl,
                                     public NativeCpuRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    void advance(Metrics& metrics, std::vector<U8>& survivorTable, bool normalize) const;
    U32 traceStart(const std::vector<U8>& survivorTable, U32 state) const;
    U32 bestTailBitingState(Metrics& metrics);
    void loadRow(U64 row);
    void decodeRow(U8* bits);
    Result decodeService();

    std::array<std::array<std::array<F32, 4>, 2>, kStateCount> branchSigns = {};
    std::vector<U8> survivors;
    std::vector<U8> trialSurvivors;
    std::vector<U8> bestSurvivors;
    std::vector<U8> decodedBits;
    std::vector<F32> motherBits;
    std::vector<U64> profileBlocks;
    std::vector<U64> profileVectors;
    bool profileValid = false;
};

Result ViterbiDecoderImplNativeCpu::validate() {
    JST_CHECK(ViterbiDecoderImpl::validate());

    if (!inputs().contains("llrs")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("llrs").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_VITERBI_DECODER_NATIVE_CPU] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result ViterbiDecoderImplNativeCpu::create() {
    JST_CHECK(ViterbiDecoderImpl::create());

    profileBlocks.clear();
    profileVectors.clear();
    profileValid = false;

    for (U32 nextState = 0; nextState < kStateCount; ++nextState) {
        const U8 bit = static_cast<U8>((nextState >> 5) & 1u);
        const U8 basePrevious = static_cast<U8>((nextState & 31u) << 1);
        for (U32 branch = 0; branch < 2; ++branch) {
            const U8 shiftRegister = static_cast<U8>((bit << 6) | basePrevious | branch);
            for (U32 output = 0; output < rate; ++output) {
                const bool one = Parity(static_cast<U8>(shiftRegister & polynomials[output])) != 0;
                branchSigns[nextState][branch][output] = one ? -1.0f : 1.0f;
            }
        }
    }

    survivors.assign(stepCount * kStateCount, 0);
    if (tailBiting) {
        trialSurvivors.assign(stepCount * kStateCount, 0);
        bestSurvivors.assign(stepCount * kStateCount, 0);
    }
    decodedBits.assign(outputBitCount, 0);
    motherBits.assign(stepCount * rate, 0.0f);

    return Result::SUCCESS;
}

void ViterbiDecoderImplNativeCpu::advance(Metrics& metrics,
                                          std::vector<U8>& survivorTable,
                                          const bool normalize) const {
    const F32* softBits = motherBits.data();
    Metrics next = {};

    for (U64 step = 0; step < stepCount; ++step) {
        const F32* symbol = softBits + step * rate;
        U8* survivorRow = survivorTable.data() + step * kStateCount;
        F32 maxMetric = kNegativeInfinity;

        for (U32 nextState = 0; nextState < kStateCount; ++nextState) {
            const U32 previousZero = (nextState & 31u) << 1;
            const U32 previousOne = previousZero | 1u;

            F32 branchZero = 0.0f;
            F32 branchOne = 0.0f;
            for (U32 output = 0; output < rate; ++output) {
                branchZero += symbol[output] * branchSigns[nextState][0][output];
                branchOne += symbol[output] * branchSigns[nextState][1][output];
            }

            const F32 metricZero = metrics[previousZero] + branchZero;
            const F32 metricOne = metrics[previousOne] + branchOne;
            const bool takeOne = metricOne > metricZero;
            next[nextState] = takeOne ? metricOne : metricZero;
            survivorRow[nextState] = takeOne ? 1u : 0u;
            maxMetric = std::max(maxMetric, next[nextState]);
        }

        if (normalize && (step % kNormalizationPeriod) == kNormalizationPeriod - 1 &&
            maxMetric > kUnreachableMetric) {
            for (F32& metric : next) {
                if (metric > kUnreachableMetric) {
                    metric -= maxMetric;
                }
            }
        }

        metrics = next;
    }
}

U32 ViterbiDecoderImplNativeCpu::traceStart(const std::vector<U8>& survivorTable, U32 state) const {
    for (U64 step = stepCount; step-- > 0;) {
        state = ((state & 31u) << 1) | survivorTable[step * kStateCount + state];
    }

    return state;
}

U32 ViterbiDecoderImplNativeCpu::bestTailBitingState(Metrics& metrics) {
    F32 bestClosedMetric = kNegativeInfinity;
    U32 bestClosedState = 0;
    bool foundClosed = false;
    for (U32 state = 0; state < kStateCount; ++state) {
        if (traceStart(survivors, state) == state && (!foundClosed || metrics[state] > bestClosedMetric)) {
            bestClosedMetric = metrics[state];
            bestClosedState = state;
            foundClosed = true;
        }
    }

    if (foundClosed && stepCount > kMinimumClosedSteps) {
        return bestClosedState;
    }

    F32 bestMetric = kNegativeInfinity;
    U32 bestState = 0;
    for (U32 startState = 0; startState < kStateCount; ++startState) {
        metrics.fill(kNegativeInfinity);
        metrics[startState] = 0.0f;
        advance(metrics, trialSurvivors, false);
        if (metrics[startState] > bestMetric) {
            bestMetric = metrics[startState];
            bestState = startState;
            bestSurvivors.swap(trialSurvivors);
        }
    }
    survivors.swap(bestSurvivors);

    return bestState;
}

void ViterbiDecoderImplNativeCpu::loadRow(const U64 row) {
    const auto value = [&](const U64 index) {
        return (input.rank() == 1) ? input.at<F32>(index) : input.at<F32>(row, index);
    };

    if (keptBits.empty()) {
        for (U64 index = 0; index < rowLength; ++index) {
            motherBits[index] = value(index);
        }
        return;
    }

    U64 received = 0;
    for (U64 index = 0; index < keptBits.size(); ++index) {
        motherBits[index] = keptBits[index] ? value(received++) : 0.0f;
    }
}

void ViterbiDecoderImplNativeCpu::decodeRow(U8* bits) {
    Metrics metrics = {};
    if (tailBiting) {
        metrics.fill(0.0f);
    } else {
        metrics.fill(kNegativeInfinity);
        metrics[0] = 0.0f;
    }

    const U32 passCount = tailBiting ? 2u : 1u;
    for (U32 pass = 0; pass < passCount; ++pass) {
        advance(metrics, survivors, true);
    }

    U32 state = tailBiting ? bestTailBitingState(metrics) : 0u;
    for (U64 step = stepCount; step-- > 0;) {
        if (step < outputBitCount) {
            decodedBits[step] = static_cast<U8>((state >> 5) & 1u);
        }
        state = ((state & 31u) << 1) | survivors[step * kStateCount + state];
    }

    std::memset(bits, 0, outputByteCount);
    if (packBits) {
        for (U64 bit = 0; bit < outputBitCount; ++bit) {
            if (decodedBits[bit] & 1u) {
                bits[bit >> 3] |= static_cast<U8>(1u << (7u - (bit & 7u)));
            }
        }
    } else {
        std::memcpy(bits, decodedBits.data(), outputBitCount);
    }
}

Result ViterbiDecoderImplNativeCpu::decodeService() {
    std::optional<std::vector<U64>> blocks;
    std::optional<std::vector<U64>> vectors;
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(input, "puncturingBlocks", blocks));
    JST_CHECK(ReadAttribute(input, "puncturingVectors", vectors));
    JST_CHECK(ReadAttribute(input, "packetCount", packetCount));

    const std::vector<U64> nextBlocks = blocks.value_or(std::vector<U64>{});
    const std::vector<U64> nextVectors = vectors.value_or(std::vector<U64>{});
    if (nextBlocks != profileBlocks || nextVectors != profileVectors) {
        profileBlocks = nextBlocks;
        profileVectors = nextVectors;
        profileValid = BuildDabPattern(profileBlocks, profileVectors, keptBits) &&
                       static_cast<U64>(std::count(keptBits.begin(), keptBits.end(), 1)) <= rowLength &&
                       keptBits.size() / rate <= kDabMaximumInfoBits + kTailBits;
    }

    U8* allBits = output.data<U8>();
    std::memset(allBits, 0, output.size());
    if (!profileValid) {
        state->bitCount.store(0, std::memory_order_relaxed);
        return Result::SUCCESS;
    }

    stepCount = keptBits.size() / rate;
    outputBitCount = stepCount - kTailBits;
    const U64 rows = std::min(packetCount.value_or(rowCount), rowCount);
    for (U64 row = 0; row < rows; ++row) {
        loadRow(row);
        decodeRow(allBits + row * outputByteCount);
    }
    state->bitCount.store(outputBitCount, std::memory_order_relaxed);

    return Result::SUCCESS;
}

Result ViterbiDecoderImplNativeCpu::computeSubmit() {
    if (mscPuncturing) {
        return decodeService();
    }

    for (U64 row = 0; row < rowCount; ++row) {
        loadRow(row);
        decodeRow(output.data<U8>() + row * outputByteCount);
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(ViterbiDecoderImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
