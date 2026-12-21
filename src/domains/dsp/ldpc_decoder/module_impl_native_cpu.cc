#include <jetstream/memory/attributes.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct LdpcDecoderImplNativeCpu : public LdpcDecoderImpl,
                                  public NativeCpuRuntimeContext,
                                  public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    template<bool Layered>
    void updateChecks();
    void updateVariables();
    template<bool StopAtFailure>
    U32 countFailedChecks() const;
    void packBits(U8* blockBits) const;
    U64 paddedBits(const SignalingFrame& frame, U64 group) const;
    F32 transmittedLlr(const F32* blockLlrs, const SignalingFrame& frame, U64 index) const;
    void loadSignaling(const F32* blockLlrs, const SignalingFrame& frame);
    void packSignalingBits(const SignalingFrame& frame, U8* blockBits) const;

    std::vector<F32> channel;
    std::vector<F32> posterior;
    std::vector<F32> checkMessages;
};

Result LdpcDecoderImplNativeCpu::validate() {
    JST_CHECK(LdpcDecoderImpl::validate());

    if (!inputs().contains("llrs")) {
        return Result::SUCCESS;
    }

    const Tensor& llrsTensor = inputs().at("llrs").tensor;
    if (llrsTensor.validShape() && llrsTensor.size() > 0 && llrsTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_LDPC_DECODER_NATIVE_CPU] Unsupported 'llrs' data type: {}.", llrsTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result LdpcDecoderImplNativeCpu::create() {
    JST_CHECK(LdpcDecoderImpl::create());

    channel.resize(codewordBits);
    posterior.resize(codewordBits);
    checkMessages.resize(edgeCount);

    return Result::SUCCESS;
}

template<bool Layered>
void LdpcDecoderImplNativeCpu::updateChecks() {
    const U32* checkOffsets = checkOffsetsCpu.data<U32>();
    const U32* checkVariables = checkVariablesCpu.data<U32>();
    F32* const beliefs = posterior.data();
    F32* const messages = checkMessages.data();

    // Layered min-sum: each subsequent check sees the updated beliefs.
    for (U64 check = 0; check < checkCount; ++check) {
        const U32 first = checkOffsets[check];
        const U32 last = checkOffsets[check + 1];

        F32 smallest = std::numeric_limits<F32>::infinity();
        F32 secondSmallest = std::numeric_limits<F32>::infinity();
        U32 smallestEdge = first;
        bool negative = false;
        for (U32 edge = first; edge < last; ++edge) {
            const F32 message = beliefs[checkVariables[edge]] - messages[edge];
            negative ^= message < 0.0f;
            const F32 magnitude = std::fabs(message);
            if (magnitude < smallest) {
                secondSmallest = smallest;
                smallest = magnitude;
                smallestEdge = edge;
            } else if (magnitude < secondSmallest) {
                secondSmallest = magnitude;
            }
        }

        const F32 scaledSmallest = scaleFactor * smallest;
        const F32 scaledSecondSmallest = scaleFactor * secondSmallest;
        for (U32 edge = first; edge < last; ++edge) {
            const U32 variable = checkVariables[edge];
            const F32 message = beliefs[variable] - messages[edge];
            const F32 magnitude = (edge == smallestEdge) ? scaledSecondSmallest : scaledSmallest;
            const F32 update = (negative != (message < 0.0f)) ? -magnitude : magnitude;
            messages[edge] = update;
            if constexpr (Layered) {
                beliefs[variable] = message + update;
            }
        }
    }
}

void LdpcDecoderImplNativeCpu::updateVariables() {
    const U32* variableOffsets = variableOffsetsCpu.data<U32>();
    const U32* variableEdges = variableEdgesCpu.data<U32>();

    for (U64 variable = 0; variable < codewordBits; ++variable) {
        F32 sum = channel[variable];
        for (U32 index = variableOffsets[variable]; index < variableOffsets[variable + 1]; ++index) {
            sum += checkMessages[variableEdges[index]];
        }
        posterior[variable] = sum;
    }
}

template<bool StopAtFailure>
U32 LdpcDecoderImplNativeCpu::countFailedChecks() const {
    const U32* checkOffsets = checkOffsetsCpu.data<U32>();
    const U32* checkVariables = checkVariablesCpu.data<U32>();
    const F32* beliefs = posterior.data();

    U32 failed = 0;
    for (U64 check = 0; check < checkCount; ++check) {
        U32 parity = 0;
        for (U32 edge = checkOffsets[check]; edge < checkOffsets[check + 1]; ++edge) {
            parity ^= (beliefs[checkVariables[edge]] < 0.0f) ? 1u : 0u;
        }
        if constexpr (StopAtFailure) {
            if (parity) {
                return 1;
            }
        } else {
            failed += parity;
        }
    }

    return failed;
}

void LdpcDecoderImplNativeCpu::packBits(U8* blockBits) const {
    for (U64 byte = 0; byte < infoBits / 8; ++byte) {
        U8 value = 0;
        for (U64 bit = 0; bit < 8; ++bit) {
            value = static_cast<U8>((value << 1) | ((posterior[byte * 8 + bit] < 0.0f) ? 1u : 0u));
        }
        blockBits[byte] = value;
    }
}

U64 LdpcDecoderImplNativeCpu::paddedBits(const SignalingFrame& frame, const U64 group) const {
    const U64 rank = signaling.shorteningRank[group];
    if (rank < frame.paddedGroups) {
        return kSignalingGroupBits;
    }

    return (rank == frame.paddedGroups) ? frame.partialBits : 0;
}

F32 LdpcDecoderImplNativeCpu::transmittedLlr(const F32* blockLlrs, const SignalingFrame& frame, const U64 index) const {
    const U64 modulationBits = signaling.modulationBits;
    const U64 rows = frame.transmittedBits / modulationBits;
    const U64 column = index / rows;
    const U64 row = index % rows;
    const U64 lane = (modulationBits == 2) ? column : (column + modulationBits - row % modulationBits) % modulationBits;

    return blockLlrs[row * modulationBits + lane];
}

void LdpcDecoderImplNativeCpu::loadSignaling(const F32* blockLlrs, const SignalingFrame& frame) {
    for (U64 variable = 0; variable < codewordBits; ++variable) {
        const U64 group = variable / kSignalingGroupBits;
        const U64 offset = variable % kSignalingGroupBits;

        if (variable < kSignalingInfoBits) {
            const U64 padded = paddedBits(frame, group);
            const bool partialGroup = signaling.shorteningRank[group] == frame.paddedGroups;
            if (padded == kSignalingGroupBits || (partialGroup && offset < padded)) {
                channel[variable] = kPaddingLlr;
                continue;
            }

            U64 before = partialGroup ? padded : 0;
            for (U64 earlier = 0; earlier < group; ++earlier) {
                before += paddedBits(frame, earlier);
            }
            channel[variable] = transmittedLlr(blockLlrs, frame, variable - before);
            continue;
        }

        const U64 parity = signaling.parityRank[group] * kSignalingGroupBits + offset;
        F32 llr = 0.0f;
        if (parity < frame.keptParityBits) {
            llr += transmittedLlr(blockLlrs, frame, frame.outerBits + frame.repeatedBits + parity);
        }
        for (U64 repeat = parity; repeat < frame.repeatedBits; repeat += kSignalingParityBits) {
            llr += transmittedLlr(blockLlrs, frame, frame.outerBits + repeat);
        }
        channel[variable] = llr;
    }
}

void LdpcDecoderImplNativeCpu::packSignalingBits(const SignalingFrame& frame, U8* blockBits) const {
    std::fill(blockBits, blockBits + outputBytes, U8{0});

    U64 bit = 0;
    for (U64 group = 0; group < kSignalingInfoGroups; ++group) {
        for (U64 offset = paddedBits(frame, group); offset < kSignalingGroupBits; ++offset) {
            if (posterior[group * kSignalingGroupBits + offset] < 0.0f) {
                blockBits[bit / 8] |= static_cast<U8>(0x80u >> (bit % 8));
            }
            ++bit;
        }
    }
}

Result LdpcDecoderImplNativeCpu::computeSubmit() {
    const F32* allLlrs = llrs.data<F32>();
    U8* allBits = bits.data<U8>();
    U32* allFailedChecks = failedChecks.data<U32>();

    const bool layered = profile.starts_with("dvbs2_");
    SignalingFrame frame;
    if (signaling.enabled) {
        JST_CHECK(readSignalingFrame(frame));
    }

    std::optional<U64> packetCount;
    if (llrs.rank() == 2) {
        JST_CHECK(ReadAttribute(llrs, "packetCount", packetCount));
    }
    const U64 activeCount = std::min(packetCount.value_or(batchCount), batchCount);
    for (U64 block = 0; block < activeCount; ++block) {
        const F32* blockLlrs = allLlrs + block * inputBits;
        if (signaling.enabled && !frame.valid) {
            allFailedChecks[block] = static_cast<U32>(checkCount);
            std::fill(allBits + block * outputBytes, allBits + (block + 1) * outputBytes, U8{0});
            continue;
        }

        if (signaling.enabled) {
            loadSignaling(blockLlrs, frame);
        } else {
            std::copy(blockLlrs, blockLlrs + codewordBits, channel.begin());
        }
        for (F32& value : channel) {
            if (std::isnan(value)) {
                value = 0.0f;
            }
        }
        std::copy(channel.begin(), channel.end(), posterior.begin());

        U64 iteration = 0;
        while (iteration < maxIterations && countFailedChecks<true>() != 0) {
            if (iteration == 0) {
                std::fill(checkMessages.begin(), checkMessages.end(), 0.0f);
            }
            if (layered) {
                updateChecks<true>();
            } else {
                updateChecks<false>();
                updateVariables();
            }
            ++iteration;
        }

        allFailedChecks[block] = (iteration == maxIterations) ? countFailedChecks<false>() : 0;
        if (signaling.enabled) {
            packSignalingBits(frame, allBits + block * outputBytes);
        } else {
            packBits(allBits + block * outputBytes);
        }
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(LdpcDecoderImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
