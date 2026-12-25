#ifndef JETSTREAM_TESTS_SUPPORT_ATSC3_BROADCAST_HH
#define JETSTREAM_TESTS_SUPPORT_ATSC3_BROADCAST_HH

#include <array>
#include <complex>
#include <numbers>
#include <vector>

#include <pocketfft_hdronly.h>

#include "jetstream/types.hh"

namespace Atsc3Broadcast {

using namespace Jetstream;

constexpr F64 kPi = std::numbers::pi;
constexpr U64 kBootstrapFft = 2304;
constexpr U64 kShiftGrid = 2048;
constexpr U64 kCyclicPrefix = 585;
constexpr U64 kSymbolTail = 567;
constexpr U64 kHalfCarriers = 749;
constexpr U64 kZcLength = 1499;

inline std::array<std::vector<CF64>, 4> MakeReferences() {
    std::vector<CF64> sequence(kZcLength);
    for (U64 index = 0; index < kZcLength; ++index) {
        sequence[index] = std::polar(1.0, -kPi * static_cast<F64>(137 * index * (index + 1)) / static_cast<F64>(kZcLength));
    }

    std::vector<U8> chips(4 * kHalfCarriers);
    U32 state = 0x019D;
    for (U8& chip : chips) {
        chip = static_cast<U8>(state & 1u);
        const U32 feedback = (state ^ (state >> 1) ^ (state >> 14) ^ (state >> 15)) & 1u;
        state = (state >> 1) | (feedback << 15);
    }

    std::array<std::vector<CF64>, 4> references;
    for (U64 symbol = 0; symbol < 4; ++symbol) {
        references[symbol].assign(kBootstrapFft, CF64{0.0, 0.0});
        for (U64 carrier = 0; carrier < kHalfCarriers; ++carrier) {
            references[symbol][kBootstrapFft - kHalfCarriers + carrier] =
                sequence[carrier] * (1.0 - 2.0 * chips[symbol * kHalfCarriers + carrier]);
            references[symbol][1 + carrier] =
                sequence[kHalfCarriers + 1 + carrier] * (1.0 - 2.0 * chips[symbol * kHalfCarriers + kHalfCarriers - 1 - carrier]);
        }
    }

    return references;
}

inline I64 CodebookShift(const U64 value) {
    std::array<U64, 11> bits = {};
    bits[2] = 1;
    for (U64 bit = 3; bit < 11; ++bit) {
        for (U64 tap = 0; tap < 11 - bit; ++tap) {
            bits[bit] ^= (value >> (7 - tap)) & 1u;
        }
    }
    I64 shift = 0;
    for (U64 bit = 0; bit < 11; ++bit) {
        shift |= static_cast<I64>(bits[bit] << bit);
    }

    return shift;
}

inline std::vector<CF64> MakeBootstrap(const std::array<U64, 3>& signaling) {
    const auto references = MakeReferences();
    std::vector<CF64> bootstrap;
    I64 shift = 0;
    for (U64 symbol = 0; symbol < 4; ++symbol) {
        if (symbol > 0) {
            shift -= CodebookShift(signaling[symbol - 1]);
        }
        std::vector<CF64> body(kBootstrapFft);
        for (U64 bin = 0; bin < kBootstrapFft; ++bin) {
            const I64 carrier = (bin < kBootstrapFft / 2) ? static_cast<I64>(bin) : static_cast<I64>(bin) - static_cast<I64>(kBootstrapFft);
            const F64 phase = -2.0 * kPi * static_cast<F64>(carrier * shift) / static_cast<F64>(kShiftGrid);
            body[bin] = references[symbol][bin] * (symbol == 3 ? -1.0 : 1.0) * std::polar(1.0, phase);
        }
        const pocketfft::shape_t shape = {kBootstrapFft};
        const pocketfft::stride_t stride = {static_cast<std::ptrdiff_t>(sizeof(CF64))};
        pocketfft::c2c(shape, stride, stride, {0}, pocketfft::BACKWARD, body.data(), body.data(), 1.0 / 48.0);

        const auto prefix = body.end() - static_cast<std::ptrdiff_t>(kCyclicPrefix);
        const auto tail = body.end() - static_cast<std::ptrdiff_t>(kSymbolTail);
        if (symbol == 0) {
            bootstrap.insert(bootstrap.end(), prefix, body.end());
            bootstrap.insert(bootstrap.end(), body.begin(), body.end());
            bootstrap.insert(bootstrap.end(), tail, body.end());
        } else {
            bootstrap.insert(bootstrap.end(), tail, body.end());
            bootstrap.insert(bootstrap.end(), prefix, body.end());
            bootstrap.insert(bootstrap.end(), body.begin(), body.end());
        }
    }

    return bootstrap;
}

}  // namespace Atsc3Broadcast

#endif  // JETSTREAM_TESTS_SUPPORT_ATSC3_BROADCAST_HH
