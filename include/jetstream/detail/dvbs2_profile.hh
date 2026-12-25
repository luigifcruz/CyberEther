#ifndef JETSTREAM_DETAIL_DVBS2_PROFILE_HH
#define JETSTREAM_DETAIL_DVBS2_PROFILE_HH

#include <array>
#include <optional>

#include "jetstream/types.hh"

namespace Jetstream::detail::dvbs2 {

constexpr U64 kSlotSymbols = 90;
constexpr U64 kPilotSpacingSlots = 16;
constexpr U64 kPilotBlockSymbols = 36;

struct Profile {
    U64 modcod;
    bool shortFrame;
    bool pilots;
    U64 bitsPerSymbol;
    U64 bbFrameBits;
    U64 bchCodewordBits;
    U64 fecFrameBits;
    U64 bchCorrectionLimit;
    bool reverseColumns;

    constexpr U64 pls() const {
        return (modcod << 2) | (shortFrame ? 2 : 0) | (pilots ? 1 : 0);
    }

    constexpr U64 dataSymbols() const {
        return fecFrameBits / bitsPerSymbol;
    }

    constexpr U64 slots() const {
        return dataSymbols() / kSlotSymbols;
    }

    constexpr U64 pilotBlocks() const {
        return pilots ? (slots() - 1) / kPilotSpacingSlots : 0;
    }

    constexpr U64 physicalSymbols() const {
        return kSlotSymbols + dataSymbols() + pilotBlocks() * kPilotBlockSymbols;
    }

    constexpr U64 fecBitIndex(U64 symbol, U64 bit) const {
        if (bitsPerSymbol == 2) {
            return symbol * bitsPerSymbol + bit;
        }

        const U64 column = reverseColumns ? bitsPerSymbol - 1 - bit : bit;
        return column * dataSymbols() + symbol;
    }
};

constexpr std::optional<Profile> ResolveProfile(U64 modcod, bool shortFrame, bool pilots) {
    struct Coding {
        U64 ldpcInputBits;
        U64 corrections;
    };

    // ETSI EN 302 307-1 V1.4.1, tables 5a and 5b. The BCH field
    // degree is 16 for normal frames and 14 for short frames.
    constexpr std::array<Coding, 11> normal{{
        {16200, 12}, {21600, 12}, {25920, 12}, {32400, 12}, {38880, 12},
        {43200, 10}, {48600, 12}, {51840, 12}, {54000, 10}, {57600, 8}, {58320, 8},
    }};
    constexpr std::array<Coding, 10> shortCoding{{
        {3240, 12}, {5400, 12}, {6480, 12}, {7200, 12}, {9720, 12},
        {10800, 12}, {11880, 12}, {12600, 12}, {13320, 12}, {14400, 12},
    }};

    // Table 12 enumerates MODCOD by modulation and code-rate index.
    constexpr std::array<U64, 28> rateIndex{
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        4, 5, 6, 8, 9, 10,
        5, 6, 7, 8, 9, 10,
        6, 7, 8, 9, 10,
    };
    if (modcod == 0 || modcod > rateIndex.size()) {
        return std::nullopt;
    }

    const U64 rate = rateIndex[modcod - 1];
    if (shortFrame && rate >= shortCoding.size()) {
        return std::nullopt;
    }

    const auto coding = shortFrame ? shortCoding[rate] : normal[rate];
    const U64 bitsPerSymbol = modcod <= 11 ? 2 : modcod <= 17 ? 3 : modcod <= 23 ? 4 : 5;
    const U64 bchParityBits = (shortFrame ? 14 : 16) * coding.corrections;
    return Profile{modcod, shortFrame, pilots, bitsPerSymbol,
                   coding.ldpcInputBits - bchParityBits, coding.ldpcInputBits,
                   shortFrame ? U64{16200} : U64{64800}, coding.corrections, modcod == 12};
}

}  // namespace Jetstream::detail::dvbs2

#endif  // JETSTREAM_DETAIL_DVBS2_PROFILE_HH
