#include <array>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "jetstream/detail/dvbs2_profile.hh"

using namespace Jetstream;
using namespace Jetstream::detail::dvbs2;

TEST_CASE("DVB-S2 profiles match FEC and PLFRAME geometry", "[dvbs2][profile]") {
    constexpr std::array<U64, 28> normalBbBits{
        16008, 21408, 25728, 32208, 38688, 43040, 48408, 51648, 53840, 57472, 58192,
        38688, 43040, 48408, 53840, 57472, 58192,
        43040, 48408, 51648, 53840, 57472, 58192,
        48408, 51648, 53840, 57472, 58192,
    };
    constexpr std::array<U64, 28> shortBbBits{
        3072, 5232, 6312, 7032, 9552, 10632, 11712, 12432, 13152, 14232, 0,
        9552, 10632, 11712, 13152, 14232, 0,
        10632, 11712, 12432, 13152, 14232, 0,
        11712, 12432, 13152, 14232, 0,
    };
    constexpr std::array<U64, 28> normalCorrections{
        12, 12, 12, 12, 12, 10, 12, 12, 10, 8, 8,
        12, 10, 12, 10, 8, 8,
        10, 12, 12, 10, 8, 8,
        12, 12, 10, 8, 8,
    };
    constexpr std::array<U64, 4> normalSymbols{32400, 21600, 16200, 12960};
    constexpr std::array<U64, 4> shortSymbols{8100, 5400, 4050, 3240};
    constexpr std::array<U64, 4> normalPilots{22, 14, 11, 8};
    constexpr std::array<U64, 4> shortPilots{5, 3, 2, 2};
    U64 pairCount = 0;

    for (const bool shortFrame : {false, true}) {
        for (U64 modcod = 0; modcod <= 32; ++modcod) {
            CAPTURE(shortFrame, modcod);
            const auto& bbBits = shortFrame ? shortBbBits : normalBbBits;
            const bool valid = modcod >= 1 && modcod <= bbBits.size() && bbBits[modcod - 1] != 0;
            const auto off = ResolveProfile(modcod, shortFrame, false);
            const auto on = ResolveProfile(modcod, shortFrame, true);
            REQUIRE(static_cast<bool>(off) == valid);
            REQUIRE(static_cast<bool>(on) == valid);
            if (!valid) {
                continue;
            }

            ++pairCount;
            const U64 modulation = modcod < 12 ? 0 : modcod < 18 ? 1 : modcod < 24 ? 2 : 3;
            const U64 symbols = (shortFrame ? shortSymbols : normalSymbols)[modulation];
            const U64 pilots = (shortFrame ? shortPilots : normalPilots)[modulation];
            const U64 corrections = shortFrame ? 12 : normalCorrections[modcod - 1];
            REQUIRE(on->fecFrameBits == (shortFrame ? 16200 : 64800));
            REQUIRE(on->bbFrameBits == bbBits[modcod - 1]);
            REQUIRE(on->bchCodewordBits == bbBits[modcod - 1] + (shortFrame ? 168 : 16 * corrections));
            REQUIRE(on->bchCorrectionLimit == corrections);
            REQUIRE(on->dataSymbols() == symbols);
            REQUIRE(on->pilotBlocks() == pilots);
            REQUIRE(off->pilotBlocks() == 0);
            REQUIRE(on->physicalSymbols() == 90 + symbols + 36 * pilots);
            REQUIRE(off->physicalSymbols() == 90 + symbols);
            REQUIRE(off->pls() == 4 * modcod + (shortFrame ? 2 : 0));
            REQUIRE(on->pls() == off->pls() + 1);
        }
    }

    REQUIRE(pairCount == 52);
}

TEST_CASE("DVB-S2 bit mapping preserves all FEC positions", "[dvbs2][profile]") {
    for (const bool shortFrame : {false, true}) {
        for (const U64 modcod : {4, 12, 13, 18, 24}) {
            CAPTURE(shortFrame, modcod);
            const auto profile = ResolveProfile(modcod, shortFrame, false);
            REQUIRE(profile.has_value());
            std::vector<bool> seen(profile->fecFrameBits);
            for (U64 symbol = 0; symbol < profile->dataSymbols(); ++symbol) {
                for (U64 bit = 0; bit < profile->bitsPerSymbol; ++bit) {
                    const U64 index = profile->fecBitIndex(symbol, bit);
                    REQUIRE(index < seen.size());
                    REQUIRE_FALSE(seen[index]);
                    seen[index] = true;
                }
            }
            if (modcod == 4) {
                REQUIRE(profile->fecBitIndex(1, 0) == 2);
            } else if (modcod == 12) {
                REQUIRE(profile->fecBitIndex(1, 0) == 2 * profile->dataSymbols() + 1);
                REQUIRE(profile->fecBitIndex(1, 2) == 1);
            } else {
                REQUIRE(profile->fecBitIndex(1, 0) == 1);
                REQUIRE(profile->fecBitIndex(1, 1) == profile->dataSymbols() + 1);
            }
        }
    }
}
