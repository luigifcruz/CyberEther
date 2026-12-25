#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../../src/domains/dsp/dvbs2_plframe/physical.hh"

using namespace Jetstream;
using namespace Jetstream::detail::dvbs2;

namespace {

std::vector<CF32> ReadSymbols(const std::filesystem::path& path, U64 count, U64 stride) {
    std::ifstream file(path, std::ios::binary);
    std::vector<CF32> data(count * stride);
    REQUIRE(file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(CF32)));
    REQUIRE(file.peek() == std::char_traits<char>::eof());
    if (stride == 2) {
        for (U64 i = 0; i < count; ++i) {
            data[i] = data[i * 2];
        }
        data.resize(count);
    }
    return data;
}

F32 MaxDifference(std::span<const CF32> actual, std::span<const CF32> expected) {
    REQUIRE(actual.size() == expected.size());
    F32 error = 0;
    for (U64 i = 0; i < actual.size(); ++i) {
        error = std::max(error, std::abs(actual[i] - expected[i]));
    }
    return error;
}

std::vector<CF32> DummyFrame(std::span<const CF32> sof) {
    constexpr std::array<U8, 8> kDummyPls{0x71, 0x9D, 0x83, 0xC9, 0x53, 0x42, 0x2D, 0xFA};
    std::vector<CF32> result(sof.begin(), sof.end());
    for (const U8 byte : kDummyPls) {
        for (U64 i = 0; i < 8; ++i) {
            constexpr F32 kAmplitude = std::numbers::sqrt2_v<F32> / 2;
            const F32 sign = (byte & (0x80 >> i)) ? -kAmplitude : kAmplitude;
            result.emplace_back(i % 2 == 0 ? sign : -sign, sign);
        }
    }
    result.resize(kSlotSymbols + Physical::kDummySymbols);
    return result;
}

}  // namespace

TEST_CASE("DVB-S2 physical layer reconstructs mapped cells for all modes", "[dvbs2][physical]") {
    const char* const root = std::getenv("JETSTREAM_TEST_DVBS2_PHYSICAL");
    if (!root) {
        SKIP("Set JETSTREAM_TEST_DVBS2_PHYSICAL to the generated vector directory.");
    }
    constexpr U64 kFrames = 4;
    for (U64 modcod = 1; modcod <= 28; ++modcod) {
        for (const bool shortFrame : {false, true}) {
            for (const bool pilots : {false, true}) {
                const auto profile = ResolveProfile(modcod, shortFrame, pilots);
                if (!profile) {
                    continue;
                }
                const std::string variant = std::to_string(modcod) + (shortFrame ? "-short-" : "-normal-") + (pilots ? "on" : "off");
                DYNAMIC_SECTION(variant) {
                    const auto directory = std::filesystem::path(root) / variant;
                    const auto input = ReadSymbols(directory / "physical.cf32", kFrames * profile->physicalSymbols(), 2);
                    const auto expected = ReadSymbols(directory / "mapped.cf32", kFrames * profile->dataSymbols(), 1);
                    Physical receiver(pilots ? 0 : 17);
                    U64 frames = 0;
                    U64 losses = 0;
                    constexpr U64 kPrefix = 213;
                    const auto emit = [&](const Physical::Frame& frame) {
                        REQUIRE(frames < kFrames);
                        REQUIRE(frame.header.profile);
                        REQUIRE(frame.header.profile->pls() == profile->pls());
                        REQUIRE(frame.header.symbol == kPrefix + frames * profile->physicalSymbols());
                        REQUIRE(frame.locked == (frames != 0));
                        constexpr F32 kMinimumCleanHeaderMerPowerRatio = 10000.0f;
                        REQUIRE(frame.header.residualPower <
                                frame.header.amplitude * frame.header.amplitude / kMinimumCleanHeaderMerPowerRatio);
                        REQUIRE(MaxDifference(frame.cells, std::span(expected).subspan(frames * profile->dataSymbols(), profile->dataSymbols())) < 0.001f);
                        ++frames;
                    };
                    const auto lost = [&] { ++losses; };
                    for (U64 i = 0; i < kPrefix; ++i) {
                        receiver.push({}, static_cast<F64>(i), emit, lost);
                    }
                    for (U64 i = 0; i < input.size(); ++i) {
                        receiver.push(input[i], static_cast<F64>(i + kPrefix), emit, lost);
                    }
                    REQUIRE(frames == kFrames);
                    REQUIRE(losses == 0);
                }
            }
        }
    }
}

TEST_CASE("DVB-S2 holds a thousand consecutive frames and reacquires after bad PLS", "[dvbs2][physical]") {
    const char* const root = std::getenv("JETSTREAM_TEST_DVBS2_PHYSICAL");
    if (!root) {
        SKIP("Set JETSTREAM_TEST_DVBS2_PHYSICAL to the generated vector directory.");
    }
    constexpr U64 kFrames = 4;
    constexpr U64 kContinuousLock = 1000;
    constexpr auto profile = *ResolveProfile(1, true, true);
    const auto directory = std::filesystem::path(root) / "1-short-on";
    const auto input = ReadSymbols(directory / "physical.cf32", kFrames * profile.physicalSymbols(), 2);
    const auto expected = ReadSymbols(directory / "mapped.cf32", kFrames * profile.dataSymbols(), 1);
    const auto clean = std::span(input).first(profile.physicalSymbols());
    const auto cleanCells = std::span(expected).first(profile.dataSymbols());
    auto damaged = std::vector<CF32>(clean.begin(), clean.end());
    std::fill(damaged.begin() + 26, damaged.begin() + kSlotSymbols, CF32{});
    const auto dummy = DummyFrame(clean.first(26));
    Physical receiver;
    U64 position = 0;
    U64 frames = 0;
    U64 dummyFrames = 0;
    U64 lockedFrames = 0;
    U64 losses = 0;
    U64 mostRecent = 0;
    bool correspond = true;
    const auto emit = [&](const Physical::Frame& frame) {
        mostRecent = frame.header.symbol;
        if (!frame.header.profile) {
            ++dummyFrames;
            REQUIRE(frame.cells.empty());
            return;
        }
        ++frames;
        lockedFrames += frame.locked;
        correspond &= MaxDifference(frame.cells, cleanCells) < 0.001f;
    };
    const auto send = [&](std::span<const CF32> symbols) {
        for (const auto& iq : symbols) {
            receiver.push(iq, static_cast<F64>(position++), emit, [&] { ++losses; });
        }
    };
    for (U64 i = 0; i <= kContinuousLock; ++i) {
        send(clean);
    }
    REQUIRE(lockedFrames == kContinuousLock);
    REQUIRE(losses == 0);
    send(dummy);
    REQUIRE(dummyFrames == 1);
    send(damaged);
    REQUIRE(losses == 1);
    REQUIRE(frames == kContinuousLock + 1);
    const U64 expectedSof = position;
    send(clean);
    REQUIRE(mostRecent == expectedSof);
    REQUIRE(lockedFrames == kContinuousLock);
    send(clean);
    REQUIRE(lockedFrames == kContinuousLock + 1);
    REQUIRE(correspond);
}
