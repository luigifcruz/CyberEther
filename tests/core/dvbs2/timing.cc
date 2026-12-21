#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../../src/domains/dsp/dvbs2_plframe/timing.hh"

using namespace Jetstream;
using namespace Jetstream::detail::dvbs2;

namespace {

constexpr F64 kRolloff = 0.25;
constexpr F64 kFirstCenter = 0.43;
constexpr U64 kSymbolCount = 12000;
constexpr U64 kWarmup = 2500;

std::vector<CF32> ShapeIq(std::span<const CF32> symbols, F64 actualSps) {
    constexpr I64 kTail = 10;
    constexpr F64 pi = std::numbers::pi_v<F64>;
    // Integrate the root-raised-cosine spectrum, independently of the receiver's pulse formula.
    constexpr U64 kBins = 256;
    constexpr F64 kLimit = (1 + kRolloff) / 2;
    constexpr F64 kStep = kLimit / kBins;
    constexpr F64 kFlat = (1 - kRolloff) / 2;
    constexpr U64 kResolution = 1024;
    std::array<F64, kBins> frequencies{};
    std::array<F64, kBins> gains{};
    for (U64 i = 0; i < kBins; ++i) {
        frequencies[i] = (static_cast<F64>(i) + 0.5) * kStep;
        gains[i] = frequencies[i] < kFlat ? 1.0 : std::cos(pi * (frequencies[i] - kFlat) / (2 * kRolloff));
    }
    std::vector<F32> pulse(kResolution * kTail + 1);
    for (U64 i = 0; i < pulse.size(); ++i) {
        F64 value = 0;
        const F64 angle = 2 * pi * i / kResolution;
        for (U64 bin = 0; bin < kBins; ++bin) {
            value += gains[bin] * std::cos(angle * frequencies[bin]);
        }
        pulse[i] = static_cast<F32>(2 * kStep * value);
    }
    std::vector<CF32> samples(static_cast<U64>(std::ceil(symbols.size() * actualSps)));
    for (U64 i = 0; i < samples.size(); ++i) {
        const F64 position = (static_cast<F64>(i) - kFirstCenter) / actualSps;
        const I64 nearest = static_cast<I64>(std::llround(position));
        const I64 hi = std::min(static_cast<I64>(symbols.size()) - 1, nearest + kTail);
        for (I64 symbol = std::max(I64{0}, nearest - kTail); symbol <= hi; ++symbol) {
            const U64 index = static_cast<U64>(std::llround(std::abs(position - symbol) * kResolution));
            if (index < pulse.size()) {
                samples[i] += symbols[symbol] * pulse[index];
            }
        }
    }
    return samples;
}

struct TimingStats {
    F64 rmsSymbols = 0;
    F64 evm = 0;
    U64 errors = 0;
};

TimingStats Measure(std::span<const Timing::Symbol> recovered, std::span<const CF32> expected, F64 actualSps) {
    F64 power = 0;
    F64 desired = 0;
    TimingStats stats;
    const U64 end = expected.size() - 16;
    const U64 count = end - kWarmup;
    for (U64 i = kWarmup; i < end; ++i) {
        const F64 timingError = (recovered[i].sample - kFirstCenter) / actualSps - i;
        stats.rmsSymbols += timingError * timingError;
        const CF32 value = recovered[i].value;
        power += std::norm(value);
        desired += (std::conj(expected[i]) * value).real();
        stats.errors += (value.real() < 0) != (expected[i].real() < 0);
        stats.errors += (value.imag() < 0) != (expected[i].imag() < 0);
    }
    stats.rmsSymbols = std::sqrt(stats.rmsSymbols / count);
    stats.evm = std::sqrt(std::max(1.0 - desired * desired / (power * count), 0.0));
    return stats;
}

}  // namespace

TEST_CASE("DVB-S2 Gardner timing tracks signed drift independently of input partitioning", "[dvbs2][timing]") {
    std::mt19937 rng(0xD2B52026);
    std::vector<CF32> expected(kSymbolCount);
    constexpr F32 amplitude = std::numbers::sqrt2_v<F32> / 2;
    for (auto& symbol : expected) {
        const auto label = rng();
        symbol = {(label & 1) ? amplitude : -amplitude, (label & 2) ? amplitude : -amplitude};
    }
    for (const F64 nominal : {2.0, 2.75, 4.0}) {
        for (const F64 ppm : {-2000.0, 0.0, 2000.0}) {
            DYNAMIC_SECTION(nominal << " SPS, " << ppm << " ppm") {
                const F64 actual = nominal * (1 + ppm * 1e-6);
                const auto samples = ShapeIq(expected, actual);
                Timing matched(nominal, kRolloff);
                Timing linear(nominal, kRolloff, Timing::Filter::Linear);
                std::vector<Timing::Symbol> recovered, control, partitioned;
                matched.push(samples, [&](Timing::Symbol symbol) { recovered.push_back(symbol); });
                linear.push(samples, [&](Timing::Symbol symbol) { control.push_back(symbol); });
                REQUIRE(recovered.size() >= expected.size() - 16);
                REQUIRE(control.size() >= expected.size() - 16);
                const auto result = Measure(recovered, expected, actual);
                const auto baseline = Measure(control, expected, actual);
                INFO("Matched RMS/EVM/bit-errors: " << result.rmsSymbols << '/' << result.evm << '/' << result.errors);
                INFO("Linear RMS/EVM/bit-errors: " << baseline.rmsSymbols << '/' << baseline.evm << '/' << baseline.errors);
                REQUIRE(result.rmsSymbols < 0.06);
                REQUIRE(result.errors == 0);
                REQUIRE(result.evm < baseline.evm);

                matched.reset();
                constexpr std::array<U64, 7> kCuts{1, 7, 64, 2, 173, 5, 4093};
                for (U64 offset = 0, i = 0; offset < samples.size(); ++i) {
                    const U64 length = std::min(kCuts[i % kCuts.size()], samples.size() - offset);
                    matched.push(std::span(samples).subspan(offset, length), [&](Timing::Symbol symbol) {
                        partitioned.push_back(symbol);
                    });
                    offset += length;
                }
                REQUIRE(std::ranges::equal(recovered, partitioned, [](const auto& a, const auto& b) {
                    return a.value == b.value && a.sample == b.sample;
                }));
            }
        }
    }
}
