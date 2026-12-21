#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../../src/domains/dsp/dvbs2_plframe/frontend.hh"

using namespace Jetstream;
using namespace Jetstream::detail::dvbs2;

TEST_CASE("DVB-S2 carrier commands preserve phase and refer to the measured correction", "[dvbs2][carrier]") {
    Carrier carrier;
    constexpr F64 kFirst = 0.025;
    constexpr F64 kSecond = -0.0125;
    REQUIRE(carrier.schedule({{7, 1, 0, kFirst}, 3}));
    for (U64 i = 0; i != 10; ++i) {
        const auto actual = carrier.push({1, 0});
        const F64 phase = i < 3 ? 0 : (i - 3) * kFirst;
        REQUIRE(std::abs(actual - std::polar(1.0f, static_cast<F32>(-phase))) < 1e-6f);
    }
    REQUIRE(carrier.lastExecution()->sample == 3);
    REQUIRE_FALSE(carrier.schedule({{8, 5, kFirst, 0}, 9}));
    REQUIRE(carrier.lastExecution()->command.source.frame == 7);
    // A delayed measurement still refers to the correction at its original frame.
    REQUIRE(carrier.schedule({{6, 2, 0, kSecond}, 12}));
    for (U64 i = 10; i != 30; ++i) {
        const auto actual = carrier.push({1, 0});
        const F64 phase = (std::min(i, U64{12}) - 3) * kFirst + (i > 12 ? (i - 12) * kSecond : 0);
        REQUIRE(std::abs(actual - std::polar(1.0f, static_cast<F32>(-phase))) < 1e-6f);
        REQUIRE(std::abs(carrier.phaseAt(static_cast<F64>(i)) - phase) < 1e-12);
    }
    REQUIRE(carrier.lastExecution()->sample == 12);
    REQUIRE(carrier.lastExecution()->appliedRadiansPerSample == kSecond);
}

TEST_CASE("DVB-S2 prefilter feedback preserves QPSK payload under CFO steps and ramps", "[dvbs2][carrier]") {
    const char* const root = std::getenv("JETSTREAM_TEST_DVBS2_CARRIER");
    if (!root) {
        SKIP("Set JETSTREAM_TEST_DVBS2_CARRIER to a four-frame QPSK 1/2 short pilot-on capture.");
    }
    constexpr U64 kFrames = 4;
    constexpr auto profile = *ResolveProfile(4, true, true);
    const auto read = [&](const char* name, U64 size) {
        std::ifstream file(std::filesystem::path(root) / name, std::ios::binary);
        std::vector<CF32> result(size);
        REQUIRE(file.read(reinterpret_cast<char*>(result.data()), size * sizeof(CF32)));
        return result;
    };
    const auto nominal = read("tx.cf32", 2 * kFrames * profile.physicalSymbols() + 120);
    const auto truth = read("mapped.cf32", kFrames * profile.dataSymbols());
    for (const F64 ppm : {-50., 50.}) {
        for (const F64 cfo : {-5000., 5000.}) {
            DYNAMIC_SECTION(cfo << " Hz, " << ppm << " ppm") {
                std::vector<CF32> input(nominal.size());
                F64 phase = 1.2;
                constexpr F64 kTau = 2 * std::numbers::pi_v<F64>;
                constexpr F64 kRate = 1e6;
                constexpr U64 kStep = 2 * profile.physicalSymbols() + 2000;
                for (U64 i = 0; i < input.size(); ++i) {
                    const F64 position = i / (1 + ppm * 1e-6);
                    const U64 left = static_cast<U64>(position);
                    const F32 fraction = static_cast<F32>(position - left);
                    if (left + 1 < nominal.size()) {
                        input[i] = (nominal[left] * (1 - fraction) + nominal[left + 1] * fraction) *
                                   std::polar(1.0f, static_cast<F32>(phase));
                    }
                    const F64 frequency = cfo + (i >= kStep ? 250 : 0) + 180.0 * i / input.size();
                    phase = std::remainder(phase + kTau * frequency / kRate, kTau);
                }
                const auto run = [&](U64 chunk) {
                    Frontend receiver(2, 0.25, 0);
                    std::vector<CF32> recovered;
                    U64 frames = 0;
                    U64 losses = 0;
                    for (U64 offset = 0; offset < input.size(); offset += chunk) {
                        receiver.push(std::span(input).subspan(offset, std::min(chunk, input.size() - offset)),
                            [&](const Physical::Frame& frame) {
                                REQUIRE(frame.header.profile);
                                REQUIRE(frame.header.profile->pls() == profile.pls());
                                ++frames;
                                recovered.insert(recovered.end(), frame.cells.begin(), frame.cells.end());
                            }, [&] { ++losses; });
                    }
                    REQUIRE(frames == kFrames);
                    REQUIRE(losses == 0);
                    const auto execution = receiver.carrierState().lastExecution();
                    REQUIRE(execution);
                    REQUIRE(execution->command.target == execution->sample);
                    CHECK(std::abs(execution->appliedRadiansPerSample * kRate / kTau - cfo - 400) < 350);
                    return recovered;
                };
                const auto first = run(input.size());
                REQUIRE(first == run(127));
                REQUIRE(first.size() == truth.size());
                U64 errors = 0;
                for (U64 i = 0; i < first.size(); ++i) {
                    errors += (first[i].real() < 0) != (truth[i].real() < 0);
                    errors += (first[i].imag() < 0) != (truth[i].imag() < 0);
                }
                REQUIRE(errors == 0);
            }
        }
    }
}
