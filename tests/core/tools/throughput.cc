#include <catch2/catch_test_macros.hpp>

#include <chrono>

#include "tools/throughput.hh"

using namespace Jetstream;

namespace {

constexpr U64 kBurstBytes = 2'000'000;

}  // namespace

TEST_CASE("Throughput meter smooths updates, decays on zero writes, and expires when idle",
          "[core][tools][throughput]") {
    Tools::ThroughputMeter meter;
    const auto start = Tools::ThroughputMeter::Clock::time_point{} + std::chrono::seconds(10);
    meter.reset(start);
    CHECK(meter.get(start) == 0.0f);

    meter.update(kBurstBytes, start + std::chrono::milliseconds(50));
    CHECK(meter.get(start + std::chrono::milliseconds(50)) == 0.0f);

    meter.update(0, start + std::chrono::milliseconds(100));
    const F32 initial = meter.get(start + std::chrono::milliseconds(100));
    REQUIRE(initial > 0.0f);

    meter.update(0, start + std::chrono::milliseconds(200));
    const F32 decayed = meter.get(start + std::chrono::milliseconds(200));
    CHECK(decayed > 0.0f);
    CHECK(decayed < initial);

    CHECK(meter.get(start + std::chrono::milliseconds(200) +
                    Tools::ThroughputMeter::IdleTimeout - std::chrono::milliseconds(1)) == decayed);
    CHECK(meter.get(start + std::chrono::milliseconds(200) +
                    Tools::ThroughputMeter::IdleTimeout) == 0.0f);
}

TEST_CASE("Throughput meter clears expired state and pending bytes before resuming",
          "[core][tools][throughput]") {
    Tools::ThroughputMeter meter;
    const auto start = Tools::ThroughputMeter::Clock::time_point{} + std::chrono::seconds(10);
    meter.reset(start);

    meter.update(kBurstBytes, start + std::chrono::milliseconds(50));
    meter.update(0, start + std::chrono::milliseconds(100));
    const F32 initial = meter.get(start + std::chrono::milliseconds(100));
    REQUIRE(initial > 0.0f);

    meter.update(kBurstBytes, start + std::chrono::milliseconds(150));

    const auto afterIdle = start + std::chrono::milliseconds(150) + Tools::ThroughputMeter::IdleTimeout;
    CHECK(meter.get(afterIdle) == 0.0f);

    meter.update(0, afterIdle);
    CHECK(meter.get(afterIdle) == 0.0f);

    meter.update(0, afterIdle + std::chrono::milliseconds(100));
    CHECK(meter.get(afterIdle + std::chrono::milliseconds(100)) == 0.0f);

    meter.update(kBurstBytes, afterIdle + std::chrono::milliseconds(150));
    meter.update(0, afterIdle + std::chrono::milliseconds(200));
    CHECK(meter.get(afterIdle + std::chrono::milliseconds(200)) == initial);
}

TEST_CASE("Throughput meter reports recurring isolated bursts separated by idle gaps",
          "[core][tools][throughput]") {
    constexpr U64 kBurstCount = 6;
    constexpr auto kBurstSpacing = std::chrono::milliseconds(1250);

    Tools::ThroughputMeter meter;
    const auto start = Tools::ThroughputMeter::Clock::time_point{} + std::chrono::seconds(10);
    meter.reset(start);

    auto current = start + std::chrono::milliseconds(200);
    for (U64 index = 0; index < kBurstCount; ++index) {
        meter.update(kBurstBytes, current);
        CHECK(meter.get(current) > 0.0f);
        CHECK(meter.get(current + Tools::ThroughputMeter::IdleTimeout) == 0.0f);
        current += kBurstSpacing;
    }
}
