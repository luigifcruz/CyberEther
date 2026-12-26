#include <catch2/catch_test_macros.hpp>

#include <vector>

#include "domains/io/sdr/devices/bladerf/tools/quick_tune_budget.hh"
#include "domains/io/sdr/devices/bladerf/tools/sync_layout.hh"

using namespace Jetstream;

TEST_CASE("bladeRF quick-tune budgets reuse plans and fall back before exhaustion",
          "[devices][sdr][bladerf][budget]") {
    using Decision = Radio::BladeRfQuickTuneBudget::Decision;
    Radio::BladeRfQuickTuneBudget budget(256);
    const std::vector<F64> first(200, 1.0e9);
    std::vector<F64> second(100, 2.0e9);

    REQUIRE(budget.plan(first) == Decision::Build);
    budget.built(first);
    REQUIRE(budget.used() == 200);
    REQUIRE(budget.plan(first) == Decision::Reuse);
    REQUIRE(budget.plan(second) == Decision::Fallback);
    REQUIRE(budget.remaining() == 56);

    second.resize(50);
    REQUIRE(budget.plan(second) == Decision::Build);
    budget.failed(10);
    REQUIRE(budget.used() == 210);
    REQUIRE(budget.plan(first) == Decision::Fallback);

    Radio::BladeRfQuickTuneBudget unbounded;
    REQUIRE(unbounded.plan(std::vector<F64>(1000, 1.0)) == Decision::Build);
    REQUIRE_FALSE(unbounded.remaining().has_value());
}

TEST_CASE("bladeRF stream transfers scale with the sample rate", "[devices][sdr][bladerf][sync]") {
    const auto slow = Radio::BladeRfSyncLayout::Stream(1.0e6, 1);
    CHECK(slow.bufferSamples == 2048);
    CHECK(slow.transfers == 15);
    CHECK(slow.buffers == 60);

    const auto medium = Radio::BladeRfSyncLayout::Stream(20.0e6, 1);
    CHECK(medium.bufferSamples == 40960);
    CHECK(medium.transfers == 15);
    CHECK(medium.buffers == 60);

    const auto fast = Radio::BladeRfSyncLayout::Stream(30.72e6, 1);
    CHECK(fast.bufferSamples == 61440);
    CHECK(fast.transfers == 16);
    CHECK(fast.buffers == 64);

    const auto fastest = Radio::BladeRfSyncLayout::Stream(61.44e6, 1);
    CHECK(fastest.bufferSamples == 122880);
    CHECK(fastest.transfers == 8);
    CHECK(fastest.buffers == 32);
}

TEST_CASE("bladeRF stream transfers follow the total rate of every channel",
          "[devices][sdr][bladerf][sync]") {
    for (const F64 sampleRate : {520834.0, 10.0e6, 30.72e6, 40.0e6}) {
        CAPTURE(sampleRate);
        const auto pair = Radio::BladeRfSyncLayout::Stream(sampleRate, 2);
        const auto single = Radio::BladeRfSyncLayout::Stream(sampleRate * 2.0, 1);
        CHECK(pair.bufferSamples == single.bufferSamples);
        CHECK(pair.transfers == single.transfers);
        CHECK(pair.buffers == single.buffers);
    }

    const auto limit = Radio::BladeRfSyncLayout::Stream(40.0e6, 2);
    CHECK(limit.bufferSamples == 131072);
    CHECK(limit.transfers == 8);
    CHECK(limit.buffers == 32);
}

TEST_CASE("bladeRF sweep transfers stay short enough for quick hops",
          "[devices][sdr][bladerf][sync]") {
    const auto slow = Radio::BladeRfSyncLayout::Sweep(1.0e6);
    CHECK(slow.bufferSamples == 2048);
    CHECK(slow.transfers == 8);
    CHECK(slow.buffers == 32);

    const auto first = Radio::BladeRfSyncLayout::Sweep(20.0e6);
    CHECK(first.bufferSamples == 6144);
    CHECK(first.transfers == 26);
    CHECK(first.buffers == 104);

    const auto second = Radio::BladeRfSyncLayout::Sweep(30.72e6);
    CHECK(second.bufferSamples == 8192);
    CHECK(second.transfers == 30);
    CHECK(second.buffers == 120);

    const auto fastest = Radio::BladeRfSyncLayout::Sweep(61.44e6);
    CHECK(fastest.bufferSamples == 16384);
    CHECK(fastest.transfers == 30);
    CHECK(fastest.buffers == 120);
}

TEST_CASE("bladeRF sync layouts meet the driver and USB memory limits at every rate",
          "[devices][sdr][bladerf][sync]") {
    constexpr U64 kAlignment = 2048;
    constexpr U64 kMinTransfers = 8;
    constexpr U64 kMaxTransfers = 32;
    constexpr U64 kFlightLimit = 1 << 20;
    constexpr U64 kMemoryLimit = 1 << 22;
    constexpr F64 kMinCushion = 7.0e-3;
    constexpr F64 kReadTimeout = 50.0e-3;
    constexpr F64 kTransferTimeout = 3.5;

    const auto check = [](const Radio::BladeRfSyncLayout& layout, const F64 totalRate) {
        const U64 flight = layout.transfers * layout.bufferSamples;
        CHECK(layout.bufferSamples >= kAlignment);
        CHECK(layout.bufferSamples % kAlignment == 0);
        CHECK(layout.transfers >= kMinTransfers);
        CHECK(layout.transfers <= kMaxTransfers);
        CHECK(layout.buffers > layout.transfers);
        CHECK(flight <= kFlightLimit);
        CHECK(layout.buffers * layout.bufferSamples <= kMemoryLimit);
        CHECK(static_cast<F64>(layout.bufferSamples) / totalRate < kReadTimeout);
        CHECK(static_cast<F64>(flight) / totalRate < kTransferTimeout);
        CHECK(static_cast<F64>(flight) / totalRate > kMinCushion);
    };

    for (F64 sampleRate = 80.0e3; sampleRate <= 80.0e6; sampleRate *= 1.03) {
        CAPTURE(sampleRate);
        const auto stream = Radio::BladeRfSyncLayout::Stream(sampleRate, 1);
        const auto sweep = Radio::BladeRfSyncLayout::Sweep(sampleRate);
        check(stream, sampleRate);
        check(sweep, sampleRate);
        CHECK(sweep.bufferSamples <= stream.bufferSamples);
    }
}

TEST_CASE("bladeRF sync layouts clamp out of range rates", "[devices][sdr][bladerf][sync]") {
    for (const F64 sampleRate : {0.0, 1.0}) {
        CAPTURE(sampleRate);
        const auto layout = Radio::BladeRfSyncLayout::Stream(sampleRate, 1);
        CHECK(layout.bufferSamples == 2048);
        CHECK(layout.transfers == 8);
        CHECK(layout.buffers == 32);
    }

    const auto stream = Radio::BladeRfSyncLayout::Stream(1.0e30, 2);
    CHECK(stream.bufferSamples == 131072);
    CHECK(stream.transfers == 8);
    CHECK(stream.buffers == 32);

    const auto sweep = Radio::BladeRfSyncLayout::Sweep(1.0e30);
    CHECK(sweep.bufferSamples == 131072);
    CHECK(sweep.transfers == 8);
    CHECK(sweep.buffers == 32);
}
