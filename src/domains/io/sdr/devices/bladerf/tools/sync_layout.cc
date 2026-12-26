#include "sync_layout.hh"

#include <algorithm>

namespace Jetstream::Radio {

namespace {

constexpr F64 kStreamTransferDuration = 2.0e-3;
constexpr F64 kStreamFlightDuration = 32.0e-3;
constexpr F64 kSweepTransferDuration = 0.25e-3;
constexpr F64 kSweepFlightDuration = 8.0e-3;
constexpr U64 kBufferAlignment = 2048;
constexpr U64 kMaxBufferSamples = 131072;
constexpr U64 kMaxFlightSamples = 1 << 20;
constexpr U64 kMinTransfers = 8;
constexpr U64 kMaxTransfers = 32;
constexpr U64 kBuffersPerTransfer = 4;

U64 DurationSamples(const F64 sampleRate, const F64 duration, const U64 maximum) {
    return static_cast<U64>(std::clamp(sampleRate * duration, 1.0, static_cast<F64>(maximum)));
}

BladeRfSyncLayout Create(const F64 sampleRate,
                         const F64 transferDuration,
                         const F64 flightDuration) {
    const U64 samples = DurationSamples(sampleRate, transferDuration, kMaxBufferSamples);
    const U64 aligned = ((samples + kBufferAlignment - 1) / kBufferAlignment) * kBufferAlignment;
    const U64 flight = DurationSamples(sampleRate, flightDuration, kMaxFlightSamples);
    const U64 transfers = std::clamp(flight / aligned, kMinTransfers, kMaxTransfers);
    return {
        .buffers = transfers * kBuffersPerTransfer,
        .bufferSamples = aligned,
        .transfers = transfers,
    };
}

}  // namespace

BladeRfSyncLayout BladeRfSyncLayout::Stream(const F64 sampleRate, const U64 channels) {
    return Create(sampleRate * static_cast<F64>(channels),
                  kStreamTransferDuration,
                  kStreamFlightDuration);
}

BladeRfSyncLayout BladeRfSyncLayout::Sweep(const F64 sampleRate) {
    return Create(sampleRate, kSweepTransferDuration, kSweepFlightDuration);
}

}  // namespace Jetstream::Radio
