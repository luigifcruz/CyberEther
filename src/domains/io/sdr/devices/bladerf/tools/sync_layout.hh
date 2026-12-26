#ifndef JETSTREAM_DOMAINS_IO_SDR_DEVICES_BLADERF_TOOLS_SYNC_LAYOUT_HH
#define JETSTREAM_DOMAINS_IO_SDR_DEVICES_BLADERF_TOOLS_SYNC_LAYOUT_HH

#include "jetstream/macros.hh"
#include "jetstream/types.hh"

namespace Jetstream::Radio {

struct JETSTREAM_API BladeRfSyncLayout {
    U64 buffers = 0;
    U64 bufferSamples = 0;
    U64 transfers = 0;

    static BladeRfSyncLayout Stream(F64 sampleRate, U64 channels);
    static BladeRfSyncLayout Sweep(F64 sampleRate);
};

}  // namespace Jetstream::Radio

#endif  // JETSTREAM_DOMAINS_IO_SDR_DEVICES_BLADERF_TOOLS_SYNC_LAYOUT_HH
