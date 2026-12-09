#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_FRAME_SYNC_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_FRAME_SYNC_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc3FrameSync : public Module::Config {
    F64 sampleRate = 6912000.0;
    U64 fftSize = 32768;
    U64 guardInterval = 1024;
    U64 preambleSymbols = 1;
    U64 payloadSymbols = 49;

    JST_MODULE_TYPE(atsc3_frame_sync);
    JST_MODULE_PARAMS(sampleRate, fftSize, guardInterval, preambleSymbols, payloadSymbols);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_FRAME_SYNC_MODULE_HH
