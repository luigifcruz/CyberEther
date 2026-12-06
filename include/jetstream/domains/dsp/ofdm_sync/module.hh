#ifndef JETSTREAM_DOMAINS_DSP_OFDM_SYNC_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_OFDM_SYNC_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct OfdmSync : public Module::Config {
    U64 fftSize = 2048;
    U64 guardInterval = 504;
    U64 symbolCount = 76;
    U64 startOffset = 0;
    F64 phaseIncrement = 0.0;
    F64 initialPhase = 0.0;
    bool fftShift = true;

    JST_MODULE_TYPE(ofdm_sync);
    JST_MODULE_PARAMS(fftSize, guardInterval, symbolCount, startOffset,
                      phaseIncrement, initialPhase, fftShift);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_OFDM_SYNC_MODULE_HH
