#ifndef JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Dvbs2Plframe : public Module::Config {
    F64 sampleRate = 1000000;
    F64 symbolRate = 500000;
    U64 modcod = 4;
    bool shortFrame = false;
    bool pilots = true;
    F64 rolloff = 0.25;
    U64 goldCode = 0;

    JST_MODULE_TYPE(dvbs2_plframe);
    JST_MODULE_PARAMS(sampleRate, symbolRate, modcod, shortFrame, pilots, rolloff, goldCode);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_MODULE_HH
