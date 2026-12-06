#ifndef JETSTREAM_DOMAINS_DSP_ATSC1_DEMOD_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC1_DEMOD_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc1Demod : public Module::Config {
    F64 sampleRate = 10000000.0;
    U64 constellationPoints = 4096;

    JST_MODULE_TYPE(atsc1_demod);
    JST_MODULE_PARAMS(sampleRate, constellationPoints);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC1_DEMOD_MODULE_HH
