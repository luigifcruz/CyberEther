#ifndef JETSTREAM_DOMAINS_DSP_PILOT_EQUALIZER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_PILOT_EQUALIZER_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct PilotEqualizer : public Module::Config {
    U64 activeStart = 0;
    U64 carrierCount = 0;

    JST_MODULE_TYPE(pilot_equalizer);
    JST_MODULE_PARAMS(activeStart, carrierCount);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_PILOT_EQUALIZER_MODULE_HH
