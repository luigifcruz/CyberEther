#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_DEFRAMER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_DEFRAMER_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc3Deframer : public Module::Config {
    bool layered = false;

    JST_MODULE_TYPE(atsc3_deframer);
    JST_MODULE_PARAMS(layered);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_DEFRAMER_MODULE_HH
