#ifndef JETSTREAM_DOMAINS_DSP_ATSC1_DERANDOMIZER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC1_DERANDOMIZER_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc1Derandomizer : public Module::Config {
    JST_MODULE_TYPE(atsc1_derandomizer);
    JST_MODULE_PARAMS();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC1_DERANDOMIZER_MODULE_HH
