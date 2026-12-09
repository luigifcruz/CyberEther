#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_ALP_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_ALP_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc3Alp : public Module::Config {
    JST_MODULE_TYPE(atsc3_alp);
    JST_MODULE_PARAMS();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_ALP_MODULE_HH
