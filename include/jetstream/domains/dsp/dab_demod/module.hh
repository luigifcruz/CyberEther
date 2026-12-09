#ifndef JETSTREAM_DOMAINS_DSP_DAB_DEMOD_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_DAB_DEMOD_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct DabDemod : public Module::Config {
    JST_MODULE_TYPE(dab_demod);
    JST_MODULE_PARAMS();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DAB_DEMOD_MODULE_HH
