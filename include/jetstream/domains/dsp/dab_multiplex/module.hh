#ifndef JETSTREAM_DOMAINS_DSP_DAB_MULTIPLEX_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_DAB_MULTIPLEX_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct DabMultiplex : public Module::Config {
    JST_MODULE_TYPE(dab_multiplex);
    JST_MODULE_PARAMS();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DAB_MULTIPLEX_MODULE_HH
