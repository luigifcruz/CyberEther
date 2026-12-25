#ifndef JETSTREAM_DOMAINS_DSP_DVBS2_TRANSPORT_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_DVBS2_TRANSPORT_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Dvbs2Transport : public Module::Config {
    JST_MODULE_TYPE(dvbs2_transport);
    JST_MODULE_PARAMS();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DVBS2_TRANSPORT_MODULE_HH
