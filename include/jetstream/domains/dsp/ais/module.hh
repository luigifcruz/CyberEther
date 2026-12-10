#ifndef JETSTREAM_DOMAINS_DSP_AIS_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_AIS_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Ais : public Module::Config {
    std::string slot = "A";

    JST_MODULE_TYPE(ais);
    JST_MODULE_PARAMS(slot);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_AIS_MODULE_HH
