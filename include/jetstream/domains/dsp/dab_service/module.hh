#ifndef JETSTREAM_DOMAINS_DSP_DAB_SERVICE_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_DAB_SERVICE_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct DabService : public Module::Config {
    std::string service = "auto";

    JST_MODULE_TYPE(dab_service);
    JST_MODULE_PARAMS(service);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DAB_SERVICE_MODULE_HH
