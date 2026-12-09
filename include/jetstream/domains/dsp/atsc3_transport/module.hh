#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_TRANSPORT_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_TRANSPORT_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc3Transport : public Module::Config {
    std::string service = "auto";
    U64 chunkBytes = 262144;

    JST_MODULE_TYPE(atsc3_transport);
    JST_MODULE_PARAMS(service, chunkBytes);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_TRANSPORT_MODULE_HH
