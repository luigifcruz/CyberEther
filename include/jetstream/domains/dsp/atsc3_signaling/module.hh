#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_SIGNALING_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_SIGNALING_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc3Signaling : public Module::Config {
    std::string mode = "basic";
    U64 signalingMode = 1;
    std::string plp = "auto";

    JST_MODULE_TYPE(atsc3_signaling);
    JST_MODULE_PARAMS(mode, signalingMode, plp);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_SIGNALING_MODULE_HH
