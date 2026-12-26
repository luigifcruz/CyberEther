#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_LDM_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_LDM_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc3Ldm : public Module::Config {
    std::string coreConstellation = "atsc3_qpsk";
    U64 enhancedBlockLength = 10800;

    JST_MODULE_TYPE(atsc3_ldm);
    JST_MODULE_PARAMS(coreConstellation, enhancedBlockLength);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_LDM_MODULE_HH
