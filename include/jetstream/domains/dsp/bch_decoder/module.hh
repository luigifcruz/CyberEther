#ifndef JETSTREAM_DOMAINS_DSP_BCH_DECODER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_BCH_DECODER_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct BchDecoder : public Module::Config {
    std::string profile = "atsc3_64k";
    bool descramble = true;

    JST_MODULE_TYPE(bch_decoder);
    JST_MODULE_PARAMS(profile, descramble);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_BCH_DECODER_MODULE_HH
