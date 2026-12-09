#ifndef JETSTREAM_DOMAINS_DSP_VITERBI_DECODER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_VITERBI_DECODER_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct ViterbiDecoder : public Module::Config {
    std::string mode = "dab_r1_4";
    std::string puncturing = "none";
    bool tailBiting = false;
    bool packBits = true;

    JST_MODULE_TYPE(viterbi_decoder);
    JST_MODULE_PARAMS(mode, puncturing, tailBiting, packBits);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_VITERBI_DECODER_MODULE_HH
