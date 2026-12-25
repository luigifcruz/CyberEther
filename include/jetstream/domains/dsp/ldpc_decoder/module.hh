#ifndef JETSTREAM_DOMAINS_DSP_LDPC_DECODER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_LDPC_DECODER_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct LdpcDecoder : public Module::Config {
    std::string profile = "atsc3_64k_10_15";
    U64 maxIterations = 20;
    F32 scaleFactor = 0.8f;
    U64 signalingMode = 1;
    bool outputCodeword = false;

    JST_MODULE_TYPE(ldpc_decoder);
    JST_MODULE_PARAMS(profile, maxIterations, scaleFactor, signalingMode, outputCodeword);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_LDPC_DECODER_MODULE_HH
