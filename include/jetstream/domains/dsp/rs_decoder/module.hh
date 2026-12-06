#ifndef JETSTREAM_DOMAINS_DSP_RS_DECODER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_RS_DECODER_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct RsDecoder : public Module::Config {
    U64 parityBytes = 20;
    U64 fieldPolynomial = 285;

    JST_MODULE_TYPE(rs_decoder);
    JST_MODULE_PARAMS(parityBytes, fieldPolynomial);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_RS_DECODER_MODULE_HH
