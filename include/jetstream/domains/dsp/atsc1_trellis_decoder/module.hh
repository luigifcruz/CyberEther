#ifndef JETSTREAM_DOMAINS_DSP_ATSC1_TRELLIS_DECODER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC1_TRELLIS_DECODER_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc1TrellisDecoder : public Module::Config {
    JST_MODULE_TYPE(atsc1_trellis_decoder);
    JST_MODULE_PARAMS();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC1_TRELLIS_DECODER_MODULE_HH
