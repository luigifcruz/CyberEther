#ifndef JETSTREAM_DOMAINS_DSP_MPEGTS_DEFRAMER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_MPEGTS_DEFRAMER_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct MpegtsDeframer : public Module::Config {
    U64 packetsPerTick = 384;

    JST_MODULE_TYPE(mpegts_deframer);
    JST_MODULE_PARAMS(packetsPerTick);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_MPEGTS_DEFRAMER_MODULE_HH
