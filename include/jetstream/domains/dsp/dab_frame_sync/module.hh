#ifndef JETSTREAM_DOMAINS_DSP_DAB_FRAME_SYNC_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_DAB_FRAME_SYNC_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct DabFrameSync : public Module::Config {
    JST_MODULE_TYPE(dab_frame_sync);
    JST_MODULE_PARAMS();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DAB_FRAME_SYNC_MODULE_HH
