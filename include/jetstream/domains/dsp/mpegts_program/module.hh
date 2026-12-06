#ifndef JETSTREAM_DOMAINS_DSP_MPEGTS_PROGRAM_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_MPEGTS_PROGRAM_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct MpegtsProgram : public Module::Config {
    std::string service = "auto";

    JST_MODULE_TYPE(mpegts_program);
    JST_MODULE_PARAMS(service);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_MPEGTS_PROGRAM_MODULE_HH
