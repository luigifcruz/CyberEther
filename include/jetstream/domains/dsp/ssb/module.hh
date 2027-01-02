#ifndef JETSTREAM_DOMAINS_DSP_SSB_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_SSB_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct SSB : public Module::Config {
    std::string mode = "usb";
    F32 lowCut = 300.0f;
    F32 highCut = 2700.0f;
    F32 frequencyOffset = 0.0f;
    F32 sampleRate = 48e3f;

    JST_MODULE_TYPE(ssb);
    JST_MODULE_PARAMS(mode, lowCut, highCut, frequencyOffset, sampleRate);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_SSB_MODULE_HH
