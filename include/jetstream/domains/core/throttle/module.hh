#ifndef JETSTREAM_DOMAINS_CORE_THROTTLE_MODULE_HH
#define JETSTREAM_DOMAINS_CORE_THROTTLE_MODULE_HH

#include "jetstream/module.hh"
#include "jetstream/types.hh"

namespace Jetstream::Modules {

struct Throttle : public Module::Config {
    std::string pacing = "interval";
    F32 intervalMs = 100.0f;
    F32 sampleRate = 2.0e6f;

    JST_MODULE_TYPE(throttle);
    JST_MODULE_PARAMS(pacing, intervalMs, sampleRate);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_CORE_THROTTLE_MODULE_HH
