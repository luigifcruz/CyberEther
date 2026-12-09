#ifndef JETSTREAM_DOMAINS_DSP_SOFT_DEMAPPER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_SOFT_DEMAPPER_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct SoftDemapper : public Module::Config {
    std::string constellation = "256nuc";
    F32 noiseFactor = 0.5f;
    F32 noiseVariance = 0.0f;
    F32 reliabilityExponent = 0.86f;
    bool exactLogMap = false;
    F32 llrClip = 16.0f;

    JST_MODULE_TYPE(soft_demapper);
    JST_MODULE_PARAMS(constellation, noiseFactor, noiseVariance,
                      reliabilityExponent, exactLogMap, llrClip);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_SOFT_DEMAPPER_MODULE_HH
