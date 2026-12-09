#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_CHANNEL_ESTIMATOR_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_CHANNEL_ESTIMATOR_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Atsc3ChannelEstimator : public Module::Config {
    U64 fftSize = 32768;
    U64 guardInterval = 1024;
    U64 preambleSymbols = 1;
    U64 preamblePilotSpacing = 12;
    U64 preambleReducedCarriers = 0;
    U64 payloadSymbols = 49;
    std::string pilotPattern = "SP12_2";
    U64 pilotBoost = 0;
    U64 reducedCarriers = 0;
    bool boundaryFirst = true;
    bool boundaryLast = true;
    U64 boundaryNullCells = 0;

    JST_MODULE_TYPE(atsc3_channel_estimator);
    JST_MODULE_PARAMS(fftSize, guardInterval, preambleSymbols, preamblePilotSpacing, preambleReducedCarriers,
                      payloadSymbols, pilotPattern, pilotBoost, reducedCarriers, boundaryFirst, boundaryLast,
                      boundaryNullCells);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_CHANNEL_ESTIMATOR_MODULE_HH
