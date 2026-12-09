#ifndef JETSTREAM_DOMAINS_VISUALIZATION_SIGNAL_VIEW_MODULE_HH
#define JETSTREAM_DOMAINS_VISUALIZATION_SIGNAL_VIEW_MODULE_HH

#include <string>
#include <vector>

#include "jetstream/memory/types.hh"
#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct SignalView : public Module::Config {
    std::string mode = "lineplot";
    U64 lineplotAveraging = 1;
    U64 waterfallAveraging = 1;
    bool maxHold = false;
    bool fill = true;
    F32 rangeMin = -100.0f;
    F32 rangeMax = 0.0f;
    U64 waterfallHeight = 1024;
    bool density = false;
    std::string amplitudeScale = "compressed";
    U64 persistence = 256;
    std::string colormap = "turbo";
    F32 splitRatio = 0.5f;
    std::vector<F32> markers;
    std::vector<U64> pins;
    std::vector<F32> bandCenters;
    U64 bandCount = 0;
    F32 bandBandwidth = 0.0f;
    F32 bandSampleRate = 0.0f;
    std::string xLabel = "Frequency (MHz)";
    std::string amplitudeLabel = "Amplitude (dBFS)";
    std::string waterfallLabel = "Time";
    bool clipIndicator = false;

    JST_MODULE_TYPE(signal_view);
    JST_MODULE_PARAMS(mode, lineplotAveraging, waterfallAveraging,
                      maxHold, fill, rangeMin, rangeMax, waterfallHeight,
                      density, amplitudeScale, persistence,
                      colormap, splitRatio,
                      markers, pins, bandCenters, bandCount, bandBandwidth, bandSampleRate,
                      xLabel, amplitudeLabel, waterfallLabel,
                      clipIndicator);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_VISUALIZATION_SIGNAL_VIEW_MODULE_HH
