#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/atsc3_channel_estimator/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("atsc3_channel_estimator") {
    return {
        {
            .variant = "US-50x32768",
            .inputs = {
                JST_BENCHMARK_INPUT("spectra", CF32, 50, 32768),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Atsc3ChannelEstimator config;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
