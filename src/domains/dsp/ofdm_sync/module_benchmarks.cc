#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/ofdm_sync/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("ofdm_sync") {
    return {
        {
            .variant = "DAB-Mode-I",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 193952),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                OfdmSync config;
                config.phaseIncrement = -0.001;
                return config;
            }())),
        },
        {
            .variant = "ATSC3-32K",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 1655808),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                OfdmSync config;
                config.fftSize = 32768;
                config.guardInterval = 1024;
                config.symbolCount = 49;
                config.phaseIncrement = -0.001;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
