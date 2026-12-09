#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/pilot_equalizer/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("pilot_equalizer") {
    return {
        {
            .variant = "ATSC3-32K",
            .inputs = {
                JST_BENCHMARK_INPUT("spectra", CF32, 49, 32768),
                JST_BENCHMARK_INPUT("channel", CF32, 27649),
                JST_BENCHMARK_INPUT("cellMap", U32, 1354801),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                PilotEqualizer config;
                config.activeStart = 2560;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
