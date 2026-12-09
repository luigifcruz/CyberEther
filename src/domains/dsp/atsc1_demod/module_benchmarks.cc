#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/atsc1_demod/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("atsc1_demod") {
    return {
        {
            .variant = "10MSPS-262144",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 262144),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Atsc1Demod config;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
