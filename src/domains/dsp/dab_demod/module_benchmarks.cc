#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/dab_demod/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("dab_demod") {
    return {
        {
            .variant = "Mode-I",
            .inputs = {
                JST_BENCHMARK_INPUT("spectra", CF32, 76, 2048),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                DabDemod config;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
