#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/atsc1_derandomizer/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("atsc1_derandomizer") {
    return {
        {
            .variant = "Field-312-Unlocked",
            .inputs = {
                JST_BENCHMARK_INPUT("payload", U8, 312, 187),
                JST_BENCHMARK_INPUT("valid", U8, 312),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Atsc1Derandomizer config;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
