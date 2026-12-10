#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/ais/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("ais") {
    return {
        {
            .variant = "F32-8192",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", F32, 8192),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Ais cfg;
                return cfg;
            }())),
        },
        {
            .variant = "F32-65536",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", F32, 65536),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Ais cfg;
                return cfg;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
