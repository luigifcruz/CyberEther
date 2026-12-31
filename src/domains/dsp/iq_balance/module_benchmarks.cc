#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("iq_balance") {
    return {
        {
            .variant = "CF32-8192-silence",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 8192),
            },
            .config = {},
        },
        {
            .variant = "CF32-131072-silence",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 131072),
            },
            .config = {},
        },
        {
            .variant = "CF32-1689600-silence",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 1689600),
            },
            .config = {},
        },
    };
}

}  // namespace Jetstream::Modules
