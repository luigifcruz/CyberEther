#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/filter/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("filter") {
    return {
        {
            .variant = "CF32-8192-half-band",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 8192),
            },
            .config = JST_BENCHMARK_CONFIG(Filter{}),
        },
        {
            .variant = "CF32-65536-3x200kHz",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 65536),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Filter config;
                config.bandwidth = 200e3;
                config.center = {-600e3, 0.0, 450e3};
                return config;
            }())),
        },
        {
            .variant = "F32-8192-half-band",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", F32, 8192),
            },
            .config = JST_BENCHMARK_CONFIG(Filter{}),
        },
    };
}

}  // namespace Jetstream::Modules
