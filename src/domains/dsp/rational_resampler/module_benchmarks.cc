#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/rational_resampler/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("rational_resampler") {
    return {
        {
            .variant = "CF32-65536-1to10",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", CF32, 65536),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                RationalResampler config;
                config.interpolation = 1;
                config.decimation = 10;
                return config;
            }())),
        },
        {
            .variant = "CF32-8192-3to4",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", CF32, 8192),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                RationalResampler config;
                config.interpolation = 3;
                config.decimation = 4;
                return config;
            }())),
        },
        {
            .variant = "F32-8192-1to5",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", F32, 8192),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                RationalResampler config;
                config.interpolation = 1;
                config.decimation = 5;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
