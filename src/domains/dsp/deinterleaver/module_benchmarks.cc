#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/deinterleaver/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("deinterleaver") {
    return {
        {
            .variant = "ATSC3-Frequency-49x27649",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", CF32, 49, 27649),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Deinterleaver config;
                config.mode = "atsc3_frequency_32k";
                return config;
            }())),
        },
        {
            .variant = "ATSC3-Bit-64x64800",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", F32, 64, 64800),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Deinterleaver config;
                config.mode = "atsc3_bit_64k_9_15_256qam";
                return config;
            }())),
        },
        {
            .variant = "DAB-Frequency-75x1536",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", CF32, 75, 1536),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Deinterleaver config;
                config.mode = "dab_mode1_freq";
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
