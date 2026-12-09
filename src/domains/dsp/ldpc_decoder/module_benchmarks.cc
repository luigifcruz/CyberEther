#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/ldpc_decoder/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("ldpc_decoder") {
    return {
        {
            .variant = "ATSC3-64K-10_15",
            .inputs = {
                JST_BENCHMARK_INPUT("llrs", F32, 64800),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                LdpcDecoder config;
                config.profile = "atsc3_64k_10_15";
                return config;
            }())),
        },
        {
            .variant = "ATSC3-64K-10_15-Frame",
            .inputs = {
                JST_BENCHMARK_INPUT("llrs", F32, 160, 64800),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                LdpcDecoder config;
                config.profile = "atsc3_64k_10_15";
                config.maxIterations = 10;
                return config;
            }())),
        },
        {
            .variant = "ATSC3-16K-3_15",
            .inputs = {
                JST_BENCHMARK_INPUT("llrs", F32, 16200),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                LdpcDecoder config;
                config.profile = "atsc3_16k_3_15";
                return config;
            }())),
        },
        {
            .variant = "ATSC3-L1-Basic-1",
            .inputs = {
                JST_BENCHMARK_INPUT("llrs", F32, 7640),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                LdpcDecoder config;
                config.profile = "atsc3_l1_basic";
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
