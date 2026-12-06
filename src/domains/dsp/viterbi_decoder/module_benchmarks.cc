#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/viterbi_decoder/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("viterbi_decoder") {
    return {
        {
            .variant = "DAB-FIC-3096",
            .inputs = {
                JST_BENCHMARK_INPUT("llrs", F32, 3096),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                ViterbiDecoder config;
                config.mode = "dab_r1_4";
                return config;
            }())),
        },
        {
            .variant = "R1_2-16384",
            .inputs = {
                JST_BENCHMARK_INPUT("llrs", F32, 16384),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                ViterbiDecoder config;
                config.mode = "r1_2";
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
