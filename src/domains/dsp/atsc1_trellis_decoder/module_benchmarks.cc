#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/atsc1_trellis_decoder/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("atsc1_trellis_decoder") {
    return {
        {
            .variant = "Field-312",
            .inputs = {
                JST_BENCHMARK_INPUT("segments", F32, 312, 832),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Atsc1TrellisDecoder config;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
