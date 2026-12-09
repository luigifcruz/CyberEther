#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/rs_decoder/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("rs_decoder") {
    return {
        {
            .variant = "ATSC1-Field-312x207",
            .inputs = {
                JST_BENCHMARK_INPUT("codewords", U8, 312, 207),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                RsDecoder config;
                config.parityBytes = 20;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
