#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/bch_decoder/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("bch_decoder") {
    return {
        {
            .variant = "ATSC3-64K-Frame-160",
            .inputs = {
                JST_BENCHMARK_INPUT("bits", U8, 160, 5400),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                BchDecoder config;
                config.profile = "atsc3_64k";
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
