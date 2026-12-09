#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/mpegts_deframer/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("mpegts_deframer") {
    return {
        {
            .variant = "ATSC1-Field",
            .inputs = {
                JST_BENCHMARK_INPUT("payload", U8, 312, 187),
                JST_BENCHMARK_INPUT("valid", U8, 312),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                MpegtsDeframer config;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
