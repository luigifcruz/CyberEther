#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/atsc3_deframer/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("atsc3_deframer") {
    return {
        {
            .variant = "ATSC3-32K-NoPLP",
            .inputs = {
                JST_BENCHMARK_INPUT("preambleCells", CF32, 20000),
                JST_BENCHMARK_INPUT("payloadCells", CF32, 1354801),
                JST_BENCHMARK_INPUT("detail", U8, 1024),
                JST_BENCHMARK_INPUT("preambleReliability", F32, 20000),
                JST_BENCHMARK_INPUT("payloadReliability", F32, 1354801),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Atsc3Deframer config;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
