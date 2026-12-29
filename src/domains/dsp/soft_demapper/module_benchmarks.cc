#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/soft_demapper/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("soft_demapper") {
    SoftDemapper nonuniform;

    SoftDemapper dab;
    dab.constellation = "dab_qpsk";

    SoftDemapper exact;
    exact.exactLogMap = true;

    return {
        {
            .variant = "256nuc-8100-reliability",
            .inputs = {
                JST_BENCHMARK_INPUT("cells", CF32, 8100),
                JST_BENCHMARK_INPUT("reliability", F32, 8100),
            },
            .config = JST_BENCHMARK_CONFIG(nonuniform),
        },
        {
            .variant = "dab_qpsk-75x1536",
            .inputs = {
                JST_BENCHMARK_INPUT("cells", CF32, 75, 1536),
            },
            .config = JST_BENCHMARK_CONFIG(dab),
        },
        {
            .variant = "256nuc-8100-exact",
            .inputs = {
                JST_BENCHMARK_INPUT("cells", CF32, 8100),
            },
            .config = JST_BENCHMARK_CONFIG(exact),
        },
    };
}

}  // namespace Jetstream::Modules
