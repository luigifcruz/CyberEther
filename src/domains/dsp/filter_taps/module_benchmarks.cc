#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/filter_taps/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("filter_taps") {
    FilterTaps single;
    single.taps = 1001;

    FilterTaps bank;
    bank.taps = 501;
    bank.center = {-0.4e6, -0.2e6, 0.0, 0.2e6, 0.4e6, 0.1e6, 0.3e6, -0.3e6};

    return {
        {
            .variant = "1001-taps",
            .inputs = {},
            .config = JST_BENCHMARK_CONFIG(single),
        },
        {
            .variant = "501-taps-8-heads",
            .inputs = {},
            .config = JST_BENCHMARK_CONFIG(bank),
        },
    };
}

}  // namespace Jetstream::Modules
