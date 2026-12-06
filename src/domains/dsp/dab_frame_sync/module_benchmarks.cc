#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/dab_frame_sync/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("dab_frame_sync") {
    return {
        {
            .variant = "Mode-I-131072",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 131072),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                DabFrameSync config;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
