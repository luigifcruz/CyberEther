#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/atsc3_frame_sync/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("atsc3_frame_sync") {
    return {
        {
            .variant = "US-131072",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 131072),
            },
            .config = JST_BENCHMARK_CONFIG(([]{
                Atsc3FrameSync config;
                return config;
            }())),
        },
    };
}

}  // namespace Jetstream::Modules
