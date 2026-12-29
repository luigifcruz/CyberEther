#include "jetstream/benchmark.hh"
#include "jetstream/domains/visualization/frame/module.hh"
#include "jetstream/registry.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("frame") {
    Frame config;

    return {
        {
            .variant = "512x512",
            .inputs = {
                JST_BENCHMARK_INPUT("frame", F32, 512, 512),
            },
            .config = JST_BENCHMARK_CONFIG(config),
        },
        {
            .variant = "720x1280x4",
            .inputs = {
                JST_BENCHMARK_INPUT("frame", F32, 720, 1280, 4),
            },
            .config = JST_BENCHMARK_CONFIG(config),
        },
    };
}

}  // namespace Jetstream::Modules
