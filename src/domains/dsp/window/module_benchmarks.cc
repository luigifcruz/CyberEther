#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/window/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("window") {
    Window shortWindow;
    shortWindow.size = 2048;

    Window large;
    large.size = 65536;

    return {
        {
            .variant = "2048",
            .inputs = {},
            .config = JST_BENCHMARK_CONFIG(shortWindow),
        },
        {
            .variant = "65536",
            .inputs = {},
            .config = JST_BENCHMARK_CONFIG(large),
        },
    };
}

}  // namespace Jetstream::Modules
