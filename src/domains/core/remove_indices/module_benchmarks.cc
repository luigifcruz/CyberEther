#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/core/remove_indices/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("remove_indices") {
    RemoveIndices antennas;
    antennas.axis = 0;
    antennas.indices = {3, 40};

    RemoveIndices products;
    products.axis = -1;
    products.indices = {2};

    RemoveIndices channels;
    channels.axis = 1;
    channels.indices = {0, 8, 16, 24, 32, 40, 48, 56};

    return {
        {
            .variant = "CF32-antennas-64x64x32",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", CF32, 64, 64, 32),
            },
            .config = JST_BENCHMARK_CONFIG(antennas),
        },
        {
            .variant = "CF32-products-64x256x4",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", CF32, 64, 256, 4),
            },
            .config = JST_BENCHMARK_CONFIG(products),
        },
        {
            .variant = "CF32-channels-64x64x16",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", CF32, 64, 64, 16),
            },
            .config = JST_BENCHMARK_CONFIG(channels),
        },
        {
            .variant = "CI8-antennas-64x64x32",
            .inputs = {
                JST_BENCHMARK_INPUT("buffer", CI8, 64, 64, 32),
            },
            .config = JST_BENCHMARK_CONFIG(antennas),
        },
    };
}

}  // namespace Jetstream::Modules
