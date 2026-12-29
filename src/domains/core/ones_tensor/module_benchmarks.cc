#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/core/ones_tensor/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("ones_tensor") {
    OnesTensor real;
    real.shape = {65536};
    real.dataType = "F32";

    OnesTensor complex;
    complex.shape = {8192};
    complex.dataType = "CF32";

    OnesTensor complexLarge;
    complexLarge.shape = {65536};
    complexLarge.dataType = "CF32";

    return {
        {
            .variant = "F32-65536",
            .inputs = {},
            .config = JST_BENCHMARK_CONFIG(real),
        },
        {
            .variant = "CF32-8192",
            .inputs = {},
            .config = JST_BENCHMARK_CONFIG(complex),
        },
        {
            .variant = "CF32-65536",
            .inputs = {},
            .config = JST_BENCHMARK_CONFIG(complexLarge),
        },
    };
}

}  // namespace Jetstream::Modules
