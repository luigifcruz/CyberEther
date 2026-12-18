#include "jetstream/benchmark.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/fft/module.hh"

namespace Jetstream::Modules {

JST_BENCHMARKS("fft") {
    return {
        {
            .variant = "CF32-8192",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 8192),
            },
            .config = JST_BENCHMARK_CONFIG(Fft{}),
        },
        {
            .variant = "CF64-8192",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF64, 8192),
            },
            .config = JST_BENCHMARK_CONFIG(Fft{}),
        },
        {
            .variant = "CF32-65536",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF32, 65536),
            },
            .config = JST_BENCHMARK_CONFIG(Fft{}),
        },
        {
            .variant = "CF64-65536",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", CF64, 65536),
            },
            .config = JST_BENCHMARK_CONFIG(Fft{}),
        },
        {
            .variant = "F32-8192",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", F32, 8192),
            },
            .config = JST_BENCHMARK_CONFIG(Fft{}),
        },
        {
            .variant = "F64-8192",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", F64, 8192),
            },
            .config = JST_BENCHMARK_CONFIG(Fft{}),
        },
        {
            .variant = "F32-65536",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", F32, 65536),
            },
            .config = JST_BENCHMARK_CONFIG(Fft{}),
        },
        {
            .variant = "F64-65536",
            .inputs = {
                JST_BENCHMARK_INPUT("signal", F64, 65536),
            },
            .config = JST_BENCHMARK_CONFIG(Fft{}),
        },
    };
}

}  // namespace Jetstream::Modules
