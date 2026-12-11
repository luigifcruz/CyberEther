#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "jetstream/constants.hh"
#include "jetstream/domains/dsp/filter/module.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/testing.hh"

using namespace Jetstream;

namespace {

TensorMap FilterInput(const Tensor& input) {
    TensorMap ports;
    ports["signal"].requested("source", "signal");
    ports["signal"].tensor = input;
    return ports;
}

void RequireValidationError(const DeviceType device,
                            const RuntimeType runtime,
                            const ProviderType& provider,
                            const Modules::Filter& config,
                            const Tensor& cpuInput) {
    Tensor input = cpuInput;
    if (device != DeviceType::CPU) {
        Tensor deviceInput;
        if (deviceInput.create(device, cpuInput) != Result::SUCCESS) {
            Buffer::Config fallbackConfig{};
            if (device == DeviceType::Vulkan) {
                fallbackConfig.residency = Residency::Shared;
            }
            REQUIRE(detail::CopyTensorToDevice(deviceInput, device, cpuInput, fallbackConfig) ==
                    Result::SUCCESS);
        }
        REQUIRE(deviceInput.propagateAttributes(cpuInput) == Result::SUCCESS);
        input = deviceInput;
    }

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("filter", device, runtime, provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, FilterInput(input)) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

template<typename T>
T StreamSample(const U64 time, const U64 lane) {
    const F64 angleA = 2.0 * JST_PI * 0.1735615 * static_cast<F64>(time) + static_cast<F64>(lane);
    const F64 angleB = 2.0 * JST_PI * (-0.2) * static_cast<F64>(time) + 0.5 * static_cast<F64>(lane);
    if constexpr (std::is_same_v<T, CF32>) {
        const CF64 value = std::polar(0.7, angleA) + std::polar(0.4, angleB);
        return CF32(static_cast<F32>(value.real()), static_cast<F32>(value.imag()));
    } else {
        return static_cast<F32>(0.7 * std::cos(angleA) + 0.4 * std::cos(angleB));
    }
}

U64 ExpectedProducedCount(const F64 currentTime,
                          const U64 streamLength,
                          const F64 step,
                          F64& updatedTime) {
    const F64 duration = static_cast<F64>(streamLength);
    if (currentTime >= duration) {
        updatedTime = currentTime - duration;
        return 0;
    }

    U64 produced = static_cast<U64>(std::floor((duration - currentTime) / step)) + 1;
    while (produced > 0 && currentTime + static_cast<F64>(produced - 1) * step >= duration) {
        --produced;
    }
    while (currentTime + static_cast<F64>(produced) * step < duration) {
        ++produced;
    }

    updatedTime = currentTime + static_cast<F64>(produced) * step - duration;
    if (updatedTime < 0.0) {
        updatedTime = 0.0;
    }
    return produced;
}

template<typename T>
std::vector<CF32> StreamFilterOutputs(const DeviceType device,
                                      const RuntimeType runtime,
                                      const ProviderType& provider,
                                      const Modules::Filter& config,
                                      const U64 samples,
                                      const U64 frames,
                                      const std::string& layout) {
    constexpr U64 kBatches = 2;
    const bool sampleFirst = layout == "sample-first";
    const bool strided = layout == "strided";
    const Index sampleAxis = sampleFirst ? Index{0} : Index{1};
    const Index batchAxis = sampleFirst ? Index{1} : Index{0};

    Tensor input;
    const Shape inputShape = sampleFirst
                                 ? Shape{samples, kBatches}
                                 : Shape{kBatches, strided ? (2 * samples + 1) : samples};
    REQUIRE(input.create(DeviceType::CPU, TypeToDataType<T>(), inputShape) == Result::SUCCESS);
    if (strided) {
        REQUIRE(input.slice({Token(), Token(U64{1}, 2 * samples + 1, U64{2})}) == Result::SUCCESS);
        REQUIRE(input.offset() > 0);
        REQUIRE_FALSE(input.contiguous());
    }
    REQUIRE(input.setAttribute("sampleAxis", sampleAxis) == Result::SUCCESS);
    REQUIRE(input.setAttribute("batchAxis", batchAxis) == Result::SUCCESS);

    TestContext ctx("filter", device, runtime, provider);
    ctx.setConfig(config);
    ctx.setInput("signal", input);
    REQUIRE(ctx.start() == Result::SUCCESS);

    const F64 step = config.sampleRate / config.bandwidth;
    U64 outputSamples = static_cast<U64>(std::ceil(static_cast<F64>(samples) / step));
    while (static_cast<F64>(outputSamples) * step < static_cast<F64>(samples)) {
        ++outputSamples;
    }
    const U64 quantum = kBatches * outputSamples;

    std::vector<CF32> collected;
    F64 nextTime = 0.0;
    U64 pendingCount = 0;

    for (U64 frame = 0; frame < frames; ++frame) {
        for (U64 batch = 0; batch < kBatches; ++batch) {
            for (U64 sample = 0; sample < samples; ++sample) {
                const U64 time = (frame * kBatches + batch) * samples + sample;
                const U64 offset = batch * input.stride(batchAxis) +
                                   sample * input.stride(sampleAxis);
                input.data<T>()[offset] = StreamSample<T>(time, 0);
            }
        }

        REQUIRE(ctx.compute() == Result::SUCCESS);

        F64 updatedTime = 0.0;
        const U64 produced = ExpectedProducedCount(nextTime, kBatches * samples, step, updatedTime);
        nextTime = updatedTime;
        pendingCount += produced;
        if (pendingCount < quantum) {
            continue;
        }
        pendingCount -= quantum;

        const auto& frameOutput = ctx.output("buffer");
        const Index outputChannelAxis = std::any_cast<Index>(frameOutput.attribute("channelAxis"));
        const Index outputSampleAxis = std::any_cast<Index>(frameOutput.attribute("sampleAxis"));
        const Index outputBatchAxis = std::any_cast<Index>(frameOutput.attribute("batchAxis"));
        const U64 headCount = frameOutput.shape(outputChannelAxis);
        REQUIRE(frameOutput.shape(outputSampleAxis) == outputSamples);
        for (U64 head = 0; head < headCount; ++head) {
            for (U64 batch = 0; batch < kBatches; ++batch) {
                for (U64 sample = 0; sample < outputSamples; ++sample) {
                    const U64 offset = head * frameOutput.stride(outputChannelAxis) +
                                       batch * frameOutput.stride(outputBatchAxis) +
                                       sample * frameOutput.stride(outputSampleAxis);
                    collected.push_back(frameOutput.data<CF32>()[offset]);
                }
            }
        }
    }

    REQUIRE(ctx.stop() == Result::SUCCESS);
    REQUIRE(!collected.empty());
    return collected;
}

}  // namespace

TEST_CASE("Filter - CPU registration", "[modules][filter]") {
    const auto implementations = Registry::ListAvailableModules("filter");
    REQUIRE(!implementations.empty());
    const auto cpuIt = std::find_if(implementations.begin(), implementations.end(),
                                    [](const auto& impl) {
                                        return impl.device == DeviceType::CPU &&
                                               impl.runtime == RuntimeType::NATIVE;
                                    });
    REQUIRE(cpuIt != implementations.end());
}

TEST_CASE("Filter - Validates configuration and input metadata", "[modules][filter][validation]") {
    const auto implementations = Registry::ListAvailableModules("filter");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {64}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);

            Modules::Filter config;
            SECTION("zero sample rate") {
                config.sampleRate = 0.0;
            }
            SECTION("nonfinite sample rate") {
                config.sampleRate = std::numeric_limits<F64>::infinity();
            }
            SECTION("zero bandwidth") {
                config.bandwidth = 0.0;
            }
            SECTION("bandwidth above sample rate") {
                config.bandwidth = config.sampleRate * 1.1;
            }
            SECTION("stalled countdown ratio") {
                Tensor singleSample;
                REQUIRE(singleSample.create(DeviceType::CPU, DataType::CF32, {1}) == Result::SUCCESS);
                REQUIRE(singleSample.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
                input = singleSample;
                config.sampleRate = std::ldexp(1.0, 54);
                config.bandwidth = 1.0;
                config.center = {0.0};
            }
            SECTION("zero taps") {
                config.taps = 0;
            }
            SECTION("even taps") {
                config.taps = 100;
            }
            SECTION("overflowing taps") {
                config.taps = std::numeric_limits<U64>::max();
            }
            SECTION("empty center vector") {
                config.center.clear();
            }
            SECTION("nonfinite center") {
                config.center = {std::numeric_limits<F64>::quiet_NaN()};
            }
            SECTION("center outside Nyquist") {
                config.center = {config.sampleRate * 0.6};
            }
            SECTION("nested channel axis") {
                Tensor channelized;
                REQUIRE(channelized.create(DeviceType::CPU, DataType::CF32, {2, 64}) == Result::SUCCESS);
                REQUIRE(channelized.setAttribute("channelAxis", Index{0}) == Result::SUCCESS);
                REQUIRE(channelized.setAttribute("sampleAxis", Index{1}) == Result::SUCCESS);
                input = channelized;
            }
            SECTION("missing sample axis on multidimensional input") {
                Tensor untagged;
                REQUIRE(untagged.create(DeviceType::CPU, DataType::CF32, {2, 64}) == Result::SUCCESS);
                input = untagged;
            }
            SECTION("near-limit broadcast extent") {
                Tensor broadcast;
                REQUIRE(broadcast.create(DeviceType::CPU, DataType::U8, {1}) == Result::SUCCESS);
                REQUIRE(broadcast.broadcastTo({std::numeric_limits<U64>::max() - 10}) ==
                        Result::SUCCESS);
                REQUIRE(broadcast.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
                input = broadcast;
                config.bandwidth = config.sampleRate;
                config.taps = 1;
            }
            SECTION("unsupported dtype") {
                Tensor unsupported;
                REQUIRE(unsupported.create(DeviceType::CPU, DataType::U8, {64}) == Result::SUCCESS);
                REQUIRE(unsupported.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
                input = unsupported;
            }

            RequireValidationError(impl.device, impl.runtime, impl.provider, config, input);
        }
    }
}

TEST_CASE("Filter - Arbitrary rate bandpass, downconversion, and rejection on every implementation",
          "[modules][filter][frequency]") {
    constexpr F64 kSampleRate = 2.0e6;
    constexpr F64 kBandwidth = 213.7e3;
    constexpr F64 kCenter0 = 347.123e3;
    constexpr F64 kCenter1 = -400.0e3;
    constexpr F64 kToneOffset0 = 15.0e3;
    constexpr U64 kInputSamples = 4096;
    constexpr U64 kTaps = 101;
    constexpr U64 kTransientSamples = 20;

    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kInputSamples}) == Result::SUCCESS);
    REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
    for (U64 sample = 0; sample < kInputSamples; ++sample) {
        const F64 time = static_cast<F64>(sample);
        const CF64 tone0 = std::polar(1.0, 2.0 * JST_PI * ((kCenter0 + kToneOffset0) / kSampleRate) * time);
        const CF64 tone1 = std::polar(0.75, 2.0 * JST_PI * (kCenter1 / kSampleRate) * time);
        const CF64 interferer = std::polar(2.0, 2.0 * JST_PI * (0.0 / kSampleRate) * time);
        const CF64 total = tone0 + tone1 + interferer;
        input.at<CF32>(sample) = CF32(static_cast<F32>(total.real()),
                                      static_cast<F32>(total.imag()));
    }

    Modules::Filter config;
    config.sampleRate = kSampleRate;
    config.bandwidth = kBandwidth;
    config.center = {kCenter0, kCenter1, 750.0e3};
    config.taps = kTaps;

    const auto implementations = Registry::ListAvailableModules("filter");
    REQUIRE(!implementations.empty());

    const F64 step = kSampleRate / kBandwidth;
    const F64 delay = static_cast<F64>(kTaps + 1) / 2.0;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("filter", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("signal", input);
            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("buffer");
            REQUIRE(output.dtype() == DataType::CF32);
            REQUIRE(output.shape(0) == 3);
            REQUIRE(output.shape(1) == static_cast<U64>(std::ceil(kInputSamples / step)));
            REQUIRE(std::any_cast<Index>(output.attribute("channelAxis")) == Index{0});
            REQUIRE(std::any_cast<Index>(output.attribute("sampleAxis")) == Index{1});
            REQUIRE_THAT(std::any_cast<F32>(output.attribute("sampleRate")),
                         Catch::Matchers::WithinAbs(static_cast<F32>(kBandwidth), 1e-2f));

            F64 head0ErrorPower = 0.0;
            F64 head1ErrorPower = 0.0;
            F64 head2StopbandPower = 0.0;
            const U64 checkedCount = output.shape(1) - kTransientSamples;
            for (U64 index = kTransientSamples; index < output.shape(1); ++index) {
                const F64 inputTime = static_cast<F64>(index) * step - delay;
                const CF64 expected0 = std::polar(1.0,
                                                  2.0 * JST_PI * (kToneOffset0 / kSampleRate) * inputTime);
                const CF64 expected1(0.75, 0.0);
                head0ErrorPower += std::norm(static_cast<CF64>(output.at<CF32>(0, index)) - expected0);
                head1ErrorPower += std::norm(static_cast<CF64>(output.at<CF32>(1, index)) - expected1);
                head2StopbandPower += std::norm(static_cast<CF64>(output.at<CF32>(2, index)));
            }

            REQUIRE(std::sqrt(head0ErrorPower / checkedCount) < 2.0e-3);
            REQUIRE(std::sqrt(head1ErrorPower / checkedCount) < 2.0e-3);
            REQUIRE(std::sqrt(head2StopbandPower / checkedCount) < 1.0e-3);
        }
    }
}

TEST_CASE("Filter - Streaming FM demodulation is click-free across buffer seams",
          "[modules][filter][streaming][fm]") {
    constexpr F64 kSampleRate = 2.0e6;
    constexpr F64 kBandwidth = 213.7e3;
    constexpr F64 kCenter = 347.123e3;
    constexpr F64 kAudioFrequency = 1000.0;
    constexpr F64 kDeviation = 50.0e3;
    constexpr U64 kBufferSize = 1024;
    constexpr U64 kFrames = 10;
    constexpr U64 kTaps = 101;
    constexpr U64 kTransientSamples = 20;

    Modules::Filter config;
    config.sampleRate = kSampleRate;
    config.bandwidth = kBandwidth;
    config.center = {kCenter};
    config.taps = kTaps;

    const F64 step = kSampleRate / kBandwidth;
    const F64 delay = static_cast<F64>(kTaps + 1) / 2.0;

    const auto implementations = Registry::ListAvailableModules("filter");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kBufferSize}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);

            TestContext ctx("filter", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("signal", input);
            REQUIRE(ctx.start() == Result::SUCCESS);

            U64 outputSamples = static_cast<U64>(std::ceil(static_cast<F64>(kBufferSize) / step));
            while (static_cast<F64>(outputSamples) * step < static_cast<F64>(kBufferSize)) {
                ++outputSamples;
            }
            std::vector<CF32> stream;
            F64 nextTime = 0.0;
            U64 pendingCount = 0;

            for (U64 frame = 0; frame < kFrames; ++frame) {
                for (U64 sample = 0; sample < kBufferSize; ++sample) {
                    const F64 time = static_cast<F64>(frame * kBufferSize + sample);
                    const F64 fmPhase = 2.0 * JST_PI * (kCenter / kSampleRate) * time +
                                        (kDeviation / kAudioFrequency) *
                                            std::sin(2.0 * JST_PI * (kAudioFrequency / kSampleRate) * time);
                    const CF64 signal = std::polar(1.0, fmPhase) +
                                        std::polar(2.0, 2.0 * JST_PI * (-400.0e3 / kSampleRate) * time);
                    input.at<CF32>(sample) = CF32(static_cast<F32>(signal.real()),
                                                  static_cast<F32>(signal.imag()));
                }

                REQUIRE(ctx.compute() == Result::SUCCESS);

                F64 updatedTime = 0.0;
                const U64 produced = ExpectedProducedCount(nextTime, kBufferSize, step, updatedTime);
                nextTime = updatedTime;
                pendingCount += produced;
                if (pendingCount < outputSamples) {
                    continue;
                }
                pendingCount -= outputSamples;

                const Tensor& output = ctx.output("buffer");
                for (U64 index = 0; index < outputSamples; ++index) {
                    stream.push_back(output.at<CF32>(0, index));
                }
            }

            REQUIRE(ctx.stop() == Result::SUCCESS);
            REQUIRE(stream.size() > kTransientSamples + 2);

            F64 maxError = 0.0;
            for (U64 index = kTransientSamples; index + 1 < stream.size(); ++index) {
                const CF64 previous = static_cast<CF64>(stream[index]);
                const CF64 current = static_cast<CF64>(stream[index + 1]);
                const F64 demodulated = std::arg(std::conj(previous) * current) *
                                        (kBandwidth / (2.0 * JST_PI * kDeviation));
                const F64 midpointTime = ((static_cast<F64>(index) + 0.5) * step - delay) / kSampleRate;
                const F64 expected = std::cos(2.0 * JST_PI * kAudioFrequency * midpointTime);
                maxError = std::max(maxError, std::abs(demodulated - expected));
            }
            REQUIRE(maxError < 1.0e-3);
        }
    }
}

TEST_CASE("Filter - Streaming matches CPU across layouts, dtypes, and devices",
          "[modules][filter][streaming]") {
    const auto implementations = Registry::ListAvailableModules("filter");
    REQUIRE(!implementations.empty());

    Modules::Filter config;
    config.sampleRate = 2.0e6;
    config.bandwidth = 317.4e3;
    config.center = {347.123e3, -400.0e3};
    config.taps = 31;

    constexpr U64 kFrames = 12;
    const std::array<U64, 2> sampleSizes{13, 128};
    const std::array<std::string, 3> layouts{"contiguous", "sample-first", "strided"};

    for (const U64 samples : sampleSizes) {
        for (const std::string& layout : layouts) {
            const auto expectedComplex = StreamFilterOutputs<CF32>(
                DeviceType::CPU, RuntimeType::NATIVE, "generic", config, samples, kFrames, layout);
            const auto expectedReal = StreamFilterOutputs<F32>(
                DeviceType::CPU, RuntimeType::NATIVE, "generic", config, samples, kFrames, layout);

            for (const auto& impl : implementations) {
                DYNAMIC_SECTION("Device: " << impl.device
                                << " Runtime: " << impl.runtime
                                << " Provider: " << impl.provider
                                << " Samples: " << samples
                                << " Layout: " << layout) {
                    const auto actualComplex = StreamFilterOutputs<CF32>(
                        impl.device, impl.runtime, impl.provider, config, samples, kFrames, layout);
                    REQUIRE(actualComplex.size() == expectedComplex.size());
                    for (U64 index = 0; index < expectedComplex.size(); ++index) {
                        CAPTURE(index);
                        REQUIRE(std::abs(actualComplex[index] - expectedComplex[index]) < 2.0e-4f);
                    }

                    const auto actualReal = StreamFilterOutputs<F32>(
                        impl.device, impl.runtime, impl.provider, config, samples, kFrames, layout);
                    REQUIRE(actualReal.size() == expectedReal.size());
                    for (U64 index = 0; index < expectedReal.size(); ++index) {
                        CAPTURE(index);
                        REQUIRE(std::abs(actualReal[index] - expectedReal[index]) < 2.0e-4f);
                    }
                }
            }
        }
    }
}

TEST_CASE("Filter - Reconfigures center in place and recreates on rate or tap changes",
          "[modules][filter][reconfigure]") {
    constexpr F64 kSampleRate = 2.0e6;
    constexpr F64 kBandwidth = 250.0e3;
    constexpr U64 kBufferSize = 1024;

    const auto implementations = Registry::ListAvailableModules("filter");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kBufferSize}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            for (U64 sample = 0; sample < kBufferSize; ++sample) {
                const F64 time = static_cast<F64>(sample);
                const CF64 signal = std::polar(1.0, 2.0 * JST_PI * (300.0e3 / kSampleRate) * time) +
                                    std::polar(1.0, 2.0 * JST_PI * (-250.0e3 / kSampleRate) * time);
                input.at<CF32>(sample) = CF32(static_cast<F32>(signal.real()),
                                              static_cast<F32>(signal.imag()));
            }

            Modules::Filter config;
            config.sampleRate = kSampleRate;
            config.bandwidth = kBandwidth;
            config.center = {300.0e3};
            config.taps = 51;

            TestContext ctx("filter", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("signal", input);
            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);

            const Index initialOutputId = ctx.output("buffer").id();

            Modules::Filter retuned = config;
            retuned.center = {-250.0e3};
            REQUIRE(ctx.reconfigure(retuned) == Result::SUCCESS);
            REQUIRE(ctx.output("buffer").id() == initialOutputId);

            REQUIRE(ctx.compute() == Result::SUCCESS);
            const Tensor& output = ctx.output("buffer");
            const U64 steadyStart = output.shape(1) / 2;
            F64 averageMagnitude = 0.0;
            for (U64 index = steadyStart; index < output.shape(1); ++index) {
                averageMagnitude += std::abs(output.at<CF32>(0, index));
            }
            averageMagnitude /= static_cast<F64>(output.shape(1) - steadyStart);
            REQUIRE_THAT(averageMagnitude, Catch::Matchers::WithinAbs(1.0, 2.0e-2));

            Modules::Filter resized = retuned;
            resized.bandwidth = 200.0e3;
            REQUIRE(ctx.reconfigure(resized) == Result::RECREATE);

            resized = retuned;
            resized.taps = 61;
            REQUIRE(ctx.reconfigure(resized) == Result::RECREATE);

            resized = retuned;
            resized.center = {-250.0e3, 300.0e3};
            REQUIRE(ctx.reconfigure(resized) == Result::RECREATE);

            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Filter - Live retuning preserves pre-retune oscillator mapping in retained history",
          "[modules][filter][reconfigure][history]") {
    const auto implementations = Registry::ListAvailableModules("filter");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {4}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            for (U64 sample = 0; sample < 4; ++sample) {
                input.at<CF32>(sample) = CF32(1.0f, 0.0f);
            }

            Modules::Filter config;
            config.sampleRate = 8.0;
            config.bandwidth = 8.0;
            config.center = {0.0};
            config.taps = 1;

            TestContext ctx("filter", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("signal", input);
            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);

            Modules::Filter retuned = config;
            retuned.center = {2.0};
            REQUIRE(ctx.reconfigure(retuned) == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);

            const Tensor& output = ctx.output("buffer");
            REQUIRE(output.shape() == Shape{1, 4});
            REQUIRE(std::abs(output.at<CF32>(0, 0) - CF32(1.0f, 0.0f)) < 1.0e-5f);
            REQUIRE(std::abs(output.at<CF32>(0, 1) - CF32(1.0f, 0.0f)) < 1.0e-5f);
            REQUIRE(std::abs(output.at<CF32>(0, 2) - CF32(0.0f, -1.0f)) < 1.0e-5f);
            REQUIRE(std::abs(output.at<CF32>(0, 3) - CF32(-1.0f, 0.0f)) < 1.0e-5f);

            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }
}
