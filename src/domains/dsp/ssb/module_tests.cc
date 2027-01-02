#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <any>
#include <cmath>
#include <limits>
#include <vector>

#include "jetstream/constants.hh"
#include "jetstream/domains/dsp/ssb/module.hh"
#include "jetstream/registry.hh"
#include "jetstream/testing.hh"

using namespace Jetstream;

namespace {

void RequireSsbValidationError(const Registry::ModuleRegistration& impl,
                               const Modules::SSB& config,
                               const DataType dtype) {
    Tensor input;
    REQUIRE(input.create(impl.device, dtype, {16}) == Result::SUCCESS);
    REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("test", "signal");
    inputs["signal"].tensor = input;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("ssb",
                                  impl.device,
                                  impl.runtime,
                                  impl.provider,
                                  module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

void RequireSsbSignalValidationError(const Registry::ModuleRegistration& impl,
                                     const Tensor& input,
                                     const Modules::SSB& config = Modules::SSB{}) {
    TensorMap inputs;
    inputs["signal"].requested("test", "signal");
    inputs["signal"].tensor = input;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("ssb",
                                  impl.device,
                                  impl.runtime,
                                  impl.provider,
                                  module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

F32 ToneAmplitude(const F32* samples,
                  const U64 stride,
                  const U64 firstSample,
                  const U64 totalSamples,
                  const F32 frequency,
                  const F32 sampleRate) {
    F64 cosineSum = 0.0;
    F64 sineSum = 0.0;
    F64 windowSum = 0.0;
    const U64 count = totalSamples - firstSample;
    for (U64 index = 0; index < count; ++index) {
        const U64 sample = firstSample + index;
        const F64 windowPhase = 2.0 * JST_PI * static_cast<F64>(index) /
                                static_cast<F64>(count - 1);
        const F64 window = 0.42 - 0.5 * std::cos(windowPhase) +
                           0.08 * std::cos(2.0 * windowPhase);
        const F64 phase = 2.0 * JST_PI * static_cast<F64>(frequency) *
                          static_cast<F64>(sample) / static_cast<F64>(sampleRate);
        const F64 value = static_cast<F64>(samples[sample * stride]) * window;
        cosineSum += value * std::cos(phase);
        sineSum += value * std::sin(phase);
        windowSum += window;
    }
    return static_cast<F32>(2.0 * std::hypot(cosineSum, sineSum) / windowSum);
}

F32 RmsLevel(const F32* samples,
             const U64 stride,
             const U64 firstSample,
             const U64 totalSamples) {
    F64 energy = 0.0;
    const U64 count = totalSamples - firstSample;
    for (U64 sample = firstSample; sample < totalSamples; ++sample) {
        const F64 value = static_cast<F64>(samples[sample * stride]);
        energy += value * value;
    }
    return static_cast<F32>(std::sqrt(energy / static_cast<F64>(count)));
}

F32 PeakAmplitude(const F32* samples,
                  const U64 stride,
                  const U64 firstSample,
                  const U64 totalSamples) {
    F32 peak = 0.0f;
    for (U64 sample = firstSample; sample < totalSamples; ++sample) {
        peak = std::max(peak, std::abs(samples[sample * stride]));
    }
    return peak;
}

void FillComplexTone(Tensor& tensor,
                     const F32 frequency,
                     const F32 sampleRate,
                     const U64 startSample = 0,
                     const F32 amplitude = 1.0f) {
    auto* data = tensor.data<CF32>();
    for (U64 sample = 0; sample < tensor.size(); ++sample) {
        const F64 phase = 2.0 * JST_PI * static_cast<F64>(frequency) *
                          static_cast<F64>(startSample + sample) /
                          static_cast<F64>(sampleRate);
        data[sample] = CF32{
            amplitude * static_cast<F32>(std::cos(phase)),
            amplitude * static_cast<F32>(std::sin(phase)),
        };
    }
}

}  // namespace

TEST_CASE("SSB - USB recovers upper sideband and rejects lower sideband",
          "[modules][ssb][usb]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 48e3f;
    constexpr U64 kSampleCount = 8192;
    constexpr U64 kSettleSamples = 2048;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ssb", impl.device, impl.runtime, impl.provider);

            Modules::SSB config;
            config.mode = "usb";
            config.lowCut = 300.0f;
            config.highCut = 2700.0f;
            config.sampleRate = kSampleRate;
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kSampleCount}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);

            auto* data = input.data<CF32>();
            for (U64 sample = 0; sample < kSampleCount; ++sample) {
                const F64 time = static_cast<F64>(sample) / static_cast<F64>(kSampleRate);
                const F64 wantedPhase = 2.0 * JST_PI * 1000.0 * time;
                const F64 unwantedPhase = -2.0 * JST_PI * 1400.0 * time;
                const F64 adjacentPhase = 2.0 * JST_PI * 3600.0 * time;
                data[sample] = CF32{
                    static_cast<F32>(std::cos(wantedPhase) + std::cos(unwantedPhase) +
                                     std::cos(adjacentPhase) + 0.5),
                    static_cast<F32>(std::sin(wantedPhase) + std::sin(unwantedPhase) +
                                     std::sin(adjacentPhase)),
                };
            }
            ctx.setInput("signal", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("signal");
            REQUIRE(output.dtype() == DataType::F32);
            REQUIRE(output.shape() == Shape{kSampleCount});

            const F32 wantedAmplitude = ToneAmplitude(output.data<F32>(),
                                                      1,
                                                      kSettleSamples,
                                                      kSampleCount,
                                                      1000.0f,
                                                      kSampleRate);
            const F32 oppositeAmplitude = ToneAmplitude(output.data<F32>(),
                                                        1,
                                                        kSettleSamples,
                                                        kSampleCount,
                                                        1400.0f,
                                                        kSampleRate);
            const F32 adjacentAmplitude = ToneAmplitude(output.data<F32>(),
                                                        1,
                                                        kSettleSamples,
                                                        kSampleCount,
                                                        3600.0f,
                                                        kSampleRate);

            F64 dcSum = 0.0;
            for (U64 sample = kSettleSamples; sample < kSampleCount; ++sample) {
                dcSum += static_cast<F64>(output.at<F32>(sample));
            }
            const F32 dcLevel = static_cast<F32>(
                std::abs(dcSum / static_cast<F64>(kSampleCount - kSettleSamples)));

            REQUIRE_THAT(wantedAmplitude, Catch::Matchers::WithinAbs(0.995f, 0.02f));
            REQUIRE(oppositeAmplitude < 5.0e-4f);
            REQUIRE(adjacentAmplitude < 3.0e-3f);
            REQUIRE(dcLevel < 0.03f);
        }
    }
}

TEST_CASE("SSB - LSB recovers lower sideband and rejects upper sideband",
          "[modules][ssb][lsb]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 48e3f;
    constexpr U64 kSampleCount = 8192;
    constexpr U64 kSettleSamples = 2048;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ssb", impl.device, impl.runtime, impl.provider);

            Modules::SSB config;
            config.mode = "lsb";
            config.lowCut = 300.0f;
            config.highCut = 2700.0f;
            config.sampleRate = kSampleRate;
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kSampleCount}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);

            auto* data = input.data<CF32>();
            for (U64 sample = 0; sample < kSampleCount; ++sample) {
                const F64 time = static_cast<F64>(sample) / static_cast<F64>(kSampleRate);
                const F64 wantedLow = -2.0 * JST_PI * 700.0 * time;
                const F64 wantedHigh = -2.0 * JST_PI * 1900.0 * time;
                const F64 unwantedUsb = 2.0 * JST_PI * 1300.0 * time;
                data[sample] = CF32{
                    static_cast<F32>(std::cos(wantedLow) + 0.5 * std::cos(wantedHigh) +
                                     std::cos(unwantedUsb)),
                    static_cast<F32>(std::sin(wantedLow) + 0.5 * std::sin(wantedHigh) +
                                     std::sin(unwantedUsb)),
                };
            }
            ctx.setInput("signal", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("signal");
            const F32 lowTone = ToneAmplitude(output.data<F32>(),
                                              1,
                                              kSettleSamples,
                                              kSampleCount,
                                              700.0f,
                                              kSampleRate);
            const F32 highTone = ToneAmplitude(output.data<F32>(),
                                               1,
                                               kSettleSamples,
                                               kSampleCount,
                                               1900.0f,
                                               kSampleRate);
            const F32 unwantedTone = ToneAmplitude(output.data<F32>(),
                                                   1,
                                                   kSettleSamples,
                                                   kSampleCount,
                                                   1300.0f,
                                                   kSampleRate);

            REQUIRE_THAT(lowTone, Catch::Matchers::WithinAbs(0.995f, 0.02f));
            REQUIRE_THAT(highTone, Catch::Matchers::WithinAbs(0.497f, 0.02f));
            REQUIRE(unwantedTone < 5.0e-4f);
        }
    }
}

TEST_CASE("SSB - Frequency offset aligns shifted carrier",
          "[modules][ssb][offset]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 48e3f;
    constexpr U64 kSampleCount = 8192;
    constexpr U64 kSettleSamples = 2048;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            SECTION("USB positive carrier offset") {
                TestContext ctx("ssb", impl.device, impl.runtime, impl.provider);

                Modules::SSB config;
                config.mode = "usb";
                config.lowCut = 300.0f;
                config.highCut = 2700.0f;
                config.frequencyOffset = 500.0f;
                config.sampleRate = kSampleRate;
                ctx.setConfig(config);

                Tensor input;
                REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kSampleCount}) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
                FillComplexTone(input, 1500.0f, kSampleRate);
                ctx.setInput("signal", input);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& output = ctx.output("signal");
                const F32 shiftedAudio = ToneAmplitude(output.data<F32>(),
                                                       1,
                                                       kSettleSamples,
                                                       kSampleCount,
                                                       1000.0f,
                                                       kSampleRate);
                const F32 unshiftedAudio = ToneAmplitude(output.data<F32>(),
                                                         1,
                                                         kSettleSamples,
                                                         kSampleCount,
                                                         1500.0f,
                                                         kSampleRate);

                REQUIRE_THAT(shiftedAudio, Catch::Matchers::WithinAbs(0.995f, 0.02f));
                REQUIRE(unshiftedAudio < 1.0e-2f);
            }

            SECTION("LSB negative carrier offset") {
                TestContext ctx("ssb", impl.device, impl.runtime, impl.provider);

                Modules::SSB config;
                config.mode = "lsb";
                config.lowCut = 300.0f;
                config.highCut = 2700.0f;
                config.frequencyOffset = -400.0f;
                config.sampleRate = kSampleRate;
                ctx.setConfig(config);

                Tensor input;
                REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kSampleCount}) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
                FillComplexTone(input, -1600.0f, kSampleRate);
                ctx.setInput("signal", input);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& output = ctx.output("signal");
                const F32 shiftedAudio = ToneAmplitude(output.data<F32>(),
                                                       1,
                                                       kSettleSamples,
                                                       kSampleCount,
                                                       1200.0f,
                                                       kSampleRate);

                REQUIRE_THAT(shiftedAudio, Catch::Matchers::WithinAbs(0.995f, 0.02f));
            }
        }
    }
}

TEST_CASE("SSB - Narrow passband works at high sample rates",
          "[modules][ssb][narrow]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 240e3f;
    constexpr U64 kSampleCount = 32768;
    constexpr U64 kSettleSamples = 16384;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ssb", impl.device, impl.runtime, impl.provider);

            Modules::SSB config;
            config.mode = "usb";
            config.lowCut = 500.0f;
            config.highCut = 900.0f;
            config.sampleRate = kSampleRate;
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kSampleCount}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);

            auto* data = input.data<CF32>();
            for (U64 sample = 0; sample < kSampleCount; ++sample) {
                const F64 time = static_cast<F64>(sample) / static_cast<F64>(kSampleRate);
                const F64 cwPhase = 2.0 * JST_PI * 700.0 * time;
                const F64 oppositePhase = -2.0 * JST_PI * 700.0 * time;
                const F64 nearbyPhase = 2.0 * JST_PI * 1500.0 * time;
                data[sample] = CF32{
                    static_cast<F32>(std::cos(cwPhase) + std::cos(oppositePhase) +
                                     std::cos(nearbyPhase)),
                    static_cast<F32>(std::sin(cwPhase) + std::sin(oppositePhase) +
                                     std::sin(nearbyPhase)),
                };
            }
            ctx.setInput("signal", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("signal");
            const F32 cwAmplitude = ToneAmplitude(output.data<F32>(),
                                                  1,
                                                  kSettleSamples,
                                                  kSampleCount,
                                                  700.0f,
                                                  kSampleRate);
            const F32 nearbyAmplitude = ToneAmplitude(output.data<F32>(),
                                                      1,
                                                      kSettleSamples,
                                                      kSampleCount,
                                                      1500.0f,
                                                      kSampleRate);

            REQUIRE_THAT(cwAmplitude, Catch::Matchers::WithinAbs(0.995f, 0.02f));
            REQUIRE(nearbyAmplitude < 5.0e-4f);
        }
    }
}

TEST_CASE("SSB - Preserves state seamlessly across buffers and batches",
          "[modules][ssb][continuity]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 48e3f;
    constexpr U64 kBatchCount = 4;
    constexpr U64 kChunkSize = 512;
    constexpr U64 kTotalSamples = kBatchCount * kChunkSize;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::SSB config;
            config.mode = "usb";
            config.lowCut = 300.0f;
            config.highCut = 2700.0f;
            config.frequencyOffset = 125.0f;
            config.sampleRate = kSampleRate;

            TestContext singleCtx("ssb", impl.device, impl.runtime, impl.provider);
            singleCtx.setConfig(config);
            Tensor fullInput;
            REQUIRE(fullInput.create(DeviceType::CPU, DataType::CF32, {kTotalSamples}) ==
                    Result::SUCCESS);
            REQUIRE(fullInput.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            FillComplexTone(fullInput, 1125.0f, kSampleRate);
            singleCtx.setInput("signal", fullInput);
            REQUIRE(singleCtx.run() == Result::SUCCESS);
            const Tensor& singleOutput = singleCtx.output("signal");

            TestContext chunkedCtx("ssb", impl.device, impl.runtime, impl.provider);
            chunkedCtx.setConfig(config);
            Tensor chunkInput;
            REQUIRE(chunkInput.create(DeviceType::CPU, DataType::CF32, {kChunkSize}) ==
                    Result::SUCCESS);
            REQUIRE(chunkInput.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            chunkedCtx.setInput("signal", chunkInput);
            REQUIRE(chunkedCtx.start() == Result::SUCCESS);

            for (U64 chunk = 0; chunk < kBatchCount; ++chunk) {
                std::copy_n(fullInput.data<CF32>() + chunk * kChunkSize,
                            kChunkSize,
                            chunkInput.data<CF32>());
                REQUIRE(chunkedCtx.compute() == Result::SUCCESS);
                const Tensor& chunkOutput = chunkedCtx.output("signal");
                for (U64 sample = 0; sample < kChunkSize; ++sample) {
                    const F32 expected = singleOutput.at<F32>(chunk * kChunkSize + sample);
                    REQUIRE_THAT(chunkOutput.at<F32>(sample),
                                 Catch::Matchers::WithinAbs(expected, 1.0e-5f));
                }
            }
            REQUIRE(chunkedCtx.stop() == Result::SUCCESS);

            TestContext batchedCtx("ssb", impl.device, impl.runtime, impl.provider);
            batchedCtx.setConfig(config);
            Tensor batchedInput;
            REQUIRE(batchedInput.create(DeviceType::CPU,
                                        DataType::CF32,
                                        {kBatchCount, kChunkSize}) == Result::SUCCESS);
            REQUIRE(batchedInput.setAttribute("batchAxis", Index{0}) == Result::SUCCESS);
            REQUIRE(batchedInput.setAttribute("sampleAxis", Index{1}) == Result::SUCCESS);
            std::copy_n(fullInput.data<CF32>(), kTotalSamples, batchedInput.data<CF32>());
            batchedCtx.setInput("signal", batchedInput);
            REQUIRE(batchedCtx.run() == Result::SUCCESS);
            const Tensor& batchedOutput = batchedCtx.output("signal");

            for (U64 batch = 0; batch < kBatchCount; ++batch) {
                for (U64 sample = 0; sample < kChunkSize; ++sample) {
                    const F32 expected = singleOutput.at<F32>(batch * kChunkSize + sample);
                    REQUIRE_THAT(batchedOutput.at<F32>(batch, sample),
                                 Catch::Matchers::WithinAbs(expected, 1.0e-5f));
                }
            }
        }
    }
}

TEST_CASE("SSB - Keeps channels independent for either sample-axis placement",
          "[modules][ssb][axes]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 48e3f;
    constexpr U64 kSampleCount = 4096;
    constexpr U64 kSettleSamples = 1536;

    for (const auto& impl : implementations) {
        for (const bool sampleFirst : {false, true}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " sampleFirst: " << sampleFirst) {
                TestContext ctx("ssb", impl.device, impl.runtime, impl.provider);

                Modules::SSB config;
                config.mode = "usb";
                config.sampleRate = kSampleRate;
                ctx.setConfig(config);

                const Shape inputShape = sampleFirst
                    ? Shape{kSampleCount, 2}
                    : Shape{2, kSampleCount};
                Tensor input;
                REQUIRE(input.create(DeviceType::CPU, DataType::CF32, inputShape) ==
                        Result::SUCCESS);
                const Index sampleAxis = sampleFirst ? 0 : 1;
                const Index channelAxis = sampleFirst ? 1 : 0;
                REQUIRE(input.setAttribute("sampleAxis", sampleAxis) == Result::SUCCESS);
                REQUIRE(input.setAttribute("channelAxis", channelAxis) == Result::SUCCESS);

                for (U64 sample = 0; sample < kSampleCount; ++sample) {
                    const F64 phase = 2.0 * JST_PI * 1200.0 *
                                      static_cast<F64>(sample) /
                                      static_cast<F64>(kSampleRate);
                    const CF32 usbTone{
                        static_cast<F32>(std::cos(phase)),
                        static_cast<F32>(std::sin(phase)),
                    };
                    const CF32 lsbTone{
                        static_cast<F32>(std::cos(phase)),
                        static_cast<F32>(-std::sin(phase)),
                    };
                    if (sampleFirst) {
                        input.at<CF32>(sample, 0) = usbTone;
                        input.at<CF32>(sample, 1) = lsbTone;
                    } else {
                        input.at<CF32>(0, sample) = usbTone;
                        input.at<CF32>(1, sample) = lsbTone;
                    }
                }
                ctx.setInput("signal", input);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& output = ctx.output("signal");
                const U64 sampleStride = output.stride(sampleAxis);
                const U64 channelStride = output.stride(channelAxis);
                const F32 channel0 = ToneAmplitude(output.data<F32>(),
                                                   sampleStride,
                                                   kSettleSamples,
                                                   kSampleCount,
                                                   1200.0f,
                                                   kSampleRate);
                const F32 channel1 = RmsLevel(output.data<F32>() + channelStride,
                                              sampleStride,
                                              kSettleSamples,
                                              kSampleCount);

                REQUIRE_THAT(channel0, Catch::Matchers::WithinAbs(0.995f, 0.02f));
                REQUIRE(channel1 < 5.0e-4f);
                REQUIRE(std::any_cast<Index>(output.attribute("sampleAxis")) == sampleAxis);
                REQUIRE(std::any_cast<Index>(output.attribute("channelAxis")) == channelAxis);
            }
        }
    }
}

TEST_CASE("SSB - Handles sliced and strided discontiguous input",
          "[modules][ssb][discontiguous]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 48e3f;
    constexpr U64 kSampleCount = 2048;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor backing;
            REQUIRE(backing.create(DeviceType::CPU,
                                   DataType::CF32,
                                   {3, kSampleCount + 16}) == Result::SUCCESS);
            std::fill_n(backing.data<CF32>(), backing.size(), CF32{0.0f, 0.0f});

            Tensor contiguous;
            REQUIRE(contiguous.create(DeviceType::CPU,
                                      DataType::CF32,
                                      {kSampleCount}) == Result::SUCCESS);
            REQUIRE(contiguous.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            FillComplexTone(contiguous, 1500.0f, kSampleRate);

            for (U64 sample = 0; sample < kSampleCount; ++sample) {
                backing.at<CF32>(1, sample + 7) = contiguous.at<CF32>(sample);
            }

            Tensor sliced = backing;
            REQUIRE(sliced.slice({Token{U64{1}}, Token{U64{7}, U64{7} + kSampleCount}}) ==
                    Result::SUCCESS);
            REQUIRE(sliced.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            REQUIRE(sliced.offset() > 0);

            Tensor stridedBacking;
            REQUIRE(stridedBacking.create(DeviceType::CPU,
                                          DataType::CF32,
                                          {kSampleCount, 2}) == Result::SUCCESS);
            for (U64 sample = 0; sample < kSampleCount; ++sample) {
                stridedBacking.at<CF32>(sample, 0) = CF32{9.0f, -9.0f};
                stridedBacking.at<CF32>(sample, 1) = contiguous.at<CF32>(sample);
            }
            Tensor strided = stridedBacking;
            REQUIRE(strided.slice({Token{}, Token{U64{1}}}) == Result::SUCCESS);
            REQUIRE(strided.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            REQUIRE_FALSE(strided.contiguous());
            REQUIRE(strided.stride(0) == 2);

            Modules::SSB config;
            config.mode = "usb";
            config.sampleRate = kSampleRate;

            TestContext contiguousCtx("ssb", impl.device, impl.runtime, impl.provider);
            contiguousCtx.setConfig(config);
            contiguousCtx.setInput("signal", contiguous);
            REQUIRE(contiguousCtx.run() == Result::SUCCESS);
            const Tensor& reference = contiguousCtx.output("signal");

            TestContext slicedCtx("ssb", impl.device, impl.runtime, impl.provider);
            slicedCtx.setConfig(config);
            slicedCtx.setInput("signal", sliced);
            REQUIRE(slicedCtx.run() == Result::SUCCESS);
            const Tensor& slicedOutput = slicedCtx.output("signal");

            TestContext stridedCtx("ssb", impl.device, impl.runtime, impl.provider);
            stridedCtx.setConfig(config);
            stridedCtx.setInput("signal", strided);
            REQUIRE(stridedCtx.run() == Result::SUCCESS);
            const Tensor& stridedOutput = stridedCtx.output("signal");

            for (U64 sample = 0; sample < kSampleCount; ++sample) {
                REQUIRE_THAT(slicedOutput.at<F32>(sample),
                             Catch::Matchers::WithinAbs(reference.at<F32>(sample), 1.0e-6f));
                REQUIRE_THAT(stridedOutput.at<F32>(sample),
                             Catch::Matchers::WithinAbs(reference.at<F32>(sample), 1.0e-6f));
            }
        }
    }
}

TEST_CASE("SSB - Broadcast inputs match materialized tensors",
          "[modules][ssb][broadcast]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 48e3f;
    constexpr U64 kSampleCount = 2048;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::SSB config;
            config.mode = "usb";
            config.sampleRate = kSampleRate;

            SECTION("channel broadcast duplicates lane output") {
                Tensor singleChannel;
                REQUIRE(singleChannel.create(DeviceType::CPU,
                                             DataType::CF32,
                                             {1, kSampleCount}) == Result::SUCCESS);
                FillComplexTone(singleChannel, 1500.0f, kSampleRate);

                Tensor broadcast = singleChannel;
                REQUIRE(broadcast.broadcastTo({2, kSampleCount}) == Result::SUCCESS);
                REQUIRE(broadcast.setAttribute("channelAxis", Index{0}) == Result::SUCCESS);
                REQUIRE(broadcast.setAttribute("sampleAxis", Index{1}) == Result::SUCCESS);
                REQUIRE(broadcast.stride(0) == 0);

                Tensor referenceInput;
                REQUIRE(referenceInput.create(DeviceType::CPU,
                                              DataType::CF32,
                                              {kSampleCount}) == Result::SUCCESS);
                REQUIRE(referenceInput.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
                std::copy_n(singleChannel.data<CF32>(),
                            kSampleCount,
                            referenceInput.data<CF32>());

                TestContext referenceCtx("ssb", impl.device, impl.runtime, impl.provider);
                referenceCtx.setConfig(config);
                referenceCtx.setInput("signal", referenceInput);
                REQUIRE(referenceCtx.run() == Result::SUCCESS);
                const Tensor& reference = referenceCtx.output("signal");

                TestContext broadcastCtx("ssb", impl.device, impl.runtime, impl.provider);
                broadcastCtx.setConfig(config);
                broadcastCtx.setInput("signal", broadcast);
                REQUIRE(broadcastCtx.run() == Result::SUCCESS);
                const Tensor& output = broadcastCtx.output("signal");

                REQUIRE(output.shape() == Shape{2, kSampleCount});
                for (U64 channel = 0; channel < 2; ++channel) {
                    for (U64 sample = 0; sample < kSampleCount; ++sample) {
                        REQUIRE_THAT(output.at<F32>(channel, sample),
                                     Catch::Matchers::WithinAbs(reference.at<F32>(sample), 1.0e-6f));
                    }
                }
            }

            SECTION("sample broadcast matches constant carrier input") {
                Tensor broadcast;
                REQUIRE(broadcast.create(DeviceType::CPU, DataType::CF32, {1}) ==
                        Result::SUCCESS);
                broadcast.at<CF32>(0) = CF32{1.0f, -0.5f};
                REQUIRE(broadcast.broadcastTo({kSampleCount}) == Result::SUCCESS);
                REQUIRE(broadcast.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
                REQUIRE(broadcast.stride(0) == 0);

                Tensor materialized;
                REQUIRE(materialized.create(DeviceType::CPU,
                                            DataType::CF32,
                                            {kSampleCount}) == Result::SUCCESS);
                REQUIRE(materialized.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
                std::fill_n(materialized.data<CF32>(), kSampleCount, CF32{1.0f, -0.5f});

                TestContext referenceCtx("ssb", impl.device, impl.runtime, impl.provider);
                referenceCtx.setConfig(config);
                referenceCtx.setInput("signal", materialized);
                REQUIRE(referenceCtx.run() == Result::SUCCESS);
                const Tensor& reference = referenceCtx.output("signal");

                TestContext broadcastCtx("ssb", impl.device, impl.runtime, impl.provider);
                broadcastCtx.setConfig(config);
                broadcastCtx.setInput("signal", broadcast);
                REQUIRE(broadcastCtx.run() == Result::SUCCESS);
                const Tensor& output = broadcastCtx.output("signal");

                for (U64 sample = 0; sample < kSampleCount; ++sample) {
                    REQUIRE_THAT(output.at<F32>(sample),
                                 Catch::Matchers::WithinAbs(reference.at<F32>(sample), 1.0e-6f));
                }
            }
        }
    }
}

TEST_CASE("SSB - Non-finite samples do not poison filter state",
          "[modules][ssb][nonfinite]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 48e3f;
    constexpr U64 kSampleCount = 4096;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ssb", impl.device, impl.runtime, impl.provider);

            Modules::SSB config;
            config.mode = "usb";
            config.sampleRate = kSampleRate;
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kSampleCount}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            FillComplexTone(input, 1500.0f, kSampleRate);
            input.at<CF32>(100) = CF32{std::numeric_limits<F32>::quiet_NaN(), 0.0f};
            input.at<CF32>(101) = CF32{0.0f, std::numeric_limits<F32>::infinity()};
            ctx.setInput("signal", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("signal");
            REQUIRE(std::isnan(output.at<F32>(100)));
            REQUIRE(std::isnan(output.at<F32>(101)));
            for (U64 sample = 102; sample < kSampleCount; ++sample) {
                REQUIRE(std::isfinite(output.at<F32>(sample)));
            }

            const F32 recovered = ToneAmplitude(output.data<F32>(),
                                                1,
                                                2048,
                                                kSampleCount,
                                                1500.0f,
                                                kSampleRate);
            REQUIRE_THAT(recovered, Catch::Matchers::WithinAbs(0.995f, 0.02f));
        }
    }
}

TEST_CASE("SSB - Reconfigures mode, passband, and frequency offset in place",
          "[modules][ssb][reconfigure]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    constexpr F32 kSampleRate = 48e3f;
    constexpr U64 kSampleCount = 4096;
    constexpr U64 kSettleSamples = 1536;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ssb", impl.device, impl.runtime, impl.provider);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kSampleCount}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            FillComplexTone(input, -1500.0f, kSampleRate);
            ctx.setInput("signal", input);

            Modules::SSB config;
            config.mode = "usb";
            config.sampleRate = kSampleRate;
            ctx.setConfig(config);

            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);

            const Tensor& output = ctx.output("signal");
            const F32 rejectedRms = RmsLevel(output.data<F32>(),
                                             1,
                                             kSettleSamples,
                                             kSampleCount);
            REQUIRE(rejectedRms < 5.0e-4f);

            config.mode = "lsb";
            REQUIRE(ctx.reconfigure(config) == Result::SUCCESS);

            FillComplexTone(input, -1500.0f, kSampleRate, kSampleCount);
            REQUIRE(ctx.compute() == Result::SUCCESS);

            const F32 recoveredLsb = ToneAmplitude(output.data<F32>(),
                                                   1,
                                                   kSettleSamples,
                                                   kSampleCount,
                                                   1500.0f,
                                                   kSampleRate);
            REQUIRE_THAT(recoveredLsb, Catch::Matchers::WithinAbs(0.995f, 0.02f));

            config.mode = "usb";
            config.frequencyOffset = 300.0f;
            REQUIRE(ctx.reconfigure(config) == Result::SUCCESS);

            FillComplexTone(input, 1300.0f, kSampleRate, 2 * kSampleCount);
            REQUIRE(ctx.compute() == Result::SUCCESS);

            const F32 recoveredOffset = ToneAmplitude(output.data<F32>(),
                                                      1,
                                                      kSettleSamples,
                                                      kSampleCount,
                                                      1000.0f,
                                                      kSampleRate);
            REQUIRE_THAT(recoveredOffset, Catch::Matchers::WithinAbs(0.995f, 0.02f));

            config.frequencyOffset = 0.0f;
            config.lowCut = 300.0f;
            config.highCut = 2700.0f;
            REQUIRE(ctx.reconfigure(config) == Result::SUCCESS);
            FillComplexTone(input, 1500.0f, kSampleRate, 3 * kSampleCount);
            REQUIRE(ctx.compute() == Result::SUCCESS);

            config.lowCut = 500.0f;
            config.highCut = 900.0f;
            REQUIRE(ctx.reconfigure(config) == Result::SUCCESS);
            std::fill_n(input.data<CF32>(), kSampleCount, CF32{0.0f, 0.0f});
            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(PeakAmplitude(output.data<F32>(), 1, 0, kSampleCount) == 0.0f);

            auto* data = input.data<CF32>();
            for (U64 sample = 0; sample < kSampleCount; ++sample) {
                const F64 time = static_cast<F64>(5 * kSampleCount + sample) /
                                 static_cast<F64>(kSampleRate);
                const F64 narrowPhase = 2.0 * JST_PI * 700.0 * time;
                const F64 outsidePhase = 2.0 * JST_PI * 1500.0 * time;
                data[sample] = CF32{
                    static_cast<F32>(std::cos(narrowPhase) + std::cos(outsidePhase)),
                    static_cast<F32>(std::sin(narrowPhase) + std::sin(outsidePhase)),
                };
            }
            REQUIRE(ctx.compute() == Result::SUCCESS);

            const F32 narrowTone = ToneAmplitude(output.data<F32>(),
                                                 1,
                                                 kSettleSamples,
                                                 kSampleCount,
                                                 700.0f,
                                                 kSampleRate);
            const F32 rejectedWideTone = ToneAmplitude(output.data<F32>(),
                                                       1,
                                                       kSettleSamples,
                                                       kSampleCount,
                                                       1500.0f,
                                                       kSampleRate);
            REQUIRE_THAT(narrowTone, Catch::Matchers::WithinAbs(0.995f, 0.02f));
            REQUIRE(rejectedWideTone < 5.0e-4f);

            config.lowCut = 300.0f;
            config.highCut = 400.0f;
            REQUIRE(ctx.reconfigure(config) == Result::SUCCESS);
            std::fill_n(input.data<CF32>(), kSampleCount, CF32{0.0f, 0.0f});
            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(PeakAmplitude(output.data<F32>(), 1, 0, kSampleCount) == 0.0f);

            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }
}

TEST_CASE("SSB - Publishes baseband frequency metadata",
          "[modules][ssb][metadata]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ssb", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::SSB{});

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {64}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
            std::fill_n(input.data<CF32>(), input.size(), CF32{0.0f, 0.0f});
            REQUIRE(input.setAttribute("frequency", F32{2304.1e6f}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleRate", F32{48.0e3f}) == Result::SUCCESS);
            ctx.setInput("signal", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("signal");
            REQUIRE(std::any_cast<F32>(output.attribute("frequency")) == 0.0f);
            REQUIRE(std::any_cast<F32>(output.attribute("sampleRate")) == 48.0e3f);
            REQUIRE(std::any_cast<Index>(output.attribute("sampleAxis")) == Index{0});
        }
    }
}

TEST_CASE("SSB - Validation rejects invalid configurations and inputs",
          "[modules][ssb][validation]") {
    const auto implementations = Registry::ListAvailableModules("ssb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            SECTION("mode must be usb or lsb") {
                Modules::SSB config;
                config.mode = "dsb";
                RequireSsbValidationError(impl, config, DataType::CF32);

                config.mode = "";
                RequireSsbValidationError(impl, config, DataType::CF32);
            }

            SECTION("sample rate must be finite and positive") {
                Modules::SSB config;
                for (const F32 rate : {0.0f, -48e3f,
                                       std::numeric_limits<F32>::quiet_NaN(),
                                       std::numeric_limits<F32>::infinity()}) {
                    config.sampleRate = rate;
                    RequireSsbValidationError(impl, config, DataType::CF32);
                }
            }

            SECTION("low cut must be finite and non-negative") {
                Modules::SSB config;
                for (const F32 cut : {-10.0f, std::numeric_limits<F32>::quiet_NaN()}) {
                    config.lowCut = cut;
                    RequireSsbValidationError(impl, config, DataType::CF32);
                }
            }

            SECTION("high cut must be finite, above low cut, and below Nyquist") {
                Modules::SSB config;
                config.sampleRate = 48e3f;
                config.lowCut = 300.0f;

                config.highCut = 300.0f;
                RequireSsbValidationError(impl, config, DataType::CF32);

                config.highCut = 200.0f;
                RequireSsbValidationError(impl, config, DataType::CF32);

                config.highCut = 24e3f;
                RequireSsbValidationError(impl, config, DataType::CF32);

                config.highCut = 30e3f;
                RequireSsbValidationError(impl, config, DataType::CF32);

                config.highCut = std::numeric_limits<F32>::quiet_NaN();
                RequireSsbValidationError(impl, config, DataType::CF32);

                config.highCut = std::numeric_limits<F32>::infinity();
                RequireSsbValidationError(impl, config, DataType::CF32);
            }

            SECTION("passband width must stay within numerical range") {
                Modules::SSB config;
                config.sampleRate = 20e6f;
                config.lowCut = 300.0f;
                config.highCut = 301.0f;
                RequireSsbValidationError(impl, config, DataType::CF32);
            }

            SECTION("frequency offset must be finite and within half the sample rate") {
                Modules::SSB config;
                config.sampleRate = 48e3f;

                config.frequencyOffset = 24001.0f;
                RequireSsbValidationError(impl, config, DataType::CF32);

                config.frequencyOffset = -24001.0f;
                RequireSsbValidationError(impl, config, DataType::CF32);

                config.frequencyOffset = std::numeric_limits<F32>::quiet_NaN();
                RequireSsbValidationError(impl, config, DataType::CF32);

                config.frequencyOffset = std::numeric_limits<F32>::infinity();
                RequireSsbValidationError(impl, config, DataType::CF32);
            }

            SECTION("input must be CF32") {
                RequireSsbValidationError(impl, Modules::SSB{}, DataType::F32);
            }

            SECTION("oversized broadcast exceeds allocation range") {
                Tensor oversized;
                REQUIRE(oversized.create(impl.device, DataType::CF32, {1, 1}) ==
                        Result::SUCCESS);
                REQUIRE(oversized.broadcastTo({U64{1} << 58, U64{1}}) == Result::SUCCESS);
                REQUIRE(oversized.setAttribute("channelAxis", Index{0}) == Result::SUCCESS);
                REQUIRE(oversized.setAttribute("sampleAxis", Index{1}) == Result::SUCCESS);
                RequireSsbSignalValidationError(impl, oversized);
            }

            SECTION("input signal axes must be valid") {
                Tensor missing;
                REQUIRE(missing.create(impl.device, DataType::CF32, {2, 4}) ==
                        Result::SUCCESS);
                RequireSsbSignalValidationError(impl, missing);

                Tensor wrongType;
                REQUIRE(wrongType.create(impl.device, DataType::CF32, {2, 4}) ==
                        Result::SUCCESS);
                REQUIRE(wrongType.setAttribute("sampleAxis", I64{1}) == Result::SUCCESS);
                RequireSsbSignalValidationError(impl, wrongType);

                Tensor duplicate;
                REQUIRE(duplicate.create(impl.device, DataType::CF32, {2, 4}) ==
                        Result::SUCCESS);
                REQUIRE(duplicate.setAttribute("sampleAxis", Index{1}) == Result::SUCCESS);
                REQUIRE(duplicate.setAttribute("channelAxis", Index{1}) == Result::SUCCESS);
                RequireSsbSignalValidationError(impl, duplicate);

                Tensor outOfRange;
                REQUIRE(outOfRange.create(impl.device, DataType::CF32, {2, 4}) ==
                        Result::SUCCESS);
                REQUIRE(outOfRange.setAttribute("sampleAxis", Index{2}) == Result::SUCCESS);
                RequireSsbSignalValidationError(impl, outOfRange);
            }
        }
    }
}
