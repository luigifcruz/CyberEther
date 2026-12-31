#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <random>

#include "iq_balance.hh"
#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/memory/axis.hh"
#include "jetstream/domains/dsp/iq_balance/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kSampleCount = 4096;
constexpr CF32 kImage{-0.06f, 0.04f};
constexpr CF32 kOffset{1.0f, -0.5f};
constexpr F64 kTolerance = 1e-6;
constexpr std::array<CF32, 4> kCycle = {{{1.0f, 0.0f}, {0.0f, 1.0f}, {-1.0f, 0.0f}, {0.0f, -1.0f}}};

CF32 WithImage(const CF32 sample, const CF32 image) {
    return sample + image * std::conj(sample);
}

void RequireValidationError(const Registry::ModuleRegistration& impl, const Tensor& input) {
    TensorMap inputs;
    inputs["signal"].requested("source", "signal");
    inputs["signal"].tensor = input;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("iq_balance", impl.device, impl.runtime, impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", Modules::IqBalance{}, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("IqBalance - Corrects a conjugate image without removing the signal mean",
          "[modules][iq_balance][cf32]") {
    const auto implementations = Registry::ListAvailableModules("iq_balance");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            if (!TestSupport::SupportsIqBalance(impl)) {
                Tensor signal;
                REQUIRE(signal.create(impl.device, DataType::CF32, {kSampleCount}) == Result::SUCCESS);
                RequireValidationError(impl, signal);
                continue;
            }

            TestContext ctx("iq_balance", impl.device, impl.runtime, impl.provider);
            auto input = ctx.createTensor<CF32>({kSampleCount});
            for (U64 index = 0; index < kSampleCount; ++index) {
                input.at(index) = WithImage(kCycle[index % kCycle.size()] + kOffset, kImage);
            }
            ctx.setInput("signal", input);
            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            const Tensor& output = ctx.output("signal");
            REQUIRE(output.shape() == input.shape());
            REQUIRE(output.dtype() == DataType::CF32);
            F64 error = 0.0;
            for (U64 index = 0; index < kSampleCount; ++index) {
                const CF32 expected = kCycle[index % kCycle.size()] + kOffset;
                error += std::norm(output.at<CF32>(index) - expected);
                REQUIRE(input.at(index) == WithImage(expected, kImage));
            }
            REQUIRE(std::sqrt(error / kSampleCount) < kTolerance);

            for (U64 index = 0; index < kSampleCount; ++index) {
                input.at(index) = kCycle[index % kCycle.size()] + kOffset;
            }
            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(std::equal(input.data(), input.data() + kSampleCount, ctx.output("signal").data<CF32>()));
            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }
}

TEST_CASE("IqBalance - Bypasses balanced, weak, short and degenerate signals exactly",
          "[modules][iq_balance][bypass]") {
    struct Case {
        const char* name;
        U64 count;
        CF32 image;
        F32 amplitude;
        CF32 offset;
        U64 buffers = 1;
    };
    constexpr std::array<Case, 13> cases = {{
        {"balanced", kSampleCount, {}, 1.0f, {}},
        {"weak image", kSampleCount, {0.039f, 0.0f}, 1.0f, {}},
        {"short", 100, kImage, 1.0f, {}, 16},
        {"below buffer limit", 1024, {0.012f, 0.0f}, 1.0f, {}, 64},
        {"below sample limit", 8192, {0.005f, 0.0f}, 1.0f, {}, 40},
        {"independent long buffers", 131072, {0.005f, 0.0f}, 1.0f, {}, 4},
        {"single sample", 1, {}, 1.0f, {}},
        {"zero", kSampleCount, {}, 0.0f, {}},
        {"constant", kSampleCount, {}, 0.0f, kOffset},
        {"fractional constant", kSampleCount, {}, 0.0f, {0.72256166f, 0.54960507f}},
        {"tiny", kSampleCount, kImage, 1e-20f, {}},
        {"real only near the power floor", kSampleCount, {1.0f, 0.0f}, 5e-18f, {}},
        {"real only", kSampleCount, {1.0f, 0.0f}, 1.0f, {}},
    }};
    const auto implementations = TestSupport::ListUsableIqBalanceModules();
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        for (const auto& test : cases) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Input: " << test.name) {
                TestContext ctx("iq_balance", impl.device, impl.runtime, impl.provider);
                auto input = ctx.createTensor<CF32>({test.count});
                for (U64 index = 0; index < test.count; ++index) {
                    const CF32 sample = kCycle[index % kCycle.size()] * test.amplitude;
                    input.at(index) = WithImage(sample, test.image) + test.offset;
                }
                ctx.setInput("signal", input);
                REQUIRE(ctx.start() == Result::SUCCESS);
                for (U64 frame = 0; frame < test.buffers; ++frame) {
                    REQUIRE(ctx.compute() == Result::SUCCESS);
                    REQUIRE(std::equal(input.data(), input.data() + test.count, ctx.output("signal").data<CF32>()));
                }
                REQUIRE(ctx.stop() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("IqBalance - Both circularity limits are strict", "[modules][iq_balance][threshold]") {
    constexpr U64 kDetectionLimit = 2208;
    constexpr U64 kNoncircularLimit = 3072;
    const auto implementations = TestSupport::ListUsableIqBalanceModules();
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        for (const U64 realCount : {kDetectionLimit, kDetectionLimit + 2, kNoncircularLimit - 2, kNoncircularLimit}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Real samples: " << realCount) {
                TestContext ctx("iq_balance", impl.device, impl.runtime, impl.provider);
                auto input = ctx.createTensor<CF32>({kSampleCount});
                for (U64 index = 0; index < kSampleCount; ++index) {
                    const F32 sign = index % 2 == 0 ? 1.0f : -1.0f;
                    input.at(index) = index < realCount ? CF32{sign, 0.0f} : CF32{0.0f, sign};
                }
                ctx.setInput("signal", input);
                REQUIRE(ctx.run() == Result::SUCCESS);
                const CF32* output = ctx.output("signal").data<CF32>();
                if (realCount == kDetectionLimit || realCount == kNoncircularLimit) {
                    REQUIRE(std::equal(input.data(), input.data() + kSampleCount, output));
                } else {
                    const F64 ii = realCount * std::norm(output[0]);
                    const F64 qq = (kSampleCount - realCount) * std::norm(output[realCount]);
                    REQUIRE(std::abs(ii - qq) / (ii + qq) < kTolerance);
                }
            }
        }
    }
}

TEST_CASE("IqBalance - Weak images accumulate independently and reset on signal changes",
          "[modules][iq_balance][history]") {
    constexpr U64 kSamples = 8192;
    constexpr U64 kDetectionBuffers = 8;
    constexpr U64 kChange = 2 * kDetectionBuffers;
    constexpr CF32 kWeakImage{0.006f, -0.008f};
    constexpr CF32 kFadedImage{-0.0015f, 0.002f};
    const auto implementations = TestSupport::ListUsableIqBalanceModules();
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("iq_balance", impl.device, impl.runtime, impl.provider);
            auto input = ctx.createTensor<CF32>({2, 2, kSamples});
            REQUIRE(SetSignalAxes(input, {.sample = Index{2}, .batch = Index{1}, .channel = Index{0}}) == Result::SUCCESS);
            ctx.setInput("signal", input);
            REQUIRE(ctx.start() == Result::SUCCESS);
            for (U64 frame = 0; frame <= kChange + kDetectionBuffers; ++frame) {
                const CF32 offset = frame % 2 == 0 ? kOffset : -kOffset;
                const bool faded = frame == kChange + kDetectionBuffers;
                const std::array<CF32, 4> images = {{
                    faded ? kFadedImage : (frame < kChange ? kWeakImage : -kWeakImage),
                    frame == kChange ? CF32{} : -kWeakImage,
                    frame == kChange ? CF32{1.0f, 0.0f} : kWeakImage,
                    frame % 2 == 0 ? kWeakImage : -kWeakImage,
                }};
                for (U64 lane = 0; lane < images.size(); ++lane) {
                    for (U64 index = 0; index < kSamples; ++index) {
                        const CF32 sample = kCycle[index % kCycle.size()] + offset;
                        input.data()[lane * kSamples + index] = WithImage(sample, images[lane]);
                    }
                }
                REQUIRE(ctx.compute() == Result::SUCCESS);
                const CF32* output = ctx.output("signal").data<CF32>();
                for (U64 lane = 0; lane < images.size(); ++lane) {
                    CAPTURE(frame, lane);
                    const U64 start = frame < kChange ? 0 : kChange + (lane == 0 ? 0 : 1);
                    const CF32* original = input.data() + lane * kSamples;
                    const CF32* actual = output + lane * kSamples;
                    if (lane == 3 || (lane == 0 && faded) || frame + 1 < start + kDetectionBuffers) {
                        REQUIRE(std::equal(original, original + kSamples, actual));
                    } else {
                        F64 error = 0.0;
                        for (U64 index = 0; index < kSamples; ++index) {
                            error += std::norm(actual[index] - (kCycle[index % kCycle.size()] + offset));
                        }
                        REQUIRE(std::sqrt(error / kSamples) < kTolerance);
                    }
                }
            }
            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }
}

TEST_CASE("IqBalance - Reduces weak images on a noisy tone and on random 16-QAM",
          "[modules][iq_balance][history][noise]") {
    constexpr U64 kSamples = 8192;
    constexpr U64 kBuffers = 96;
    constexpr U64 kWarmup = 16;
    constexpr CF32 kWeakImage{0.006f, -0.008f};
    constexpr F32 kNoiseDeviation = 0.03f;
    constexpr F64 kMaximumErrorRatio = 0.01;
    constexpr F64 kMaximumQamErrorRatio = 0.5;
    constexpr std::array<F32, 4> kLevels = {-3.0f, -1.0f, 1.0f, 3.0f};
    const auto implementations = TestSupport::ListUsableIqBalanceModules();
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("iq_balance", impl.device, impl.runtime, impl.provider);
            auto input = ctx.createTensor<CF32>({4, kSamples});
            REQUIRE(SetSignalAxes(input, {.sample = Index{1}, .channel = Index{0}}) == Result::SUCCESS);
            ctx.setInput("signal", input);
            REQUIRE(ctx.start() == Result::SUCCESS);
            std::mt19937 generator(19);
            std::mt19937 symbols(19);
            std::normal_distribution<F32> noise(0.0f, kNoiseDeviation);
            F64 before = 0.0;
            F64 after = 0.0;
            F64 qamBefore = 0.0;
            F64 qamAfter = 0.0;
            for (U64 frame = 0; frame < kBuffers; ++frame) {
                for (U64 index = 0; index < kSamples; ++index) {
                    const CF32 sample = kCycle[index % kCycle.size()] + CF32{noise(generator), noise(generator)};
                    const auto symbol = symbols();
                    const CF32 qam{kLevels[symbol % kLevels.size()], kLevels[(symbol / kLevels.size()) % kLevels.size()]};
                    input.at(0, index) = sample;
                    input.at(1, index) = WithImage(sample, kWeakImage);
                    input.at(2, index) = qam;
                    input.at(3, index) = WithImage(qam, kWeakImage);
                }
                REQUIRE(ctx.compute() == Result::SUCCESS);
                const CF32* output = ctx.output("signal").data<CF32>();
                REQUIRE(std::equal(input.data(), input.data() + kSamples, output));
                REQUIRE(std::equal(input.data() + 2 * kSamples, input.data() + 3 * kSamples, output + 2 * kSamples));
                if (frame >= kWarmup) {
                    for (U64 index = 0; index < kSamples; ++index) {
                        before += std::norm(input.at(1, index) - input.at(0, index));
                        after += std::norm(output[kSamples + index] - input.at(0, index));
                        qamBefore += std::norm(input.at(3, index) - input.at(2, index));
                        qamAfter += std::norm(output[3 * kSamples + index] - input.at(2, index));
                    }
                }
            }
            REQUIRE(before > 0.0);
            REQUIRE(after < kMaximumErrorRatio * before);
            REQUIRE(qamBefore > 0.0);
            REQUIRE(qamAfter < kMaximumQamErrorRatio * qamBefore);
            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }
}

TEST_CASE("IqBalance - Strided batches and channels keep independent estimates and attributes",
          "[modules][iq_balance][strided][attributes]") {
    constexpr F32 kSampleRate = 2.4e6f;
    constexpr F32 kFrequency = 93.5e6f;
    constexpr std::array<CF32, 4> images = {{kImage, -kImage, {}, {0.0f, 0.125f}}};
    const auto implementations = TestSupport::ListUsableIqBalanceModules();
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {2, kSampleCount, 2, 2}) == Result::SUCCESS);
            REQUIRE(input.slice({Token(), Token(), Token(), Token(1)}) == Result::SUCCESS);
            REQUIRE(input.offset() != 0);
            REQUIRE_FALSE(input.contiguous());
            REQUIRE(SetSignalAxes(input, {.sample = Index{1}, .batch = Index{0}, .channel = Index{2}}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleRate", kSampleRate) == Result::SUCCESS);
            REQUIRE(input.setAttribute("frequency", kFrequency) == Result::SUCCESS);
            for (U64 batch = 0; batch < 2; ++batch) {
                for (U64 channel = 0; channel < 2; ++channel) {
                    for (U64 index = 0; index < kSampleCount; ++index) {
                        const CF32 sample = kCycle[index % kCycle.size()];
                        input.at<CF32>(batch, index, channel) = WithImage(sample, images[2 * batch + channel]);
                    }
                }
            }

            TestContext ctx("iq_balance", impl.device, impl.runtime, impl.provider);
            ctx.setInput("signal", input);
            REQUIRE(ctx.run() == Result::SUCCESS);
            const Tensor& output = ctx.output("signal");
            REQUIRE(output.shape() == input.shape());
            REQUIRE(std::any_cast<F32>(output.attribute("sampleRate")) == kSampleRate);
            REQUIRE(std::any_cast<F32>(output.attribute("frequency")) == kFrequency);
            SignalAxes axes;
            REQUIRE(ResolveSignalAxes(output, axes) == Result::SUCCESS);
            REQUIRE(axes.sample == 1);
            REQUIRE(axes.batch == 0);
            REQUIRE(axes.channel == 2);
            for (U64 batch = 0; batch < 2; ++batch) {
                for (U64 channel = 0; channel < 2; ++channel) {
                    F64 error = 0.0;
                    for (U64 index = 0; index < kSampleCount; ++index) {
                        error += std::norm(output.at<CF32>(batch, index, channel) - kCycle[index % kCycle.size()]);
                    }
                    REQUIRE(std::sqrt(error / kSampleCount) < kTolerance);
                }
            }
        }
    }
}

TEST_CASE("IqBalance - Broadcast samples keep their value", "[modules][iq_balance][broadcast]") {
    const auto implementations = TestSupport::ListUsableIqBalanceModules();
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("iq_balance", impl.device, impl.runtime, impl.provider);
            auto input = ctx.createTensor<CF32>({1});
            input.at(0) = kOffset;
            REQUIRE(input.broadcastTo({kSampleCount}) == Result::SUCCESS);
            ctx.setInput("signal", input);
            REQUIRE(ctx.run() == Result::SUCCESS);
            const CF32* output = ctx.output("signal").data<CF32>();
            REQUIRE(std::all_of(output, output + kSampleCount, [](CF32 sample) { return sample == kOffset; }));
        }
    }
}

TEST_CASE("IqBalance - Uneven multichannel batches match the native CPU estimator",
          "[modules][iq_balance][parity]") {
    constexpr U64 kSamples = 8195;
    constexpr U64 kChannels = 3;
    constexpr U64 kBatches = 2;
    constexpr CF32 kLargeOffset{65536.0f, -32768.0f};
    constexpr CF32 kConstant{0.72256166f, 0.54960507f};
    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {kChannels, kBatches, kSamples}) == Result::SUCCESS);
    REQUIRE(SetSignalAxes(input, {.sample = Index{2}, .batch = Index{1}, .channel = Index{0}}) == Result::SUCCESS);
    std::mt19937 generator(19);
    std::normal_distribution<F32> normal(0.0f, 0.5f);
    for (U64 index = 0; index < kSamples; ++index) {
        const CF32 sample{normal(generator), normal(generator)};
        input.at<CF32>(0, 0, index) = WithImage(sample, kImage);
        input.at<CF32>(0, 1, index) = WithImage(sample, -kImage) + kLargeOffset;
        input.at<CF32>(1, 0, index) = kCycle[index % kCycle.size()];
        input.at<CF32>(1, 1, index) = kConstant;
        input.at<CF32>(2, 0, index) = {sample.real(), 0.0f};
        input.at<CF32>(2, 1, index) = {};
    }

    TestContext reference("iq_balance", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    reference.setInput("signal", input);
    REQUIRE(reference.run() == Result::SUCCESS);
    const Tensor& expected = reference.output("signal");
    const auto implementations = TestSupport::ListUsableIqBalanceModules();
    REQUIRE(!implementations.empty());
    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("iq_balance", impl.device, impl.runtime, impl.provider);
            ctx.setInput("signal", input);
            REQUIRE(ctx.run() == Result::SUCCESS);
            const Tensor& output = ctx.output("signal");
            REQUIRE(output.shape() == input.shape());
            for (U64 lane = 0; lane < kChannels * kBatches; ++lane) {
                CAPTURE(lane);
                const CF32* original = input.data<CF32>() + lane * kSamples;
                const CF32* actual = output.data<CF32>() + lane * kSamples;
                const CF32* cpu = expected.data<CF32>() + lane * kSamples;
                if (lane >= kBatches) {
                    REQUIRE(std::equal(original, original + kSamples, cpu));
                    REQUIRE(std::equal(cpu, cpu + kSamples, actual));
                    continue;
                }
                REQUIRE_FALSE(std::equal(original, original + kSamples, cpu));
                F64 energy = 0.0;
                F64 error = 0.0;
                for (U64 index = 0; index < kSamples; ++index) {
                    energy += std::norm(cpu[index]);
                    error += std::norm(actual[index] - cpu[index]);
                }
                REQUIRE(std::sqrt(error / energy) < kTolerance);
            }
        }
    }
}

TEST_CASE("IqBalance - A burst at the end of a long buffer contributes to the estimate",
          "[modules][iq_balance][cf32][burst]") {
    constexpr U64 kFrameSamples = 1689600;
    constexpr U64 kBurstStart = 3 * kFrameSamples / 4;
    const auto implementations = TestSupport::ListUsableIqBalanceModules();
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("iq_balance", impl.device, impl.runtime, impl.provider);
            auto input = ctx.createTensor<CF32>({kFrameSamples});
            std::fill_n(input.data(), kBurstStart, CF32{});
            for (U64 index = kBurstStart; index < kFrameSamples; ++index) {
                input.at(index) = WithImage(kCycle[index % kCycle.size()], kImage);
            }
            ctx.setInput("signal", input);
            REQUIRE(ctx.run() == Result::SUCCESS);
            const CF32* output = ctx.output("signal").data<CF32>();
            REQUIRE(std::all_of(output, output + kBurstStart, [](CF32 sample) { return sample == CF32{}; }));
            F64 error = 0.0;
            for (U64 index = kBurstStart; index < kFrameSamples; ++index) {
                error += std::norm(output[index] - kCycle[index % kCycle.size()]);
            }
            REQUIRE(std::sqrt(error / (kFrameSamples - kBurstStart)) < kTolerance);
        }
    }
}

TEST_CASE("IqBalance - Rejects real samples and missing or conflicting axes",
          "[modules][iq_balance][validation]") {
    const auto implementations = Registry::ListAvailableModules("iq_balance");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor real;
            REQUIRE(real.create(impl.device, DataType::F32, {kSampleCount}) == Result::SUCCESS);
            RequireValidationError(impl, real);

            Tensor channels;
            REQUIRE(channels.create(impl.device, DataType::CF32, {2, kSampleCount}) == Result::SUCCESS);
            RequireValidationError(impl, channels);
            REQUIRE(channels.setAttribute("sampleAxis", Index{1}) == Result::SUCCESS);
            REQUIRE(channels.setAttribute("channelAxis", Index{1}) == Result::SUCCESS);
            RequireValidationError(impl, channels);
        }
    }
}
