#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <limits>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/ofdm_sync/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kFftSize = 512;
constexpr U64 kGuardInterval = 64;
constexpr U64 kSymbolCount = 4;
constexpr U64 kStartOffset = 17;
constexpr U64 kSampleCount = kStartOffset + kSymbolCount * (kFftSize + kGuardInterval) + 32;
constexpr F64 kPhaseIncrement = -0.00123;
constexpr F64 kInitialPhase = 2.5;
constexpr F32 kTolerance = 1e-4f;

Modules::OfdmSync MakeConfig() {
    Modules::OfdmSync config;
    config.fftSize = kFftSize;
    config.guardInterval = kGuardInterval;
    config.symbolCount = kSymbolCount;
    config.startOffset = kStartOffset;
    return config;
}

Tensor MakeSignal() {
    Tensor signal;
    REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kSampleCount}) == Result::SUCCESS);
    for (U64 index = 0; index < kSampleCount; ++index) {
        const F32 time = static_cast<F32>(index) * 0.07f;
        signal.at<CF32>(index) = {std::cos(time), std::sin(time * 1.13f)};
    }

    return signal;
}

std::vector<CF32> ComputeOfdmSyncReference(const Tensor& signal,
                                           const F64 phaseIncrement,
                                           const F64 initialPhase,
                                           const bool fftShift) {
    const U64 stride = kFftSize + kGuardInterval;
    std::vector<CF32> reference(kSymbolCount * kFftSize);
    for (U64 symbol = 0; symbol < kSymbolCount; ++symbol) {
        for (U64 sample = 0; sample < kFftSize; ++sample) {
            const U64 distance = symbol * stride + kGuardInterval + sample;
            const F64 phase = initialPhase + phaseIncrement * static_cast<F64>(distance);
            const F32 sign = (fftShift && (sample & 1u)) ? -1.0f : 1.0f;
            const CF32 rotation = {static_cast<F32>(std::cos(phase)), static_cast<F32>(std::sin(phase))};
            reference[symbol * kFftSize + sample] = signal.at<CF32>(kStartOffset + distance) * rotation * sign;
        }
    }

    return reference;
}

void RequireMatchesReference(const Tensor& symbols, const std::vector<CF32>& reference) {
    REQUIRE(symbols.shape() == Shape{kSymbolCount, kFftSize});
    for (U64 index = 0; index < reference.size(); ++index) {
        REQUIRE_THAT(symbols.data<CF32>()[index].real(), Catch::Matchers::WithinAbs(reference[index].real(), kTolerance));
        REQUIRE_THAT(symbols.data<CF32>()[index].imag(), Catch::Matchers::WithinAbs(reference[index].imag(), kTolerance));
    }
}

void RequireOfdmSyncValidationError(const Registry::ModuleRegistration& impl,
                                    const Modules::OfdmSync& config,
                                    const Tensor& signal) {
    TensorMap inputs;
    inputs["signal"].requested("test", "signal");
    inputs["signal"].tensor = signal;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("ofdm_sync", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("OfdmSync - Plain settings copy the symbol bodies", "[modules][ofdm_sync][guard]") {
    auto implementations = Registry::ListAvailableModules("ofdm_sync");
    REQUIRE(!implementations.empty());

    Tensor signal = MakeSignal();

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ofdm_sync", impl.device, impl.runtime, impl.provider);

            Modules::OfdmSync config = MakeConfig();
            config.fftShift = false;
            ctx.setConfig(config);
            ctx.setInput("signal", signal);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& symbols = ctx.output("symbols");
            REQUIRE(symbols.shape() == Shape{kSymbolCount, kFftSize});
            for (U64 symbol = 0; symbol < kSymbolCount; ++symbol) {
                for (U64 sample = 0; sample < kFftSize; ++sample) {
                    const U64 source = kStartOffset + symbol * (kFftSize + kGuardInterval) + kGuardInterval + sample;
                    REQUIRE(symbols.at<CF32>(symbol, sample) == signal.at<CF32>(source));
                }
            }
        }
    }
}

TEST_CASE("OfdmSync - Rotation and shift match the reference", "[modules][ofdm_sync][rotation]") {
    auto implementations = Registry::ListAvailableModules("ofdm_sync");
    REQUIRE(!implementations.empty());

    Tensor signal = MakeSignal();
    const std::vector<CF32> reference = ComputeOfdmSyncReference(signal, kPhaseIncrement, kInitialPhase, true);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ofdm_sync", impl.device, impl.runtime, impl.provider);

            Modules::OfdmSync config = MakeConfig();
            config.phaseIncrement = kPhaseIncrement;
            config.initialPhase = kInitialPhase;
            ctx.setConfig(config);
            ctx.setInput("signal", signal);

            REQUIRE(ctx.run() == Result::SUCCESS);

            RequireMatchesReference(ctx.output("symbols"), reference);
        }
    }
}

TEST_CASE("OfdmSync - Phase attributes override the settings", "[modules][ofdm_sync][attributes]") {
    auto implementations = Registry::ListAvailableModules("ofdm_sync");
    REQUIRE(!implementations.empty());

    Tensor signal = MakeSignal();
    const std::vector<CF32> reference = ComputeOfdmSyncReference(signal, kPhaseIncrement, kInitialPhase, true);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ofdm_sync", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(MakeConfig());

            Tensor attributed = signal.clone();
            REQUIRE(attributed.setAttribute("phaseIncrement", kPhaseIncrement) == Result::SUCCESS);
            REQUIRE(attributed.setAttribute("initialPhase", kInitialPhase) == Result::SUCCESS);
            ctx.setInput("signal", attributed);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& symbols = ctx.output("symbols");
            RequireMatchesReference(symbols, reference);
            REQUIRE(!symbols.hasAttribute("phaseIncrement"));
            REQUIRE(!symbols.hasAttribute("initialPhase"));
        }
    }
}

TEST_CASE("OfdmSync - Offset input views cut the viewed frame", "[modules][ofdm_sync][offset]") {
    auto implementations = Registry::ListAvailableModules("ofdm_sync");
    REQUIRE(!implementations.empty());

    Tensor signal = MakeSignal();
    const std::vector<CF32> reference = ComputeOfdmSyncReference(signal, kPhaseIncrement, 0.0, true);

    Tensor storage;
    REQUIRE(storage.create(DeviceType::CPU, DataType::CF32, {2, kSampleCount}) == Result::SUCCESS);
    for (U64 index = 0; index < kSampleCount; ++index) {
        storage.at<CF32>(0, index) = {0.0f, 0.0f};
        storage.at<CF32>(1, index) = signal.at<CF32>(index);
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ofdm_sync", impl.device, impl.runtime, impl.provider);

            Modules::OfdmSync config = MakeConfig();
            config.phaseIncrement = kPhaseIncrement;
            ctx.setConfig(config);

            Tensor view = storage.clone();
            REQUIRE(view.slice({Token(1), Token()}) == Result::SUCCESS);
            REQUIRE(view.offset() != 0);
            ctx.setInput("signal", view);

            REQUIRE(ctx.run() == Result::SUCCESS);

            RequireMatchesReference(ctx.output("symbols"), reference);
        }
    }
}

TEST_CASE("OfdmSync - Validation rejects invalid settings and shapes", "[modules][ofdm_sync][validation]") {
    auto implementations = Registry::ListAvailableModules("ofdm_sync");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal = MakeSignal();

            Modules::OfdmSync zeroFft = MakeConfig();
            zeroFft.fftSize = 0;
            RequireOfdmSyncValidationError(impl, zeroFft, signal);

            Modules::OfdmSync zeroSymbols = MakeConfig();
            zeroSymbols.symbolCount = 0;
            RequireOfdmSyncValidationError(impl, zeroSymbols, signal);

            Modules::OfdmSync oddShift = MakeConfig();
            oddShift.fftSize = kFftSize - 1;
            RequireOfdmSyncValidationError(impl, oddShift, signal);

            Modules::OfdmSync infinitePhase = MakeConfig();
            infinitePhase.phaseIncrement = std::numeric_limits<F64>::infinity();
            RequireOfdmSyncValidationError(impl, infinitePhase, signal);

            Modules::OfdmSync tooManySymbols = MakeConfig();
            tooManySymbols.symbolCount = kSymbolCount + 1;
            RequireOfdmSyncValidationError(impl, tooManySymbols, signal);

            Tensor batched;
            REQUIRE(batched.create(DeviceType::CPU, DataType::CF32, {2, kSampleCount}) == Result::SUCCESS);
            RequireOfdmSyncValidationError(impl, MakeConfig(), batched);

            Tensor realSignal;
            REQUIRE(realSignal.create(DeviceType::CPU, DataType::F32, {kSampleCount}) == Result::SUCCESS);
            RequireOfdmSyncValidationError(impl, MakeConfig(), realSignal);
        }
    }
}
