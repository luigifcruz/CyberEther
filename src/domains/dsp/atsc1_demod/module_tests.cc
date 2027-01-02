#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <complex>
#include <array>
#include <cmath>
#include <functional>
#include <numbers>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/memory/axis.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/atsc1_demod/module.hh"

#include "module_impl.hh"

using namespace Jetstream;

namespace {

constexpr F64 kSymbolRate = 4500000.0 * 684.0 / 286.0;
constexpr U64 kSegmentSymbols = 832;
constexpr U64 kDataSegments = 312;
constexpr U64 kSegmentSyncSymbols = 4;
constexpr U64 kSamplesPerTick = 262144;
constexpr U64 kTicks = 6;
constexpr F32 kSyncLevel = 5.0f;
constexpr F32 kPilotLevel = 1.25f;
constexpr F64 kMinimumMatchRate = 0.99;
constexpr U64 kSamplesPerSymbol = 2;
constexpr F64 kNominalSampleRate = kSymbolRate * static_cast<F64>(kSamplesPerSymbol);
constexpr F64 kRollOff = 0.1152;
constexpr I64 kPulseSpanSymbols = 16;
constexpr F64 kTimingOffsetSymbols = 0.1;
constexpr F64 kPartsPerMillion = 1e-6;
constexpr U64 kFieldsPerPeriod = 2;
constexpr U64 kPeriodSamples = kFieldsPerPeriod * (kDataSegments + 1) * kSegmentSymbols * kSamplesPerSymbol;

constexpr std::array<U8, 511> kPn511 = {
    0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1,1,1,0,0,1,0,1,0,1,0,1,0,1,1,1,0,0,1,1,0,0,1,1,0,1,0,0,0,1,0,0,0,1,0,0,1,1,1,1,0,0,0,0,1,1,1,0,1,
    0,1,1,1,1,1,0,1,0,0,1,1,0,1,0,1,0,0,1,1,1,0,1,1,0,0,1,1,1,0,1,0,0,1,0,0,0,1,0,1,1,0,0,0,1,1,1,1,0,0,1,0,0,0,0,1,0,1,0,0,0,1,1,1,
    1,1,0,0,1,1,1,1,0,1,0,1,0,0,0,1,0,1,0,0,1,1,0,0,0,0,1,1,0,0,0,1,0,0,0,0,0,1,0,0,0,0,1,1,1,1,1,1,0,0,0,0,0,1,0,1,0,1,0,0,0,0,0,0,
    1,1,0,0,1,1,1,1,1,1,1,0,1,1,1,0,1,0,1,0,1,0,0,1,0,1,1,0,0,1,1,0,0,0,1,1,0,1,1,1,0,1,1,1,1,0,1,1,0,1,0,0,1,0,1,0,0,1,0,0,1,1,1,0,
    0,1,1,1,0,0,0,1,0,1,1,1,0,1,0,0,0,0,1,1,0,1,0,0,1,1,1,1,1,0,1,1,0,0,0,1,0,1,0,1,1,0,1,1,1,1,0,0,1,1,0,1,1,0,1,0,1,1,1,0,1,1,0,1,
    1,0,0,1,0,1,1,0,1,1,0,1,1,1,0,0,1,0,0,1,0,0,1,0,1,1,1,0,0,0,1,1,1,0,0,1,0,1,1,1,1,0,1,0,0,0,1,1,0,1,0,1,1,0,0,0,0,1,0,0,1,1,0,1,
    1,1,1,1,0,0,0,1,0,0,1,0,1,0,1,1,1,1,0,0,0,1,1,0,0,1,0,1,0,0,0,0,1,0,0,0,1,1,0,0,0,0,0,1,1,1,1,0,1,1,1,1,1,1,0,1,0,1,1,0,1,0,1,0,
    1,1,0,0,1,0,0,1,1,0,0,1,0,0,0,1,1,1,0,1,1,1,0,0,0,0,1,0,1,1,0,1,0,0,0,0,0,1,1,0,1,1,0,0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,1,1,1,0,
};

constexpr std::array<U8, 63> kPn63 = {
    1,1,1,0,0,1,0,0,1,0,1,1,0,1,1,1,0,1,1,0,0,1,1,0,1,0,1,0,1,1,1,1,
    1,1,0,0,0,0,0,1,0,0,0,0,1,1,0,0,0,1,0,1,0,0,1,1,1,1,0,1,0,0,0,
};

F32 SyncSymbol(const U8 bit) {
    return bit ? kSyncLevel : -kSyncLevel;
}

void AppendSegmentSync(std::vector<F32>& symbols) {
    symbols.insert(symbols.end(), {kSyncLevel, -kSyncLevel, -kSyncLevel, kSyncLevel});
}

struct VsbStream {
    std::vector<std::vector<F32>> dataSegments;
    std::vector<F32> symbols;
};

VsbStream MakeVsbStream(const U64 symbolCount) {
    std::mt19937 generator(7);
    std::uniform_int_distribution<I32> level(0, 7);

    VsbStream stream;
    stream.dataSegments.resize(kDataSegments);
    for (auto& segment : stream.dataSegments) {
        segment.resize(kSegmentSymbols - kSegmentSyncSymbols);
        for (F32& symbol : segment) {
            symbol = static_cast<F32>(2 * level(generator) - 7);
        }
    }

    for (U64 field = 0; stream.symbols.size() < symbolCount; ++field) {
        AppendSegmentSync(stream.symbols);
        for (const U8 bit : kPn511) {
            stream.symbols.push_back(SyncSymbol(bit));
        }
        for (U64 repeat = 0; repeat < 3; ++repeat) {
            const F32 sign = (repeat == 1 && field % 2 == 1) ? -1.0f : 1.0f;
            for (const U8 bit : kPn63) {
                stream.symbols.push_back(SyncSymbol(bit) * sign);
            }
        }
        while (stream.symbols.size() % kSegmentSymbols != 0) {
            stream.symbols.push_back((generator() & 1u) ? kSyncLevel : -kSyncLevel);
        }

        for (const auto& segment : stream.dataSegments) {
            AppendSegmentSync(stream.symbols);
            stream.symbols.insert(stream.symbols.end(), segment.begin(), segment.end());
        }
    }

    return stream;
}

F64 RaisedCosine(const F64 time) {
    const F64 sinc = (time == 0.0) ? 1.0 : std::sin(std::numbers::pi * time) / (std::numbers::pi * time);
    const F64 denominator = 1.0 - std::pow(2.0 * kRollOff * time, 2.0);
    if (std::abs(denominator) < 1e-9) {
        return sinc * std::numbers::pi / 4.0;
    }
    return sinc * std::cos(std::numbers::pi * kRollOff * time) / denominator;
}

std::vector<CF32> ShapeSignal(const std::vector<F32>& symbols) {
    const U64 sampleCount = symbols.size() * kSamplesPerSymbol;
    const F64 pilotStep = -2.0 * std::numbers::pi / (4.0 * static_cast<F64>(kSamplesPerSymbol));
    std::vector<CF32> samples(sampleCount);
    for (U64 sample = 0; sample < sampleCount; ++sample) {
        const F64 time = static_cast<F64>(sample) / static_cast<F64>(kSamplesPerSymbol) - kTimingOffsetSymbols;
        const I64 center = static_cast<I64>(sample / kSamplesPerSymbol);
        F64 value = kPilotLevel;
        for (I64 symbol = center - kPulseSpanSymbols; symbol <= center + kPulseSpanSymbols; ++symbol) {
            if (symbol >= 0 && symbol < static_cast<I64>(symbols.size())) {
                value += symbols[static_cast<U64>(symbol)] * RaisedCosine(time - static_cast<F64>(symbol));
            }
        }
        const F32 phase = static_cast<F32>(pilotStep * static_cast<F64>(sample % 8));
        samples[sample] = static_cast<F32>(value) * CF32(std::cos(phase), std::sin(phase));
    }

    return samples;
}

std::vector<CF32> AddMovingEcho(const std::vector<CF32>& samples,
                                const U64 delay,
                                const F32 level,
                                const F64 shiftHz) {
    const F64 phaseStep = 2.0 * std::numbers::pi * shiftHz / kNominalSampleRate;
    std::vector<CF32> output = samples;
    for (U64 index = delay; index < samples.size(); ++index) {
        const F32 phase = static_cast<F32>(phaseStep * static_cast<F64>(index));
        output[index] += level * CF32(std::cos(phase), std::sin(phase)) * samples[index - delay];
    }

    return output;
}

void FillSignal(Tensor& signal, const std::vector<CF32>& samples, const U64 firstSample) {
    std::copy(samples.begin() + static_cast<std::ptrdiff_t>(firstSample),
              samples.begin() + static_cast<std::ptrdiff_t>(firstSample + signal.size()),
              signal.data<CF32>());
}

F32 Slice(const F32 value) {
    return std::clamp(2.0f * std::round((value + 7.0f) / 2.0f) - 7.0f, -7.0f, 7.0f);
}

std::vector<F32> DemodulateTicks(const Registry::ModuleRegistration& impl,
                                 const Tensor& signal,
                                 const std::function<void(U64)>& fillSignal) {
    TensorMap inputs;
    inputs["signal"].requested("test", "signal");
    inputs["signal"].tensor = signal;

    Modules::Atsc1Demod config;
    config.sampleRate = kNominalSampleRate;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("atsc1_demod", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);

    Runtime runtime("test", impl.device, impl.runtime);
    REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);

    std::vector<F32> symbols;
    for (U64 tick = 0; tick < kTicks; ++tick) {
        fillSignal(tick * kSamplesPerTick);

        std::unordered_set<std::string> skippedModules;
        std::unordered_set<std::string> stalledModules;
        std::unordered_set<std::string> failedModules;
        REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
        REQUIRE(failedModules.empty());

        const Tensor& segments = module->outputs().at("segments").tensor;
        const U64 segmentCount = std::any_cast<U64>(segments.attribute("segmentCount"));
        symbols.insert(symbols.end(), segments.data<F32>(), segments.data<F32>() + segmentCount * kSegmentSymbols);
    }

    bool locked = false;
    REQUIRE(module->readout("locked", locked) == Result::SUCCESS);
    REQUIRE(locked);

    REQUIRE(runtime.destroy() == Result::SUCCESS);
    REQUIRE(module->destroy() == Result::SUCCESS);

    return symbols;
}

F64 MatchRate(const std::vector<F32>& symbols, const std::vector<F32>& reference, const U64 firstSymbol) {
    U64 matched = 0;
    for (U64 index = firstSymbol; index < reference.size(); ++index) {
        matched += Slice(symbols[index]) == Slice(reference[index]) ? 1 : 0;
    }

    return static_cast<F64>(matched) / static_cast<F64>(reference.size() - firstSymbol);
}

void RequireAtsc1ValidationError(const Modules::Atsc1Demod& config, const Tensor& signal) {
    TensorMap inputs;
    inputs["signal"].requested("test", "signal");
    inputs["signal"].tensor = signal;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("atsc1_demod", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

std::vector<CF32> DropSamples(const std::vector<CF32>& samples, const U64 offset, const U64 count) {
    std::vector<CF32> output = samples;
    const auto first = output.begin() + static_cast<std::ptrdiff_t>(offset);
    output.erase(first, first + static_cast<std::ptrdiff_t>(count));

    return output;
}

CF32 SampleCubic(const std::vector<CF32>& samples, const F64 position) {
    const I64 index = static_cast<I64>(std::floor(position));
    const F32 fraction = static_cast<F32>(position - static_cast<F64>(index));
    const F32 fraction2 = fraction * fraction;
    const F32 fraction3 = fraction2 * fraction;
    const F32 weight0 = -0.5f * fraction3 + fraction2 - 0.5f * fraction;
    const F32 weight1 = 1.5f * fraction3 - 2.5f * fraction2 + 1.0f;
    const F32 weight2 = -1.5f * fraction3 + 2.0f * fraction2 + 0.5f * fraction;
    const F32 weight3 = 0.5f * fraction3 - 0.5f * fraction2;

    return weight0 * samples[static_cast<U64>(index - 1)] +
           weight1 * samples[static_cast<U64>(index)] +
           weight2 * samples[static_cast<U64>(index + 1)] +
           weight3 * samples[static_cast<U64>(index + 2)];
}

std::vector<CF32> AddBasebandEcho(const std::vector<CF32>& samples, const U64 delay, const F32 level) {
    const F64 pilotStep = -2.0 * std::numbers::pi / (4.0 * static_cast<F64>(kSamplesPerSymbol));
    const F64 echoPhase = pilotStep * static_cast<F64>(delay);
    const CF32 echoRotation(static_cast<F32>(std::cos(echoPhase)), static_cast<F32>(std::sin(echoPhase)));

    std::vector<CF32> output = samples;
    for (U64 index = delay; index < samples.size(); ++index) {
        output[index] += level * echoRotation * samples[index - delay];
    }

    return output;
}

std::vector<CF32> ShiftCarrier(const std::vector<CF32>& samples, const F64 offsetHz) {
    const F64 carrierStep = 2.0 * std::numbers::pi * offsetHz / kNominalSampleRate;
    std::vector<CF32> output = samples;
    for (U64 index = 0; index < output.size(); ++index) {
        const F64 phase = carrierStep * static_cast<F64>(index);
        output[index] *= CF32(static_cast<F32>(std::cos(phase)), static_cast<F32>(std::sin(phase)));
    }

    return output;
}

std::vector<CF32> ResamplePeriodic(const std::vector<CF32>& periodicSamples,
                                   const U64 outputCount,
                                   const F64 startOffsetPpm,
                                   const F64 endOffsetPpm,
                                   F64& phaseOffset) {
    constexpr U64 kWrapMargin = 64;
    const F64 period = static_cast<F64>(kPeriodSamples);
    std::vector<CF32> output(outputCount);
    for (U64 index = 0; index < outputCount; ++index) {
        const F64 progress = outputCount > 1 ? static_cast<F64>(index) / static_cast<F64>(outputCount - 1) : 0.0;
        const F64 rateOffsetPpm = startOffsetPpm + (endOffsetPpm - startOffsetPpm) * progress;
        output[index] = SampleCubic(periodicSamples, static_cast<F64>(kWrapMargin) + phaseOffset);
        phaseOffset += 1.0 + rateOffsetPpm * kPartsPerMillion;
        if (phaseOffset >= period) {
            phaseOffset -= period;
        }
    }

    return output;
}

std::vector<CF32> ResamplePeriodic(const std::vector<CF32>& periodicSamples,
                                   const U64 outputCount,
                                   const F64 startOffsetPpm,
                                   const F64 endOffsetPpm) {
    F64 phaseOffset = 0.0;

    return ResamplePeriodic(periodicSamples, outputCount, startOffsetPpm, endOffsetPpm, phaseOffset);
}

void RequireLockedStream(const Registry::ModuleRegistration& impl,
                         const char* scenario,
                         const VsbStream& stream,
                         const std::vector<CF32>& inputSamples,
                         const U64 samplesPerTick,
                         const U64 ticks,
                         const U64 compareStartTick,
                         const U64 minimumComparedSegments,
                         const std::vector<std::pair<U64, bool>>& expectedLocks,
                         const F64 sampleRate = kNominalSampleRate) {
    constexpr F32 kMinimumSnr = 20.0f;

    CAPTURE(scenario);

    Tensor signal;
    REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {samplesPerTick}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("test", "signal");
    inputs["signal"].tensor = signal;

    Modules::Atsc1Demod config;
    config.sampleRate = sampleRate;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("atsc1_demod",
                                  impl.device,
                                  impl.runtime,
                                  impl.provider,
                                  module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);

    Runtime runtime("test", impl.device, impl.runtime);
    REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);

    U64 matched = 0;
    U64 compared = 0;
    I64 fieldPosition = -1;
    for (U64 tick = 0; tick < ticks; ++tick) {
        CAPTURE(tick);
        FillSignal(signal, inputSamples, tick * samplesPerTick);

        std::unordered_set<std::string> skippedModules;
        std::unordered_set<std::string> stalledModules;
        std::unordered_set<std::string> failedModules;
        REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
        REQUIRE(failedModules.empty());

        for (const auto& [checkTick, expectedLocked] : expectedLocks) {
            if (tick == checkTick) {
                bool tickLocked = false;
                REQUIRE(module->readout("locked", tickLocked) == Result::SUCCESS);
                REQUIRE(tickLocked == expectedLocked);
            }
        }

        if (tick < compareStartTick) {
            continue;
        }

        const Tensor& segments = module->outputs().at("segments").tensor;
        const U64 segmentCount = std::any_cast<U64>(segments.attribute("segmentCount"));
        const I64 firstFieldSegment = std::any_cast<I64>(segments.attribute("firstFieldSegment"));

        for (U64 row = 0; row < segmentCount; ++row) {
            if (static_cast<I64>(row) == firstFieldSegment) {
                fieldPosition = 0;
            }
            if (fieldPosition < 0) {
                continue;
            }

            const auto& sent = stream.dataSegments[static_cast<U64>(fieldPosition) % kDataSegments];
            for (U64 symbol = 0; symbol < sent.size(); ++symbol) {
                matched += Slice(segments.at<F32>(row, kSegmentSyncSymbols + symbol)) == sent[symbol] ? 1 : 0;
                ++compared;
            }
            ++fieldPosition;
        }
    }

    bool locked = false;
    F32 snr = 0.0f;
    REQUIRE(module->readout("locked", locked) == Result::SUCCESS);
    REQUIRE(module->readout("snr", snr) == Result::SUCCESS);
    REQUIRE(locked);
    REQUIRE(snr > kMinimumSnr);
    REQUIRE(compared >= minimumComparedSegments * (kSegmentSymbols - kSegmentSyncSymbols));
    REQUIRE(static_cast<F64>(matched) / static_cast<F64>(compared) >= kMinimumMatchRate);

    REQUIRE(runtime.destroy() == Result::SUCCESS);
    REQUIRE(module->destroy() == Result::SUCCESS);
}

}  // namespace

TEST_CASE("Atsc1Demod - Synthetic 8-VSB fields lock and slice to the sent symbols", "[modules][atsc1_demod][lock]") {
    constexpr U64 kInitialLockCheckTick = 2;

    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    const VsbStream stream = MakeVsbStream(kSamplesPerTick * kTicks / kSamplesPerSymbol + kSegmentSymbols);
    const std::vector<CF32> samples = ShapeSignal(stream.symbols);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            RequireLockedStream(impl,
                                "clean stream",
                                stream,
                                samples,
                                kSamplesPerTick,
                                kTicks,
                                0,
                                kDataSegments,
                                {{kInitialLockCheckTick, true}});
        }
    }
}

TEST_CASE("Atsc1Demod - Symbols recover after a burst at the pilot frequency", "[modules][atsc1_demod][burst]") {
    constexpr U64 kBurstStart = 730011;
    constexpr U64 kBurstSamples = 2048;
    constexpr F32 kBurstLevel = 18.0f;
    constexpr F64 kMinimumBurstMatchRate = 0.95;
    constexpr U64 kRecoveredSymbols = 64 * kSegmentSymbols;

    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    const VsbStream stream = MakeVsbStream(kSamplesPerTick * kTicks / kSamplesPerSymbol + kSegmentSymbols);
    const std::vector<CF32> samples = ShapeSignal(stream.symbols);
    const F64 pilotStep = -2.0 * std::numbers::pi / (4.0 * static_cast<F64>(kSamplesPerSymbol));
    std::vector<CF32> disturbedSamples = samples;
    for (U64 index = 0; index < kBurstSamples; ++index) {
        const F32 phase = static_cast<F32>(pilotStep * static_cast<F64>((kBurstStart + index) % 8));
        disturbedSamples[kBurstStart + index] += kBurstLevel * CF32(std::cos(phase), std::sin(phase));
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kSamplesPerTick}) == Result::SUCCESS);

            const auto cleanSymbols = DemodulateTicks(impl, signal, [&](const U64 firstSample) {
                FillSignal(signal, samples, firstSample);
            });
            const auto disturbedSymbols = DemodulateTicks(impl, signal, [&](const U64 firstSample) {
                FillSignal(signal, disturbedSamples, firstSample);
            });

            REQUIRE(cleanSymbols.size() > kRecoveredSymbols);
            REQUIRE(disturbedSymbols.size() == cleanSymbols.size());

            REQUIRE(MatchRate(disturbedSymbols, cleanSymbols, 0) >= kMinimumBurstMatchRate);
            REQUIRE(MatchRate(disturbedSymbols, cleanSymbols, cleanSymbols.size() - kRecoveredSymbols) >=
                    kMinimumMatchRate);
        }
    }
}

TEST_CASE("Atsc1Demod - The equalizer follows a moving echo", "[modules][atsc1_demod][echo]") {
    constexpr U64 kEchoDelay = 14;
    constexpr F32 kEchoLevel = 0.3f;
    constexpr F64 kEchoShiftHz = 100.0;

    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    const VsbStream stream = MakeVsbStream(kSamplesPerTick * kTicks / kSamplesPerSymbol + kSegmentSymbols);
    const std::vector<CF32> samples = ShapeSignal(stream.symbols);
    const std::vector<CF32> echoSamples = AddMovingEcho(samples, kEchoDelay, kEchoLevel, kEchoShiftHz);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kSamplesPerTick}) == Result::SUCCESS);

            const auto cleanSymbols = DemodulateTicks(impl, signal, [&](const U64 firstSample) {
                FillSignal(signal, samples, firstSample);
            });
            const auto echoSymbols = DemodulateTicks(impl, signal, [&](const U64 firstSample) {
                FillSignal(signal, echoSamples, firstSample);
            });

            REQUIRE(!cleanSymbols.empty());
            REQUIRE(echoSymbols.size() == cleanSymbols.size());
            REQUIRE(MatchRate(echoSymbols, cleanSymbols, 0) >= kMinimumMatchRate);
        }
    }
}

TEST_CASE("Atsc1Demod - The feedback taps cancel a long moving echo", "[modules][atsc1_demod][feedback]") {
    constexpr U64 kEchoDelay = 40;
    constexpr F32 kEchoLevel = 0.4f;
    constexpr F64 kEchoShiftHz = 50.0;
    constexpr F64 kMinimumEchoMatchRate = 0.95;

    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    const VsbStream stream = MakeVsbStream(kSamplesPerTick * kTicks / kSamplesPerSymbol + kSegmentSymbols);
    const std::vector<CF32> samples = ShapeSignal(stream.symbols);
    const std::vector<CF32> echoSamples = AddMovingEcho(samples, kEchoDelay, kEchoLevel, kEchoShiftHz);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kSamplesPerTick}) == Result::SUCCESS);

            const auto cleanSymbols = DemodulateTicks(impl, signal, [&](const U64 firstSample) {
                FillSignal(signal, samples, firstSample);
            });
            const auto echoSymbols = DemodulateTicks(impl, signal, [&](const U64 firstSample) {
                FillSignal(signal, echoSamples, firstSample);
            });

            REQUIRE(!cleanSymbols.empty());
            REQUIRE(echoSymbols.size() == cleanSymbols.size());
            REQUIRE(MatchRate(echoSymbols, cleanSymbols, 0) >= kMinimumEchoMatchRate);
        }
    }
}

TEST_CASE("Atsc1Demod - Signals without a pilot stay unlocked", "[modules][atsc1_demod][unlocked]") {
    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("atsc1_demod", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::Atsc1Demod{});

            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kSamplesPerTick}) == Result::SUCCESS);
            std::mt19937 generator(3);
            std::normal_distribution<F32> noise(0.0f, 1.0f);
            for (U64 index = 0; index < signal.size(); ++index) {
                signal.at<CF32>(index) = {noise(generator), noise(generator)};
            }
            ctx.setInput("signal", signal);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& segments = ctx.output("segments");
            REQUIRE(segments.shape(1) == kSegmentSymbols);
            REQUIRE(std::any_cast<U64>(segments.attribute("segmentCount")) == 0);
            REQUIRE(std::any_cast<I64>(segments.attribute("firstFieldSegment")) == -1);
        }
    }
}

TEST_CASE("Atsc1Demod - Segment rows cover every symbol one buffer can produce", "[modules][atsc1_demod][shape]") {
    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("atsc1_demod", impl.device, impl.runtime, impl.provider);

            Modules::Atsc1Demod config;
            config.sampleRate = kSymbolRate;
            ctx.setConfig(config);

            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kSegmentSymbols * 10}) == Result::SUCCESS);
            ctx.setInput("signal", signal);

            REQUIRE(ctx.run() == Result::SUCCESS);
            REQUIRE(ctx.output("segments").shape(0) * kSegmentSymbols >= kSegmentSymbols * 10);
            REQUIRE(ctx.output("constellation").shape() == Shape{4096});
        }
    }
}

TEST_CASE("Atsc1Demod - Validation rejects invalid settings and shapes", "[modules][atsc1_demod][validation]") {
    Tensor signal;
    REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {16384}) == Result::SUCCESS);

    Modules::Atsc1Demod slowRate;
    slowRate.sampleRate = 5000000.0;
    RequireAtsc1ValidationError(slowRate, signal);

    Modules::Atsc1Demod fastRate;
    fastRate.sampleRate = 50000000.0;
    RequireAtsc1ValidationError(fastRate, signal);

    Modules::Atsc1Demod fewPoints;
    fewPoints.constellationPoints = 16;
    RequireAtsc1ValidationError(fewPoints, signal);

    Tensor batched;
    REQUIRE(batched.create(DeviceType::CPU, DataType::CF32, {2, 8192}) == Result::SUCCESS);
    RequireAtsc1ValidationError(Modules::Atsc1Demod{}, batched);

    Tensor realSignal;
    REQUIRE(realSignal.create(DeviceType::CPU, DataType::F32, {16384}) == Result::SUCCESS);
    RequireAtsc1ValidationError(Modules::Atsc1Demod{}, realSignal);

    Tensor channelSignal;
    REQUIRE(channelSignal.create(DeviceType::CPU, DataType::CF32, {2, 16384}) == Result::SUCCESS);
    REQUIRE(SetSignalAxes(channelSignal, {.sample = Index{1}, .channel = Index{0}}) == Result::SUCCESS);
    RequireAtsc1ValidationError(Modules::Atsc1Demod{}, channelSignal);
}

TEST_CASE("Atsc1Demod - Batched signals match the one-dimensional stream", "[modules][atsc1_demod][axes]") {
    constexpr U64 kBatches = 16;
    constexpr U64 kSamplesPerBatch = kSamplesPerTick / kBatches;

    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    const VsbStream stream = MakeVsbStream(kSamplesPerTick * kTicks / kSamplesPerSymbol + kSegmentSymbols);
    const std::vector<CF32> samples = ShapeSignal(stream.symbols);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor linearSignal;
            REQUIRE(linearSignal.create(DeviceType::CPU, DataType::CF32, {kSamplesPerTick}) == Result::SUCCESS);

            Tensor batchFirstSignal;
            REQUIRE(batchFirstSignal.create(DeviceType::CPU, DataType::CF32, {kBatches, kSamplesPerBatch}) ==
                    Result::SUCCESS);
            REQUIRE(SetSignalAxes(batchFirstSignal, {.sample = Index{1}, .batch = Index{0}}) == Result::SUCCESS);

            Tensor sampleFirstSignal;
            REQUIRE(sampleFirstSignal.create(DeviceType::CPU, DataType::CF32, {kSamplesPerBatch, kBatches}) ==
                    Result::SUCCESS);
            REQUIRE(SetSignalAxes(sampleFirstSignal, {.sample = Index{0}, .batch = Index{1}}) == Result::SUCCESS);

            const auto linearSegments = DemodulateTicks(impl, linearSignal, [&](const U64 firstSample) {
                FillSignal(linearSignal, samples, firstSample);
            });
            const auto batchFirstSegments = DemodulateTicks(impl, batchFirstSignal, [&](const U64 firstSample) {
                FillSignal(batchFirstSignal, samples, firstSample);
            });
            const auto sampleFirstSegments = DemodulateTicks(impl, sampleFirstSignal, [&](const U64 firstSample) {
                for (U64 batch = 0; batch < kBatches; ++batch) {
                    for (U64 sample = 0; sample < kSamplesPerBatch; ++sample) {
                        sampleFirstSignal.at<CF32>(sample, batch) =
                            samples[firstSample + batch * kSamplesPerBatch + sample];
                    }
                }
            });

            REQUIRE(!linearSegments.empty());
            REQUIRE(batchFirstSegments == linearSegments);
            REQUIRE(sampleFirstSegments == linearSegments);
        }
    }
}

TEST_CASE("Atsc1Demod - Field lock recovers after lost samples", "[modules][atsc1_demod][recovery]") {
    constexpr U64 kRecoveryTicks = 12;
    constexpr U64 kPreCutLockCheckTick = 2;
    constexpr U64 kAcquisitionCutTicks = 8;
    constexpr U64 kAcquisitionCutCheckTick = 1;
    constexpr U64 kAcquisitionPostCutTick = 2;
    constexpr U64 kSmallTickSamples = 65536;
    constexpr U64 kSmallTickCount = 32;
    constexpr U64 kSmallTickCheckTick = 7;
    constexpr U64 kSmallTickPostCutTick = 8;
    constexpr U64 kBoundaryTickSamples = 470528;
    constexpr U64 kBoundaryTickCount = 4;
    constexpr U64 kBoundaryUnlockedTick = 0;
    constexpr U64 kBoundaryLockedTick = 1;
    constexpr U64 kLargeTickSamples = 1048576;
    constexpr U64 kLargeTickCount = 3;
    constexpr U64 kLargeBufferMinimumSegments = 4 * kDataSegments;
    constexpr U64 kTimeoutBoundaryMinimumSegments = 5 * kDataSegments;
    constexpr U64 kDoubleCutUnlockedCheckTick = 5;
    constexpr U64 kDoubleCutPostCutTick = 6;
    constexpr U64 kAcquisitionCutSample = 450000;
    constexpr U64 kFirstFieldSyncSample = (kDataSegments + 1) * kSegmentSymbols * kSamplesPerSymbol;
    constexpr U64 kTimeoutBoundaryStartSample = (kDataSegments - 1) * kSegmentSymbols * kSamplesPerSymbol;
    constexpr U64 kDoubleCutFirstSample = 700000;
    constexpr U64 kDoubleCutSecondSample = 1500000;
    constexpr U64 kDroppedSamples = 1003;
    constexpr U64 kDroppedFieldSyncSamples = kSegmentSymbols * kSamplesPerSymbol;
    constexpr U64 kBoundaryDroppedSegments = 100;
    constexpr U64 kBoundaryDroppedSamples =
        kBoundaryDroppedSegments * kSegmentSymbols * kSamplesPerSymbol + kDroppedSamples;

    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    const U64 totalSamples =
        kTimeoutBoundaryStartSample + kLargeTickSamples * kLargeTickCount + kDroppedFieldSyncSamples;
    const VsbStream stream = MakeVsbStream(totalSamples / kSamplesPerSymbol + kSegmentSymbols);
    const std::vector<CF32> cleanSamples = ShapeSignal(stream.symbols);

    const std::vector<CF32> acquisitionCutSamples = DropSamples(cleanSamples, kAcquisitionCutSample, kDroppedSamples);
    const std::vector<CF32> boundaryCutSamples =
        DropSamples(cleanSamples, kAcquisitionCutSample, kBoundaryDroppedSamples);
    const std::vector<CF32> droppedFieldSyncSamples =
        DropSamples(cleanSamples, kFirstFieldSyncSample, kDroppedFieldSyncSamples);
    const auto timeoutBoundaryBegin =
        droppedFieldSyncSamples.begin() + static_cast<std::ptrdiff_t>(kTimeoutBoundaryStartSample);
    const std::vector<CF32> timeoutBoundarySamples(timeoutBoundaryBegin, droppedFieldSyncSamples.end());
    const std::vector<CF32> largeCutSamples = DropSamples(cleanSamples, kFirstFieldSyncSample, kDroppedSamples);
    const std::vector<CF32> doubleCutSamples =
        DropSamples(DropSamples(cleanSamples, kDoubleCutSecondSample, kDroppedSamples),
                    kDoubleCutFirstSample,
                    kDroppedSamples);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            RequireLockedStream(impl,
                                "acquisition cut",
                                stream,
                                acquisitionCutSamples,
                                kSamplesPerTick,
                                kAcquisitionCutTicks,
                                kAcquisitionPostCutTick,
                                kDataSegments,
                                {{kAcquisitionCutCheckTick, false}});
            RequireLockedStream(impl,
                                "acquisition cut across small ticks",
                                stream,
                                acquisitionCutSamples,
                                kSmallTickSamples,
                                kSmallTickCount,
                                kSmallTickPostCutTick,
                                kDataSegments,
                                {{kSmallTickCheckTick, false}});
            RequireLockedStream(impl,
                                "exact timeout boundary",
                                stream,
                                boundaryCutSamples,
                                kBoundaryTickSamples,
                                kBoundaryTickCount,
                                kBoundaryLockedTick,
                                kDataSegments,
                                {{kBoundaryUnlockedTick, false}, {kBoundaryLockedTick, true}});
            RequireLockedStream(impl,
                                "post-lock double cut",
                                stream,
                                doubleCutSamples,
                                kSamplesPerTick,
                                kRecoveryTicks,
                                kDoubleCutPostCutTick,
                                kDataSegments,
                                {{kPreCutLockCheckTick, true}, {kDoubleCutUnlockedCheckTick, false}});
            RequireLockedStream(impl,
                                "large buffer dropped field sync",
                                stream,
                                droppedFieldSyncSamples,
                                kLargeTickSamples,
                                kLargeTickCount,
                                0,
                                kLargeBufferMinimumSegments,
                                {{0, true}});
            RequireLockedStream(impl,
                                "large buffer timeout-boundary field sync",
                                stream,
                                timeoutBoundarySamples,
                                kLargeTickSamples,
                                kLargeTickCount,
                                0,
                                kTimeoutBoundaryMinimumSegments,
                                {{0, true}});
            RequireLockedStream(impl,
                                "large buffer cut",
                                stream,
                                largeCutSamples,
                                kLargeTickSamples,
                                kLargeTickCount,
                                0,
                                kLargeBufferMinimumSegments,
                                {{0, true}});
        }
    }
}

TEST_CASE("Atsc1Demod - Field lock acquires under a strong static baseband echo",
          "[modules][atsc1_demod][echo]") {
    constexpr U64 kEchoDelaySamples = 3;
    constexpr F32 kEchoLevel = 0.65f;
    constexpr F64 kEchoCarrierOffsetHz = 40000.0;
    constexpr U64 kEchoTicks = 12;
    constexpr U64 kEchoCompareStartTick = 2;

    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    const VsbStream stream = MakeVsbStream(kSamplesPerTick * kEchoTicks / kSamplesPerSymbol + kSegmentSymbols);
    const std::vector<CF32> cleanSamples = ShapeSignal(stream.symbols);
    const std::vector<CF32> staticEchoSamples =
        ShiftCarrier(AddBasebandEcho(cleanSamples, kEchoDelaySamples, kEchoLevel), kEchoCarrierOffsetHz);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            RequireLockedStream(impl,
                                "strong static baseband echo",
                                stream,
                                staticEchoSamples,
                                kSamplesPerTick,
                                kEchoTicks,
                                kEchoCompareStartTick,
                                kDataSegments,
                                {});
        }
    }
}

TEST_CASE("Atsc1Demod - Symbol timing escapes saturated drift rails and preserves near-limit offsets",
          "[modules][atsc1_demod][timing]") {
    constexpr U64 kPeriodicMarginSamples = 1024;
    constexpr U64 kSweepTicks = 26;
    constexpr U64 kSweepHoldTicks = 2;
    constexpr U64 kRailPreSwitchTicks = kSweepTicks + kSweepHoldTicks;
    constexpr U64 kRailTailTicks = 16;
    constexpr U64 kRailLockedCheckTick = kSweepTicks - 2;
    constexpr U64 kRailCompareStartTick = kRailPreSwitchTicks + 2;
    constexpr F64 kRailSaturationPpm = 520.0;
    constexpr U64 kLargeTickSamples = 1048576;
    constexpr U64 kPersistentSweepTicks = 7;
    constexpr U64 kPersistentHoldTicks = 5;
    constexpr U64 kPersistentTotalTicks = kPersistentSweepTicks + kPersistentHoldTicks;
    constexpr U64 kPersistentCutDropSamples = 1003;
    constexpr U64 kPersistentCutTailSamples = 200000;
    constexpr U64 kPersistentCutSample =
        (kPersistentSweepTicks + 1) * kLargeTickSamples - kPersistentCutTailSamples;
    constexpr U64 kPersistentLockedCheckTick = kPersistentSweepTicks - 1;
    constexpr U64 kPersistentUnlockedCheckTick = kPersistentSweepTicks;
    constexpr U64 kPersistentRelockCheckTick = kPersistentSweepTicks + 1;
    constexpr U64 kPersistentCompareStartTick = kPersistentSweepTicks + 1;
    constexpr U64 kPersistentMinimumSegments = 4 * kDataSegments;
    constexpr F64 kPersistentOffsetPpm = 480.0;

    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    const U64 baseSampleCount = kPeriodSamples + 2 * kPeriodicMarginSamples;
    const VsbStream stream = MakeVsbStream(baseSampleCount / kSamplesPerSymbol + kSegmentSymbols);
    const std::vector<CF32> baseSamples = ShapeSignal(stream.symbols);

    const std::vector<CF32> cleanTail = ResamplePeriodic(baseSamples, kRailTailTicks * kSamplesPerTick, 0.0, 0.0);

    const auto makeRailRecoverySamples = [&](const F64 targetPpm) {
        F64 phaseOffset = 0.0;
        std::vector<CF32> samples =
            ResamplePeriodic(baseSamples, kSweepTicks * kSamplesPerTick, 0.0, targetPpm, phaseOffset);
        const std::vector<CF32> saturatedHold =
            ResamplePeriodic(baseSamples, kSweepHoldTicks * kSamplesPerTick, targetPpm, targetPpm, phaseOffset);
        samples.insert(samples.end(), saturatedHold.begin(), saturatedHold.end());
        samples.insert(samples.end(), cleanTail.begin(), cleanTail.end());

        return samples;
    };

    const auto makePersistentOffsetCutSamples = [&](const F64 targetPpm) {
        F64 phaseOffset = 0.0;
        std::vector<CF32> samples =
            ResamplePeriodic(baseSamples, kPersistentSweepTicks * kLargeTickSamples, 0.0, targetPpm, phaseOffset);
        const std::vector<CF32> holdSamples =
            ResamplePeriodic(baseSamples,
                             kPersistentHoldTicks * kLargeTickSamples + kPersistentCutDropSamples,
                             targetPpm,
                             targetPpm,
                             phaseOffset);
        samples.insert(samples.end(), holdSamples.begin(), holdSamples.end());

        return DropSamples(samples, kPersistentCutSample, kPersistentCutDropSamples);
    };

    const std::vector<CF32> minRailSamples = makeRailRecoverySamples(kRailSaturationPpm);
    const std::vector<CF32> maxRailSamples = makeRailRecoverySamples(-kRailSaturationPpm);
    const std::vector<CF32> persistentPositiveSamples = makePersistentOffsetCutSamples(kPersistentOffsetPpm);
    const std::vector<CF32> persistentNegativeSamples = makePersistentOffsetCutSamples(-kPersistentOffsetPpm);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            RequireLockedStream(impl,
                                "recovery from saturated minimum timing step rail",
                                stream,
                                minRailSamples,
                                kSamplesPerTick,
                                kRailPreSwitchTicks + kRailTailTicks,
                                kRailCompareStartTick,
                                kDataSegments,
                                {{kRailLockedCheckTick, true}});
            RequireLockedStream(impl,
                                "recovery from saturated maximum timing step rail",
                                stream,
                                maxRailSamples,
                                kSamplesPerTick,
                                kRailPreSwitchTicks + kRailTailTicks,
                                kRailCompareStartTick,
                                kDataSegments,
                                {{kRailLockedCheckTick, true}});
            RequireLockedStream(impl,
                                "persistent positive near-limit offset after sample loss on large buffers",
                                stream,
                                persistentPositiveSamples,
                                kLargeTickSamples,
                                kPersistentTotalTicks,
                                kPersistentCompareStartTick,
                                kPersistentMinimumSegments,
                                {{kPersistentLockedCheckTick, true},
                                 {kPersistentUnlockedCheckTick, false},
                                 {kPersistentRelockCheckTick, true}});
            RequireLockedStream(impl,
                                "persistent negative near-limit offset after sample loss on large buffers",
                                stream,
                                persistentNegativeSamples,
                                kLargeTickSamples,
                                kPersistentTotalTicks,
                                kPersistentCompareStartTick,
                                kPersistentMinimumSegments,
                                {{kPersistentLockedCheckTick, true},
                                 {kPersistentUnlockedCheckTick, false},
                                 {kPersistentRelockCheckTick, true}});
        }
    }
}

TEST_CASE("Atsc1Demod - Symbol timing pulls in sample-rate offsets across pilot retries",
          "[modules][atsc1_demod][timing]") {
    constexpr U64 kPeriodicMarginSamples = 1024;
    constexpr U64 kOffsetTicks = 28;
    constexpr U64 kOffsetCompareStartTick = 20;
    constexpr F64 kRateOffsetPpm = 80.0;

    auto implementations = Registry::ListAvailableModules("atsc1_demod");
    REQUIRE(!implementations.empty());

    const U64 baseSampleCount = kPeriodSamples + 2 * kPeriodicMarginSamples;
    const VsbStream stream = MakeVsbStream(baseSampleCount / kSamplesPerSymbol + kSegmentSymbols);
    const std::vector<CF32> baseSamples = ShapeSignal(stream.symbols);
    const std::vector<CF32> nominalStream = ResamplePeriodic(baseSamples, kOffsetTicks * kSamplesPerTick, 0.0, 0.0);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            RequireLockedStream(impl,
                                "positive sample-rate offset pull-in",
                                stream,
                                nominalStream,
                                kSamplesPerTick,
                                kOffsetTicks,
                                kOffsetCompareStartTick,
                                kDataSegments,
                                {},
                                kNominalSampleRate * (1.0 + kRateOffsetPpm * kPartsPerMillion));
            RequireLockedStream(impl,
                                "negative sample-rate offset pull-in",
                                stream,
                                nominalStream,
                                kSamplesPerTick,
                                kOffsetTicks,
                                kOffsetCompareStartTick,
                                kDataSegments,
                                {},
                                kNominalSampleRate * (1.0 - kRateOffsetPpm * kPartsPerMillion));
        }
    }
}
