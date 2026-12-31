#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "atsc3_broadcast.hh"
#include "iq_balance.hh"
#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/scheduler.hh"
#include "jetstream/memory/axis.hh"
#include "jetstream/domains/core/duplicate/module.hh"
#include "jetstream/domains/dsp/atsc3_frame_sync/module.hh"
#include "jetstream/domains/dsp/iq_balance/module.hh"
#include "jetstream/domains/dsp/ofdm_sync/module.hh"

using namespace Jetstream;

namespace {

constexpr F64 kPi = std::numbers::pi;
constexpr F64 kSampleRate = 6912000.0;
constexpr U64 kFftSize = 8192;
constexpr U64 kGuardInterval = 1024;
constexpr U64 kPreambleSymbols = 1;
constexpr U64 kPayloadSymbols = 15;
constexpr U64 kFrames = 12;
constexpr U64 kLeadIn = 50000;
constexpr U64 kChunk = 131072;
constexpr F64 kCarrierOffset = 6437.0;
constexpr F32 kNoiseLevel = 0.02f;
constexpr std::array<U64, 3> kSignaling = {0, 2, 110};

struct Broadcast {
    std::vector<CF32> received;
    std::vector<std::vector<CF64>> frames;
};

Broadcast MakeBroadcast(const std::array<U64, 3>& signaling = kSignaling,
                        const U64 guardInterval = kGuardInterval,
                        const U64 payloadSymbols = kPayloadSymbols) {
    std::mt19937 generator(9);
    std::normal_distribution<F64> gaussian(0.0, 1.0);
    const std::vector<CF64> bootstrap = Atsc3Broadcast::MakeBootstrap(signaling);

    std::vector<CF64> clean(kLeadIn, CF64{0.0, 0.0});
    Broadcast broadcast;
    for (U64 index = 0; index < kFrames; ++index) {
        clean.insert(clean.end(), bootstrap.begin(), bootstrap.end());
        std::vector<CF64> frame;
        for (U64 symbol = 0; symbol < kPreambleSymbols + payloadSymbols; ++symbol) {
            std::vector<CF64> body(kFftSize);
            for (CF64& value : body) {
                value = CF64{gaussian(generator), gaussian(generator)} * 0.5;
            }
            frame.insert(frame.end(), body.end() - static_cast<std::ptrdiff_t>(guardInterval), body.end());
            frame.insert(frame.end(), body.begin(), body.end());
        }
        clean.insert(clean.end(), frame.begin(), frame.end());
        broadcast.frames.push_back(frame);
    }
    clean.resize(clean.size() + 2 * kChunk, CF64{0.0, 0.0});

    broadcast.received.resize(clean.size());
    for (U64 index = 0; index < clean.size(); ++index) {
        const CF64 rotated = clean[index] * std::polar(1.0, 2.0 * kPi * kCarrierOffset * static_cast<F64>(index) / kSampleRate);
        broadcast.received[index] = {static_cast<F32>(rotated.real() + kNoiseLevel * gaussian(generator)),
                                     static_cast<F32>(rotated.imag() + kNoiseLevel * gaussian(generator))};
    }

    return broadcast;
}

F64 FrameMatch(const Tensor& frame, const F64 phaseIncrement, const std::vector<CF64>& sent) {
    CF64 correlation = {0.0, 0.0};
    F64 receivedEnergy = 0.0;
    F64 sentEnergy = 0.0;
    for (U64 index = 0; index < sent.size(); ++index) {
        const CF32 value = frame.at<CF32>(index);
        const CF64 derotated = CF64{value.real(), value.imag()} * std::polar(1.0, phaseIncrement * static_cast<F64>(index));
        correlation += std::conj(sent[index]) * derotated;
        receivedEnergy += std::norm(derotated);
        sentEnergy += std::norm(sent[index]);
    }

    return std::abs(correlation) / std::sqrt(receivedEnergy * sentEnergy);
}

Modules::Atsc3FrameSync MakeConfig() {
    Modules::Atsc3FrameSync config;
    config.sampleRate = kSampleRate;
    config.fftSize = kFftSize;
    config.guardInterval = kGuardInterval;
    config.preambleSymbols = kPreambleSymbols;
    config.payloadSymbols = kPayloadSymbols;
    return config;
}

void RequireFrameSyncValidationError(const Modules::Atsc3FrameSync& config, const Tensor& signal) {
    TensorMap inputs;
    inputs["signal"].requested("test", "signal");
    inputs["signal"].tensor = signal;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("atsc3_frame_sync", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("Atsc3FrameSync - Bootstraps cut every frame with the right carrier offset",
          "[modules][atsc3_frame_sync][frames]") {
    auto implementations = Registry::ListAvailableModules("atsc3_frame_sync");
    REQUIRE(!implementations.empty());

    const Broadcast broadcast = MakeBroadcast();

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kChunk}) == Result::SUCCESS);

            TensorMap inputs;
            inputs["signal"].requested("test", "signal");
            inputs["signal"].tensor = signal;

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("atsc3_frame_sync", impl.device, impl.runtime,
                                          impl.provider, module) == Result::SUCCESS);
            REQUIRE(module->create("test", MakeConfig(), inputs) == Result::SUCCESS);

            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
            const Tensor& frame = module->outputs().at("frame").tensor;

            U64 nextFrame = 0;
            U64 matchedFrames = 0;
            for (U64 offset = 0; offset + kChunk <= broadcast.received.size(); offset += kChunk) {
                std::copy(broadcast.received.begin() + static_cast<std::ptrdiff_t>(offset),
                          broadcast.received.begin() + static_cast<std::ptrdiff_t>(offset + kChunk),
                          signal.data<CF32>());

                std::unordered_set<std::string> skippedModules;
                std::unordered_set<std::string> stalledModules;
                std::unordered_set<std::string> failedModules;
                REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
                if (!skippedModules.empty()) {
                    continue;
                }

                const F64 phaseIncrement = std::any_cast<F64>(frame.attribute("phaseIncrement"));
                F64 bestMatch = 0.0;
                U64 bestFrame = 0;
                for (U64 index = nextFrame; index < broadcast.frames.size(); ++index) {
                    const F64 match = FrameMatch(frame, phaseIncrement, broadcast.frames[index]);
                    if (match > bestMatch) {
                        bestMatch = match;
                        bestFrame = index;
                    }
                }
                REQUIRE(bestMatch > 0.99);
                nextFrame = bestFrame + 1;
                ++matchedFrames;

                bool locked = false;
                F32 carrierOffset = 0.0f;
                REQUIRE(module->readout("locked", locked) == Result::SUCCESS);
                REQUIRE(module->readout("carrierOffset", carrierOffset) == Result::SUCCESS);
                REQUIRE(locked);
                REQUIRE(std::abs(carrierOffset - static_cast<F32>(kCarrierOffset)) < 5.0f);

                U64 preambleFftSize = 0;
                U64 preambleGuardInterval = 0;
                U64 preamblePilotSpacing = 0;
                U64 l1BasicMode = 0;
                REQUIRE(module->readout("preambleFftSize", preambleFftSize) == Result::SUCCESS);
                REQUIRE(module->readout("preambleGuardInterval", preambleGuardInterval) == Result::SUCCESS);
                REQUIRE(module->readout("preamblePilotSpacing", preamblePilotSpacing) == Result::SUCCESS);
                REQUIRE(module->readout("l1BasicMode", l1BasicMode) == Result::SUCCESS);
                REQUIRE(preambleFftSize == 32768);
                REQUIRE(preambleGuardInterval == 1024);
                REQUIRE(preamblePilotSpacing == 12);
                REQUIRE(l1BasicMode == 1);
            }

            REQUIRE(matchedFrames == kFrames);
            REQUIRE(nextFrame == kFrames);

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Atsc3FrameSync - Image rejection precedes carrier rotation on consecutive frames",
          "[modules][atsc3_frame_sync][frames][iq_balance]") {
    constexpr U64 kInputSamples = 4 * kChunk;
    constexpr U64 kTestFrames = 2;
    constexpr CF32 kImage{-0.06f, 0.04f};
    constexpr F64 kCarrierChange = 50.0;
    constexpr F64 kCarrierTolerance = 5.0;
    constexpr F64 kMaximumRelativeError = 0.01;
    constexpr F64 kRotationTolerance = 1e-6;
    Broadcast broadcast = MakeBroadcast();
    const U64 bootstrap = Atsc3Broadcast::MakeBootstrap(kSignaling).size();
    const U64 period = bootstrap + broadcast.frames.front().size();
    const U64 secondStart = kLeadIn + period;
    for (U64 index = secondStart; index < kInputSamples; ++index) {
        const F64 phase = 2.0 * kPi * kCarrierChange * static_cast<F64>(index - secondStart) / kSampleRate;
        broadcast.received[index] *= static_cast<CF32>(std::polar(1.0, phase));
    }

    const auto implementations = TestSupport::ListUsableIqBalanceModules();
    REQUIRE(!implementations.empty());
    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kInputSamples}) == Result::SUCCESS);
            for (U64 index = 0; index < kInputSamples; ++index) {
                const CF32 sample = broadcast.received[index];
                signal.at<CF32>(index) = sample + kImage * std::conj(sample);
            }

            Scheduler scheduler(SchedulerType::SYNCHRONOUS);
            REQUIRE(scheduler.create(nullptr) == Result::SUCCESS);
            const Registry::BlockTarget host{DeviceType::CPU, RuntimeType::NATIVE, "generic"};
            const Registry::BlockTarget target{impl.device, impl.runtime, impl.provider};
            const auto add = [&](const Registry::BlockTarget& placement,
                                 const std::string& name,
                                 const Module::Config& config,
                                 const TensorMap& inputs) {
                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule(config.type(), placement.device, placement.runtime,
                                              placement.provider, module) == Result::SUCCESS);
                REQUIRE(module->device() == placement.device);
                REQUIRE(module->runtime() == placement.runtime);
                REQUIRE(module->provider() == placement.provider);
                REQUIRE(module->create(name, config, inputs) == Result::SUCCESS);
                REQUIRE(scheduler.add(module) == Result::SUCCESS);
                return module;
            };

            TensorMap inputs;
            inputs["buffer"].requested("test", "buffer");
            inputs["buffer"].tensor = signal;
            const auto source = add(host, "source", Modules::Duplicate{}, inputs);
            const auto sync = add(host, "atsc3_frame_sync", MakeConfig(), {{"signal", source->outputs().at("buffer")}});
            Modules::Duplicate duplicateConfig;
            duplicateConfig.residency = "shared";
            duplicateConfig.outputDevice = GetDeviceName(impl.device);
            const auto duplicate = add(host, "duplicate_frame", duplicateConfig, {{"buffer", sync->outputs().at("frame")}});
            const auto balance = add(target, "iq_balance", Modules::IqBalance{}, {{"signal", duplicate->outputs().at("buffer")}});
            Modules::OfdmSync ofdmConfig;
            ofdmConfig.fftSize = kFftSize;
            ofdmConfig.guardInterval = kGuardInterval;
            ofdmConfig.symbolCount = kPreambleSymbols + kPayloadSymbols;
            const auto ofdm = add(target, "ofdm_sync", ofdmConfig, {{"signal", balance->outputs().at("signal")}});
            const auto frameReadback = add(target, "read_frame", Modules::Duplicate{}, {{"buffer", balance->outputs().at("signal")}});
            const auto symbolReadback = add(target, "read_symbols", Modules::Duplicate{}, {{"buffer", ofdm->outputs().at("symbols")}});

            const Tensor& raw = sync->outputs().at("frame").tensor;
            const Tensor& balanced = balance->outputs().at("signal").tensor;
            REQUIRE(duplicate->outputs().at("buffer").tensor.device() == impl.device);
            REQUIRE(balanced.device() == impl.device);
            REQUIRE(balanced.nativeDevice() == impl.device);
            REQUIRE(ofdm->outputs().at("symbols").tensor.device() == impl.device);
            const Tensor& frame = frameReadback->outputs().at("buffer").tensor;
            const Tensor& symbols = symbolReadback->outputs().at("buffer").tensor;
            REQUIRE(frame.shape() == Shape{broadcast.frames.front().size()});
            REQUIRE(symbols.shape() == Shape{ofdmConfig.symbolCount, kFftSize});
            for (U64 number = 0; number < kTestFrames; ++number) {
                std::unordered_set<std::string> failed;
                REQUIRE(scheduler.compute(failed) == Result::SUCCESS);
                REQUIRE(failed.empty());
                const F64 increment = std::any_cast<F64>(raw.attribute("phaseIncrement"));
                const F64 carrier = -increment * kSampleRate / (2.0 * kPi);
                REQUIRE(std::abs(carrier - (kCarrierOffset + number * kCarrierChange)) < kCarrierTolerance);
                REQUIRE(std::any_cast<F64>(balanced.attribute("phaseIncrement")) == increment);
                REQUIRE(std::any_cast<U64>(balanced.attribute("restartCount")) == 0);

                const U64 first = kLeadIn + number * period + bootstrap;
                REQUIRE(std::equal(raw.data<CF32>(), raw.data<CF32>() + raw.size(), signal.data<CF32>() + first));
                F64 energy = 0.0;
                F64 error = 0.0;
                F64 rotationError = 0.0;
                for (U64 index = 0; index < frame.size(); ++index) {
                    const CF32 expected = broadcast.received[first + index];
                    energy += std::norm(expected);
                    error += std::norm(frame.at<CF32>(index) - expected);
                    const U64 position = index % (kFftSize + kGuardInterval);
                    if (position < kGuardInterval) {
                        continue;
                    }
                    const U64 symbol = index / (kFftSize + kGuardInterval);
                    const U64 sample = position - kGuardInterval;
                    const F64 sign = sample % 2 == 0 ? 1.0 : -1.0;
                    const CF64 rotation = sign * std::polar(1.0, increment * static_cast<F64>(index));
                    const CF64 rotated = static_cast<CF64>(frame.at<CF32>(index)) * rotation;
                    rotationError += std::norm(static_cast<CF64>(symbols.at<CF32>(symbol, sample)) - rotated);
                }
                REQUIRE(std::sqrt(error / energy) < kMaximumRelativeError);
                REQUIRE(std::sqrt(rotationError / energy) < kRotationTolerance);
            }

            REQUIRE(scheduler.destroy() == Result::SUCCESS);
            for (const auto& module : {symbolReadback, frameReadback, ofdm, balance, duplicate, sync, source}) {
                REQUIRE(module->destroy() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("Atsc3FrameSync - Bootstraps report the preamble structure, and reserved ones report none",
          "[modules][atsc3_frame_sync][preamble]") {
    struct Expected {
        U64 structure;
        U64 fftSize;
        U64 guardInterval;
        U64 pilotSpacing;
        U64 l1BasicMode;
    };
    const std::array<Expected, 3> cases = {{
        {27, 8192, 1536, 4, 3},
        {159, 32768, 4864, 3, 5},
        {160, 0, 0, 0, 0},
    }};

    for (const auto& impl : Registry::ListAvailableModules("atsc3_frame_sync")) {
        for (const auto& expected : cases) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Structure: " << expected.structure) {
                Tensor signal;
                REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kChunk}) == Result::SUCCESS);
                TensorMap inputs;
                inputs["signal"].requested("test", "signal");
                inputs["signal"].tensor = signal;

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("atsc3_frame_sync", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("test", MakeConfig(), inputs) == Result::SUCCESS);
                Runtime runtime("test", impl.device, impl.runtime);
                REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);

                const auto play = [&](const Broadcast& broadcast) {
                    bool locked = false;
                    for (U64 offset = 0; offset + kChunk <= broadcast.received.size(); offset += kChunk) {
                        std::copy(broadcast.received.begin() + static_cast<std::ptrdiff_t>(offset),
                                  broadcast.received.begin() + static_cast<std::ptrdiff_t>(offset + kChunk),
                                  signal.data<CF32>());
                        std::unordered_set<std::string> skippedModules;
                        std::unordered_set<std::string> stalledModules;
                        std::unordered_set<std::string> failedModules;
                        REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
                        bool frameLocked = false;
                        REQUIRE(module->readout("locked", frameLocked) == Result::SUCCESS);
                        locked = locked || frameLocked;
                    }
                    REQUIRE(locked);
                };

                play(MakeBroadcast());
                U64 initialFftSize = 0;
                REQUIRE(module->readout("preambleFftSize", initialFftSize) == Result::SUCCESS);
                REQUIRE(initialFftSize == 32768);

                play(MakeBroadcast({0, 2, expected.structure}));

                U64 fftSize = 0;
                U64 guardInterval = 0;
                U64 pilotSpacing = 0;
                U64 l1BasicMode = 0;
                REQUIRE(module->readout("preambleFftSize", fftSize) == Result::SUCCESS);
                REQUIRE(module->readout("preambleGuardInterval", guardInterval) == Result::SUCCESS);
                REQUIRE(module->readout("preamblePilotSpacing", pilotSpacing) == Result::SUCCESS);
                REQUIRE(module->readout("l1BasicMode", l1BasicMode) == Result::SUCCESS);
                REQUIRE(fftSize == expected.fftSize);
                REQUIRE(guardInterval == expected.guardInterval);
                REQUIRE(pilotSpacing == expected.pilotSpacing);
                REQUIRE(l1BasicMode == expected.l1BasicMode);

                bool reservedPreamble = false;
                REQUIRE(module->readout("reservedPreamble", reservedPreamble) == Result::SUCCESS);
                REQUIRE(reservedPreamble == (expected.fftSize == 0));

                REQUIRE(runtime.destroy() == Result::SUCCESS);
                REQUIRE(module->destroy() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("Atsc3FrameSync - Noise alone never locks", "[modules][atsc3_frame_sync][noise]") {
    auto implementations = Registry::ListAvailableModules("atsc3_frame_sync");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("atsc3_frame_sync", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(MakeConfig());

            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {600000}) == Result::SUCCESS);
            std::mt19937 generator(4);
            std::normal_distribution<F32> noise(0.0f, 1.0f);
            for (U64 index = 0; index < signal.size(); ++index) {
                signal.at<CF32>(index) = {noise(generator), noise(generator)};
            }
            ctx.setInput("signal", signal);

            REQUIRE(ctx.run() == Result::SUCCESS);
            REQUIRE(ctx.output("frame").shape() == Shape{(kPreambleSymbols + kPayloadSymbols) * (kFftSize + kGuardInterval)});
        }
    }
}

TEST_CASE("Atsc3FrameSync - Validation rejects invalid layouts and shapes", "[modules][atsc3_frame_sync][validation]") {
    Tensor signal;
    REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kChunk}) == Result::SUCCESS);

    Modules::Atsc3FrameSync oddRate = MakeConfig();
    oddRate.sampleRate = 6900000.0;
    RequireFrameSyncValidationError(oddRate, signal);

    Modules::Atsc3FrameSync driftedRate = MakeConfig();
    driftedRate.sampleRate = 6911000.0;
    RequireFrameSyncValidationError(driftedRate, signal);

    Modules::Atsc3FrameSync slowRate = MakeConfig();
    slowRate.sampleRate = 5376000.0;
    RequireFrameSyncValidationError(slowRate, signal);

    Modules::Atsc3FrameSync smallFft = MakeConfig();
    smallFft.fftSize = 4096;
    RequireFrameSyncValidationError(smallFft, signal);

    Modules::Atsc3FrameSync wideGuard = MakeConfig();
    wideGuard.guardInterval = kFftSize;
    RequireFrameSyncValidationError(wideGuard, signal);

    Modules::Atsc3FrameSync noPayload = MakeConfig();
    noPayload.payloadSymbols = 0;
    RequireFrameSyncValidationError(noPayload, signal);

    Tensor batched;
    REQUIRE(batched.create(DeviceType::CPU, DataType::CF32, {2, kChunk}) == Result::SUCCESS);
    RequireFrameSyncValidationError(MakeConfig(), batched);

    Tensor channelSignal;
    REQUIRE(channelSignal.create(DeviceType::CPU, DataType::CF32, {2, kChunk}) == Result::SUCCESS);
    REQUIRE(SetSignalAxes(channelSignal, {.sample = Index{1}, .channel = Index{0}}) == Result::SUCCESS);
    RequireFrameSyncValidationError(MakeConfig(), channelSignal);

    Tensor realSignal;
    REQUIRE(realSignal.create(DeviceType::CPU, DataType::F32, {kChunk}) == Result::SUCCESS);
    RequireFrameSyncValidationError(MakeConfig(), realSignal);
}

TEST_CASE("Atsc3FrameSync - Batched inputs and hardware-rounded sample rates cut every frame",
          "[modules][atsc3_frame_sync][frames]") {
    constexpr U64 kBatchCount = 8;
    constexpr U64 kSamplesPerBatch = kChunk / kBatchCount;
    constexpr F64 kHardwareSampleRate = 6911999.0;

    auto implementations = Registry::ListAvailableModules("atsc3_frame_sync");
    REQUIRE(!implementations.empty());

    const Broadcast broadcast = MakeBroadcast();

    for (const auto& impl : implementations) {
        for (const bool batchFirst : {true, false}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " BatchFirst: " << batchFirst) {
                Tensor signal;
                const Shape shape = batchFirst ? Shape{kBatchCount, kSamplesPerBatch}
                                               : Shape{kSamplesPerBatch, kBatchCount};
                REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, shape) == Result::SUCCESS);
                const SignalAxes axes = batchFirst ? SignalAxes{.sample = Index{1}, .batch = Index{0}}
                                                   : SignalAxes{.sample = Index{0}, .batch = Index{1}};
                REQUIRE(SetSignalAxes(signal, axes) == Result::SUCCESS);

                TensorMap inputs;
                inputs["signal"].requested("test", "signal");
                inputs["signal"].tensor = signal;

                Modules::Atsc3FrameSync config = MakeConfig();
                config.sampleRate = kHardwareSampleRate;

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("atsc3_frame_sync", impl.device, impl.runtime,
                                              impl.provider, module) == Result::SUCCESS);
                REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);

                Runtime runtime("test", impl.device, impl.runtime);
                REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
                const Tensor& frame = module->outputs().at("frame").tensor;

                SignalAxes outputAxes;
                REQUIRE(ResolveSignalAxes(frame, outputAxes) == Result::SUCCESS);
                REQUIRE(outputAxes.sample == Index{0});
                REQUIRE_FALSE(outputAxes.batch.has_value());

                U64 nextFrame = 0;
                U64 matchedFrames = 0;
                for (U64 offset = 0; offset + kChunk <= broadcast.received.size(); offset += kChunk) {
                    if (batchFirst) {
                        std::copy(broadcast.received.begin() + static_cast<std::ptrdiff_t>(offset),
                                  broadcast.received.begin() + static_cast<std::ptrdiff_t>(offset + kChunk),
                                  signal.data<CF32>());
                    } else {
                        for (U64 batch = 0; batch < kBatchCount; ++batch) {
                            for (U64 sample = 0; sample < kSamplesPerBatch; ++sample) {
                                signal.at<CF32>(sample, batch) =
                                    broadcast.received[offset + batch * kSamplesPerBatch + sample];
                            }
                        }
                    }

                    std::unordered_set<std::string> skippedModules;
                    std::unordered_set<std::string> stalledModules;
                    std::unordered_set<std::string> failedModules;
                    REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
                    if (!skippedModules.empty()) {
                        continue;
                    }

                    const F64 phaseIncrement = std::any_cast<F64>(frame.attribute("phaseIncrement"));
                    F64 bestMatch = 0.0;
                    U64 bestFrame = 0;
                    for (U64 index = nextFrame; index < broadcast.frames.size(); ++index) {
                        const F64 match = FrameMatch(frame, phaseIncrement, broadcast.frames[index]);
                        if (match > bestMatch) {
                            bestMatch = match;
                            bestFrame = index;
                        }
                    }
                    REQUIRE(bestMatch > 0.99);
                    nextFrame = bestFrame + 1;
                    ++matchedFrames;
                }

                REQUIRE(matchedFrames == kFrames);
                REQUIRE(nextFrame == kFrames);

                REQUIRE(runtime.destroy() == Result::SUCCESS);
                REQUIRE(module->destroy() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("Atsc3FrameSync - Buffers over one frame drain without losing frames",
          "[modules][atsc3_frame_sync][frames][buffered]") {
    constexpr U64 kLargeChunk = 4 * kChunk;
    constexpr U64 kMaximumCycles = 64;
    const Broadcast broadcast = MakeBroadcast();

    for (const auto& impl : Registry::ListAvailableModules("atsc3_frame_sync")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kLargeChunk}) == Result::SUCCESS);
            TensorMap sourceInputs;
            sourceInputs["buffer"].requested("test", "buffer");
            sourceInputs["buffer"].tensor = signal;
            std::shared_ptr<Module> source;
            REQUIRE(Registry::BuildModule("duplicate", DeviceType::CPU, RuntimeType::NATIVE, "generic", source) ==
                    Result::SUCCESS);
            REQUIRE(source->create("source", Modules::Duplicate{}, sourceInputs) == Result::SUCCESS);
            const Tensor& sourceOutput = source->outputs().at("buffer").tensor;

            TensorMap inputs;
            inputs["signal"] = source->outputs().at("buffer");
            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("atsc3_frame_sync", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", MakeConfig(), inputs) == Result::SUCCESS);
            const Tensor& frame = module->outputs().at("frame").tensor;

            Scheduler scheduler(SchedulerType::SYNCHRONOUS);
            REQUIRE(scheduler.create(nullptr) == Result::SUCCESS);
            REQUIRE(scheduler.add(source) == Result::SUCCESS);
            REQUIRE(scheduler.add(module) == Result::SUCCESS);

            U64 offset = 0;
            const auto loadChunk = [&]() {
                std::fill_n(signal.data<CF32>(), kLargeChunk, CF32{0.0f, 0.0f});
                if (offset < broadcast.received.size()) {
                    const U64 count = std::min<U64>(kLargeChunk, broadcast.received.size() - offset);
                    std::copy_n(broadcast.received.begin() + static_cast<std::ptrdiff_t>(offset), count,
                                signal.data<CF32>());
                }
                offset += kLargeChunk;
            };

            loadChunk();
            U64 nextFrame = 0;
            for (U64 cycle = 0; cycle < kMaximumCycles && nextFrame < kFrames; ++cycle) {
                std::unordered_set<std::string> failedModules;
                REQUIRE(scheduler.compute(failedModules) == Result::SUCCESS);
                REQUIRE(failedModules.empty());
                if (sourceOutput.at<CF32>(0) == signal.at<CF32>(0)) {
                    loadChunk();
                }

                const F64 phaseIncrement = std::any_cast<F64>(frame.attribute("phaseIncrement"));
                if (FrameMatch(frame, phaseIncrement, broadcast.frames[nextFrame]) > 0.99) {
                    ++nextFrame;
                }
            }
            REQUIRE(nextFrame == kFrames);

            REQUIRE(scheduler.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
            REQUIRE(source->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Atsc3FrameSync - Predictions inside a longer frame are searched again",
          "[modules][atsc3_frame_sync][frames][layout]") {
    constexpr U64 kAlignedGuard = 5632;
    constexpr U64 kLongPayload = 10;
    constexpr U64 kShortPayload = 4;
    const Broadcast broadcast = MakeBroadcast(kSignaling, kAlignedGuard, kLongPayload);

    for (const auto& impl : Registry::ListAvailableModules("atsc3_frame_sync")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kChunk / 2}) == Result::SUCCESS);
            TensorMap inputs;
            inputs["signal"].requested("test", "signal");
            inputs["signal"].tensor = signal;

            Modules::Atsc3FrameSync config = MakeConfig();
            config.guardInterval = kAlignedGuard;
            config.payloadSymbols = kShortPayload;
            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("atsc3_frame_sync", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);
            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
            const Tensor& frame = module->outputs().at("frame").tensor;

            U64 nextFrame = 0;
            for (U64 offset = 0; offset + signal.size() <= broadcast.received.size(); offset += signal.size()) {
                std::copy_n(broadcast.received.begin() + static_cast<std::ptrdiff_t>(offset), signal.size(),
                            signal.data<CF32>());
                std::unordered_set<std::string> skippedModules;
                std::unordered_set<std::string> stalledModules;
                std::unordered_set<std::string> failedModules;
                REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
                if (!skippedModules.empty()) {
                    continue;
                }

                REQUIRE(nextFrame < kFrames);
                const std::vector<CF64> start(broadcast.frames[nextFrame].begin(),
                                              broadcast.frames[nextFrame].begin() +
                                                  static_cast<std::ptrdiff_t>(frame.size()));
                REQUIRE(FrameMatch(frame, std::any_cast<F64>(frame.attribute("phaseIncrement")), start) > 0.99);
                ++nextFrame;
            }
            REQUIRE(nextFrame == kFrames);

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Atsc3FrameSync - A reserved bootstrap is reported at once and expires",
          "[modules][atsc3_frame_sync][preamble][reserved]") {
    constexpr U64 kReservedStructure = 160;
    constexpr U64 kSearchSamples = 500000;
    constexpr U64 kExpirySamples = 5 * static_cast<U64>(kSampleRate);
    const auto bootstrap = Atsc3Broadcast::MakeBootstrap({0, 2, kReservedStructure});
    const U64 bootstrapEnd = kLeadIn + bootstrap.size();

    for (const auto& impl : Registry::ListAvailableModules("atsc3_frame_sync")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kChunk}) == Result::SUCCESS);
            TensorMap inputs;
            inputs["signal"].requested("test", "signal");
            inputs["signal"].tensor = signal;

            Modules::Atsc3FrameSync config = MakeConfig();
            config.payloadSymbols = 100;
            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("atsc3_frame_sync", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);
            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);

            for (U64 offset = 0; offset < bootstrapEnd + kExpirySamples + 2 * kChunk; offset += kChunk) {
                std::fill_n(signal.data<CF32>(), kChunk, CF32{0.0f, 0.0f});
                for (U64 index = 0; index < bootstrap.size(); ++index) {
                    const U64 position = kLeadIn + index;
                    if (position >= offset && position < offset + kChunk) {
                        signal.at<CF32>(position - offset) = {static_cast<F32>(bootstrap[index].real()),
                                                              static_cast<F32>(bootstrap[index].imag())};
                    }
                }
                std::unordered_set<std::string> skippedModules;
                std::unordered_set<std::string> stalledModules;
                std::unordered_set<std::string> failedModules;
                REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);

                const U64 received = offset + kChunk;
                bool reserved = false;
                REQUIRE(module->readout("reservedPreamble", reserved) == Result::SUCCESS);
                if (received >= bootstrapEnd + kExpirySamples + 2) {
                    REQUIRE_FALSE(reserved);
                } else if (received >= kSearchSamples && received + 2 < bootstrapEnd + kExpirySamples) {
                    REQUIRE(reserved);
                }
            }

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Atsc3FrameSync - A lost frame marks one restart", "[modules][atsc3_frame_sync][frames][restart]") {
    constexpr U64 kLostFrame = 5;
    Broadcast broadcast = MakeBroadcast();
    const U64 frameLength = 4 * (kGuardInterval + kFftSize);
    const U64 period = Atsc3Broadcast::MakeBootstrap(kSignaling).size() + broadcast.frames.front().size();
    std::fill_n(broadcast.received.begin() + static_cast<std::ptrdiff_t>(kLeadIn + kLostFrame * period),
                period - frameLength, CF32{0.0f, 0.0f});

    for (const auto& impl : Registry::ListAvailableModules("atsc3_frame_sync")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kChunk}) == Result::SUCCESS);
            TensorMap inputs;
            inputs["signal"].requested("test", "signal");
            inputs["signal"].tensor = signal;

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("atsc3_frame_sync", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", MakeConfig(), inputs) == Result::SUCCESS);
            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
            const Tensor& frame = module->outputs().at("frame").tensor;

            U64 emittedFrames = 0;
            for (U64 offset = 0; offset + kChunk <= broadcast.received.size(); offset += kChunk) {
                std::copy_n(broadcast.received.begin() + static_cast<std::ptrdiff_t>(offset), kChunk,
                            signal.data<CF32>());
                std::unordered_set<std::string> skippedModules;
                std::unordered_set<std::string> stalledModules;
                std::unordered_set<std::string> failedModules;
                REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
                if (skippedModules.empty()) {
                    ++emittedFrames;
                    REQUIRE(std::any_cast<U64>(frame.attribute("restartCount")) ==
                            (emittedFrames > kLostFrame ? 1 : 0));
                }
            }
            REQUIRE(emittedFrames == kFrames - 1);

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}
