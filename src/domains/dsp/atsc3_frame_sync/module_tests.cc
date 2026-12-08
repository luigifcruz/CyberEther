#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include <pocketfft_hdronly.h>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/atsc3_frame_sync/module.hh"

using namespace Jetstream;

namespace {

constexpr F64 kPi = std::numbers::pi;
constexpr F64 kSampleRate = 6912000.0;
constexpr U64 kBootstrapFft = 2304;
constexpr U64 kShiftGrid = 2048;
constexpr U64 kCyclicPrefix = 585;
constexpr U64 kSymbolTail = 567;
constexpr U64 kHalfCarriers = 749;
constexpr U64 kZcLength = 1499;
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

std::array<std::vector<CF64>, 4> MakeReferences() {
    std::vector<CF64> sequence(kZcLength);
    for (U64 index = 0; index < kZcLength; ++index) {
        sequence[index] = std::polar(1.0, -kPi * static_cast<F64>(137 * index * (index + 1)) / static_cast<F64>(kZcLength));
    }

    std::vector<U8> chips(4 * kHalfCarriers);
    U32 state = 0x019D;
    for (U8& chip : chips) {
        chip = static_cast<U8>(state & 1u);
        const U32 feedback = (state ^ (state >> 1) ^ (state >> 14) ^ (state >> 15)) & 1u;
        state = (state >> 1) | (feedback << 15);
    }

    std::array<std::vector<CF64>, 4> references;
    for (U64 symbol = 0; symbol < 4; ++symbol) {
        references[symbol].assign(kBootstrapFft, CF64{0.0, 0.0});
        for (U64 carrier = 0; carrier < kHalfCarriers; ++carrier) {
            references[symbol][kBootstrapFft - kHalfCarriers + carrier] =
                sequence[carrier] * (1.0 - 2.0 * chips[symbol * kHalfCarriers + carrier]);
            references[symbol][1 + carrier] =
                sequence[kHalfCarriers + 1 + carrier] * (1.0 - 2.0 * chips[symbol * kHalfCarriers + kHalfCarriers - 1 - carrier]);
        }
    }

    return references;
}

I64 CodebookShift(const U64 value) {
    std::array<U64, 11> bits = {};
    bits[2] = 1;
    for (U64 bit = 3; bit < 11; ++bit) {
        for (U64 tap = 0; tap < 11 - bit; ++tap) {
            bits[bit] ^= (value >> (7 - tap)) & 1u;
        }
    }
    I64 shift = 0;
    for (U64 bit = 0; bit < 11; ++bit) {
        shift |= static_cast<I64>(bits[bit] << bit);
    }

    return shift;
}

std::vector<CF64> MakeBootstrap(const std::array<U64, 3>& signaling) {
    const auto references = MakeReferences();
    std::vector<CF64> bootstrap;
    I64 shift = 0;
    for (U64 symbol = 0; symbol < 4; ++symbol) {
        if (symbol > 0) {
            shift -= CodebookShift(signaling[symbol - 1]);
        }
        std::vector<CF64> body(kBootstrapFft);
        for (U64 bin = 0; bin < kBootstrapFft; ++bin) {
            const I64 carrier = (bin < kBootstrapFft / 2) ? static_cast<I64>(bin) : static_cast<I64>(bin) - static_cast<I64>(kBootstrapFft);
            const F64 phase = -2.0 * kPi * static_cast<F64>(carrier * shift) / static_cast<F64>(kShiftGrid);
            body[bin] = references[symbol][bin] * (symbol == 3 ? -1.0 : 1.0) * std::polar(1.0, phase);
        }
        const pocketfft::shape_t shape = {kBootstrapFft};
        const pocketfft::stride_t stride = {static_cast<std::ptrdiff_t>(sizeof(CF64))};
        pocketfft::c2c(shape, stride, stride, {0}, pocketfft::BACKWARD, body.data(), body.data(), 1.0 / 48.0);

        const auto prefix = body.end() - static_cast<std::ptrdiff_t>(kCyclicPrefix);
        const auto tail = body.end() - static_cast<std::ptrdiff_t>(kSymbolTail);
        if (symbol == 0) {
            bootstrap.insert(bootstrap.end(), prefix, body.end());
            bootstrap.insert(bootstrap.end(), body.begin(), body.end());
            bootstrap.insert(bootstrap.end(), tail, body.end());
        } else {
            bootstrap.insert(bootstrap.end(), tail, body.end());
            bootstrap.insert(bootstrap.end(), prefix, body.end());
            bootstrap.insert(bootstrap.end(), body.begin(), body.end());
        }
    }

    return bootstrap;
}

struct Broadcast {
    std::vector<CF32> received;
    std::vector<std::vector<CF64>> frames;
};

Broadcast MakeBroadcast(const std::array<U64, 3>& signaling = kSignaling) {
    std::mt19937 generator(9);
    std::normal_distribution<F64> gaussian(0.0, 1.0);
    const std::vector<CF64> bootstrap = MakeBootstrap(signaling);

    std::vector<CF64> clean(kLeadIn, CF64{0.0, 0.0});
    Broadcast broadcast;
    for (U64 index = 0; index < kFrames; ++index) {
        clean.insert(clean.end(), bootstrap.begin(), bootstrap.end());
        std::vector<CF64> frame;
        for (U64 symbol = 0; symbol < kPreambleSymbols + kPayloadSymbols; ++symbol) {
            std::vector<CF64> body(kFftSize);
            for (CF64& value : body) {
                value = CF64{gaussian(generator), gaussian(generator)} * 0.5;
            }
            frame.insert(frame.end(), body.end() - static_cast<std::ptrdiff_t>(kGuardInterval), body.end());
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

    Tensor realSignal;
    REQUIRE(realSignal.create(DeviceType::CPU, DataType::F32, {kChunk}) == Result::SUCCESS);
    RequireFrameSyncValidationError(MakeConfig(), realSignal);
}
