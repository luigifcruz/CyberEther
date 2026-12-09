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
#include "jetstream/domains/dsp/dab_frame_sync/module.hh"

using namespace Jetstream;

namespace {

constexpr F64 kPi = std::numbers::pi;
constexpr F64 kSampleRate = 2048000.0;
constexpr U64 kFftSize = 2048;
constexpr U64 kGuardInterval = 504;
constexpr U64 kSymbolSamples = kFftSize + kGuardInterval;
constexpr U64 kNullSamples = 2656;
constexpr U64 kSymbols = 76;
constexpr U64 kFrameSamples = kSymbols * kSymbolSamples;
constexpr U64 kTransmissionSamples = kNullSamples + kFrameSamples;
constexpr I64 kLowestCarrier = -768;
constexpr I64 kHighestCarrier = 768;
constexpr U64 kFrames = 6;
constexpr U64 kLeadIn = 50000;
constexpr U64 kChunk = 65536;
constexpr F32 kNoiseLevel = 0.05f;
constexpr F64 kMinimumMatch = 0.99;
constexpr F32 kOffsetTolerance = 5.0f;

constexpr std::array<std::array<U8, 32>, 4> kPhaseCodes = {{
    {0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 2, 2, 1, 1, 0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 2, 2, 1, 1},
    {0, 3, 2, 3, 0, 1, 3, 0, 2, 1, 2, 3, 2, 3, 3, 0, 0, 3, 2, 3, 0, 1, 3, 0, 2, 1, 2, 3, 2, 3, 3, 0},
    {0, 0, 0, 2, 0, 2, 1, 3, 2, 2, 0, 2, 2, 0, 1, 3, 0, 0, 0, 2, 0, 2, 1, 3, 2, 2, 0, 2, 2, 0, 1, 3},
    {0, 1, 2, 1, 0, 3, 3, 2, 2, 3, 2, 1, 2, 1, 3, 2, 0, 1, 2, 1, 0, 3, 3, 2, 2, 3, 2, 1, 2, 1, 3, 2},
}};

constexpr std::array<std::array<I64, 3>, 48> kPrsBlocks = {{
    {-768, 0, 1}, {-736, 1, 2}, {-704, 2, 0}, {-672, 3, 1}, {-640, 0, 3}, {-608, 1, 2},
    {-576, 2, 2}, {-544, 3, 3}, {-512, 0, 2}, {-480, 1, 1}, {-448, 2, 2}, {-416, 3, 3},
    {-384, 0, 1}, {-352, 1, 2}, {-320, 2, 3}, {-288, 3, 3}, {-256, 0, 2}, {-224, 1, 2},
    {-192, 2, 2}, {-160, 3, 1}, {-128, 0, 1}, {-96, 1, 3}, {-64, 2, 1}, {-32, 3, 2},
    {1, 0, 3}, {33, 3, 1}, {65, 2, 1}, {97, 1, 1}, {129, 0, 2}, {161, 3, 2},
    {193, 2, 1}, {225, 1, 0}, {257, 0, 2}, {289, 3, 2}, {321, 2, 3}, {353, 1, 3},
    {385, 0, 0}, {417, 3, 2}, {449, 2, 1}, {481, 1, 3}, {513, 0, 3}, {545, 3, 3},
    {577, 2, 3}, {609, 1, 0}, {641, 0, 3}, {673, 3, 0}, {705, 2, 1}, {737, 1, 1},
}};

U64 Bin(const I64 carrier) {
    return static_cast<U64>((carrier + static_cast<I64>(kFftSize)) % static_cast<I64>(kFftSize));
}

void AppendSymbol(std::vector<CF64>& frame, std::vector<CF64> carriers) {
    const pocketfft::shape_t shape = {kFftSize};
    const pocketfft::stride_t stride = {static_cast<std::ptrdiff_t>(sizeof(CF64))};
    pocketfft::c2c(shape, stride, stride, {0}, false, carriers.data(), carriers.data(), 1.0 / std::sqrt(1536.0));
    frame.insert(frame.end(), carriers.end() - static_cast<std::ptrdiff_t>(kGuardInterval), carriers.end());
    frame.insert(frame.end(), carriers.begin(), carriers.end());
}

struct Broadcast {
    std::vector<std::vector<CF64>> frames;
    std::vector<CF32> received;
};

Broadcast MakeBroadcast(const F64 carrierOffset) {
    std::mt19937 generator(7);
    std::uniform_int_distribution<U32> quadrant(0, 3);
    std::normal_distribution<F64> gaussian(0.0, 1.0);

    std::vector<CF64> reference(kFftSize, CF64{0.0, 0.0});
    for (const auto& [firstCarrier, code, offset] : kPrsBlocks) {
        for (U64 carrier = 0; carrier < 32; ++carrier) {
            const U64 phase = (kPhaseCodes[static_cast<U64>(code)][carrier] + static_cast<U64>(offset)) % 4;
            reference[Bin(firstCarrier + static_cast<I64>(carrier))] = std::polar(1.0, kPi / 2.0 * static_cast<F64>(phase));
        }
    }

    Broadcast broadcast;
    std::vector<CF64> clean;
    for (U64 index = 0; index < kLeadIn; ++index) {
        clean.push_back(CF64{gaussian(generator), gaussian(generator)} * std::sqrt(0.5));
    }
    for (U64 frameIndex = 0; frameIndex < kFrames; ++frameIndex) {
        std::vector<CF64> frame;
        AppendSymbol(frame, reference);
        for (U64 symbol = 1; symbol < kSymbols; ++symbol) {
            std::vector<CF64> carriers(kFftSize, CF64{0.0, 0.0});
            for (I64 carrier = kLowestCarrier; carrier <= kHighestCarrier; ++carrier) {
                if (carrier != 0) {
                    carriers[Bin(carrier)] = std::polar(1.0, kPi / 4.0 + kPi / 2.0 * static_cast<F64>(quadrant(generator)));
                }
            }
            AppendSymbol(frame, carriers);
        }
        clean.insert(clean.end(), kNullSamples, CF64{0.0, 0.0});
        clean.insert(clean.end(), frame.begin(), frame.end());
        broadcast.frames.push_back(std::move(frame));
    }
    clean.insert(clean.end(), kTransmissionSamples, CF64{0.0, 0.0});

    broadcast.received.resize(clean.size());
    for (U64 index = 0; index < clean.size(); ++index) {
        const CF64 rotated = clean[index] * std::polar(1.0, 2.0 * kPi * carrierOffset * static_cast<F64>(index) / kSampleRate);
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

}  // namespace

TEST_CASE("DabFrameSync - Phase references cut every frame with the right carrier offset",
          "[modules][dab_frame_sync][frames]") {
    auto implementations = Registry::ListAvailableModules("dab_frame_sync");
    REQUIRE(!implementations.empty());

    for (const F64 carrierOffset : {3437.0, -12730.0}) {
        const Broadcast broadcast = MakeBroadcast(carrierOffset);

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Offset: " << carrierOffset
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                Tensor signal;
                REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {kChunk}) == Result::SUCCESS);

                TensorMap inputs;
                inputs["signal"].requested("test", "signal");
                inputs["signal"].tensor = signal;

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("dab_frame_sync", impl.device, impl.runtime,
                                              impl.provider, module) == Result::SUCCESS);
                REQUIRE(module->create("test", Modules::DabFrameSync{}, inputs) == Result::SUCCESS);

                Runtime runtime("test", impl.device, impl.runtime);
                REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
                const Tensor& frame = module->outputs().at("frame").tensor;
                REQUIRE(frame.shape() == Shape{kFrameSamples});

                U64 nextFrame = 0;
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

                    REQUIRE(nextFrame < kFrames);
                    const F64 phaseIncrement = std::any_cast<F64>(frame.attribute("phaseIncrement"));
                    REQUIRE(FrameMatch(frame, phaseIncrement, broadcast.frames[nextFrame]) > kMinimumMatch);
                    ++nextFrame;

                    bool locked = false;
                    F32 measuredOffset = 0.0f;
                    REQUIRE(module->readout("locked", locked) == Result::SUCCESS);
                    REQUIRE(module->readout("carrierOffset", measuredOffset) == Result::SUCCESS);
                    REQUIRE(locked);
                    REQUIRE(std::abs(measuredOffset - static_cast<F32>(carrierOffset)) < kOffsetTolerance);
                }

                REQUIRE(nextFrame == kFrames);

                REQUIRE(runtime.destroy() == Result::SUCCESS);
                REQUIRE(module->destroy() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("DabFrameSync - Noise alone never locks", "[modules][dab_frame_sync][noise]") {
    auto implementations = Registry::ListAvailableModules("dab_frame_sync");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("dab_frame_sync", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::DabFrameSync{});

            Tensor signal;
            REQUIRE(signal.create(DeviceType::CPU, DataType::CF32, {2 * kTransmissionSamples + kFrameSamples}) ==
                    Result::SUCCESS);
            std::mt19937 generator(4);
            std::normal_distribution<F32> noise(0.0f, 1.0f);
            for (U64 index = 0; index < signal.size(); ++index) {
                signal.at<CF32>(index) = {noise(generator), noise(generator)};
            }
            ctx.setInput("signal", signal);

            REQUIRE(ctx.run() == Result::SUCCESS);
            REQUIRE(ctx.output("frame").shape() == Shape{kFrameSamples});
        }
    }
}

TEST_CASE("DabFrameSync - Validation rejects invalid shapes", "[modules][dab_frame_sync][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("dab_frame_sync")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto reject = [&impl](const Tensor& signal) {
                TensorMap inputs;
                inputs["signal"].requested("test", "signal");
                inputs["signal"].tensor = signal;

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("dab_frame_sync", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("test", Modules::DabFrameSync{}, inputs) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            };

            Tensor batched;
            REQUIRE(batched.create(DeviceType::CPU, DataType::CF32, {2, kChunk}) == Result::SUCCESS);
            reject(batched);

            Tensor realSignal;
            REQUIRE(realSignal.create(DeviceType::CPU, DataType::F32, {kChunk}) == Result::SUCCESS);
            reject(realSignal);
        }
    }
}
