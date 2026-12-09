#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/dab_demod/module.hh"

using namespace Jetstream;

namespace {

constexpr F64 kPi = std::numbers::pi;
constexpr U64 kFftSize = 2048;
constexpr U64 kSymbols = 76;
constexpr U64 kCarriers = 1536;
constexpr U64 kHalfCarriers = 768;
constexpr F32 kTolerance = 1e-4f;
constexpr F64 kPhaseTolerance = 1e-3;

U64 CarrierBin(const U64 carrier) {
    return (carrier < kHalfCarriers) ? carrier + 256 : carrier + 257;
}

struct Frame {
    std::vector<CF32> spectra;
    std::vector<U64> quadrants;
    std::vector<CF32> reference;
};

Frame MakeFrame() {
    std::mt19937 generator(11);
    std::uniform_int_distribution<U64> quadrant(0, 3);
    std::uniform_real_distribution<F64> gain(0.2, 2.0);
    std::uniform_real_distribution<F64> phase(-kPi, kPi);

    Frame frame;
    frame.spectra.resize(kSymbols * kFftSize);
    for (U64 bin = 0; bin < kFftSize; ++bin) {
        frame.spectra[bin] = std::polar(static_cast<F32>(gain(generator)), static_cast<F32>(phase(generator)));
    }
    frame.quadrants.resize((kSymbols - 1) * kCarriers);
    for (U64 symbol = 1; symbol < kSymbols; ++symbol) {
        for (U64 bin = 0; bin < kFftSize; ++bin) {
            frame.spectra[symbol * kFftSize + bin] = std::polar(static_cast<F32>(gain(generator)),
                                                                static_cast<F32>(phase(generator)));
        }
        for (U64 carrier = 0; carrier < kCarriers; ++carrier) {
            const U64 bin = CarrierBin(carrier);
            const U64 step = quadrant(generator);
            frame.quadrants[(symbol - 1) * kCarriers + carrier] = step;
            const CF64 previous = frame.spectra[(symbol - 1) * kFftSize + bin];
            const CF64 current = previous * std::polar(gain(generator), kPi / 4.0 + kPi / 2.0 * static_cast<F64>(step));
            frame.spectra[symbol * kFftSize + bin] = CF32(current);
        }
    }

    F64 energy = 0.0;
    frame.reference.resize((kSymbols - 1) * kCarriers);
    for (U64 symbol = 0; symbol + 1 < kSymbols; ++symbol) {
        for (U64 carrier = 0; carrier < kCarriers; ++carrier) {
            const U64 bin = CarrierBin(carrier);
            const CF64 difference = CF64(frame.spectra[(symbol + 1) * kFftSize + bin]) *
                                    std::conj(CF64(frame.spectra[symbol * kFftSize + bin]));
            const CF64 value = difference / std::sqrt(std::abs(difference));
            frame.reference[symbol * kCarriers + carrier] = CF32(value);
            energy += std::norm(value);
        }
    }
    const F64 gainOut = 1.0 / std::sqrt(energy / static_cast<F64>(frame.reference.size()));
    for (CF32& value : frame.reference) {
        value *= static_cast<F32>(gainOut);
    }

    return frame;
}

}  // namespace

TEST_CASE("DabDemod - Carrier differences follow the sent phases at unit power", "[modules][dab_demod][symbols]") {
    auto implementations = Registry::ListAvailableModules("dab_demod");
    REQUIRE(!implementations.empty());

    const Frame frame = MakeFrame();

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("dab_demod", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::DabDemod{});

            Tensor spectra;
            REQUIRE(spectra.create(DeviceType::CPU, DataType::CF32, {kSymbols, kFftSize}) == Result::SUCCESS);
            for (U64 index = 0; index < frame.spectra.size(); ++index) {
                spectra.data<CF32>()[index] = frame.spectra[index];
            }
            ctx.setInput("spectra", spectra);

            REQUIRE(ctx.run() == Result::SUCCESS);
            const Tensor& symbols = ctx.output("symbols");
            REQUIRE(symbols.shape() == Shape{kSymbols - 1, kCarriers});

            F32 worst = 0.0f;
            F64 phaseError = 0.0;
            for (U64 index = 0; index < frame.reference.size(); ++index) {
                const CF32 value = symbols.at<CF32>(index / kCarriers, index % kCarriers);
                worst = std::max(worst, std::abs(value - frame.reference[index]));
                const F64 expected = kPi / 4.0 + kPi / 2.0 * static_cast<F64>(frame.quadrants[index]);
                phaseError = std::max(phaseError, std::abs(std::arg(CF64(value) * std::polar(1.0, -expected))));
            }
            REQUIRE(worst < kTolerance);
            REQUIRE(phaseError < kPhaseTolerance);
        }
    }
}

TEST_CASE("DabDemod - Validation rejects invalid spectra", "[modules][dab_demod][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("dab_demod")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto reject = [&impl](const Tensor& spectra) {
                TensorMap inputs;
                inputs["spectra"].requested("test", "spectra");
                inputs["spectra"].tensor = spectra;

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("dab_demod", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("test", Modules::DabDemod{}, inputs) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            };

            Tensor shortFrame;
            REQUIRE(shortFrame.create(DeviceType::CPU, DataType::CF32, {kSymbols - 1, kFftSize}) == Result::SUCCESS);
            reject(shortFrame);

            Tensor flat;
            REQUIRE(flat.create(DeviceType::CPU, DataType::CF32, {kSymbols * kFftSize}) == Result::SUCCESS);
            reject(flat);

            Tensor real;
            REQUIRE(real.create(DeviceType::CPU, DataType::F32, {kSymbols, kFftSize}) == Result::SUCCESS);
            reject(real);
        }
    }
}
