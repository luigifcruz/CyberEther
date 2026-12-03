#include <catch2/catch_test_macros.hpp>

#include <any>
#include <limits>
#include <memory>
#include <string>

#include "jetstream/config.hh"
#include "jetstream/domains/core/signal_attributes/module.hh"
#include "jetstream/memory/attributes.hh"
#include "jetstream/registry.hh"
#include "jetstream/testing.hh"

using namespace Jetstream;

namespace {

std::shared_ptr<Module> CreateSignalAttributesModule(
    const Registry::ModuleRegistration& implementation,
    const Modules::SignalAttributes& config,
    const Tensor& input,
    const Result expected = Result::SUCCESS) {
    TensorMap inputs;
    inputs["buffer"].requested("source", "buffer");
    inputs["buffer"].tensor = input;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("signal_attributes",
                                  implementation.device,
                                  implementation.runtime,
                                  implementation.provider,
                                  module) == Result::SUCCESS);
    REQUIRE(module->create("signal_attributes", config, inputs) == expected);
    return module;
}

}  // namespace

TEST_CASE("Signal attributes module updates output attributes without copying storage",
          "[modules][signal_attributes][metadata]") {
    const auto implementations = Registry::ListAvailableModules("signal_attributes");
    REQUIRE(!implementations.empty());
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    REQUIRE_FALSE(Registry::ListAvailableModules("signal_attributes",
                                                 DeviceType::Vulkan,
                                                 RuntimeType::NATIVE,
                                                 "generic").empty());
#endif

    for (const auto& implementation : implementations) {
        DYNAMIC_SECTION("Device: " << implementation.device
                        << " Runtime: " << implementation.runtime
                        << " Provider: " << implementation.provider) {
            Tensor input(implementation.device, DataType::F32, {2, 4});
            REQUIRE(input.setAttribute(std::string(SampleRateAttribute), F32{1.0e6f}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute(std::string(FrequencyAttribute), F32{100.0e6f}) ==
                    Result::SUCCESS);

            Modules::SignalAttributes config;
            config.sampleRate = 2.0e6f;
            config.frequency = 915.0e6f;

            const auto module = CreateSignalAttributesModule(implementation, config, input);
            const Tensor& output = module->outputs().at("buffer").tensor;

            REQUIRE(output.id() != input.id());
            REQUIRE(output.sharesStorage(input));
            REQUIRE(output.device() == input.device());
            REQUIRE(output.dtype() == input.dtype());
            REQUIRE(output.shape() == input.shape());
            REQUIRE(output.stride() == input.stride());
            REQUIRE(output.offset() == input.offset());

            REQUIRE(std::any_cast<F32>(output.attribute(std::string(SampleRateAttribute))) ==
                    2.0e6f);
            REQUIRE(std::any_cast<F32>(output.attribute(std::string(FrequencyAttribute))) ==
                    915.0e6f);

            REQUIRE(std::any_cast<F32>(input.attribute(std::string(SampleRateAttribute))) ==
                    1.0e6f);
            REQUIRE(std::any_cast<F32>(input.attribute(std::string(FrequencyAttribute))) ==
                    100.0e6f);

            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Signal attributes module runs via TestContext across all implementations",
          "[modules][signal_attributes]") {
    const auto implementations = Registry::ListAvailableModules("signal_attributes");
    REQUIRE(!implementations.empty());

    for (const auto& implementation : implementations) {
        DYNAMIC_SECTION("Device: " << implementation.device
                        << " Runtime: " << implementation.runtime
                        << " Provider: " << implementation.provider) {
            TestContext ctx("signal_attributes",
                            implementation.device,
                            implementation.runtime,
                            implementation.provider);

            Modules::SignalAttributes config;
            config.sampleRate = 48000.0f;
            config.frequency = 144.39e6f;
            ctx.setConfig(config);

            auto input = ctx.createTensor<F32>({8});
            for (U64 i = 0; i < 8; ++i) {
                input.at(i) = static_cast<F32>(i);
            }
            ctx.setInput("buffer", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const auto& output = ctx.output("buffer");
            REQUIRE(output.shape() == Shape{8});
            REQUIRE(std::any_cast<F32>(output.attribute(std::string(SampleRateAttribute))) ==
                    48000.0f);
            REQUIRE(std::any_cast<F32>(output.attribute(std::string(FrequencyAttribute))) ==
                    144.39e6f);
            for (U64 i = 0; i < 8; ++i) {
                REQUIRE(output.at<F32>(i) == static_cast<F32>(i));
            }
        }
    }
}

TEST_CASE("Signal attributes module validates sample rate and frequency",
          "[modules][signal_attributes][validation]") {
    const auto implementations = Registry::ListAvailableModules("signal_attributes");
    REQUIRE(!implementations.empty());

    for (const auto& implementation : implementations) {
        DYNAMIC_SECTION("Device: " << implementation.device
                        << " Runtime: " << implementation.runtime
                        << " Provider: " << implementation.provider) {
            Tensor input(implementation.device, DataType::F32, {4});

            Modules::SignalAttributes negativeRate;
            negativeRate.sampleRate = -1.0f;
            CreateSignalAttributesModule(implementation, negativeRate, input, Result::ERROR);

            Modules::SignalAttributes nonFiniteFreq;
            nonFiniteFreq.frequency = std::numeric_limits<F32>::infinity();
            CreateSignalAttributesModule(implementation, nonFiniteFreq, input, Result::ERROR);
        }
    }
}
