#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <limits>
#include <type_traits>
#include <unordered_set>

#include "jetstream/domains/core/ones_tensor/module.hh"
#include "jetstream/registry.hh"
#include "jetstream/testing.hh"

using namespace Jetstream;

namespace {

void RequireOnesTensorValidationError(const Registry::ModuleRegistration& impl,
                                      const Modules::OnesTensor& config) {
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("ones_tensor", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, {}) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

template<typename T>
void ExpectOnesTensorSuccess(const std::vector<U64>& shape, const T& expected) {
    const auto implementations = Registry::ListAvailableModules("ones_tensor");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Type: " << NumericTypeInfo<T>::name << " Device: " << impl.device
                        << " Runtime: " << impl.runtime << " Provider: " << impl.provider) {
            TestContext ctx("ones_tensor", impl.device, impl.runtime, impl.provider);

            Modules::OnesTensor config;
            config.shape = shape;
            config.dataType = NumericTypeInfo<T>::name;
            ctx.setConfig(config);

            REQUIRE(ctx.run() == Result::SUCCESS);

            auto& out = ctx.output("buffer");
            REQUIRE(out.shape() == shape);
            REQUIRE(out.dtype() == TypeToDataType<T>());
            REQUIRE(out.size() > 0);

            const T* outData = out.data<T>();
            for (U64 i = 0; i < out.size(); ++i) {
                if constexpr (std::is_floating_point_v<T>) {
                    REQUIRE_THAT(outData[i], Catch::Matchers::WithinAbs(expected, 1e-6));
                } else {
                    REQUIRE_THAT(outData[i].real(), Catch::Matchers::WithinAbs(expected.real(), 1e-6));
                    REQUIRE_THAT(outData[i].imag(), Catch::Matchers::WithinAbs(expected.imag(), 1e-6));
                }
            }
        }
    }
}

}  // namespace

TEST_CASE("Ones Tensor Module - F32", "[modules][ones_tensor][F32]") {
    ExpectOnesTensorSuccess<F32>({2, 3}, 1.0f);
}

TEST_CASE("Ones Tensor Module - CF32", "[modules][ones_tensor][CF32]") {
    ExpectOnesTensorSuccess<CF32>({2, 2, 2}, CF32(1.0f, 0.0f));
}

TEST_CASE("Ones Tensor Module - F64", "[modules][ones_tensor][F64]") {
    ExpectOnesTensorSuccess<F64>({2, 3}, 1.0);
}

TEST_CASE("Ones Tensor Module - CF64", "[modules][ones_tensor][CF64]") {
    ExpectOnesTensorSuccess<CF64>({2, 2, 2}, CF64(1.0, 0.0));
}

TEST_CASE("Ones Tensor Module - Repeated compute rematerializes the same tensor",
          "[modules][ones_tensor][continuity]") {
    const auto implementations = Registry::ListAvailableModules("ones_tensor");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime << " Provider: " << impl.provider) {
            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("ones_tensor",
                                          impl.device,
                                          impl.runtime,
                                          impl.provider,
                                          module) == Result::SUCCESS);

            Modules::OnesTensor config;
            config.shape = {4};
            config.dataType = "F32";

            REQUIRE(module->create("test", config, TensorMap{}) == Result::SUCCESS);

            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);

            std::unordered_set<std::string> skippedModules;
            std::unordered_set<std::string> stalledModules;
            std::unordered_set<std::string> failedModules;
            REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
            REQUIRE(skippedModules.empty());

            const auto initialId = module->outputs().at("buffer").tensor.id();
            Tensor firstOutput = module->outputs().at("buffer").tensor;
            if (firstOutput.device() != DeviceType::CPU) {
                firstOutput = Tensor(DeviceType::CPU, firstOutput);
            }
            REQUIRE_THAT(firstOutput.at<F32>(0), Catch::Matchers::WithinAbs(1.0f, 1e-6f));

            Tensor corruptedOutput = module->outputs().at("buffer").tensor;
            if (corruptedOutput.device() != DeviceType::CPU) {
                corruptedOutput = Tensor(DeviceType::CPU, corruptedOutput);
            }
            corruptedOutput.at<F32>(0) = 0.0f;
            corruptedOutput.at<F32>(3) = 0.0f;

            skippedModules.clear();

            stalledModules.clear();
            REQUIRE(runtime.compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
            REQUIRE(skippedModules.empty());

            const auto& secondOutput = module->outputs().at("buffer").tensor;
            REQUIRE(secondOutput.id() == initialId);

            Tensor secondCpuOutput = secondOutput;
            if (secondCpuOutput.device() != DeviceType::CPU) {
                secondCpuOutput = Tensor(DeviceType::CPU, secondCpuOutput);
            }
            REQUIRE_THAT(secondCpuOutput.at<F32>(0), Catch::Matchers::WithinAbs(1.0f, 1e-6f));
            REQUIRE_THAT(secondCpuOutput.at<F32>(3), Catch::Matchers::WithinAbs(1.0f, 1e-6f));

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Ones Tensor Module - Validation rejects invalid config",
          "[modules][ones_tensor][validation]") {
    const auto implementations = Registry::ListAvailableModules("ones_tensor");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        SECTION("empty shape") {
            Modules::OnesTensor config;
            config.shape = {};
            RequireOnesTensorValidationError(impl, config);
        }

        SECTION("zero dimension") {
            Modules::OnesTensor config;
            config.shape = {2, 0, 4};
            RequireOnesTensorValidationError(impl, config);
        }

        SECTION("invalid dtype") {
            Modules::OnesTensor config;
            config.dataType = "I32";
            RequireOnesTensorValidationError(impl, config);
        }
    }
}

TEST_CASE("Ones Tensor Module - Validation rejects layout overflow",
          "[modules][ones_tensor][validation][overflow]") {
    const auto implementations = Registry::ListAvailableModules("ones_tensor");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime << " Provider: " << impl.provider) {
            Modules::OnesTensor config;
            config.shape = {std::numeric_limits<U64>::max(), 2};
            RequireOnesTensorValidationError(impl, config);

            config.shape = {std::numeric_limits<U64>::max() / sizeof(F32) + 1};
            RequireOnesTensorValidationError(impl, config);
        }
    }
}

TEST_CASE("Ones Tensor Module - Validation rejects unsupported allocation size",
          "[modules][ones_tensor][validation][allocation]") {
    const auto implementations = Registry::ListAvailableModules("ones_tensor");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime << " Provider: " << impl.provider) {
            Modules::OnesTensor config;
            config.shape = {std::numeric_limits<U64>::max() / sizeof(F32)};
            RequireOnesTensorValidationError(impl, config);
        }
    }
}

TEST_CASE("Ones Tensor Module - CUDA validation rejects unsupported grid size",
          "[modules][ones_tensor][validation][cuda]") {
    const auto implementations = Registry::ListAvailableModules("ones_tensor");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        if (impl.device != DeviceType::CUDA) {
            continue;
        }

        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime << " Provider: " << impl.provider) {
            Modules::OnesTensor config;
            config.shape = {
                static_cast<U64>(std::numeric_limits<I32>::max()) * 256 + 1,
            };
            RequireOnesTensorValidationError(impl, config);
        }
    }
}
