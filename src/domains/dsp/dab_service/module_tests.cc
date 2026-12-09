#include <catch2/catch_test_macros.hpp>

#include <any>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/dab_service/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kRows = 4;
constexpr U64 kValidRows = 3;
constexpr U64 kCifBits = 55296;
constexpr U64 kCapacityUnitBits = 64;

Parser::Map MakeService(const U64 serviceId,
                        const std::string& label,
                        const std::string& audio,
                        const U64 startCu,
                        const U64 sizeCu,
                        const std::vector<U64>& blocks,
                        const std::vector<U64>& vectors) {
    Parser::Map service;
    REQUIRE(Parser::Serialize(service, "serviceId", serviceId) == Result::SUCCESS);
    REQUIRE(Parser::Serialize(service, "label", label) == Result::SUCCESS);
    REQUIRE(Parser::Serialize(service, "audio", audio) == Result::SUCCESS);
    REQUIRE(Parser::Serialize(service, "bitrate", U64{48}) == Result::SUCCESS);
    REQUIRE(Parser::Serialize(service, "startCu", startCu) == Result::SUCCESS);
    REQUIRE(Parser::Serialize(service, "sizeCu", sizeCu) == Result::SUCCESS);
    REQUIRE(Parser::Serialize(service, "puncturingBlocks", blocks) == Result::SUCCESS);
    REQUIRE(Parser::Serialize(service, "puncturingVectors", vectors) == Result::SUCCESS);
    return service;
}

Tensor MakeCifs(const bool withEnsemble) {
    Tensor cifs;
    REQUIRE(cifs.create(DeviceType::CPU, DataType::F32, {kRows, kCifBits}) == Result::SUCCESS);
    for (U64 index = 0; index < cifs.size(); ++index) {
        cifs.data<F32>()[index] = static_cast<F32>(index % 1000) * 0.001f + 1.0f;
    }
    REQUIRE(cifs.setAttribute("packetCount", kValidRows) == Result::SUCCESS);
    if (withEnsemble) {
        Parser::Map ensemble;
        ensemble["services"] = Parser::Sequence{
            MakeService(0xC221, "Radio One", "DAB", 0, 2, {3, 4, 26, 3}, {24, 14, 8, 15}),
            MakeService(0xC222, "Radio Two", "DAB+", 10, 3, {33, 3}, {8, 7}),
        };
        REQUIRE(cifs.setAttribute("ensemble", ensemble) == Result::SUCCESS);
    }
    return cifs;
}

struct ServiceRun {
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;
};

ServiceRun RunService(const Registry::ModuleRegistration& impl, const std::string& selector, Tensor& cifs) {
    TensorMap inputs;
    inputs["cifs"].requested("test", "cifs");
    inputs["cifs"].tensor = cifs;

    Modules::DabService config;
    config.service = selector;

    ServiceRun run;
    REQUIRE(Registry::BuildModule("dab_service", impl.device, impl.runtime, impl.provider, run.module) ==
            Result::SUCCESS);
    REQUIRE(run.module->create("test", config, inputs) == Result::SUCCESS);
    run.runtime = std::make_unique<Runtime>("test", impl.device, impl.runtime);
    REQUIRE(run.runtime->create({{"test", run.module}}) == Result::SUCCESS);
    std::unordered_set<std::string> skippedModules;
    std::unordered_set<std::string> stalledModules;
    std::unordered_set<std::string> failedModules;
    REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
    REQUIRE(failedModules.empty());
    return run;
}

std::string Readout(const ServiceRun& run) {
    std::string service;
    REQUIRE(run.module->readout("service", service) == Result::SUCCESS);
    return service;
}

}  // namespace

TEST_CASE("DabService - The selected service's subchannel leads each row", "[modules][dab_service][select]") {
    for (const auto& impl : Registry::ListAvailableModules("dab_service")) {
        for (const std::string selector : {"C222", "radio two", "Radio Two"}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Selector: " << selector) {
                Tensor cifs = MakeCifs(true);
                const ServiceRun run = RunService(impl, selector, cifs);
                const Tensor& bits = run.module->outputs().at("bits").tensor;

                REQUIRE(Readout(run) == "C222 Radio Two");
                REQUIRE(std::any_cast<U64>(bits.attribute("packetCount")) == kValidRows);
                REQUIRE(std::any_cast<U64>(bits.attribute("bitrate")) == 48);
                REQUIRE(std::any_cast<bool>(bits.attribute("aacAudio")));
                REQUIRE(std::any_cast<std::vector<U64>>(bits.attribute("puncturingBlocks")) == std::vector<U64>{33, 3});
                REQUIRE(std::any_cast<std::vector<U64>>(bits.attribute("puncturingVectors")) == std::vector<U64>{8, 7});

                const U64 firstBit = 10 * kCapacityUnitBits;
                const U64 subchannelBits = 3 * kCapacityUnitBits;
                for (U64 row = 0; row < kRows; ++row) {
                    for (U64 bit = 0; bit < kCifBits; ++bit) {
                        const F32 expected = (row < kValidRows && bit < subchannelBits)
                                                 ? cifs.at<F32>(row, firstBit + bit)
                                                 : 0.0f;
                        if (bits.at<F32>(row, bit) != expected) {
                            FAIL("Row " << row << " bit " << bit << " differs.");
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("DabService - Auto takes the first service and a missing one leaves nothing",
          "[modules][dab_service][select]") {
    for (const auto& impl : Registry::ListAvailableModules("dab_service")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor cifs = MakeCifs(true);
            const ServiceRun automatic = RunService(impl, "auto", cifs);
            REQUIRE(Readout(automatic) == "C221 Radio One");
            const Tensor& automaticBits = automatic.module->outputs().at("bits").tensor;
            REQUIRE_FALSE(std::any_cast<bool>(automaticBits.attribute("aacAudio")));
            REQUIRE(automaticBits.at<F32>(0, 0) == cifs.at<F32>(0, 0));

            const ServiceRun missing = RunService(impl, "Radio Nine", cifs);
            REQUIRE(Readout(missing) == "None");
            REQUIRE(std::any_cast<U64>(missing.module->outputs().at("bits").tensor.attribute("packetCount")) == 0);

            Tensor bare = MakeCifs(false);
            const ServiceRun noList = RunService(impl, "auto", bare);
            REQUIRE(Readout(noList) == "None");
            REQUIRE(std::any_cast<U64>(noList.module->outputs().at("bits").tensor.attribute("packetCount")) == 0);
        }
    }
}

TEST_CASE("DabService - Validation rejects invalid settings and shapes", "[modules][dab_service][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("dab_service")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto reject = [&impl](const std::string& selector, const Shape& shape, const DataType type) {
                Tensor cifs;
                REQUIRE(cifs.create(DeviceType::CPU, type, shape) == Result::SUCCESS);
                TensorMap inputs;
                inputs["cifs"].requested("test", "cifs");
                inputs["cifs"].tensor = cifs;

                Modules::DabService config;
                config.service = selector;
                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("dab_service", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("test", config, inputs) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            };

            reject("", {kRows, kCifBits}, DataType::F32);
            reject("auto", {kRows, kCifBits - 1}, DataType::F32);
            reject("auto", {kCifBits}, DataType::F32);
            reject("auto", {kRows, kCifBits}, DataType::CF32);
        }
    }
}
