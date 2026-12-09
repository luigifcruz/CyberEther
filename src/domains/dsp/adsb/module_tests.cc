#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <any>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <string>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/instance.hh"
#include "jetstream/scheduler_context.hh"
#include "jetstream/domains/dsp/adsb/module.hh"

#include "module_impl.hh"
#include "flowgraph_fixture.hh"

using namespace Jetstream;

namespace {

struct AdsbImplAccess : Modules::AdsbImpl {
    static auto inputMember() {
        return &AdsbImplAccess::input;
    }

    static auto aircraftMapMember() { return &AdsbImplAccess::aircraftMap; }
    static auto aircraftTableMember() { return &AdsbImplAccess::aircraftTable; }
    static auto aircraftTableDirtyMember() { return &AdsbImplAccess::aircraftTableDirty; }
    static auto mapTargetsDirtyMember() { return &AdsbImplAccess::mapTargetsDirty; }
};

TensorMap AdsbInput(const Tensor& input) {
    TensorMap inputs;
    inputs["signal"].requested("test", "signal");
    inputs["signal"].tensor = input;
    return inputs;
}

void RequireAdsbValidationError(const Registry::ModuleRegistration& impl,
                                const Tensor& input) {
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("adsb", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);

    Result result = Result::SUCCESS;
    REQUIRE_NOTHROW(result = module->create("test", Modules::Adsb{},
                                            AdsbInput(input)));
    REQUIRE(result == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());

    const auto* adsb = module->getImpl<Modules::AdsbImpl>();
    REQUIRE(adsb != nullptr);
    REQUIRE((adsb->*AdsbImplAccess::inputMember()).empty());
    REQUIRE((adsb->*AdsbImplAccess::aircraftMapMember()).empty());
    REQUIRE((adsb->*AdsbImplAccess::aircraftTableMember()).get().empty());
    Parser::Map table;
    REQUIRE(module->readout("aircraftTable", table) == Result::ERROR);
}

Parser::Map AircraftTable(const std::shared_ptr<Module>& module) {
    Parser::Map table;
    REQUIRE(module->readout("aircraftTable", table) == Result::SUCCESS);
    return table;
}

}  // namespace

TEST_CASE("ADS-B - Silence Input",
          "[modules][adsb][silence]") {
    auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            TestContext ctx("adsb", impl.device, impl.runtime,
                           impl.provider);

            Modules::Adsb config;
            ctx.setConfig(config);

            const U64 bufferSize = 240;
            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32,
                                  {bufferSize}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("frequency", F32{1090e6f}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleRate", F32{2e6f}) ==
                    Result::SUCCESS);

            ctx.setInput("signal", input);
            REQUIRE(ctx.run() == Result::SUCCESS);

        }
    }
}

TEST_CASE("ADS-B - Random Noise Input",
          "[modules][adsb][noise]") {
    auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            TestContext ctx("adsb", impl.device, impl.runtime,
                           impl.provider);

            Modules::Adsb config;
            ctx.setConfig(config);

            // Create low-level noise input.
            const U64 bufferSize = 65536;
            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32,
                                 {bufferSize}) == Result::SUCCESS);

            for (U64 i = 0; i < bufferSize; ++i) {
                const F32 r = static_cast<F32>(i % 7) * 0.001f - 0.003f;
                const F32 q = static_cast<F32>(i % 11) * 0.001f - 0.005f;
                input.at<CF32>(i) = CF32(r, q);
            }
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) ==
                    Result::SUCCESS);

            ctx.setInput("signal", input);
            REQUIRE(ctx.run() == Result::SUCCESS);

        }
    }
}

TEST_CASE("ADS-B - Invalid Input DType",
          "[modules][adsb][validation]") {
    auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            Tensor input;
            REQUIRE(input.create(impl.device, DataType::F32,
                                  {8192}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) ==
                    Result::SUCCESS);
            RequireAdsbValidationError(impl, input);
        }
    }
}

TEST_CASE("ADS-B - Malformed Metadata",
          "[modules][adsb][validation][metadata]") {
    const auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            for (const std::string& key : {std::string("frequency"),
                                           std::string("sampleRate")}) {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::CF32,
                                     {8192}) == Result::SUCCESS);
                const F64 value = key == "frequency" ? 1090e6 : 2e6;
                REQUIRE(input.setAttribute(key, value) == Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleAxis", Index{0}) ==
                        Result::SUCCESS);
                RequireAdsbValidationError(impl, input);
            }
        }
    }
}

TEST_CASE("ADS-B - Input Size Boundaries",
          "[modules][adsb][validation][size]") {
    const auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            SECTION("libmodes minimum") {
                Tensor input;
                REQUIRE(input.create(reinterpret_cast<void*>(0x1000),
                                     impl.device,
                                     DataType::CF32,
                                     {239}) == Result::SUCCESS);
                REQUIRE(input.contiguous());
                REQUIRE(input.setAttribute("sampleAxis", Index{0}) ==
                        Result::SUCCESS);
                RequireAdsbValidationError(impl, input);
            }

            SECTION("libmodes sample-count representation") {
                constexpr U64 inputSize =
                    static_cast<U64>(std::numeric_limits<U32>::max()) + 1;
                Tensor input;
                REQUIRE(input.create(reinterpret_cast<void*>(0x1000),
                                     impl.device,
                                     DataType::CF32,
                                     {inputSize}) == Result::SUCCESS);
                REQUIRE(input.contiguous());
                REQUIRE(input.size() == inputSize);
                REQUIRE(input.setAttribute("sampleAxis", Index{0}) ==
                        Result::SUCCESS);
                RequireAdsbValidationError(impl, input);
            }
        }
    }
}

TEST_CASE("ADS-B - Metadata Validation Preserves Live State",
          "[modules][adsb][validation][metadata][rollback]") {
    const auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            Tensor input;
            REQUIRE(input.create(impl.device, DataType::CF32, {8192}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("frequency", F32{1090e6f}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleRate", F32{2e6f}) ==
                    Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) ==
                    Result::SUCCESS);

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("adsb", impl.device, impl.runtime,
                                          impl.provider, module) == Result::SUCCESS);
            REQUIRE(module->create("test", Modules::Adsb{}, AdsbInput(input)) ==
                    Result::SUCCESS);

            auto* adsb = module->getImpl<Modules::AdsbImpl>();
            REQUIRE(adsb != nullptr);
            const Tensor& activeInput = adsb->*AdsbImplAccess::inputMember();
            const Index inputId = activeInput.id();
            REQUIRE(module->outputs().empty());
            const auto emptyTable = AircraftTable(module);
            REQUIRE(Parser::Get<std::vector<std::string>>(emptyTable, "columns") ==
                    std::vector<std::string>{"ICAO", "Callsign", "Alt (ft)", "Speed (kt)", "Hdg", "Lat", "Lon"});
            REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(emptyTable, "rows").empty());
            auto& aircraft = adsb->*AdsbImplAccess::aircraftMapMember();
            auto& tableDirty = adsb->*AdsbImplAccess::aircraftTableDirtyMember();
            aircraft[0xABC123] = {
                .icao = 0xABC123, .callsign = "TEST123", .latitude = 38, .longitude = -122,
                .hasCallsign = true, .hasPosition = true,
            };
            tableDirty = true;
            adsb->updateAircraftTable();
            const auto table = AircraftTable(module);
            REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(table, "rows") ==
                    std::vector<std::vector<std::string>>{{"ABC123", "TEST123", "-", "-", "-", "38.0000", "-122.0000"}});
            REQUIRE_FALSE(tableDirty);
            adsb->updateAircraftTable();
            REQUIRE(AircraftTable(module) == table);

            REQUIRE(input.setAttribute("sampleRate", F64{2e6}) ==
                    Result::SUCCESS);
            REQUIRE(adsb->validate() == Result::ERROR);
            REQUIRE(module->state() == Module::State::CREATED);
            REQUIRE(activeInput.id() == inputId);
            REQUIRE(aircraft.size() == 1);
            REQUIRE(aircraft.at(0xABC123).callsign == "TEST123");
            REQUIRE(aircraft.at(0xABC123).hasPosition);
            REQUIRE(AircraftTable(module) == table);

            REQUIRE(input.setAttribute("sampleRate", F32{4e6f}) == Result::SUCCESS);
            REQUIRE(adsb->validate() == Result::ERROR);
            REQUIRE(std::any_cast<F32>(activeInput.attribute("sampleRate")) ==
                    4e6f);
            REQUIRE(AircraftTable(module) == table);
            aircraft.clear();
            tableDirty = true;
            adsb->updateAircraftTable();
            REQUIRE(AircraftTable(module) == emptyTable);

            REQUIRE(input.setAttribute("sampleRate", F32{2e6f}) == Result::SUCCESS);
            REQUIRE(adsb->validate() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("ADS-B - Signal Axis Validation",
          "[modules][adsb][validation][layout]") {
    const auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            SECTION("multi-axis sample role is required") {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::CF32, {2, 240}) ==
                        Result::SUCCESS);
                RequireAdsbValidationError(impl, input);
            }

            SECTION("sample role type must be exact") {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::CF32, {240}) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleAxis", I64{0}) ==
                        Result::SUCCESS);
                RequireAdsbValidationError(impl, input);
            }

            SECTION("roles must be distinct") {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::CF32, {240}) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleAxis", Index{0}) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("batchAxis", Index{0}) ==
                        Result::SUCCESS);
                RequireAdsbValidationError(impl, input);
            }

            SECTION("channels are unsupported") {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::CF32, {2, 240}) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("channelAxis", Index{0}) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleAxis", Index{1}) ==
                        Result::SUCCESS);
                RequireAdsbValidationError(impl, input);
            }

            SECTION("unidentified auxiliary dimensions are unsupported") {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::CF32, {2, 240}) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleAxis", Index{1}) ==
                        Result::SUCCESS);
                RequireAdsbValidationError(impl, input);
            }
        }
    }
}

TEST_CASE("ADS-B - Ordered Batch Layouts",
          "[modules][adsb][layout][batch]") {
    const auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            for (const bool sampleFirst : {false, true}) {
                TestContext ctx("adsb", impl.device, impl.runtime, impl.provider);
                ctx.setConfig(Modules::Adsb{});

                Tensor input;
                const Shape shape = sampleFirst ? Shape{240, 2} : Shape{2, 240};
                REQUIRE(input.create(impl.device, DataType::CF32, shape) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute(
                            "sampleAxis", static_cast<Index>(sampleFirst ? 0 : 1)) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute(
                            "batchAxis", static_cast<Index>(sampleFirst ? 1 : 0)) ==
                        Result::SUCCESS);
                ctx.setInput("signal", input);
                REQUIRE(ctx.run() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("ADS-B - Map Targets",
          "[modules][adsb][environment]") {
    using AircraftInfo = Modules::AdsbImpl::AircraftInfo;

    std::map<U32, AircraftInfo> aircraft;
    aircraft[0xABC123] = {
        .icao = 0xABC123, .callsign = "UAL123", .altitude = 32000, .speed = 240,
        .heading = 45, .latitude = 38, .longitude = -122,
        .hasCallsign = true, .hasAltitude = true, .hasVelocity = true, .hasPosition = true,
        .lastPositionTimestamp = 9000,
        .track = {{37.9, -122.1}, {38, -122}},
    };
    aircraft[0x000042] = {.icao = 0x42, .latitude = -10, .longitude = 20,
                          .hasPosition = true, .lastPositionTimestamp = 12000};
    aircraft[0xDEF456] = {.icao = 0xDEF456, .callsign = "NOPOS", .hasCallsign = true};

    const auto source = Modules::AdsbImpl::MapTargets(aircraft, 10000, 500000);
    REQUIRE(Parser::Get<std::string>(source, "kind") == "targets");
    REQUIRE(Parser::Get<std::string>(source, "style") == "adsb");
    REQUIRE(Parser::Get<std::string>(source, "category") == "aircraft");

    const auto& targets = std::any_cast<const Parser::Sequence&>(source.at("targets"));
    REQUIRE(targets.size() == 2);

    const auto& quiet = std::any_cast<const Parser::Map&>(targets[0]);
    REQUIRE(std::any_cast<std::string>(quiet.at("id")) == "000042");
    REQUIRE(std::any_cast<std::string>(quiet.at("label")).empty());
    REQUIRE(std::any_cast<U64>(quiet.at("updated")) == 500000);
    REQUIRE_FALSE(quiet.contains("altitude"));
    REQUIRE_FALSE(quiet.contains("heading"));
    REQUIRE_FALSE(quiet.contains("speed"));

    const auto& full = std::any_cast<const Parser::Map&>(targets[1]);
    REQUIRE(std::any_cast<std::string>(full.at("id")) == "ABC123");
    REQUIRE(std::any_cast<std::string>(full.at("label")) == "UAL123");
    REQUIRE(std::any_cast<F64>(full.at("latitude")) == 38.0);
    REQUIRE(std::any_cast<F64>(full.at("longitude")) == -122.0);
    REQUIRE(std::any_cast<F64>(full.at("altitude")) == 32000.0);
    REQUIRE(std::any_cast<F64>(full.at("heading")) == 45.0);
    REQUIRE(std::any_cast<F64>(full.at("speed")) == 240.0);
    REQUIRE(std::any_cast<U64>(full.at("updated")) == 499000);
    const auto& track = std::any_cast<const Parser::Sequence&>(full.at("track"));
    REQUIRE(track.size() == 2);
    const auto& last = std::any_cast<const Parser::Sequence&>(track[1]);
    REQUIRE(std::any_cast<F64>(last[0]) == 38.0);
    REQUIRE(std::any_cast<F64>(last[1]) == -122.0);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ADS-B - Map Publishing",
                 "[modules][adsb][environment]") {
    const auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    const std::shared_ptr<Flowgraph::Environment> environment(
        std::shared_ptr<void>{}, &flowgraph->environment());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            REQUIRE(environment->clearAll() == Result::SUCCESS);

            Tensor input;
            REQUIRE(input.create(impl.device, DataType::CF32, {8192}) == Result::SUCCESS);

            Modules::Adsb config;
            config.slot = "C";

            REQUIRE(environment->set("geo/C/receiver", Parser::Map{{"kind", std::string("targets")}}) ==
                    Result::SUCCESS);
            std::shared_ptr<Module> silent;
            REQUIRE(Registry::BuildModule("adsb", impl.device, impl.runtime,
                                          impl.provider, silent, environment) == Result::SUCCESS);
            REQUIRE(silent->create("receiver", config, AdsbInput(input)) == Result::SUCCESS);
            REQUIRE(silent->destroy() == Result::SUCCESS);
            REQUIRE(environment->has("geo/C/receiver"));
            REQUIRE(environment->clear("geo/C/receiver") == Result::SUCCESS);

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("adsb", impl.device, impl.runtime,
                                          impl.provider, module, environment) == Result::SUCCESS);
            REQUIRE(module->create("receiver", config, AdsbInput(input)) == Result::SUCCESS);

            auto* adsb = module->getImpl<Modules::AdsbImpl>();
            REQUIRE(adsb != nullptr);
            REQUIRE(adsb->getMapKey() == "geo/C/receiver");

            auto& aircraft = adsb->*AdsbImplAccess::aircraftMapMember();
            auto& dirty = adsb->*AdsbImplAccess::mapTargetsDirtyMember();

            REQUIRE(adsb->publishMapTargets(1000, 100000) == Result::SUCCESS);
            REQUIRE_FALSE(environment->has("geo/C/receiver"));

            aircraft[0xABC123] = {.icao = 0xABC123, .latitude = 38, .longitude = -122,
                                  .hasPosition = true, .lastPositionTimestamp = 1000};
            dirty = true;
            REQUIRE(adsb->publishMapTargets(1000, 100000) == Result::SUCCESS);
            REQUIRE(environment->has("geo/C/receiver"));
            REQUIRE_FALSE(dirty);

            const auto published = [&] {
                Parser::Map value;
                REQUIRE(environment->get("geo/C/receiver", value) == Result::SUCCESS);
                return std::any_cast<const Parser::Sequence&>(value.at("targets")).size();
            };
            REQUIRE(published() == 1);

            aircraft[0xDEF456] = {.icao = 0xDEF456, .latitude = 39, .longitude = -121,
                                  .hasPosition = true, .lastPositionTimestamp = 1100};
            dirty = true;
            REQUIRE(adsb->publishMapTargets(1249, 100249) == Result::SUCCESS);
            REQUIRE(published() == 1);
            REQUIRE(dirty);
            REQUIRE(adsb->publishMapTargets(1250, 100250) == Result::SUCCESS);
            REQUIRE(published() == 2);
            REQUIRE_FALSE(dirty);

            REQUIRE(module->destroy() == Result::SUCCESS);
            REQUIRE_FALSE(environment->has("geo/C/receiver"));
        }
    }
}

TEST_CASE("ADS-B - Slot Validation",
          "[modules][adsb][validation]") {
    const auto implementations = Registry::ListAvailableModules("adsb");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(impl.device, DataType::CF32, {8192}) == Result::SUCCESS);

            for (const auto* slot : {"", "E", "a"}) {
                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("adsb", impl.device, impl.runtime,
                                              impl.provider, module) == Result::SUCCESS);
                Modules::Adsb config;
                config.slot = slot;
                REQUIRE(module->create("test", config, AdsbInput(input)) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            }
        }
    }
}
