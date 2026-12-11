#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "jetstream/constants.hh"
#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/module_context.hh"
#include "jetstream/runtime_context_native_cpu.hh"
#include "jetstream/domains/dsp/ais/module.hh"

#include "module_impl.hh"
#include "flowgraph_fixture.hh"

using namespace Jetstream;

namespace {

constexpr F64 kSymbolRate = 9600.0;

struct AisImplAccess : Modules::AisImpl {
    static auto inputMember() { return &AisImplAccess::input; }
    static auto shipMapMember() { return &AisImplAccess::shipMap; }
    static auto shipTableMember() { return &AisImplAccess::shipTable; }
    static auto shipTableDirtyMember() { return &AisImplAccess::shipTableDirty; }
    static auto mapTargetsDirtyMember() { return &AisImplAccess::mapTargetsDirty; }
};

TensorMap AisInput(const Tensor& input) {
    TensorMap inputs;
    inputs["signal"].requested("test", "signal");
    inputs["signal"].tensor = input;
    return inputs;
}

void RequireAisValidationError(const Registry::ModuleRegistration& impl, const Tensor& input) {
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("ais", impl.device, impl.runtime, impl.provider, module) ==
            Result::SUCCESS);

    Result result = Result::SUCCESS;
    REQUIRE_NOTHROW(result = module->create("test", Modules::Ais{}, AisInput(input)));
    REQUIRE(result == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());

    const auto* ais = module->getImpl<Modules::AisImpl>();
    REQUIRE(ais != nullptr);
    REQUIRE((ais->*AisImplAccess::inputMember()).empty());
    REQUIRE((ais->*AisImplAccess::shipMapMember()).empty());
    REQUIRE((ais->*AisImplAccess::shipTableMember()).get().empty());
    Parser::Map table;
    REQUIRE(module->readout("shipTable", table) == Result::ERROR);
}

Parser::Map ShipTable(const std::shared_ptr<Module>& module) {
    Parser::Map table;
    REQUIRE(module->readout("shipTable", table) == Result::SUCCESS);
    return table;
}

std::vector<std::vector<std::string>> ShipRows(const std::shared_ptr<Module>& module) {
    return Parser::Get<std::vector<std::vector<std::string>>>(ShipTable(module), "rows");
}

struct MessageBits {
    std::vector<U8> bits;

    void push(const U64 value, const U32 width) {
        for (I32 bit = static_cast<I32>(width) - 1; bit >= 0; --bit) {
            bits.push_back(static_cast<U8>((value >> bit) & 1));
        }
    }

    void pushSigned(const I64 value, const U32 width) {
        push(static_cast<U64>(value) & ((U64{1} << width) - 1), width);
    }

    void pushText(const std::string& text, const U32 characters) {
        for (U32 i = 0; i < characters; ++i) {
            const char c = i < text.size() ? text[i] : '@';
            push(static_cast<U64>(c >= 64 ? c - 64 : c), 6);
        }
    }

    void pushPosition(const F64 latitude, const F64 longitude) {
        pushSigned(std::lround(longitude * 600000.0), 28);
        pushSigned(std::lround(latitude * 600000.0), 27);
    }
};

std::vector<U8> PositionReport(const U32 mmsi, const F64 latitude, const F64 longitude,
                               const F64 sog, const F64 cog, const U32 heading) {
    MessageBits message;
    message.push(1, 6);
    message.push(0, 2);
    message.push(mmsi, 30);
    message.push(0, 4);
    message.push(0x80, 8);
    message.push(static_cast<U64>(std::lround(sog * 10.0)), 10);
    message.push(1, 1);
    message.pushPosition(latitude, longitude);
    message.push(static_cast<U64>(std::lround(cog * 10.0)), 12);
    message.push(heading, 9);
    message.push(0, 6 + 2 + 3 + 1 + 19);
    return message.bits;
}

std::vector<U8> StaticReport(const U32 mmsi, const std::string& name) {
    MessageBits message;
    message.push(5, 6);
    message.push(0, 2);
    message.push(mmsi, 30);
    message.push(0, 2 + 30);
    message.pushText("CALL", 7);
    message.pushText(name, 20);
    message.push(70, 8);
    message.push(0, 9 + 9 + 6 + 6 + 4 + 4 + 5 + 5 + 6 + 8);
    message.pushText("OAKLAND", 20);
    message.push(0, 2);
    return message.bits;
}

std::vector<U8> ClassBReport(const U32 mmsi, const F64 latitude, const F64 longitude,
                             const F64 sog, const F64 cog) {
    MessageBits message;
    message.push(18, 6);
    message.push(0, 2);
    message.push(mmsi, 30);
    message.push(0, 8);
    message.push(static_cast<U64>(std::lround(sog * 10.0)), 10);
    message.push(1, 1);
    message.pushPosition(latitude, longitude);
    message.push(static_cast<U64>(std::lround(cog * 10.0)), 12);
    message.push(511, 9);
    message.push(0, 6 + 2 + 8 + 19);
    return message.bits;
}

std::vector<U8> ClassBName(const U32 mmsi, const std::string& name) {
    MessageBits message;
    message.push(24, 6);
    message.push(0, 2);
    message.push(mmsi, 30);
    message.push(0, 2);
    message.pushText(name, 20);
    return message.bits;
}

std::vector<U8> FrameBits(const std::vector<U8>& message, const bool corrupt = false) {
    std::vector<U8> bytes(message.size() / 8, 0);
    for (U64 i = 0; i < message.size(); ++i) {
        bytes[i / 8] |= static_cast<U8>(message[i] << (7 - i % 8));
    }
    U16 crc = 0xFFFF;
    for (const U8 byte : bytes) {
        crc ^= byte;
        for (U32 bit = 0; bit < 8; ++bit) {
            crc = (crc & 1) ? static_cast<U16>((crc >> 1) ^ 0x8408) : static_cast<U16>(crc >> 1);
        }
    }
    crc ^= 0xFFFF;
    bytes.push_back(static_cast<U8>(crc & 0xFF));
    bytes.push_back(static_cast<U8>(crc >> 8));
    if (corrupt) {
        bytes[3] ^= 0x10;
    }

    const std::vector<U8> flag = {0, 1, 1, 1, 1, 1, 1, 0};
    std::vector<U8> raw;
    for (U32 i = 0; i < 24; ++i) {
        raw.push_back(static_cast<U8>(i % 2));
    }
    raw.insert(raw.end(), flag.begin(), flag.end());
    U32 ones = 0;
    for (const U8 byte : bytes) {
        for (U32 bit = 0; bit < 8; ++bit) {
            const U8 value = (byte >> bit) & 1;
            raw.push_back(value);
            ones = value ? ones + 1 : 0;
            if (ones == 5) {
                raw.push_back(0);
                ones = 0;
            }
        }
    }
    raw.insert(raw.end(), flag.begin(), flag.end());
    raw.insert(raw.end(), 8, 0);
    return raw;
}

std::vector<F32> Modulate(const std::vector<std::vector<U8>>& frames, const F32 sampleRate) {
    std::vector<U8> symbols(16, 0);
    for (const auto& frame : frames) {
        symbols.insert(symbols.end(), frame.begin(), frame.end());
        symbols.insert(symbols.end(), 16, 1);
    }

    std::vector<F32> levels;
    bool level = false;
    for (const U8 bit : symbols) {
        if (!bit) {
            level = !level;
        }
        levels.push_back(level ? 1.0f : -1.0f);
    }

    const U64 count = static_cast<U64>(static_cast<F64>(levels.size()) * sampleRate / kSymbolRate);
    std::vector<F32> samples(count);
    for (U64 n = 0; n < count; ++n) {
        samples[n] = levels[static_cast<U64>(static_cast<F64>(n) * kSymbolRate / sampleRate)];
    }
    return samples;
}

std::vector<F32> ShapedModulate(const std::vector<U8>& frame, const F32 sampleRate,
                               const F64 bt, const F64 offset) {
    std::vector<U8> symbols(16, 0);
    symbols.insert(symbols.end(), frame.begin(), frame.end());
    symbols.insert(symbols.end(), 16, 1);

    std::vector<F64> levels;
    F64 level = 1.0;
    for (const U8 bit : symbols) {
        if (!bit) {
            level = -level;
        }
        levels.push_back(level);
    }

    const F64 spread = std::sqrt(2.0 * std::log(2.0)) / (2.0 * JST_PI * bt);
    const U64 count = static_cast<U64>(static_cast<F64>(levels.size()) * sampleRate / kSymbolRate);
    std::vector<F32> samples(count);
    for (U64 n = 0; n < count; ++n) {
        const F64 t = static_cast<F64>(n) * kSymbolRate / sampleRate + offset;
        F64 value = 0.0;
        for (I64 k = static_cast<I64>(t) - 3; k <= static_cast<I64>(t) + 3; ++k) {
            if (k < 0 || k >= static_cast<I64>(levels.size())) {
                continue;
            }
            const F64 kd = static_cast<F64>(k);
            value += levels[static_cast<U64>(k)] *
                     0.5 * (std::erf((t - kd) / spread) - std::erf((t - kd - 1.0) / spread));
        }
        samples[n] = static_cast<F32>(value);
    }
    return samples;
}

Tensor ChannelInput(const std::vector<std::vector<F32>>& channels, const F32 sampleRate) {
    U64 size = 0;
    for (const auto& channel : channels) {
        size = std::max<U64>(size, channel.size());
    }

    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::F32, {channels.size(), size}) == Result::SUCCESS);
    for (U64 c = 0; c < channels.size(); ++c) {
        for (U64 n = 0; n < size; ++n) {
            input.at<F32>(c, n) = n < channels[c].size() ? channels[c][n] : -1.0f;
        }
    }
    REQUIRE(input.setAttribute("channelAxis", Index{0}) == Result::SUCCESS);
    REQUIRE(input.setAttribute("sampleAxis", Index{1}) == Result::SUCCESS);
    REQUIRE(input.setAttribute("sampleRate", sampleRate) == Result::SUCCESS);
    return input;
}

void Compute(const Registry::ModuleRegistration& impl, std::shared_ptr<Module>& module, const Tensor& input) {
    REQUIRE(Registry::BuildModule("ais", impl.device, impl.runtime, impl.provider, module) ==
            Result::SUCCESS);
    REQUIRE(module->create("test", Modules::Ais{}, AisInput(input)) == Result::SUCCESS);
    auto runtime = std::dynamic_pointer_cast<NativeCpuRuntimeContext>(module->context()->runtime());
    REQUIRE(runtime != nullptr);
    REQUIRE(runtime->computeSubmit() == Result::SUCCESS);
}

}  // namespace

TEST_CASE("AIS - Silence Input",
          "[modules][ais][silence]") {
    auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ais", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::Ais{});

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::F32, {4096}) == Result::SUCCESS);
            ctx.setInput("signal", input);
            REQUIRE(ctx.run() == Result::SUCCESS);
        }
    }
}

TEST_CASE("AIS - Random Noise Input",
          "[modules][ais][noise]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ais", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::Ais{});

            constexpr U64 bufferSize = 65536;
            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::F32, {bufferSize}) == Result::SUCCESS);
            for (U64 i = 0; i < bufferSize; ++i) {
                input.at<F32>(i) = static_cast<F32>(i % 7) * 0.1f - 0.3f +
                                   static_cast<F32>(i % 11) * 0.01f;
            }
            REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);

            ctx.setInput("signal", input);
            REQUIRE(ctx.run() == Result::SUCCESS);
        }
    }
}

TEST_CASE("AIS - Decodes Both Channels",
          "[modules][ais][decode]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    constexpr F32 sampleRate = 50e3f;
    const auto channelA = Modulate({
        FrameBits(PositionReport(366123456, 37.8, -122.4, 12.3, 90.0, 91)),
        FrameBits(StaticReport(366123456, "PACIFIC TRADER")),
    }, sampleRate);
    const auto channelB = Modulate({
        FrameBits(ClassBReport(338000001, 37.7, -122.5, 8.5, 180.0)),
        FrameBits(ClassBName(338000001, "SEA LION")),
    }, sampleRate);

    const auto input = ChannelInput({channelA, channelB}, sampleRate);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            std::shared_ptr<Module> module;
            Compute(impl, module, input);

            const auto table = ShipTable(module);
            REQUIRE(Parser::Get<std::vector<std::string>>(table, "columns") ==
                    std::vector<std::string>{"MMSI", "Name", "Speed (kt)", "Hdg", "Lat", "Lon"});
            REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(table, "rows") ==
                    std::vector<std::vector<std::string>>{
                        {"338000001", "SEA LION", "8.5", "180", "37.7000", "-122.5000"},
                        {"366123456", "PACIFIC TRADER", "12.3", "91", "37.8000", "-122.4000"},
                    });
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("AIS - Decodes Smoothed Bits At The Minimum Rate",
          "[modules][ais][decode]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    constexpr F32 sampleRate = 38.4e3f;
    const auto frame = FrameBits(PositionReport(366123456, 37.8, -122.4, 12.3, 90.0, 91));

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (U32 step = 0; step < 64; ++step) {
                const auto input = ChannelInput({ShapedModulate(frame, sampleRate, 0.25, step / 64.0)},
                                                sampleRate);
                std::shared_ptr<Module> module;
                Compute(impl, module, input);

                CAPTURE(step);
                REQUIRE(ShipRows(module).size() == 1);
                REQUIRE(module->destroy() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("AIS - Drops Frames With A Bad CRC",
          "[modules][ais][decode]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    constexpr F32 sampleRate = 48e3f;
    const auto input = ChannelInput({Modulate({
        FrameBits(PositionReport(366123456, 37.8, -122.4, 12.3, 90.0, 91), true),
    }, sampleRate)}, sampleRate);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            std::shared_ptr<Module> module;
            Compute(impl, module, input);

            REQUIRE(ShipRows(module).empty());
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("AIS - Invalid Input DType",
          "[modules][ais][validation]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(impl.device, DataType::CF32, {4096}) == Result::SUCCESS);
            RequireAisValidationError(impl, input);
        }
    }
}

TEST_CASE("AIS - Malformed Metadata",
          "[modules][ais][validation][metadata]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(impl.device, DataType::F32, {4096}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleRate", F64{48e3}) == Result::SUCCESS);
            RequireAisValidationError(impl, input);
        }
    }
}

TEST_CASE("AIS - Metadata Validation Preserves Live State",
          "[modules][ais][validation][metadata][rollback]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(impl.device, DataType::F32, {4096}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("sampleRate", F32{48e3f}) == Result::SUCCESS);

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("ais", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", Modules::Ais{}, AisInput(input)) == Result::SUCCESS);

            auto* ais = module->getImpl<Modules::AisImpl>();
            REQUIRE(ais != nullptr);
            const Tensor& activeInput = ais->*AisImplAccess::inputMember();
            const Index inputId = activeInput.id();
            REQUIRE(module->outputs().empty());
            const auto emptyTable = ShipTable(module);
            REQUIRE(Parser::Get<std::vector<std::string>>(emptyTable, "columns") ==
                    std::vector<std::string>{"MMSI", "Name", "Speed (kt)", "Hdg", "Lat", "Lon"});
            REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(emptyTable, "rows").empty());
            auto& ships = ais->*AisImplAccess::shipMapMember();
            auto& tableDirty = ais->*AisImplAccess::shipTableDirtyMember();
            ships[366123456] = {
                .mmsi = 366123456, .name = "PACIFIC TRADER", .latitude = 37.8, .longitude = -122.4,
                .hasName = true, .hasPosition = true,
            };
            tableDirty = true;
            ais->updateShipTable();
            const auto table = ShipTable(module);
            REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(table, "rows") ==
                    std::vector<std::vector<std::string>>{
                        {"366123456", "PACIFIC TRADER", "-", "-", "37.8000", "-122.4000"}});
            REQUIRE_FALSE(tableDirty);
            ais->updateShipTable();
            REQUIRE(ShipTable(module) == table);

            REQUIRE(input.setAttribute("sampleRate", F64{48e3}) == Result::SUCCESS);
            REQUIRE(ais->validate() == Result::ERROR);
            REQUIRE(module->state() == Module::State::CREATED);
            REQUIRE(activeInput.id() == inputId);
            REQUIRE(ships.size() == 1);
            REQUIRE(ships.at(366123456).name == "PACIFIC TRADER");
            REQUIRE(ships.at(366123456).hasPosition);
            REQUIRE(ShipTable(module) == table);

            REQUIRE(input.setAttribute("sampleRate", F32{30e3f}) == Result::SUCCESS);
            REQUIRE(ais->validate() == Result::ERROR);
            REQUIRE(std::any_cast<F32>(activeInput.attribute("sampleRate")) == 30e3f);
            REQUIRE(ShipTable(module) == table);
            ships.clear();
            tableDirty = true;
            ais->updateShipTable();
            REQUIRE(ShipTable(module) == emptyTable);

            REQUIRE(input.setAttribute("sampleRate", F32{48e3f}) == Result::SUCCESS);
            REQUIRE(ais->validate() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("AIS - Signal Axis Validation",
          "[modules][ais][validation][layout]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            SECTION("multi-axis sample role is required") {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::F32, {2, 4096}) == Result::SUCCESS);
                RequireAisValidationError(impl, input);
            }

            SECTION("sample role type must be exact") {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::F32, {4096}) == Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleAxis", I64{0}) == Result::SUCCESS);
                RequireAisValidationError(impl, input);
            }

            SECTION("roles must be distinct") {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::F32, {4096}) == Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleAxis", Index{0}) == Result::SUCCESS);
                REQUIRE(input.setAttribute("batchAxis", Index{0}) == Result::SUCCESS);
                RequireAisValidationError(impl, input);
            }
        }
    }
}

TEST_CASE("AIS - Ordered Batch Layouts",
          "[modules][ais][layout][batch]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    constexpr F32 sampleRate = 48e3f;
    auto samples = Modulate({
        FrameBits(PositionReport(366123456, 37.8, -122.4, 12.3, 90.0, 91)),
    }, sampleRate);
    samples.resize(samples.size() + samples.size() % 2, -1.0f);
    const U64 half = samples.size() / 2;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (const bool sampleFirst : {false, true}) {
                Tensor input;
                const Shape shape = sampleFirst ? Shape{half, 2} : Shape{2, half};
                REQUIRE(input.create(DeviceType::CPU, DataType::F32, shape) == Result::SUCCESS);
                for (U64 batch = 0; batch < 2; ++batch) {
                    for (U64 sample = 0; sample < half; ++sample) {
                        const F32 value = samples[batch * half + sample];
                        if (sampleFirst) {
                            input.at<F32>(sample, batch) = value;
                        } else {
                            input.at<F32>(batch, sample) = value;
                        }
                    }
                }
                REQUIRE(input.setAttribute("sampleAxis", static_cast<Index>(sampleFirst ? 0 : 1)) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("batchAxis", static_cast<Index>(sampleFirst ? 1 : 0)) ==
                        Result::SUCCESS);
                REQUIRE(input.setAttribute("sampleRate", sampleRate) == Result::SUCCESS);

                std::shared_ptr<Module> module;
                Compute(impl, module, input);

                CAPTURE(sampleFirst);
                REQUIRE(ShipRows(module).size() == 1);
                REQUIRE(module->destroy() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("AIS - Offset Input Views",
          "[modules][ais][layout][offset]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    constexpr F32 sampleRate = 48e3f;
    const auto samples = Modulate({
        FrameBits(PositionReport(366123456, 37.8, -122.4, 12.3, 90.0, 91)),
    }, sampleRate);

    Tensor storage;
    REQUIRE(storage.create(DeviceType::CPU, DataType::F32, {2, samples.size()}) == Result::SUCCESS);
    for (U64 sample = 0; sample < samples.size(); ++sample) {
        storage.at<F32>(0, sample) = -1.0f;
        storage.at<F32>(1, sample) = samples[sample];
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input = storage.clone();
            REQUIRE(input.slice({Token(1), Token()}) == Result::SUCCESS);
            REQUIRE(input.offset() != 0);
            REQUIRE(input.rank() == 1);
            REQUIRE(input.setAttribute("sampleRate", sampleRate) == Result::SUCCESS);

            std::shared_ptr<Module> module;
            Compute(impl, module, input);

            REQUIRE(ShipRows(module).size() == 1);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("AIS - Sample Rate Validation",
          "[modules][ais][validation]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(impl.device, DataType::F32, {4096}) == Result::SUCCESS);

            const auto create = [&](const std::optional<F32> sampleRate) {
                if (sampleRate) {
                    REQUIRE(input.setAttribute("sampleRate", *sampleRate) == Result::SUCCESS);
                }
                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("ais", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                const auto result = module->create("test", Modules::Ais{}, AisInput(input));
                (void)module->destroy();
                return result;
            };

            REQUIRE(create(std::nullopt) == Result::SUCCESS);
            REQUIRE(create(38.4e3f) == Result::SUCCESS);
            REQUIRE(create(288e3f) == Result::SUCCESS);
            REQUIRE(create(30e3f) == Result::ERROR);
            REQUIRE(create(25e6f) == Result::ERROR);
            REQUIRE(create(std::nanf("")) == Result::ERROR);
            REQUIRE(create(std::numeric_limits<F32>::infinity()) == Result::ERROR);
        }
    }
}

TEST_CASE("AIS - Map Targets",
          "[modules][ais][environment]") {
    using ShipInfo = Modules::AisImpl::ShipInfo;

    std::map<U32, ShipInfo> ships;
    ships[366123456] = {
        .mmsi = 366123456, .name = "PACIFIC TRADER", .speed = 12.5f, .heading = 262,
        .latitude = 37.8, .longitude = -122.4,
        .hasName = true, .hasSpeed = true, .hasHeading = true, .hasPosition = true,
        .lastPositionTimestamp = 9000,
        .track = {{37.81, -122.39}, {37.8, -122.4}},
    };
    ships[1000] = {.mmsi = 1000, .latitude = -10, .longitude = 20,
                   .hasPosition = true, .lastPositionTimestamp = 12000};
    ships[338000001] = {.mmsi = 338000001, .name = "NOPOS", .hasName = true};

    const auto source = Modules::AisImpl::MapTargets(ships, 10000, 500000);
    REQUIRE(Parser::Get<std::string>(source, "kind") == "targets");
    REQUIRE(Parser::Get<std::string>(source, "style") == "ais");
    REQUIRE(Parser::Get<std::string>(source, "category") == "ship");

    const auto& targets = std::any_cast<const Parser::Sequence&>(source.at("targets"));
    REQUIRE(targets.size() == 2);

    const auto& quiet = std::any_cast<const Parser::Map&>(targets[0]);
    REQUIRE(std::any_cast<std::string>(quiet.at("id")) == "000001000");
    REQUIRE(std::any_cast<std::string>(quiet.at("label")).empty());
    REQUIRE(std::any_cast<U64>(quiet.at("updated")) == 500000);
    REQUIRE_FALSE(quiet.contains("heading"));
    REQUIRE_FALSE(quiet.contains("speed"));

    const auto& full = std::any_cast<const Parser::Map&>(targets[1]);
    REQUIRE(std::any_cast<std::string>(full.at("id")) == "366123456");
    REQUIRE(std::any_cast<std::string>(full.at("label")) == "PACIFIC TRADER");
    REQUIRE(std::any_cast<F64>(full.at("latitude")) == 37.8);
    REQUIRE(std::any_cast<F64>(full.at("longitude")) == -122.4);
    REQUIRE(std::any_cast<F64>(full.at("heading")) == 262.0);
    REQUIRE(std::any_cast<F64>(full.at("speed")) == 12.5);
    REQUIRE(std::any_cast<U64>(full.at("updated")) == 499000);
    REQUIRE(std::any_cast<const Parser::Sequence&>(full.at("track")).size() == 2);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "AIS - Map Publishing",
                 "[modules][ais][environment]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    const std::shared_ptr<Flowgraph::Environment> environment(
        std::shared_ptr<void>{}, &flowgraph->environment());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            REQUIRE(environment->clearAll() == Result::SUCCESS);

            Tensor input;
            REQUIRE(input.create(impl.device, DataType::F32, {4096}) == Result::SUCCESS);

            Modules::Ais config;
            config.slot = "C";

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("ais", impl.device, impl.runtime, impl.provider,
                                          module, environment) == Result::SUCCESS);
            REQUIRE(module->create("receiver", config, AisInput(input)) == Result::SUCCESS);

            auto* ais = module->getImpl<Modules::AisImpl>();
            REQUIRE(ais != nullptr);
            REQUIRE(ais->getMapKey() == "geo/C/receiver");

            auto& ships = ais->*AisImplAccess::shipMapMember();
            auto& dirty = ais->*AisImplAccess::mapTargetsDirtyMember();

            REQUIRE(ais->publishMapTargets(1000, 100000) == Result::SUCCESS);
            REQUIRE_FALSE(environment->has("geo/C/receiver"));

            ships[366123456] = {.mmsi = 366123456, .latitude = 37.8, .longitude = -122.4,
                                .hasPosition = true, .lastPositionTimestamp = 1000};
            dirty = true;
            REQUIRE(ais->publishMapTargets(1000, 100000) == Result::SUCCESS);
            REQUIRE(environment->has("geo/C/receiver"));
            REQUIRE_FALSE(dirty);

            ships[338000001] = {.mmsi = 338000001, .latitude = 37.7, .longitude = -122.5,
                                .hasPosition = true, .lastPositionTimestamp = 1100};
            dirty = true;
            REQUIRE(ais->publishMapTargets(1249, 100249) == Result::SUCCESS);
            REQUIRE(dirty);
            REQUIRE(ais->publishMapTargets(1250, 100250) == Result::SUCCESS);
            REQUIRE_FALSE(dirty);

            Parser::Map value;
            REQUIRE(environment->get("geo/C/receiver", value) == Result::SUCCESS);
            REQUIRE(std::any_cast<const Parser::Sequence&>(value.at("targets")).size() == 2);

            REQUIRE(module->destroy() == Result::SUCCESS);
            REQUIRE_FALSE(environment->has("geo/C/receiver"));
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "AIS - Publishes Decoded Ships",
                 "[modules][ais][environment]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    const std::shared_ptr<Flowgraph::Environment> environment(
        std::shared_ptr<void>{}, &flowgraph->environment());

    constexpr F32 sampleRate = 48e3f;
    const auto input = ChannelInput({Modulate({
        FrameBits(PositionReport(366123456, 37.8, -122.4, 12.3, 90.0, 91)),
    }, sampleRate)}, sampleRate);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            REQUIRE(environment->clearAll() == Result::SUCCESS);

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("ais", impl.device, impl.runtime, impl.provider,
                                          module, environment) == Result::SUCCESS);
            REQUIRE(module->create("receiver", Modules::Ais{}, AisInput(input)) == Result::SUCCESS);
            auto runtime = std::dynamic_pointer_cast<NativeCpuRuntimeContext>(module->context()->runtime());
            REQUIRE(runtime != nullptr);
            REQUIRE(runtime->computeSubmit() == Result::SUCCESS);

            Parser::Map value;
            REQUIRE(environment->get("geo/A/receiver", value) == Result::SUCCESS);
            const auto& targets = std::any_cast<const Parser::Sequence&>(value.at("targets"));
            REQUIRE(targets.size() == 1);
            const auto& target = std::any_cast<const Parser::Map&>(targets[0]);
            REQUIRE(std::any_cast<std::string>(target.at("id")) == "366123456");
            REQUIRE(std::abs(std::any_cast<F64>(target.at("latitude")) - 37.8) < 1e-4);
            REQUIRE(std::abs(std::any_cast<F64>(target.at("longitude")) + 122.4) < 1e-4);

            REQUIRE(module->destroy() == Result::SUCCESS);
            REQUIRE_FALSE(environment->has("geo/A/receiver"));
        }
    }
}

TEST_CASE("AIS - Slot Validation",
          "[modules][ais][validation]") {
    const auto implementations = Registry::ListAvailableModules("ais");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(impl.device, DataType::F32, {4096}) == Result::SUCCESS);

            for (const auto* slot : {"", "E", "a"}) {
                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("ais", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                Modules::Ais config;
                config.slot = slot;
                REQUIRE(module->create("test", config, AisInput(input)) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            }
        }
    }
}
