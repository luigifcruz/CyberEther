#include <catch2/catch_test_macros.hpp>

#include <any>
#include <array>
#include <charconv>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/dab_multiplex/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kFibBytes = 30;
constexpr U64 kFibCrcBytes = 32;
constexpr U64 kFicBlockBytes = 96;
constexpr U64 kFibsPerBlock = 3;
constexpr const char* kCapturedFicBlock =
    "02bee071346db4ce605bab81babdab95d620bd5f1dc70d37185bcc0feb05daffce94697f458eb2cf"
    "1f741adbb05afaa814af2ee073a4f5d448670bdb343b6b56096c9efa7fbb4760362a471b57131100"
    "846139561bd37228569fb24b7e4d4b4f";
constexpr U64 kEnsembleId = 0xCE15;
constexpr U64 kMscRows = 2;
constexpr U64 kMscColumns = 8;

using Bytes = std::vector<U8>;

Bytes Fig(const U8 type, const Bytes& data) {
    Bytes fig = {static_cast<U8>((type << 5) | data.size())};
    fig.insert(fig.end(), data.begin(), data.end());
    return fig;
}

Bytes Label(const U8 header, const U64 identifier, const std::string& text) {
    Bytes data = {header, static_cast<U8>(identifier >> 8), static_cast<U8>(identifier)};
    for (U64 index = 0; index < 16; ++index) {
        data.push_back(index < text.size() ? static_cast<U8>(text[index]) : static_cast<U8>(' '));
    }
    data.push_back(0xFF);
    data.push_back(0x00);
    return Fig(1, data);
}

Bytes Component(const U64 service, const U8 first, const U8 subchannel) {
    return {static_cast<U8>(service >> 8), static_cast<U8>(service), 0x01, first,
            static_cast<U8>((subchannel << 2) | 0x02)};
}

std::array<U8, kFicBlockBytes> EnergyDispersal() {
    std::array<U8, kFicBlockBytes> sequence = {};
    U16 state = 0x01FF;
    for (U8& value : sequence) {
        for (U64 bit = 0; bit < 8; ++bit) {
            const U16 feedback = ((state >> 8) ^ (state >> 4)) & 1u;
            value = static_cast<U8>((value << 1) | feedback);
            state = static_cast<U16>(((state << 1) | feedback) & 0x01FF);
        }
    }
    return sequence;
}

U16 FibCrc(const Bytes& fib) {
    U16 crc = 0xFFFF;
    for (const U8 value : fib) {
        for (U64 bit = 0; bit < 8; ++bit) {
            const bool feedback = ((crc >> 15) ^ ((value >> (7 - bit)) & 1u)) != 0;
            crc = static_cast<U16>(crc << 1);
            if (feedback) {
                crc ^= 0x1021;
            }
        }
    }
    return static_cast<U16>(~crc);
}

Bytes HexBytes(const std::string& hex) {
    Bytes bytes;
    for (U64 index = 0; index + 1 < hex.size(); index += 2) {
        U8 value = 0;
        std::from_chars(hex.data() + index, hex.data() + index + 2, value, 16);
        bytes.push_back(value);
    }
    return bytes;
}

std::vector<Bytes> PackFibs(const std::vector<Bytes>& figs) {
    std::vector<Bytes> packed;
    Bytes current;
    for (const Bytes& fig : figs) {
        if (current.size() + fig.size() > kFibBytes) {
            current.resize(kFibBytes, 0xFF);
            packed.push_back(current);
            current.clear();
        }
        current.insert(current.end(), fig.begin(), fig.end());
    }
    current.resize(kFibBytes, 0xFF);
    packed.push_back(current);
    return packed;
}

std::vector<Bytes> EnsembleFibs(const U64 ensembleId) {
    Bytes subchannels = {0x01};
    for (const U8 value : {U8{0x04}, U8{0x00}, U8{0x08}}) {
        subchannels.push_back(value);
    }
    for (const U8 value : {U8{0x08}, U8{42}, U8{0x88}, U8{36}}) {
        subchannels.push_back(value);
    }
    for (const U8 value : {U8{0x0C}, U8{78}, U8{0x90}, U8{54}}) {
        subchannels.push_back(value);
    }
    for (const U8 value : {U8{0x10}, U8{0x10}, U8{0x48}}) {
        subchannels.push_back(value);
    }

    Bytes components = {0x02};
    for (const Bytes& entry : {Component(0xC221, 0x00, 1), Component(0xC222, 0x3F, 2), Component(0xC223, 0x3F, 3),
                               Component(0xC224, 0x40, 4), Component(0xC225, 0x3F, 9)}) {
        components.insert(components.end(), entry.begin(), entry.end());
    }

    return PackFibs({
        Fig(0, {0x00, static_cast<U8>(ensembleId >> 8), static_cast<U8>(ensembleId), 0x00, 0x00}),
        Fig(0, subchannels),
        Fig(0, {0x81, 0x04, 0x00, 0x80 | 0x0C, 0x30}),
        Fig(0, components),
        Label(0x00, ensembleId, "BBC National"),
        Label(0x01, 0xC221, "Radio One"),
        Label(0x09, 0xC221, "Elsewhere"),
        Label(0x01, 0xC222, "Radio Two"),
        Label(0x01, 0xC223, "Radio Three"),
    });
}

struct MultiplexRun {
    Tensor fic;
    Tensor msc;
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;

    MultiplexRun(const Registry::ModuleRegistration& impl, const U64 blocks) {
        REQUIRE(fic.create(DeviceType::CPU, DataType::U8, {blocks, kFicBlockBytes}) == Result::SUCCESS);
        REQUIRE(msc.create(DeviceType::CPU, DataType::F32, {kMscRows, kMscColumns}) == Result::SUCCESS);
        for (U64 index = 0; index < msc.size(); ++index) {
            msc.data<F32>()[index] = static_cast<F32>(index) - 3.5f;
        }

        TensorMap inputs;
        for (const auto& [key, tensor] : {std::pair<std::string, Tensor*>{"fic", &fic}, {"msc", &msc}}) {
            inputs[key].requested("test", key);
            inputs[key].tensor = *tensor;
        }
        REQUIRE(Registry::BuildModule("dab_multiplex", impl.device, impl.runtime, impl.provider, module) ==
                Result::SUCCESS);
        REQUIRE(module->create("test", Modules::DabMultiplex{}, inputs) == Result::SUCCESS);
        runtime = std::make_unique<Runtime>("test", impl.device, impl.runtime);
        REQUIRE(runtime->create({{"test", module}}) == Result::SUCCESS);
    }

    void run(const std::vector<Bytes>& rows, const std::vector<U8>& flags) {
        const auto dispersal = EnergyDispersal();
        for (U64 row = 0; row < fic.shape(0) * kFibsPerBlock; ++row) {
            Bytes fib = (row < rows.size()) ? rows[row] : Bytes(kFibBytes, 0xFF);
            U16 crc = FibCrc(fib);
            if (row >= flags.size() || flags[row] == 0) {
                crc ^= 0x0001;
            }
            fib.push_back(static_cast<U8>(crc >> 8));
            fib.push_back(static_cast<U8>(crc));
            for (U64 index = 0; index < kFibCrcBytes; ++index) {
                const U64 position = (row % kFibsPerBlock) * kFibCrcBytes + index;
                fic.at<U8>(row / kFibsPerBlock, position) = fib[index] ^ dispersal[position];
            }
        }
        compute();
    }

    void runBlocks(const std::vector<Bytes>& blocks) {
        for (U64 row = 0; row < fic.shape(0); ++row) {
            for (U64 index = 0; index < kFicBlockBytes; ++index) {
                fic.at<U8>(row, index) = blocks[row][index];
            }
        }
        compute();
    }

    void compute() {
        std::unordered_set<std::string> skippedModules;
        std::unordered_set<std::string> stalledModules;
        std::unordered_set<std::string> failedModules;
        REQUIRE(runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
        REQUIRE(failedModules.empty());
    }

    Parser::Map ensemble() const {
        return std::any_cast<Parser::Map>(module->outputs().at("multiplex").tensor.attribute("ensemble"));
    }
};

Parser::Map ServiceAt(const Parser::Map& ensemble, const U64 index) {
    const auto services = std::any_cast<Parser::Sequence>(ensemble.at("services"));
    return std::any_cast<Parser::Map>(services.at(index));
}

}  // namespace

TEST_CASE("DabMultiplex - FIGs build the audio services of the ensemble", "[modules][dab_multiplex][figs]") {
    for (const auto& impl : Registry::ListAvailableModules("dab_multiplex")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            std::vector<Bytes> rows = EnsembleFibs(kEnsembleId);
            Bytes corrupted = Label(0x01, 0xC222, "Corrupted");
            corrupted.resize(kFibBytes, 0xFF);
            rows.push_back(corrupted);
            std::vector<U8> flags(rows.size(), 1);
            flags.back() = 0;

            MultiplexRun run(impl, 4);
            run.run(rows, flags);

            const Parser::Map ensemble = run.ensemble();
            REQUIRE(Parser::Get<U64>(ensemble, "id") == kEnsembleId);
            REQUIRE(Parser::Get<std::string>(ensemble, "label") == "BBC National");
            REQUIRE(std::any_cast<Parser::Sequence>(ensemble.at("services")).size() == 3);

            const Parser::Map uep = ServiceAt(ensemble, 0);
            REQUIRE(Parser::Get<U64>(uep, "serviceId") == 0xC221);
            REQUIRE(Parser::Get<std::string>(uep, "label") == "Radio One");
            REQUIRE(Parser::Get<std::string>(uep, "audio") == "DAB");
            REQUIRE(Parser::Get<U64>(uep, "subchannel") == 1);
            REQUIRE(Parser::Get<U64>(uep, "bitrate") == 48);
            REQUIRE(Parser::Get<U64>(uep, "startCu") == 0);
            REQUIRE(Parser::Get<U64>(uep, "sizeCu") == 42);
            REQUIRE(Parser::Get<std::string>(uep, "protection") == "UEP 2");
            REQUIRE(Parser::Get<std::vector<U64>>(uep, "puncturingBlocks") == std::vector<U64>{3, 4, 26, 3});
            REQUIRE(Parser::Get<std::vector<U64>>(uep, "puncturingVectors") == std::vector<U64>{24, 14, 8, 15});

            const Parser::Map eepA = ServiceAt(ensemble, 1);
            REQUIRE(Parser::Get<std::string>(eepA, "label") == "Radio Two");
            REQUIRE(Parser::Get<std::string>(eepA, "audio") == "DAB+");
            REQUIRE(Parser::Get<U64>(eepA, "bitrate") == 48);
            REQUIRE(Parser::Get<U64>(eepA, "startCu") == 42);
            REQUIRE(Parser::Get<std::string>(eepA, "protection") == "EEP 3-A");
            REQUIRE(Parser::Get<std::vector<U64>>(eepA, "puncturingBlocks") == std::vector<U64>{33, 3});
            REQUIRE(Parser::Get<std::vector<U64>>(eepA, "puncturingVectors") == std::vector<U64>{8, 7});

            const Parser::Map eepB = ServiceAt(ensemble, 2);
            REQUIRE(Parser::Get<U64>(eepB, "bitrate") == 64);
            REQUIRE(Parser::Get<U64>(eepB, "sizeCu") == 54);
            REQUIRE(Parser::Get<std::string>(eepB, "protection") == "EEP 1-B");
            REQUIRE(Parser::Get<std::vector<U64>>(eepB, "puncturingBlocks") == std::vector<U64>{45, 3});
            REQUIRE(Parser::Get<std::vector<U64>>(eepB, "puncturingVectors") == std::vector<U64>{10, 9});

            const Tensor& multiplex = run.module->outputs().at("multiplex").tensor;
            REQUIRE(multiplex.shape() == Shape{kMscRows, kMscColumns});
            for (U64 index = 0; index < multiplex.size(); ++index) {
                REQUIRE(multiplex.data<F32>()[index] == run.msc.data<F32>()[index]);
            }

            std::string label;
            U64 validFibs = 0;
            U64 totalFibs = 0;
            Parser::Map table;
            REQUIRE(run.module->readout("ensemble", label) == Result::SUCCESS);
            REQUIRE(run.module->readout("validFibs", validFibs) == Result::SUCCESS);
            REQUIRE(run.module->readout("totalFibs", totalFibs) == Result::SUCCESS);
            REQUIRE(run.module->readout("serviceTable", table) == Result::SUCCESS);
            REQUIRE(label == "BBC National");
            REQUIRE(validFibs == rows.size() - 1);
            REQUIRE(totalFibs == 12);
            const auto tableRows = Parser::Get<std::vector<std::vector<std::string>>>(table, "rows");
            REQUIRE(tableRows.size() == 3);
            REQUIRE(tableRows[0] == std::vector<std::string>{"C221", "Radio One", "DAB", "48 kbps", "UEP 2"});

            run.run(PackFibs({Fig(0, {0x00, 0xCE, 0x16, 0x00, 0x00})}), {1});
            REQUIRE(Parser::Get<U64>(run.ensemble(), "id") == 0xCE16);
            REQUIRE(std::any_cast<Parser::Sequence>(run.ensemble().at("services")).empty());
        }
    }
}

TEST_CASE("DabMultiplex - Validation rejects invalid inputs", "[modules][dab_multiplex][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("dab_multiplex")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto reject = [&impl](const Shape& ficShape, const Shape& mscShape, const DataType mscType) {
                Tensor fic;
                Tensor msc;
                REQUIRE(fic.create(DeviceType::CPU, DataType::U8, ficShape) == Result::SUCCESS);
                REQUIRE(msc.create(DeviceType::CPU, mscType, mscShape) == Result::SUCCESS);
                TensorMap inputs;
                for (const auto& [key, tensor] : {std::pair<std::string, Tensor*>{"fic", &fic}, {"msc", &msc}}) {
                    inputs[key].requested("test", key);
                    inputs[key].tensor = *tensor;
                }

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("dab_multiplex", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("test", Modules::DabMultiplex{}, inputs) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            };

            reject({4, 95}, {72, 3072}, DataType::F32);
            reject({4 * 96}, {72, 3072}, DataType::F32);
            reject({4, 96}, {72 * 3072}, DataType::F32);
            reject({4, 96}, {72, 3072}, DataType::CF32);
        }
    }
}

TEST_CASE("DabMultiplex - A captured FIC block passes each FIB CRC", "[modules][dab_multiplex][crc]") {
    const Bytes captured = HexBytes(kCapturedFicBlock);
    REQUIRE(captured.size() == kFicBlockBytes);
    Bytes corrupted = captured;
    corrupted[40] ^= 0x10;

    for (const auto& impl : Registry::ListAvailableModules("dab_multiplex")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            MultiplexRun run(impl, 2);
            run.runBlocks({captured, corrupted});

            U64 validFibs = 0;
            U64 totalFibs = 0;
            REQUIRE(run.module->readout("validFibs", validFibs) == Result::SUCCESS);
            REQUIRE(run.module->readout("totalFibs", totalFibs) == Result::SUCCESS);
            REQUIRE(validFibs == 5);
            REQUIRE(totalFibs == 6);
        }
    }
}
