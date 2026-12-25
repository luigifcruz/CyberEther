#include <catch2/catch_test_macros.hpp>

#include <any>
#include <array>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/memory/attributes.hh"
#include "jetstream/domains/dsp/atsc3_signaling/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kPreambleCells = 23756;
constexpr U64 kBasicCells = 3820;
constexpr U64 kBasicBytes = 21;
constexpr U64 kDetailBytes = 31;
constexpr U64 kDetailCells = 3078;
constexpr U64 kDetailCapacity = 400;
constexpr U64 kCrcBits = 32;
constexpr U64 kFirstPlpSize = 1234567;
constexpr U64 kLdmCorePlp = 2;
constexpr U64 kFirstPlpBlockStart = 4097;
constexpr U64 kFirstPlpDepth = 3;
constexpr U64 kFirstPlpStartRow = 511;
constexpr U64 kSecondPlpStart = 1300000;
constexpr U64 kSecondPlpSize = 4321;
constexpr U64 kSecondPlpBlockStart = 99;
constexpr U64 kNullCells = 17;

class BitWriter {
 public:
    void write(const U64 value, const U64 width) {
        for (U64 index = 0; index < width; ++index) {
            bits.push_back(static_cast<U8>((value >> (width - 1 - index)) & 1u));
        }
    }

    std::vector<U8> bytes(const U64 count) const {
        std::vector<U8> packed(count, 0);
        for (U64 index = 0; index < bits.size(); ++index) {
            packed[index / 8] |= static_cast<U8>(bits[index] << (7 - index % 8));
        }

        return packed;
    }

    U64 size() const {
        return bits.size();
    }

 private:
    std::vector<U8> bits;
};

void AppendCrc(std::vector<U8>& bytes, const U64 messageBytes) {
    U32 crc = 0xFFFFFFFF;
    for (U64 index = 0; index < messageBytes; ++index) {
        for (U64 bit = 0; bit < 8; ++bit) {
            const bool feedback = ((crc >> 31) ^ ((bytes[index] >> (7 - bit)) & 1u)) != 0;
            crc <<= 1;
            if (feedback) {
                crc ^= 0x00210801;
            }
        }
    }
    if (bytes.size() < messageBytes + 4) {
        bytes.resize(messageBytes + 4, 0);
    }
    for (U64 index = 0; index < 4; ++index) {
        bytes[messageBytes + index] = static_cast<U8>(crc >> (24 - 8 * index));
    }
}

std::vector<U8> MakeBasic(const U64 preambleSymbols) {
    BitWriter writer;
    writer.write(0, 3);
    writer.write(0, 1);
    writer.write(1, 1);
    writer.write(0, 2);
    writer.write(0, 1);
    writer.write(0, 2);
    writer.write(0, 1);
    writer.write(200, 10);
    writer.write(0, 13);
    writer.write(0, 8);
    writer.write(preambleSymbols - 1, 3);
    writer.write(0, 3);
    writer.write(0, 2);
    writer.write(kDetailBytes, 13);
    writer.write(0, 3);
    writer.write(0, 2);
    writer.write(kDetailCells, 19);
    writer.write(0, 1);
    writer.write(0, 2);
    writer.write(2, 2);
    writer.write(0, 3);
    writer.write(5, 4);
    writer.write(48, 11);
    writer.write(8, 5);
    writer.write(0, 3);
    writer.write(1, 1);
    writer.write(1, 1);
    writer.write(0, 48);
    REQUIRE(writer.size() == kBasicBytes * 8);

    std::vector<U8> bytes = writer.bytes(kBasicBytes);
    AppendCrc(bytes, kBasicBytes);

    return bytes;
}

std::vector<U8> MakeDetail(U64& signalingBits,
                           const U64 llsPlp = 0,
                           const U64 modulation = 3,
                           const bool extended = false) {
    BitWriter writer;
    writer.write(0, 4);
    writer.write(0, 3);
    writer.write(0, 1);
    writer.write(kNullCells, 13);
    writer.write(1, 6);

    writer.write(0, 6);
    writer.write(llsPlp == 0 ? 1 : 0, 1);
    writer.write(0, 2);
    writer.write(0, 24);
    writer.write(kFirstPlpSize, 24);
    writer.write(0, 2);
    writer.write(1, 4);
    writer.write(modulation, 4);
    writer.write(8, 4);
    writer.write(1, 2);
    writer.write(kFirstPlpBlockStart, 22);
    writer.write(0, 1);
    if (modulation == 0) {
        writer.write(extended ? 1 : 0, 1);
    }
    writer.write(kFirstPlpDepth, 3);
    writer.write(kFirstPlpStartRow, 11);

    writer.write(1, 6);
    writer.write(llsPlp == 1 ? 1 : 0, 1);
    writer.write(0, 2);
    writer.write(kSecondPlpStart, 24);
    writer.write(kSecondPlpSize, 24);
    writer.write(0, 2);
    writer.write(5, 4);
    writer.write(0, 4);
    writer.write(2, 4);
    writer.write(0, 2);
    writer.write(kSecondPlpBlockStart, 15);
    writer.write(0, 1);

    const U64 messageBytes = (writer.size() + 7) / 8;
    signalingBits = messageBytes * 8 + kCrcBits;

    std::vector<U8> bytes = writer.bytes(kDetailCapacity);
    AppendCrc(bytes, messageBytes);

    return bytes;
}

std::vector<U8> MakeLdmDetail(U64& signalingBits,
                              const U64 injectionLevel,
                              const U64 enhancedSize = kFirstPlpSize,
                              const bool enhancedLls = false,
                              const bool enhancedInterleaved = true,
                              const bool coreDispersed = false) {
    BitWriter writer;
    writer.write(0, 4);
    writer.write(0, 3);
    writer.write(1, 1);
    writer.write(kNullCells, 13);
    writer.write(1, 6);

    writer.write(kLdmCorePlp, 6);
    writer.write(enhancedLls ? 0 : 1, 1);
    writer.write(0, 2);
    writer.write(0, 24);
    writer.write(kFirstPlpSize, 24);
    writer.write(0, 2);
    writer.write(1, 4);
    writer.write(0, 4);
    writer.write(2, 4);
    writer.write(1, 2);
    writer.write(kFirstPlpBlockStart, 22);
    writer.write(coreDispersed ? 1 : 0, 1);
    if (coreDispersed) {
        writer.write(1, 14);
        writer.write(2 * kFirstPlpSize, 24);
    }
    writer.write(0, 1);
    writer.write(kFirstPlpDepth, 3);
    writer.write(kFirstPlpStartRow, 11);

    writer.write(1, 6);
    writer.write(enhancedLls ? 1 : 0, 1);
    writer.write(1, 2);
    writer.write(0, 24);
    writer.write(enhancedSize, 24);
    writer.write(0, 2);
    writer.write(1, 4);
    writer.write(2, 4);
    writer.write(4, 4);
    if (enhancedInterleaved) {
        writer.write(1, 2);
        writer.write(kSecondPlpBlockStart, 22);
    } else {
        writer.write(0, 2);
        writer.write(0, 15);
    }
    writer.write(injectionLevel, 5);

    const U64 messageBytes = (writer.size() + 7) / 8;
    signalingBits = messageBytes * 8 + kCrcBits;

    std::vector<U8> bytes = writer.bytes(kDetailCapacity);
    AppendCrc(bytes, messageBytes);

    return bytes;
}

struct SignalingRun {
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;
};

SignalingRun RunSignaling(const Modules::Atsc3Signaling& config, TensorMap inputs) {
    SignalingRun run;
    REQUIRE(Registry::BuildModule("atsc3_signaling", DeviceType::CPU, RuntimeType::NATIVE, "generic",
                                  run.module) == Result::SUCCESS);
    REQUIRE(run.module->create("test", config, inputs) == Result::SUCCESS);

    run.runtime = std::make_unique<Runtime>("test", DeviceType::CPU, RuntimeType::NATIVE);
    REQUIRE(run.runtime->create({{"test", run.module}}) == Result::SUCCESS);

    std::unordered_set<std::string> skippedModules;
    std::unordered_set<std::string> stalledModules;
    std::unordered_set<std::string> failedModules;
    REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
    REQUIRE(failedModules.empty());

    return run;
}

TensorMap MakeInputs(Tensor& signaling, Tensor& valid, Tensor* cells) {
    TensorMap inputs;
    inputs["signaling"].requested("test", "signaling");
    inputs["signaling"].tensor = signaling;
    inputs["valid"].requested("test", "valid");
    inputs["valid"].tensor = valid;
    if (cells != nullptr) {
        inputs["cells"].requested("test", "cells");
        inputs["cells"].tensor = *cells;
    }

    return inputs;
}

Tensor MakeBytes(const std::vector<U8>& values) {
    Tensor tensor;
    REQUIRE(tensor.create(DeviceType::CPU, DataType::U8, {values.size()}) == Result::SUCCESS);
    std::copy(values.begin(), values.end(), tensor.data<U8>());

    return tensor;
}

Tensor MakeCells() {
    Tensor cells;
    REQUIRE(cells.create(DeviceType::CPU, DataType::CF32, {kPreambleCells}) == Result::SUCCESS);
    for (U64 index = 0; index < kPreambleCells; ++index) {
        cells.at<CF32>(index) = {static_cast<F32>(index), -1.0f};
    }

    return cells;
}

U64 AttributeU64(const Tensor& tensor, const std::string& key) {
    std::optional<U64> value;
    REQUIRE(ReadAttribute(tensor, key, value) == Result::SUCCESS);
    REQUIRE(value.has_value());

    return *value;
}

template<typename T>
T Readout(const std::shared_ptr<Module>& module, const std::string& key) {
    T value{};
    REQUIRE(module->readout(key, value) == Result::SUCCESS);

    return value;
}

void RequireSignalingValidationError(const Modules::Atsc3Signaling& config, TensorMap inputs) {
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("atsc3_signaling", DeviceType::CPU, RuntimeType::NATIVE, "generic",
                                  module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("Atsc3Signaling - L1-Basic cuts the detail cells and reports the layout",
          "[modules][atsc3_signaling][basic]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_signaling")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor cells = MakeCells();
            Tensor signaling = MakeBytes(MakeBasic(1));
            Tensor valid = MakeBytes({1});

            const SignalingRun run = RunSignaling(Modules::Atsc3Signaling{}, MakeInputs(signaling, valid, &cells));
            const Tensor& detailCells = run.module->outputs().at("detailCells").tensor;

            REQUIRE(detailCells.shape() == Shape{kPreambleCells - kBasicCells});
            for (U64 index = 0; index < detailCells.size(); ++index) {
                const CF32 expected = (index < kDetailCells) ? cells.at<CF32>(kBasicCells + index) : CF32{0.0f, 0.0f};
                REQUIRE(detailCells.at<CF32>(index) == expected);
            }

            REQUIRE(AttributeU64(detailCells, "signalingBits") == kDetailBytes * 8);
            REQUIRE(AttributeU64(detailCells, "signalingCells") == kBasicCells + kDetailCells);
            REQUIRE(AttributeU64(detailCells, "subframeCount") == 1);
            REQUIRE(AttributeU64(detailCells, "timeInfo") == 0);
            REQUIRE(std::any_cast<bool>(detailCells.attribute("firstSubframeBoundary")));
            REQUIRE_FALSE(std::any_cast<bool>(detailCells.attribute("firstSubframeMimo")));

            REQUIRE(Readout<bool>(run.module, "valid"));
            REQUIRE(Readout<U64>(run.module, "fftSize") == 32768);
            REQUIRE(Readout<U64>(run.module, "guardInterval") == 1024);
            REQUIRE(Readout<U64>(run.module, "payloadSymbols") == 49);
            REQUIRE(Readout<std::string>(run.module, "pilotPattern") == "SP12_2");
            REQUIRE(Readout<U64>(run.module, "pilotBoost") == 0);
            REQUIRE(Readout<U64>(run.module, "reducedCarriers") == 0);
            REQUIRE(Readout<bool>(run.module, "boundaryFirst"));
            REQUIRE(Readout<bool>(run.module, "boundaryLast"));
            REQUIRE(Readout<U64>(run.module, "preambleSymbols") == 1);
            REQUIRE(Readout<U64>(run.module, "subframes") == 1);
            REQUIRE(Readout<U64>(run.module, "detailMode") == 1);
            REQUIRE(Readout<U64>(run.module, "detailBytes") == kDetailBytes);
        }
    }
}

TEST_CASE("Atsc3Signaling - L1-Basic without a valid CRC or with several preamble symbols cuts no cells",
          "[modules][atsc3_signaling][basic]") {
    for (const auto& [preambleSymbols, crcValid] : std::vector<std::pair<U64, U8>>{{1, 0}, {2, 1}}) {
        INFO("Preamble symbols " << preambleSymbols << ", CRC " << static_cast<U32>(crcValid));
        Tensor cells = MakeCells();
        Tensor signaling = MakeBytes(MakeBasic(preambleSymbols));
        Tensor valid = MakeBytes({crcValid});

        const SignalingRun run = RunSignaling(Modules::Atsc3Signaling{}, MakeInputs(signaling, valid, &cells));
        const Tensor& detailCells = run.module->outputs().at("detailCells").tensor;

        REQUIRE(AttributeU64(detailCells, "signalingBits") == 0);
        REQUIRE(detailCells.at<CF32>(0) == CF32{0.0f, 0.0f});
        REQUIRE(Readout<bool>(run.module, "valid") == (crcValid == 1));
    }
}

TEST_CASE("Atsc3Signaling - L1-Detail publishes the selected PLP", "[modules][atsc3_signaling][detail]") {
    U64 signalingBits = 0;
    const std::vector<U8> message = MakeDetail(signalingBits);

    for (const auto& [plp, id] : std::vector<std::pair<std::string, U64>>{{"0", 0}, {"1", 1}, {"5", 5}}) {
        INFO("PLP " << plp);
        Tensor signaling = MakeBytes(message);
        REQUIRE(signaling.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("timeInfo", U64{0}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("subframeCount", U64{1}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeMimo", false) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeBoundary", true) == Result::SUCCESS);
        Tensor valid = MakeBytes({1});

        Modules::Atsc3Signaling config;
        config.mode = "detail";
        config.plp = plp;
        const SignalingRun run = RunSignaling(config, MakeInputs(signaling, valid, nullptr));
        const Tensor& detail = run.module->outputs().at("detail").tensor;

        REQUIRE(Readout<bool>(run.module, "valid"));
        REQUIRE_FALSE(Readout<bool>(run.module, "frequencyInterleaver"));
        REQUIRE(Readout<U64>(run.module, "boundaryNullCells") == kNullCells);
        const auto table = Readout<Parser::Map>(run.module, "plpTable");
        REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(table, "rows").size() == 2);
        REQUIRE(AttributeU64(detail, "signalingBits") == signalingBits);
        REQUIRE(Readout<U64>(run.module, "plp") == id);

        if (plp == "0") {
            REQUIRE(AttributeU64(detail, "plpStart") == 0);
            REQUIRE(AttributeU64(detail, "plpSize") == kFirstPlpSize);
            REQUIRE(AttributeU64(detail, "plpFecType") == 1);
            REQUIRE(AttributeU64(detail, "plpModulation") == 3);
            REQUIRE(AttributeU64(detail, "plpCodeRate") == 8);
            REQUIRE(AttributeU64(detail, "plpTimeInterleaving") == 1);
            REQUIRE(AttributeU64(detail, "plpFecBlockStart") == kFirstPlpBlockStart);
            REQUIRE(AttributeU64(detail, "plpInterleaverDepth") == kFirstPlpDepth);
            REQUIRE(AttributeU64(detail, "plpInterleaverStartRow") == kFirstPlpStartRow);
            REQUIRE(Readout<std::string>(run.module, "plpModulation") == "256-QAM");
            REQUIRE(Readout<std::string>(run.module, "plpCodeRate") == "10/15");
            REQUIRE(Readout<std::string>(run.module, "plpFecType") == "BCH 64K");
            REQUIRE(Readout<std::string>(run.module, "plpInterleaving") == "CTI");
        } else if (plp == "1") {
            REQUIRE(AttributeU64(detail, "plpStart") == kSecondPlpStart);
            REQUIRE(AttributeU64(detail, "plpSize") == kSecondPlpSize);
            REQUIRE(AttributeU64(detail, "plpFecType") == 5);
            REQUIRE(AttributeU64(detail, "plpCodeRate") == 2);
            REQUIRE(AttributeU64(detail, "plpTimeInterleaving") == 0);
            REQUIRE(AttributeU64(detail, "plpFecBlockStart") == kSecondPlpBlockStart);
            REQUIRE(Readout<std::string>(run.module, "plpFecType") == "64K");
            REQUIRE(Readout<std::string>(run.module, "plpInterleaving") == "None");
        } else {
            REQUIRE(AttributeU64(detail, "plpSize") == 0);
            REQUIRE(Readout<std::string>(run.module, "plpModulation").empty());
        }
    }
}

TEST_CASE("Atsc3Signaling - L1-Detail labels extended time interleaving", "[modules][atsc3_signaling][detail]") {
    for (const bool extended : {false, true}) {
        INFO("Extended " << extended);
        U64 signalingBits = 0;
        Tensor signaling = MakeBytes(MakeDetail(signalingBits, 0, 0, extended));
        REQUIRE(signaling.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("timeInfo", U64{0}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("subframeCount", U64{1}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeMimo", false) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeBoundary", true) == Result::SUCCESS);
        Tensor valid = MakeBytes({1});

        Modules::Atsc3Signaling config;
        config.mode = "detail";
        config.plp = "0";
        const SignalingRun run = RunSignaling(config, MakeInputs(signaling, valid, nullptr));
        const Tensor& detail = run.module->outputs().at("detail").tensor;

        REQUIRE(Readout<bool>(run.module, "valid"));
        REQUIRE(AttributeU64(detail, "plpInterleaverDepth") == kFirstPlpDepth);
        REQUIRE(AttributeU64(detail, "plpInterleaverStartRow") == kFirstPlpStartRow);
        REQUIRE(Readout<std::string>(run.module, "plpModulation") == "QPSK");
        REQUIRE(Readout<std::string>(run.module, "plpInterleaving") == (extended ? "Extended CTI" : "CTI"));
    }
}

TEST_CASE("Atsc3Signaling - Auto follows the PLP that carries the service list",
          "[modules][atsc3_signaling][detail]") {
    for (const U64 llsPlp : {U64{0}, U64{1}, U64{2}}) {
        INFO("LLS PLP " << llsPlp);
        U64 signalingBits = 0;
        Tensor signaling = MakeBytes(MakeDetail(signalingBits, llsPlp));
        REQUIRE(signaling.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("timeInfo", U64{0}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("subframeCount", U64{1}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeMimo", false) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeBoundary", true) == Result::SUCCESS);
        Tensor valid = MakeBytes({1});

        Modules::Atsc3Signaling config;
        config.mode = "detail";
        const SignalingRun run = RunSignaling(config, MakeInputs(signaling, valid, nullptr));
        const Tensor& detail = run.module->outputs().at("detail").tensor;

        const U64 expected = llsPlp == 1 ? 1 : 0;
        REQUIRE(Readout<U64>(run.module, "plp") == expected);
        REQUIRE(AttributeU64(detail, "plpSize") == (expected == 1 ? kSecondPlpSize : kFirstPlpSize));
        const auto rows = Parser::Get<std::vector<std::vector<std::string>>>(
            Readout<Parser::Map>(run.module, "plpTable"), "rows");
        REQUIRE(rows.size() == 2);
        REQUIRE(rows[0].back() == (llsPlp == 0 ? "Yes" : "No"));
        REQUIRE(rows[1].back() == (llsPlp == 1 ? "Yes" : "No"));
    }
}

TEST_CASE("Atsc3Signaling - L1-Detail without a valid CRC publishes no PLP", "[modules][atsc3_signaling][detail]") {
    U64 signalingBits = 0;
    Tensor signaling = MakeBytes(MakeDetail(signalingBits));
    REQUIRE(signaling.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);
    REQUIRE(signaling.setAttribute("subframeCount", U64{1}) == Result::SUCCESS);
    Tensor valid = MakeBytes({0});

    Modules::Atsc3Signaling config;
    config.mode = "detail";
    const SignalingRun run = RunSignaling(config, MakeInputs(signaling, valid, nullptr));

    REQUIRE_FALSE(Readout<bool>(run.module, "valid"));
    REQUIRE(AttributeU64(run.module->outputs().at("detail").tensor, "plpSize") == 0);
}

TEST_CASE("Atsc3Signaling - A corrupted CRC fails the signaling even with a valid codeword",
          "[modules][atsc3_signaling][crc]") {
    std::vector<U8> basic = MakeBasic(1);
    basic[3] ^= 0x01;
    Tensor cells = MakeCells();
    Tensor basicSignaling = MakeBytes(basic);
    Tensor basicValid = MakeBytes({1});
    const SignalingRun basicRun =
        RunSignaling(Modules::Atsc3Signaling{}, MakeInputs(basicSignaling, basicValid, &cells));
    REQUIRE_FALSE(Readout<bool>(basicRun.module, "valid"));
    REQUIRE(AttributeU64(basicRun.module->outputs().at("detailCells").tensor, "signalingBits") == 0);

    U64 signalingBits = 0;
    std::vector<U8> detail = MakeDetail(signalingBits);
    detail[signalingBits / 8 - 1] ^= 0x80;
    Tensor detailSignaling = MakeBytes(detail);
    REQUIRE(detailSignaling.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);
    REQUIRE(detailSignaling.setAttribute("subframeCount", U64{1}) == Result::SUCCESS);
    Tensor detailValid = MakeBytes({1});

    Modules::Atsc3Signaling config;
    config.mode = "detail";
    const SignalingRun detailRun = RunSignaling(config, MakeInputs(detailSignaling, detailValid, nullptr));
    REQUIRE_FALSE(Readout<bool>(detailRun.module, "valid"));
    REQUIRE(AttributeU64(detailRun.module->outputs().at("detail").tensor, "plpSize") == 0);
}

TEST_CASE("Atsc3Signaling - Validation rejects invalid settings and shapes",
          "[modules][atsc3_signaling][validation]") {
    Tensor cells = MakeCells();
    Tensor signaling = MakeBytes(MakeBasic(1));
    Tensor valid = MakeBytes({1});

    Modules::Atsc3Signaling unknownMode;
    unknownMode.mode = "full";
    RequireSignalingValidationError(unknownMode, MakeInputs(signaling, valid, &cells));

    Modules::Atsc3Signaling zeroMode;
    zeroMode.signalingMode = 0;
    RequireSignalingValidationError(zeroMode, MakeInputs(signaling, valid, &cells));

    Modules::Atsc3Signaling eighthMode;
    eighthMode.signalingMode = 8;
    RequireSignalingValidationError(eighthMode, MakeInputs(signaling, valid, &cells));

    Modules::Atsc3Signaling largePlp;
    largePlp.plp = "64";
    RequireSignalingValidationError(largePlp, MakeInputs(signaling, valid, &cells));

    Modules::Atsc3Signaling namedPlp;
    namedPlp.plp = "first";
    RequireSignalingValidationError(namedPlp, MakeInputs(signaling, valid, &cells));

    Tensor fewCells;
    REQUIRE(fewCells.create(DeviceType::CPU, DataType::CF32, {kBasicCells}) == Result::SUCCESS);
    RequireSignalingValidationError(Modules::Atsc3Signaling{}, MakeInputs(signaling, valid, &fewCells));

    Tensor shortSignaling = MakeBytes(std::vector<U8>(kBasicBytes - 1, 0));
    RequireSignalingValidationError(Modules::Atsc3Signaling{}, MakeInputs(shortSignaling, valid, &cells));

    Tensor realCells;
    REQUIRE(realCells.create(DeviceType::CPU, DataType::F32, {kPreambleCells}) == Result::SUCCESS);
    RequireSignalingValidationError(Modules::Atsc3Signaling{}, MakeInputs(signaling, valid, &realCells));
}

TEST_CASE("Atsc3Signaling - L1-Detail publishes LDM enhancement layer and core PLP attributes",
          "[modules][atsc3_signaling][detail][ldm]") {
    constexpr U64 kInjectionLevel = 11;
    U64 signalingBits = 0;
    Tensor signaling = MakeBytes(MakeLdmDetail(signalingBits, kInjectionLevel));
    REQUIRE(signaling.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);
    REQUIRE(signaling.setAttribute("timeInfo", U64{0}) == Result::SUCCESS);
    REQUIRE(signaling.setAttribute("subframeCount", U64{1}) == Result::SUCCESS);
    REQUIRE(signaling.setAttribute("firstSubframeMimo", false) == Result::SUCCESS);
    REQUIRE(signaling.setAttribute("firstSubframeBoundary", true) == Result::SUCCESS);
    Tensor valid = MakeBytes({1});

    Modules::Atsc3Signaling config;
    config.mode = "detail";
    config.plp = "1";
    const SignalingRun run = RunSignaling(config, MakeInputs(signaling, valid, nullptr));
    const Tensor& detail = run.module->outputs().at("detail").tensor;

    REQUIRE(Readout<bool>(run.module, "valid"));
    REQUIRE(Readout<U64>(run.module, "plp") == 1);
    REQUIRE(Readout<U64>(run.module, "plpLayer") == 1);
    REQUIRE(Readout<U64>(run.module, "plpLdmInjectionLevel") == kInjectionLevel);
    REQUIRE(Readout<std::string>(run.module, "plpModulation") == "64-QAM");
    REQUIRE(Readout<std::string>(run.module, "plpCodeRate") == "6/15");
    REQUIRE(Readout<std::string>(run.module, "plpFecType") == "BCH 64K");
    REQUIRE(Readout<std::string>(run.module, "plpInterleaving") == "CTI");
    REQUIRE(Readout<std::string>(run.module, "corePlpModulation") == "QPSK");
    REQUIRE(Readout<std::string>(run.module, "corePlpCodeRate") == "4/15");
    REQUIRE(Readout<std::string>(run.module, "corePlpFecType") == "BCH 64K");
    REQUIRE(Readout<bool>(run.module, "fillsCorePlp"));

    REQUIRE(AttributeU64(detail, "plpLayer") == 1);
    REQUIRE(AttributeU64(detail, "plpLdmInjectionLevel") == kInjectionLevel);
    REQUIRE(AttributeU64(detail, "plpTimeInterleaving") == 1);
    REQUIRE(AttributeU64(detail, "plpInterleaverDepth") == kFirstPlpDepth);
    REQUIRE(AttributeU64(detail, "plpInterleaverStartRow") == kFirstPlpStartRow);
    REQUIRE(AttributeU64(detail, "plpFecBlockStart") == kSecondPlpBlockStart);
    REQUIRE(AttributeU64(detail, "plpId") == 1);
    REQUIRE(AttributeU64(detail, "corePlpId") == kLdmCorePlp);
    REQUIRE(AttributeU64(detail, "corePlpStart") == 0);
    REQUIRE(AttributeU64(detail, "corePlpSize") == kFirstPlpSize);
    REQUIRE(AttributeU64(detail, "corePlpFecType") == 1);
    REQUIRE(AttributeU64(detail, "corePlpModulation") == 0);
    REQUIRE(AttributeU64(detail, "corePlpCodeRate") == 2);
    REQUIRE(AttributeU64(detail, "corePlpFecBlockStart") == kFirstPlpBlockStart);
}

TEST_CASE("Atsc3Signaling - L1-Detail reports an enhancement layer that does not fill its core",
          "[modules][atsc3_signaling][detail][ldm]") {
    for (const U64 enhancedSize : {kFirstPlpSize / 2, kFirstPlpSize + 1}) {
        INFO("Enhanced size: " << enhancedSize);
        U64 signalingBits = 0;
        Tensor signaling = MakeBytes(MakeLdmDetail(signalingBits, 11, enhancedSize));
        REQUIRE(signaling.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("timeInfo", U64{0}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("subframeCount", U64{1}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeMimo", false) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeBoundary", true) == Result::SUCCESS);
        Tensor valid = MakeBytes({1});

        Modules::Atsc3Signaling config;
        config.mode = "detail";
        config.plp = "1";
        const SignalingRun run = RunSignaling(config, MakeInputs(signaling, valid, nullptr));

        REQUIRE(Readout<U64>(run.module, "plpLayer") == 1);
        REQUIRE(Readout<std::string>(run.module, "plpFecType") == "BCH 64K");
        REQUIRE_FALSE(Readout<bool>(run.module, "fillsCorePlp"));
    }
}

TEST_CASE("Atsc3Signaling - L1-Detail follows a service list on the enhancement layer",
          "[modules][atsc3_signaling][detail][ldm]") {
    struct CoreCase {
        const char* label;
        bool interleaved;
        bool dispersed;
        bool matches;
    };
    constexpr std::array<CoreCase, 3> kCases = {{
        {"matching core", true, false, true},
        {"other interleaving", false, false, false},
        {"dispersed core", true, true, false},
    }};

    for (const auto& entry : kCases) {
        INFO(entry.label);
        U64 signalingBits = 0;
        Tensor signaling = MakeBytes(MakeLdmDetail(signalingBits, 11, kFirstPlpSize, true, entry.interleaved,
                                                   entry.dispersed));
        REQUIRE(signaling.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("timeInfo", U64{0}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("subframeCount", U64{1}) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeMimo", false) == Result::SUCCESS);
        REQUIRE(signaling.setAttribute("firstSubframeBoundary", true) == Result::SUCCESS);
        Tensor valid = MakeBytes({1});

        Modules::Atsc3Signaling config;
        config.mode = "detail";
        config.plp = "auto";
        const SignalingRun run = RunSignaling(config, MakeInputs(signaling, valid, nullptr));

        REQUIRE(Readout<bool>(run.module, "valid"));
        REQUIRE(Readout<U64>(run.module, "plp") == 1);
        REQUIRE(Readout<U64>(run.module, "plpLayer") == 1);
        REQUIRE(Readout<bool>(run.module, "fillsCorePlp") == entry.matches);
        REQUIRE(AttributeU64(run.module->outputs().at("detail").tensor, "plpId") == 1);
    }
}
