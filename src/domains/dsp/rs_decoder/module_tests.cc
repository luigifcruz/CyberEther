#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <random>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/rs_decoder/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kFieldOrder = 255;
constexpr U32 kFieldPolynomial = 0x11D;
constexpr U64 kErrorSpacing = 9;

struct GaloisField {
    std::array<U8, 2 * kFieldOrder> exponent = {};
    std::array<U8, kFieldOrder + 1> logarithm = {};

    U8 multiply(const U8 a, const U8 b) const {
        if (a == 0 || b == 0) {
            return 0;
        }
        return exponent[logarithm[a] + logarithm[b]];
    }
};

GaloisField MakeGaloisField() {
    GaloisField field;
    U32 value = 1;
    for (U64 power = 0; power < kFieldOrder; ++power) {
        field.exponent[power] = static_cast<U8>(value);
        field.exponent[power + kFieldOrder] = static_cast<U8>(value);
        field.logarithm[value] = static_cast<U8>(power);
        value <<= 1;
        if (value & 0x100) {
            value ^= kFieldPolynomial;
        }
    }

    return field;
}

std::vector<U8> EncodeReedSolomon(const std::vector<U8>& message, const U64 parityBytes) {
    const GaloisField field = MakeGaloisField();

    std::vector<U8> generator(parityBytes + 1, 0);
    generator[0] = 1;
    for (U64 root = 0; root < parityBytes; ++root) {
        for (U64 index = root + 1; index >= 1; --index) {
            generator[index] ^= field.multiply(generator[index - 1], field.exponent[root]);
        }
    }

    std::vector<U8> remainder(parityBytes, 0);
    for (const U8 symbol : message) {
        const U8 feedback = symbol ^ remainder[0];
        for (U64 term = 0; term + 1 < parityBytes; ++term) {
            remainder[term] = remainder[term + 1] ^ field.multiply(feedback, generator[term + 1]);
        }
        remainder[parityBytes - 1] = field.multiply(feedback, generator[parityBytes]);
    }

    std::vector<U8> codeword = message;
    codeword.insert(codeword.end(), remainder.begin(), remainder.end());

    return codeword;
}

std::vector<U8> RandomBytes(const U64 count, const U32 seed) {
    std::mt19937 generator(seed);
    std::vector<U8> bytes(count);
    for (U8& value : bytes) {
        value = static_cast<U8>(generator());
    }

    return bytes;
}

void RequireRsDecoderValidationError(const Modules::RsDecoder& config, const Tensor& codewords) {
    for (const auto& impl : Registry::ListAvailableModules("rs_decoder")) {
        TensorMap inputs;
        inputs["codewords"].requested("test", "codewords");
        inputs["codewords"].tensor = codewords;

        std::shared_ptr<Module> module;
        REQUIRE(Registry::BuildModule("rs_decoder", impl.device, impl.runtime, impl.provider, module) ==
                Result::SUCCESS);
        REQUIRE(module->create("test", config, inputs) == Result::ERROR);
        REQUIRE(module->state() == Module::State::ERRORED);
        REQUIRE(module->outputs().empty());
    }
}

}  // namespace

TEST_CASE("RsDecoder - Corrects up to half the parity bytes", "[modules][rs_decoder][correction]") {
    auto implementations = Registry::ListAvailableModules("rs_decoder");
    REQUIRE(!implementations.empty());

    struct CodeCase {
        U64 codewordBytes;
        U64 parityBytes;
    };

    for (const auto& code : {CodeCase{207, 20}, CodeCase{120, 10}}) {
        const U64 payloadBytes = code.codewordBytes - code.parityBytes;
        const U64 correctable = code.parityBytes / 2;
        const U64 rows = correctable + 2;
        const std::vector<U8> original = EncodeReedSolomon(RandomBytes(payloadBytes, 41), code.parityBytes);

        Tensor codewords;
        REQUIRE(codewords.create(DeviceType::CPU, DataType::U8, {rows, code.codewordBytes}) == Result::SUCCESS);
        for (U64 row = 0; row < rows; ++row) {
            U8* codeword = codewords.data<U8>() + row * code.codewordBytes;
            std::copy(original.begin(), original.end(), codeword);
            for (U64 error = 0; error < row; ++error) {
                codeword[error * kErrorSpacing] ^= static_cast<U8>(error + 1);
            }
        }

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Code: " << code.codewordBytes << "/" << payloadBytes
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("rs_decoder", impl.device, impl.runtime, impl.provider);

                Modules::RsDecoder config;
                config.parityBytes = code.parityBytes;
                ctx.setConfig(config);
                ctx.setInput("codewords", codewords);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& payload = ctx.output("payload");
                const Tensor& valid = ctx.output("valid");
                REQUIRE(payload.shape() == Shape{rows, payloadBytes});
                REQUIRE(valid.shape() == Shape{rows});
                for (U64 row = 0; row <= correctable; ++row) {
                    INFO("Errors " << row);
                    REQUIRE(valid.at<U8>(row) == 1);
                    for (U64 index = 0; index < payloadBytes; ++index) {
                        REQUIRE(payload.at<U8>(row, index) == original[index]);
                    }
                }
                REQUIRE(valid.at<U8>(rows - 1) == 0);
            }
        }
    }
}

TEST_CASE("RsDecoder - Packet count attribute limits the decoded rows", "[modules][rs_decoder][attributes]") {
    auto implementations = Registry::ListAvailableModules("rs_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> codeword = EncodeReedSolomon(RandomBytes(187, 7), 20);

    Tensor codewords;
    REQUIRE(codewords.create(DeviceType::CPU, DataType::U8, {3, 207}) == Result::SUCCESS);
    for (U64 row = 0; row < 3; ++row) {
        std::copy(codeword.begin(), codeword.end(), codewords.data<U8>() + row * 207);
    }
    REQUIRE(codewords.setAttribute("packetCount", U64{2}) == Result::SUCCESS);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("rs_decoder", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::RsDecoder{});
            ctx.setInput("codewords", codewords);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& valid = ctx.output("valid");
            REQUIRE(valid.at<U8>(0) == 1);
            REQUIRE(valid.at<U8>(1) == 1);
            REQUIRE(valid.at<U8>(2) == 0);
            REQUIRE(std::any_cast<U64>(ctx.output("payload").attribute("packetCount")) == 2);
        }
    }
}

TEST_CASE("RsDecoder - Offset input views decode the viewed row", "[modules][rs_decoder][offset]") {
    auto implementations = Registry::ListAvailableModules("rs_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> codeword = EncodeReedSolomon(RandomBytes(187, 53), 20);

    Tensor storage;
    REQUIRE(storage.create(DeviceType::CPU, DataType::U8, {2, 207}) == Result::SUCCESS);
    std::fill(storage.data<U8>(), storage.data<U8>() + 207, U8{0x5A});
    std::copy(codeword.begin(), codeword.end(), storage.data<U8>() + 207);
    storage.data<U8>()[207 + 3] ^= 0x40;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("rs_decoder", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(Modules::RsDecoder{});

            Tensor codewords = storage.clone();
            REQUIRE(codewords.slice({Token(1), Token()}) == Result::SUCCESS);
            REQUIRE(codewords.offset() != 0);
            ctx.setInput("codewords", codewords);

            REQUIRE(ctx.run() == Result::SUCCESS);

            REQUIRE(ctx.output("valid").at<U8>(0) == 1);
            REQUIRE(ctx.output("payload").at<U8>(0, 3) == codeword[3]);
        }
    }
}

TEST_CASE("RsDecoder - Validation rejects invalid settings and shapes", "[modules][rs_decoder][validation]") {
    Tensor codewords;
    REQUIRE(codewords.create(DeviceType::CPU, DataType::U8, {207}) == Result::SUCCESS);

    Modules::RsDecoder oddParity;
    oddParity.parityBytes = 7;
    RequireRsDecoderValidationError(oddParity, codewords);

    Modules::RsDecoder noParity;
    noParity.parityBytes = 0;
    RequireRsDecoderValidationError(noParity, codewords);

    Modules::RsDecoder smallPolynomial;
    smallPolynomial.fieldPolynomial = 0xFF;
    RequireRsDecoderValidationError(smallPolynomial, codewords);

    Modules::RsDecoder reduciblePolynomial;
    reduciblePolynomial.fieldPolynomial = 0x11B;
    RequireRsDecoderValidationError(reduciblePolynomial, codewords);

    Tensor longCodewords;
    REQUIRE(longCodewords.create(DeviceType::CPU, DataType::U8, {256}) == Result::SUCCESS);
    RequireRsDecoderValidationError(Modules::RsDecoder{}, longCodewords);

    Tensor shortCodewords;
    REQUIRE(shortCodewords.create(DeviceType::CPU, DataType::U8, {20}) == Result::SUCCESS);
    RequireRsDecoderValidationError(Modules::RsDecoder{}, shortCodewords);

    Tensor floats;
    REQUIRE(floats.create(DeviceType::CPU, DataType::F32, {207}) == Result::SUCCESS);
    RequireRsDecoderValidationError(Modules::RsDecoder{}, floats);
}
