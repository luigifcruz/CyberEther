#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <bit>
#include <random>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/bch_decoder/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kBitsPerByte = 8;
constexpr U64 kRows = 3;
constexpr U64 kCorrectableErrors = 12;
constexpr U64 kShortCodewordBytes = 405;
constexpr U64 kLongCodewordBytes = 5400;
constexpr U64 kSignalingBits = 248;
constexpr U64 kSignalingBytes = kSignalingBits / kBitsPerByte;
constexpr U64 kShortCheckBytes = 21;

constexpr std::array<U32, 12> kLongMinimalPolynomials = {
    0x1002D, 0x10173, 0x10FBD, 0x15A55, 0x11F2F, 0x1F7B5,
    0x1AF65, 0x17367, 0x10EA1, 0x175A7, 0x13A2D, 0x11AE3,
};

constexpr std::array<U32, 12> kShortMinimalPolynomials = {
    0x0402B, 0x04941, 0x04647, 0x05591, 0x06B55, 0x06389,
    0x06CE5, 0x04F21, 0x0460F, 0x05A49, 0x05811, 0x065EF,
};

struct ProfileCase {
    const char* profile;
    U64 codewordBytes;
    const std::array<U32, 12>* polynomials;
    U64 correctionLimit = kCorrectableErrors;
};

const std::array<ProfileCase, 6> kProfiles = {{
    {"atsc3_64k", kLongCodewordBytes, &kLongMinimalPolynomials},
    {"atsc3_16k", kShortCodewordBytes, &kShortMinimalPolynomials},
    {"dvbs2_normal_t12", 4050, &kLongMinimalPolynomials},
    {"dvbs2_normal_t10", 5400, &kLongMinimalPolynomials, 10},
    {"dvbs2_normal_t8", 7200, &kLongMinimalPolynomials, 8},
    {"dvbs2_short", 900, &kShortMinimalPolynomials},
}};

std::vector<U8> MakeGenerator(const std::array<U32, 12>& polynomials, const U64 count = kCorrectableErrors) {
    std::vector<U8> generator = {1};
    for (U64 index = 0; index < count; ++index) {
        const U32 polynomial = polynomials[index];
        const U64 degree = static_cast<U64>(std::bit_width(polynomial)) - 1;
        std::vector<U8> product(generator.size() + degree, 0);
        for (U64 power = 0; power < generator.size(); ++power) {
            for (U64 term = 0; term <= degree; ++term) {
                product[power + term] ^= generator[power] & ((polynomial >> term) & 1u);
            }
        }
        generator = product;
    }

    return generator;
}

void EncodeSystematic(U8* codeword, const U64 codewordBytes, const std::vector<U8>& generator) {
    const U64 degree = generator.size() - 1;
    const U64 messageBytes = codewordBytes - degree / kBitsPerByte;
    std::vector<U8> remainder(degree, 0);

    for (U64 index = 0; index < messageBytes * kBitsPerByte; ++index) {
        const U8 bit = (codeword[index / kBitsPerByte] >> (kBitsPerByte - 1 - index % kBitsPerByte)) & 1u;
        const U8 feedback = bit ^ remainder[degree - 1];
        for (U64 power = degree - 1; power > 0; --power) {
            remainder[power] = remainder[power - 1] ^ (feedback & generator[power]);
        }
        remainder[0] = feedback & generator[0];
    }

    for (U64 index = 0; index < degree; ++index) {
        const U64 bitIndex = messageBytes * kBitsPerByte + index;
        U8& byte = codeword[bitIndex / kBitsPerByte];
        const U8 mask = static_cast<U8>(1u << (kBitsPerByte - 1 - bitIndex % kBitsPerByte));
        byte = remainder[degree - 1 - index] ? (byte | mask) : (byte & ~mask);
    }
}

void FillRandomBytes(U8* bytes, const U64 count, const U32 seed) {
    std::mt19937 generator(seed);
    for (U64 index = 0; index < count; ++index) {
        bytes[index] = static_cast<U8>(generator());
    }
}

void FlipBit(U8* codeword, const U64 bit) {
    codeword[bit / kBitsPerByte] ^= static_cast<U8>(0x80u >> (bit % kBitsPerByte));
}

void RequireBchValidationError(const Modules::BchDecoder& config, const Tensor& bits) {
    for (const auto& impl : Registry::ListAvailableModules("bch_decoder")) {
        TensorMap inputs;
        inputs["bits"].requested("test", "bits");
        inputs["bits"].tensor = bits;

        std::shared_ptr<Module> module;
        REQUIRE(Registry::BuildModule("bch_decoder", impl.device, impl.runtime, impl.provider, module) ==
                Result::SUCCESS);
        REQUIRE(module->create("test", config, inputs) == Result::ERROR);
        REQUIRE(module->state() == Module::State::ERRORED);
        REQUIRE(module->outputs().empty());
    }
}

}  // namespace

TEST_CASE("BchDecoder - Corrects through the profile limit", "[modules][bch_decoder][correction]") {
    auto implementations = Registry::ListAvailableModules("bch_decoder");
    REQUIRE(!implementations.empty());

    for (const auto& profile : kProfiles) {
        const std::vector<U8> generator = MakeGenerator(*profile.polynomials, profile.correctionLimit);
        const U64 checkBytes = (generator.size() - 1) / kBitsPerByte;
        const U64 payloadBytes = profile.codewordBytes - checkBytes;
        const U64 codewordBits = profile.codewordBytes * kBitsPerByte;
        const U64 rows = profile.correctionLimit + 2;

        std::vector<U8> original(profile.codewordBytes);
        FillRandomBytes(original.data(), original.size(), 17);
        EncodeSystematic(original.data(), profile.codewordBytes, generator);

        Tensor bits;
        REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {rows, profile.codewordBytes}) == Result::SUCCESS);
        for (U64 row = 0; row < rows; ++row) {
            U8* codeword = bits.data<U8>() + row * profile.codewordBytes;
            std::copy(original.begin(), original.end(), codeword);
            for (U64 error = 0; error < row; ++error) {
                FlipBit(codeword, (error * 7919 + row * 131) % codewordBits);
            }
        }

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Profile: " << profile.profile
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("bch_decoder", impl.device, impl.runtime, impl.provider);

                Modules::BchDecoder config;
                config.profile = profile.profile;
                config.descramble = false;
                ctx.setConfig(config);
                ctx.setInput("bits", bits);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& payload = ctx.output("payload");
                const Tensor& valid = ctx.output("valid");
                REQUIRE(payload.shape() == Shape{rows, payloadBytes});
                REQUIRE(valid.shape() == Shape{rows});
                for (U64 row = 0; row <= profile.correctionLimit; ++row) {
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

TEST_CASE("BchDecoder - DVB-S2 randomizer restarts at each BBFRAME", "[modules][bch_decoder][descramble]") {
    constexpr U64 kCodewordBytes = 900;
    constexpr std::array<U8, 6> kPrefix{0x03, 0xF6, 0x08, 0x34, 0x30, 0xB8};
    Tensor bits;
    REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {2, kCodewordBytes}) == Result::SUCCESS);
    std::fill_n(bits.data<U8>(), 2 * kCodewordBytes, U8{0});

    for (const auto& impl : Registry::ListAvailableModules("bch_decoder")) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("bch_decoder", impl.device, impl.runtime, impl.provider);
            Modules::BchDecoder config;
            config.profile = "dvbs2_short";
            ctx.setConfig(config);
            ctx.setInput("bits", bits);
            REQUIRE(ctx.run() == Result::SUCCESS);

            for (U64 row = 0; row < 2; ++row) {
                REQUIRE(ctx.output("valid").at<U8>(row) == 1);
                for (U64 index = 0; index < kPrefix.size(); ++index) {
                    REQUIRE(ctx.output("payload").at<U8>(row, index) == kPrefix[index]);
                }
            }
        }
    }
}

TEST_CASE("BchDecoder - Descrambling matches the CPU on every implementation", "[modules][bch_decoder][descramble]") {
    auto implementations = Registry::ListAvailableModules("bch_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> generator = MakeGenerator(kShortMinimalPolynomials);
    const U64 payloadBytes = kShortCodewordBytes - kShortCheckBytes;

    Tensor bits;
    REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {kRows, kShortCodewordBytes}) == Result::SUCCESS);
    for (U64 row = 0; row < kRows; ++row) {
        U8* codeword = bits.data<U8>() + row * kShortCodewordBytes;
        FillRandomBytes(codeword, kShortCodewordBytes, 31 + static_cast<U32>(row));
        EncodeSystematic(codeword, kShortCodewordBytes, generator);
    }
    FlipBit(bits.data<U8>() + kShortCodewordBytes, 100);

    Modules::BchDecoder config;
    config.profile = "atsc3_16k";
    config.descramble = true;

    TestContext reference("bch_decoder", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    reference.setConfig(config);
    reference.setInput("bits", bits);
    REQUIRE(reference.run() == Result::SUCCESS);
    const Tensor& referencePayload = reference.output("payload");
    const std::vector<U8> expected(referencePayload.data<U8>(), referencePayload.data<U8>() + referencePayload.size());

    for (U64 index = 0; index < payloadBytes; ++index) {
        REQUIRE((expected[index] ^ bits.at<U8>(0, index)) == (expected[2 * payloadBytes + index] ^ bits.at<U8>(2, index)));
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("bch_decoder", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("bits", bits);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& payload = ctx.output("payload");
            for (U64 row = 0; row < kRows; ++row) {
                REQUIRE(ctx.output("valid").at<U8>(row) == 1);
            }
            for (U64 index = 0; index < expected.size(); ++index) {
                REQUIRE(payload.data<U8>()[index] == expected[index]);
            }
        }
    }
}

TEST_CASE("BchDecoder - Packet count attribute limits the decoded rows", "[modules][bch_decoder][attributes]") {
    auto implementations = Registry::ListAvailableModules("bch_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> generator = MakeGenerator(kShortMinimalPolynomials);

    Tensor bits;
    REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {kRows, kShortCodewordBytes}) == Result::SUCCESS);
    for (U64 row = 0; row < kRows; ++row) {
        U8* codeword = bits.data<U8>() + row * kShortCodewordBytes;
        FillRandomBytes(codeword, kShortCodewordBytes, 5 + static_cast<U32>(row));
        EncodeSystematic(codeword, kShortCodewordBytes, generator);
    }
    REQUIRE(bits.setAttribute("packetCount", U64{2}) == Result::SUCCESS);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("bch_decoder", impl.device, impl.runtime, impl.provider);

            Modules::BchDecoder config;
            config.profile = "atsc3_16k";
            ctx.setConfig(config);
            ctx.setInput("bits", bits);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& valid = ctx.output("valid");
            REQUIRE(valid.at<U8>(0) == 1);
            REQUIRE(valid.at<U8>(1) == 1);
            REQUIRE(valid.at<U8>(2) == 0);
        }
    }
}

TEST_CASE("BchDecoder - Offset input views decode the viewed row", "[modules][bch_decoder][offset]") {
    auto implementations = Registry::ListAvailableModules("bch_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> generator = MakeGenerator(kShortMinimalPolynomials);

    Tensor storage;
    REQUIRE(storage.create(DeviceType::CPU, DataType::U8, {2, kShortCodewordBytes}) == Result::SUCCESS);
    FillRandomBytes(storage.data<U8>(), 2 * kShortCodewordBytes, 53);
    EncodeSystematic(storage.data<U8>() + kShortCodewordBytes, kShortCodewordBytes, generator);
    const U8 expected = storage.at<U8>(1, 0);
    FlipBit(storage.data<U8>() + kShortCodewordBytes, 3);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("bch_decoder", impl.device, impl.runtime, impl.provider);

            Modules::BchDecoder config;
            config.profile = "atsc3_16k";
            config.descramble = false;
            ctx.setConfig(config);

            Tensor bits = storage.clone();
            REQUIRE(bits.slice({Token(1), Token()}) == Result::SUCCESS);
            REQUIRE(bits.offset() != 0);
            ctx.setInput("bits", bits);

            REQUIRE(ctx.run() == Result::SUCCESS);

            REQUIRE(ctx.output("valid").at<U8>(0) == 1);
            REQUIRE(ctx.output("payload").at<U8>(0, 0) == expected);
        }
    }
}

TEST_CASE("BchDecoder - Signaling length attribute limits the codeword to the signaling bits",
          "[modules][bch_decoder][signaling]") {
    auto implementations = Registry::ListAvailableModules("bch_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> generator = MakeGenerator(kShortMinimalPolynomials);
    const U64 usedBytes = kSignalingBytes + kShortCheckBytes;

    std::vector<U8> original(kShortCodewordBytes);
    FillRandomBytes(original.data(), original.size(), 41);
    EncodeSystematic(original.data(), usedBytes, generator);

    Tensor bits;
    REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {kRows, kShortCodewordBytes}) == Result::SUCCESS);
    for (U64 row = 0; row < kRows; ++row) {
        std::copy(original.begin(), original.end(), bits.data<U8>() + row * kShortCodewordBytes);
    }
    for (const U64 bit : {U64{5}, U64{90}, U64{usedBytes * kBitsPerByte - 1}}) {
        FlipBit(bits.data<U8>() + kShortCodewordBytes, bit);
    }
    for (U64 bit = 0; bit < kCorrectableErrors + 1; ++bit) {
        FlipBit(bits.data<U8>() + 2 * kShortCodewordBytes, bit * 13);
    }
    REQUIRE(bits.setAttribute("signalingBits", kSignalingBits) == Result::SUCCESS);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("bch_decoder", impl.device, impl.runtime, impl.provider);

            Modules::BchDecoder config;
            config.profile = "atsc3_16k";
            config.descramble = false;
            ctx.setConfig(config);
            ctx.setInput("bits", bits);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& payload = ctx.output("payload");
            const Tensor& valid = ctx.output("valid");
            REQUIRE(valid.at<U8>(0) == 1);
            REQUIRE(valid.at<U8>(1) == 1);
            REQUIRE(valid.at<U8>(2) == 0);
            for (U64 row = 0; row < 2; ++row) {
                for (U64 index = 0; index < kShortCodewordBytes - kShortCheckBytes; ++index) {
                    const U8 expected = (index < kSignalingBytes) ? original[index] : U8{0};
                    REQUIRE(payload.at<U8>(row, index) == expected);
                }
            }
        }
    }
}

TEST_CASE("BchDecoder - Signaling lengths that do not fit fail every row", "[modules][bch_decoder][signaling]") {
    auto implementations = Registry::ListAvailableModules("bch_decoder");
    REQUIRE(!implementations.empty());

    for (const U64 signalingBits : {U64{kShortCodewordBytes * kBitsPerByte}, U64{kSignalingBits + 3}, U64{0}}) {
        Tensor bits;
        REQUIRE(bits.create(DeviceType::CPU, DataType::U8, {kRows, kShortCodewordBytes}) == Result::SUCCESS);
        FillRandomBytes(bits.data<U8>(), bits.size(), 61);
        REQUIRE(bits.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Bits: " << signalingBits
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("bch_decoder", impl.device, impl.runtime, impl.provider);

                Modules::BchDecoder config;
                config.profile = "atsc3_16k";
                ctx.setConfig(config);
                ctx.setInput("bits", bits);

                REQUIRE(ctx.run() == Result::SUCCESS);

                for (U64 row = 0; row < kRows; ++row) {
                    REQUIRE(ctx.output("valid").at<U8>(row) == 0);
                    REQUIRE(ctx.output("payload").at<U8>(row, 0) == 0);
                }
            }
        }
    }
}

TEST_CASE("BchDecoder - Validation rejects invalid settings and shapes", "[modules][bch_decoder][validation]") {
    Tensor shortBits;
    REQUIRE(shortBits.create(DeviceType::CPU, DataType::U8, {kShortCheckBytes}) == Result::SUCCESS);

    Modules::BchDecoder unknownProfile;
    unknownProfile.profile = "dvbs2_64k";
    RequireBchValidationError(unknownProfile, shortBits);

    Modules::BchDecoder shortProfile;
    shortProfile.profile = "atsc3_16k";
    RequireBchValidationError(shortProfile, shortBits);

    Tensor longBits;
    REQUIRE(longBits.create(DeviceType::CPU, DataType::U8, {2048}) == Result::SUCCESS);
    RequireBchValidationError(shortProfile, longBits);

    Tensor floats;
    REQUIRE(floats.create(DeviceType::CPU, DataType::F32, {kShortCodewordBytes}) == Result::SUCCESS);
    RequireBchValidationError(shortProfile, floats);
}
