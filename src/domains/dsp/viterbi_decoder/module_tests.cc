#include <catch2/catch_test_macros.hpp>

#include <any>
#include <array>
#include <bit>
#include <random>
#include <utility>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/viterbi_decoder/module.hh"

using namespace Jetstream;

namespace {

constexpr std::array<U8, 4> kDabPolynomials = {0133, 0171, 0145, 0133};
constexpr std::array<U8, 2> kRateHalfPolynomials = {0171, 0133};
constexpr std::array<U8, 3> kRateThirdPolynomials = {0133, 0171, 0165};
constexpr U64 kTailBits = 6;
constexpr U64 kFicBlocks = 4;
constexpr U64 kFicInfoBits = 768;
constexpr U64 kFicSentBits = 2304;
constexpr std::array<U8, 32> kPi15 = {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
                                      1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0};
constexpr std::array<U8, 32> kPi16 = {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
                                      1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0};
constexpr std::array<U8, 24> kPiTail = {1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0,
                                        1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0};

template<std::size_t Rate>
std::vector<U8> EncodeConvolutional(const std::vector<U8>& infoBits,
                                    const std::array<U8, Rate>& polynomials,
                                    const bool tailBiting) {
    U8 state = 0;
    if (tailBiting) {
        for (U64 index = infoBits.size() - kTailBits; index < infoBits.size(); ++index) {
            state = static_cast<U8>(((infoBits[index] & 1u) << 5) | (state >> 1));
        }
    }

    const U64 stepCount = tailBiting ? infoBits.size() : (infoBits.size() + kTailBits);
    std::vector<U8> codedBits(stepCount * Rate);
    for (U64 step = 0; step < stepCount; ++step) {
        const U8 bit = (step < infoBits.size()) ? (infoBits[step] & 1u) : 0u;
        const U8 shiftRegister = static_cast<U8>((bit << 6) | state);
        for (U64 output = 0; output < Rate; ++output) {
            codedBits[step * Rate + output] =
                static_cast<U8>(std::popcount(static_cast<U8>(shiftRegister & polynomials[output])) & 1);
        }
        state = static_cast<U8>((bit << 5) | (state >> 1));
    }

    return codedBits;
}

std::vector<U8> MakeRandomBits(const U64 count, const U32 seed) {
    std::mt19937 generator(seed);
    std::vector<U8> bits(count);
    for (U8& bit : bits) {
        bit = static_cast<U8>(generator() & 1u);
    }

    return bits;
}

Tensor MakeSoftBits(const std::vector<U8>& codedBits) {
    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::F32, {codedBits.size()}) == Result::SUCCESS);
    for (U64 index = 0; index < codedBits.size(); ++index) {
        input.at<F32>(index) = codedBits[index] ? -1.0f : 1.0f;
    }

    return input;
}

constexpr std::array<const char*, 24> kPuncturingVectors = {
    "11001000100010001000100010001000",
    "11001000100010001100100010001000",
    "11001000110010001100100010001000",
    "11001000110010001100100011001000",
    "11001100110010001100100011001000",
    "11001100110010001100110011001000",
    "11001100110011001100110011001000",
    "11001100110011001100110011001100",
    "11101100110011001100110011001100",
    "11101100110011001110110011001100",
    "11101100111011001110110011001100",
    "11101100111011001110110011101100",
    "11101110111011001110110011101100",
    "11101110111011001110111011101100",
    "11101110111011101110111011101100",
    "11101110111011101110111011101110",
    "11111110111011101110111011101110",
    "11111110111011101111111011101110",
    "11111110111111101111111011101110",
    "11111110111111101111111011111110",
    "11111111111111101111111011111110",
    "11111111111111101111111111111110",
    "11111111111111111111111111111110",
    "11111111111111111111111111111111",
};

std::vector<U8> ServicePattern(const std::vector<U64>& blocks, const std::vector<U64>& vectors) {
    std::vector<U8> pattern;
    for (U64 part = 0; part < blocks.size(); ++part) {
        for (U64 repeat = 0; repeat < blocks[part] * 4; ++repeat) {
            for (const char* bit = kPuncturingVectors[vectors[part] - 1]; *bit != 0; ++bit) {
                pattern.push_back(*bit == '1' ? 1 : 0);
            }
        }
    }
    pattern.insert(pattern.end(), kPiTail.begin(), kPiTail.end());

    return pattern;
}

std::vector<U8> FicPattern() {
    std::vector<U8> pattern;
    for (U64 vector = 0; vector < 21 * 4; ++vector) {
        pattern.insert(pattern.end(), kPi16.begin(), kPi16.end());
    }
    for (U64 vector = 0; vector < 3 * 4; ++vector) {
        pattern.insert(pattern.end(), kPi15.begin(), kPi15.end());
    }
    pattern.insert(pattern.end(), kPiTail.begin(), kPiTail.end());

    return pattern;
}

void RequireViterbiValidationError(const Registry::ModuleRegistration& impl,
                                   const Modules::ViterbiDecoder& config,
                                   const Tensor& input) {
    TensorMap inputs;
    inputs["llrs"].requested("test", "llrs");
    inputs["llrs"].tensor = input;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("viterbi_decoder", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("ViterbiDecoder - DAB rate 1/4 with puncturing and noise", "[modules][viterbi_decoder][dab]") {
    auto implementations = Registry::ListAvailableModules("viterbi_decoder");
    REQUIRE(!implementations.empty());

    constexpr U64 kInfoBits = 256;
    const std::vector<U8> infoBits = MakeRandomBits(kInfoBits, 42);
    const std::vector<U8> codedBits = EncodeConvolutional(infoBits, kDabPolynomials, false);

    std::mt19937 generator(7);
    std::normal_distribution<F32> noise(0.0f, 0.35f);
    std::vector<F32> softBits(codedBits.size());
    for (U64 index = 0; index < codedBits.size(); ++index) {
        const bool punctured = (index & 1u) == 1u && index < kInfoBits * 4;
        softBits[index] = punctured ? 0.0f : (codedBits[index] ? -1.0f : 1.0f) + noise(generator);
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("viterbi_decoder", impl.device, impl.runtime, impl.provider);

            Modules::ViterbiDecoder config;
            config.mode = "dab_r1_4";
            config.packBits = false;
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::F32, {softBits.size()}) == Result::SUCCESS);
            for (U64 index = 0; index < softBits.size(); ++index) {
                input.at<F32>(index) = softBits[index];
            }
            ctx.setInput("llrs", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("bits");
            REQUIRE(output.size() == kInfoBits);
            for (U64 index = 0; index < kInfoBits; ++index) {
                REQUIRE(output.at<U8>(index) == infoBits[index]);
            }
        }
    }
}

TEST_CASE("ViterbiDecoder - DAB FIC puncturing decodes every row on its own", "[modules][viterbi_decoder][dab]") {
    auto implementations = Registry::ListAvailableModules("viterbi_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> pattern = FicPattern();
    std::mt19937 generator(5);
    std::normal_distribution<F32> noise(0.0f, 0.3f);
    std::vector<std::vector<U8>> blocks;
    std::vector<F32> sent;
    for (U64 block = 0; block < kFicBlocks; ++block) {
        blocks.push_back(MakeRandomBits(kFicInfoBits, static_cast<U32>(100 + block)));
        const std::vector<U8> codedBits = EncodeConvolutional(blocks.back(), kDabPolynomials, false);
        REQUIRE(codedBits.size() == pattern.size());
        for (U64 index = 0; index < codedBits.size(); ++index) {
            if (pattern[index]) {
                sent.push_back((codedBits[index] ? -1.0f : 1.0f) + noise(generator));
            }
        }
    }
    REQUIRE(sent.size() == kFicBlocks * kFicSentBits);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("viterbi_decoder", impl.device, impl.runtime, impl.provider);

            Modules::ViterbiDecoder config;
            config.puncturing = "dab_fic";
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::F32, {kFicBlocks, kFicSentBits}) == Result::SUCCESS);
            for (U64 index = 0; index < sent.size(); ++index) {
                input.at<F32>(index / kFicSentBits, index % kFicSentBits) = sent[index];
            }
            ctx.setInput("llrs", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("bits");
            REQUIRE(output.shape() == Shape{kFicBlocks, kFicInfoBits / 8});
            for (U64 block = 0; block < kFicBlocks; ++block) {
                for (U64 bit = 0; bit < kFicInfoBits; ++bit) {
                    INFO("Block " << block << " bit " << bit);
                    REQUIRE(((output.at<U8>(block, bit / 8) >> (7 - bit % 8)) & 1u) == blocks[block][bit]);
                }
            }
        }
    }
}

TEST_CASE("ViterbiDecoder - DAB MSC puncturing follows the service profile", "[modules][viterbi_decoder][dab]") {
    auto implementations = Registry::ListAvailableModules("viterbi_decoder");
    REQUIRE(!implementations.empty());

    constexpr U64 kRows = 4;
    constexpr U64 kValidRows = 3;
    constexpr U64 kCifBits = 55296;
    constexpr U64 kMaximumBytes = 1152;
    const std::vector<std::pair<std::vector<U64>, std::vector<U64>>> profiles = {
        {{3, 4, 26, 3}, {24, 14, 8, 15}},
        {{33, 3}, {8, 7}},
    };

    for (const auto& [blocks, vectors] : profiles) {
        U64 blockCount = 0;
        for (const U64 count : blocks) {
            blockCount += count;
        }
        const U64 infoBits = blockCount * 32;
        const std::vector<U8> pattern = ServicePattern(blocks, vectors);

        std::mt19937 generator(static_cast<U32>(infoBits));
        std::normal_distribution<F32> noise(0.0f, 0.3f);
        std::vector<std::vector<U8>> frames;
        Tensor input;
        REQUIRE(input.create(DeviceType::CPU, DataType::F32, {kRows, kCifBits}) == Result::SUCCESS);
        for (U64 row = 0; row < kRows; ++row) {
            frames.push_back(MakeRandomBits(infoBits, static_cast<U32>(200 + row)));
            const std::vector<U8> codedBits = EncodeConvolutional(frames.back(), kDabPolynomials, false);
            REQUIRE(codedBits.size() == pattern.size());
            U64 sent = 0;
            for (U64 index = 0; index < codedBits.size(); ++index) {
                if (pattern[index]) {
                    input.at<F32>(row, sent++) = (codedBits[index] ? -1.0f : 1.0f) + noise(generator);
                }
            }
        }
        REQUIRE(input.setAttribute("puncturingBlocks", blocks) == Result::SUCCESS);
        REQUIRE(input.setAttribute("puncturingVectors", vectors) == Result::SUCCESS);
        REQUIRE(input.setAttribute("packetCount", kValidRows) == Result::SUCCESS);

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Bits: " << infoBits
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("viterbi_decoder", impl.device, impl.runtime, impl.provider);

                Modules::ViterbiDecoder config;
                config.puncturing = "dab_msc";
                ctx.setConfig(config);
                ctx.setInput("llrs", input);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& output = ctx.output("bits");
                REQUIRE(output.shape() == Shape{kRows, kMaximumBytes});
                REQUIRE(std::any_cast<U64>(output.attribute("bitCount")) == infoBits);
                REQUIRE(std::any_cast<U64>(output.attribute("packetCount")) == kValidRows);
                for (U64 row = 0; row < kRows; ++row) {
                    for (U64 bit = 0; bit < kMaximumBytes * 8; ++bit) {
                        const U8 decoded = (output.at<U8>(row, bit / 8) >> (7 - bit % 8)) & 1u;
                        const U8 expected = (row < kValidRows && bit < infoBits) ? frames[row][bit] : 0;
                        if (decoded != expected) {
                            FAIL("Row " << row << " bit " << bit << " differs.");
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("ViterbiDecoder - DAB MSC puncturing without a profile decodes nothing", "[modules][viterbi_decoder][dab]") {
    for (const auto& impl : Registry::ListAvailableModules("viterbi_decoder")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("viterbi_decoder", impl.device, impl.runtime, impl.provider);

            Modules::ViterbiDecoder config;
            config.puncturing = "dab_msc";
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::F32, {4, 55296}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("puncturingBlocks", std::vector<U64>{3}) == Result::SUCCESS);
            REQUIRE(input.setAttribute("puncturingVectors", std::vector<U64>{25}) == Result::SUCCESS);
            ctx.setInput("llrs", input);

            REQUIRE(ctx.run() == Result::SUCCESS);
            REQUIRE(std::any_cast<U64>(ctx.output("bits").attribute("bitCount")) == 0);
        }
    }
}

TEST_CASE("ViterbiDecoder - Terminated rate 1/2", "[modules][viterbi_decoder][terminated]") {
    auto implementations = Registry::ListAvailableModules("viterbi_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> infoBits = MakeRandomBits(128, 123);
    const std::vector<U8> codedBits = EncodeConvolutional(infoBits, kRateHalfPolynomials, false);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("viterbi_decoder", impl.device, impl.runtime, impl.provider);

            Modules::ViterbiDecoder config;
            config.mode = "r1_2";
            config.packBits = false;
            ctx.setConfig(config);
            Tensor input = MakeSoftBits(codedBits);
            ctx.setInput("llrs", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("bits");
            REQUIRE(output.size() == infoBits.size());
            for (U64 index = 0; index < infoBits.size(); ++index) {
                REQUIRE(output.at<U8>(index) == infoBits[index]);
            }
        }
    }
}

TEST_CASE("ViterbiDecoder - Tail-biting rate 1/3", "[modules][viterbi_decoder][tail-biting]") {
    auto implementations = Registry::ListAvailableModules("viterbi_decoder");
    REQUIRE(!implementations.empty());

    for (const U64 infoBitCount : {U64{24}, U64{128}}) {
        const std::vector<U8> infoBits = MakeRandomBits(infoBitCount, 321);
        const std::vector<U8> codedBits = EncodeConvolutional(infoBits, kRateThirdPolynomials, true);

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Bits: " << infoBitCount
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("viterbi_decoder", impl.device, impl.runtime, impl.provider);

                Modules::ViterbiDecoder config;
                config.mode = "r1_3";
                config.tailBiting = true;
                config.packBits = false;
                ctx.setConfig(config);
                Tensor input = MakeSoftBits(codedBits);
                ctx.setInput("llrs", input);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& output = ctx.output("bits");
                REQUIRE(output.size() == infoBits.size());
                for (U64 index = 0; index < infoBits.size(); ++index) {
                    REQUIRE(output.at<U8>(index) == infoBits[index]);
                }
            }
        }
    }
}

TEST_CASE("ViterbiDecoder - Packed output", "[modules][viterbi_decoder][packed]") {
    auto implementations = Registry::ListAvailableModules("viterbi_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> expectedBytes = {0xDE, 0xAD, 0xBE, 0xEF, 0x12, 0x34, 0x56, 0x78};
    std::vector<U8> infoBits(expectedBytes.size() * 8);
    for (U64 index = 0; index < infoBits.size(); ++index) {
        infoBits[index] = static_cast<U8>((expectedBytes[index >> 3] >> (7 - (index & 7))) & 1u);
    }
    const std::vector<U8> codedBits = EncodeConvolutional(infoBits, kDabPolynomials, false);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("viterbi_decoder", impl.device, impl.runtime, impl.provider);

            Modules::ViterbiDecoder config;
            config.mode = "dab_r1_4";
            config.packBits = true;
            ctx.setConfig(config);
            Tensor input = MakeSoftBits(codedBits);
            ctx.setInput("llrs", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("bits");
            REQUIRE(output.size() == expectedBytes.size());
            for (U64 index = 0; index < expectedBytes.size(); ++index) {
                REQUIRE(output.at<U8>(index) == expectedBytes[index]);
            }
        }
    }
}

TEST_CASE("ViterbiDecoder - Validation rejects invalid modes and lengths",
          "[modules][viterbi_decoder][validation]") {
    auto implementations = Registry::ListAvailableModules("viterbi_decoder");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::F32, {64}) == Result::SUCCESS);

            Modules::ViterbiDecoder invalidMode;
            invalidMode.mode = "r1_5";
            RequireViterbiValidationError(impl, invalidMode, input);

            Tensor oddLength;
            REQUIRE(oddLength.create(DeviceType::CPU, DataType::F32, {65}) == Result::SUCCESS);
            Modules::ViterbiDecoder dabConfig;
            RequireViterbiValidationError(impl, dabConfig, oddLength);

            Tensor shortInput;
            REQUIRE(shortInput.create(DeviceType::CPU, DataType::F32, {24}) == Result::SUCCESS);
            RequireViterbiValidationError(impl, dabConfig, shortInput);

            Tensor wrongType;
            REQUIRE(wrongType.create(DeviceType::CPU, DataType::U8, {64}) == Result::SUCCESS);
            RequireViterbiValidationError(impl, dabConfig, wrongType);

            Tensor cube;
            REQUIRE(cube.create(DeviceType::CPU, DataType::F32, {2, 2, 64}) == Result::SUCCESS);
            RequireViterbiValidationError(impl, dabConfig, cube);

            Tensor ficRow;
            REQUIRE(ficRow.create(DeviceType::CPU, DataType::F32, {kFicSentBits}) == Result::SUCCESS);
            Modules::ViterbiDecoder unknownPuncturing;
            unknownPuncturing.puncturing = "dab_uep";
            RequireViterbiValidationError(impl, unknownPuncturing, ficRow);

            Modules::ViterbiDecoder ficHalfRate;
            ficHalfRate.mode = "r1_2";
            ficHalfRate.puncturing = "dab_fic";
            RequireViterbiValidationError(impl, ficHalfRate, ficRow);

            Modules::ViterbiDecoder ficTailBiting;
            ficTailBiting.puncturing = "dab_fic";
            ficTailBiting.tailBiting = true;
            RequireViterbiValidationError(impl, ficTailBiting, ficRow);

            Tensor serviceRow;
            REQUIRE(serviceRow.create(DeviceType::CPU, DataType::F32, {55296}) == Result::SUCCESS);
            Modules::ViterbiDecoder serviceConfig;
            serviceConfig.puncturing = "dab_msc";
            RequireViterbiValidationError(impl, serviceConfig, serviceRow);

            Tensor ficShort;
            REQUIRE(ficShort.create(DeviceType::CPU, DataType::F32, {kFicSentBits - 4}) == Result::SUCCESS);
            Modules::ViterbiDecoder ficConfig;
            ficConfig.puncturing = "dab_fic";
            RequireViterbiValidationError(impl, ficConfig, ficShort);
        }
    }
}
