#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/ldpc_decoder/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kLongCodewordBits = 64800;
constexpr U64 kLongInfoBytes = 5400;
constexpr U64 kShortCodewordBits = 16200;
constexpr U64 kShortInfoBytes = 405;
constexpr U64 kBatches = 2;
constexpr U64 kLongFlippedBits = 150;
constexpr U64 kShortFlippedBits = 80;
constexpr U64 kRecoverableFlippedBits = 40;
constexpr F32 kZeroBitLlr = 4.0f;
constexpr F32 kFlippedBitLlr = -2.5f;
constexpr U64 kGroupBits = 360;
constexpr U64 kInfoBits = 3240;
constexpr U64 kFirstParityBits = 1080;
constexpr U64 kSecondParityBits = 11880;
constexpr U64 kParityBits = kFirstParityBits + kSecondParityBits;
constexpr U64 kFirstParityStep = 3;
constexpr U64 kSecondParityStep = 33;
constexpr U64 kInfoGroups = 9;
constexpr U64 kMediumInfoBits = 6480;
constexpr U64 kMediumParityBits = 9720;
constexpr U64 kMediumParityStep = 27;
constexpr U64 kBchCheckBits = 168;
constexpr U64 kBasicSignalingBits = 200;
constexpr U64 kBasicOuterBytes = 46;
constexpr F32 kSignalingAmplitude = 2.0f;
constexpr U64 kSignalingFlipSpacing = 100;
constexpr F32 kMediumSignalingAmplitude = 8.0f;
constexpr F32 kMediumSignalingFlipScale = -0.1f;
constexpr U64 kMediumSignalingFlipSpacing = 250;
constexpr F32 kMediumSignalingScaleFactor = 0.95f;
constexpr U64 kSignalingIterations = 400;

const std::vector<std::vector<U32>> kShortCodeAddresses = {
    {8, 372, 841, 4522, 5253, 7430, 8542, 9822, 10550, 11896, 11988},
    {80, 255, 667, 1511, 3549, 5239, 5422, 5497, 7157, 7854, 11267},
    {257, 406, 792, 2916, 3072, 3214, 3638, 4090, 8175, 8892, 9003},
    {80, 150, 346, 1883, 6838, 7818, 9482, 10366, 10514, 11468, 12341},
    {32, 100, 978, 3493, 6751, 7787, 8496, 10170, 10318, 10451, 12561},
    {504, 803, 856, 2048, 6775, 7631, 8110, 8221, 8371, 9443, 10990},
    {152, 283, 696, 1164, 4514, 4649, 7260, 7370, 11925, 11986, 12092},
    {127, 1034, 1044, 1842, 3184, 3397, 5931, 7577, 11898, 12339, 12689},
    {107, 513, 979, 3934, 4374, 4658, 7286, 7809, 8830, 10804, 10893},
    {2045, 2499, 7197, 8887, 9420, 9922, 10132, 10540, 10816, 11876},
    {2932, 6241, 7136, 7835, 8541, 9403, 9817, 11679, 12377, 12810},
    {2211, 2288, 3937, 4310, 5952, 6597, 9692, 10445, 11064, 11272},
};

const std::vector<std::vector<U32>> kMediumCodeAddresses = {
    {27, 430, 519, 828, 1897, 1943, 2513, 2600, 2640, 3310, 3415, 4266, 5044, 5100, 5328, 5483, 5928, 6204, 6392, 6416, 6602, 7019, 7415, 7623, 8112, 8485, 8724, 8994, 9445, 9667},
    {27, 174, 188, 631, 1172, 1427, 1779, 2217, 2270, 2601, 2813, 3196, 3582, 3895, 3908, 3948, 4463, 4955, 5120, 5809, 5988, 6478, 6604, 7096, 7673, 7735, 7795, 8925, 9613, 9670},
    {27, 370, 617, 852, 910, 1030, 1326, 1521, 1606, 2118, 2248, 2909, 3214, 3413, 3623, 3742, 3752, 4317, 4694, 5300, 5687, 6039, 6100, 6232, 6491, 6621, 6860, 7304, 8542, 8634},
    {990, 1753, 7635, 8540},
    {933, 1415, 5666, 8745},
    {27, 6567, 8707, 9216},
    {2341, 8692, 9580, 9615},
    {260, 1092, 5839, 6080},
    {352, 3750, 4847, 7726},
    {4610, 6580, 9506, 9597},
    {2512, 2974, 4814, 9348},
    {1461, 4021, 5060, 7009},
    {1796, 2883, 5553, 8306},
    {1249, 5422, 7057},
    {3965, 6968, 9422},
    {1498, 2931, 5092},
    {27, 1090, 6215},
    {26, 4232, 6354},
};

struct SignalingMode {
    std::string profile;
    U64 mode;
    bool mediumRate;
    U64 modulationBits;
    U64 maximumSignalingBits;
    std::vector<U32> shorteningOrder;
    std::vector<U32> parityOrder;
    U64 repetitionNumerator;
    U64 repetitionDenominator;
    I64 repetitionOffset;
    U64 puncturingNumerator;
    U64 puncturingDenominator;
    U64 puncturingOffset;
};

const std::vector<U32> kBasicShortening = {4, 1, 5, 2, 8, 6, 0, 7, 3};
const std::vector<U32> kBasicParity = {
    20, 23, 25, 32, 38, 41, 18, 9, 10, 11, 31, 24, 14, 15, 26, 40, 33, 19,
    28, 34, 16, 39, 27, 30, 21, 44, 43, 35, 42, 36, 12, 13, 29, 22, 37, 17,
};

std::vector<SignalingMode> BasicModes() {
    const std::array<std::pair<U64, U64>, 7> modulationAndPuncturing = {{
        {2, 9360}, {2, 11460}, {2, 12360}, {4, 12292}, {6, 12350}, {8, 12432}, {8, 12776},
    }};

    std::vector<SignalingMode> modes;
    for (U64 index = 0; index < modulationAndPuncturing.size(); ++index) {
        const I64 repetition = (index == 0) ? 3672 : 0;
        modes.push_back({"atsc3_l1_basic", index + 1, false, modulationAndPuncturing[index].first,
                         kBasicSignalingBits, kBasicShortening, kBasicParity, 0, 1, repetition, 0, 1,
                         modulationAndPuncturing[index].second});
    }

    return modes;
}

std::vector<SignalingMode> DetailModes() {
    return {
        {"atsc3_l1_detail", 1, false, 2, 2352, {7, 8, 5, 4, 1, 2, 6, 3, 0},
         {16, 22, 27, 30, 37, 44, 20, 23, 25, 32, 38, 41, 9, 10, 17, 18, 21, 33,
          35, 14, 28, 12, 15, 19, 11, 24, 29, 34, 36, 13, 40, 43, 31, 26, 39, 42},
         61, 16, -508, 7, 2, 0},
        {"atsc3_l1_detail", 2, false, 2, 3072, {6, 1, 7, 8, 0, 2, 4, 3, 5},
         {9, 31, 23, 10, 11, 25, 43, 29, 36, 16, 27, 34, 26, 18, 37, 15, 13, 17,
          35, 21, 20, 24, 44, 12, 22, 40, 19, 32, 38, 41, 30, 33, 14, 28, 39, 42},
         0, 1, 0, 2, 1, 6036},
        {"atsc3_l1_detail", 3, true, 2, 6312,
         {0, 12, 15, 13, 2, 5, 7, 9, 8, 6, 16, 10, 14, 1, 17, 11, 4, 3},
         {19, 37, 30, 42, 23, 44, 27, 40, 21, 34, 25, 32, 29, 24,
          26, 35, 39, 20, 18, 43, 31, 36, 38, 22, 33, 28, 41},
         0, 1, 0, 11, 16, 4653},
        {"atsc3_l1_detail", 4, true, 4, 6312,
         {0, 15, 5, 16, 17, 1, 6, 13, 11, 4, 7, 12, 8, 14, 2, 3, 9, 10},
         {20, 35, 42, 39, 26, 23, 30, 18, 28, 37, 32, 27, 44, 43,
          41, 40, 38, 36, 34, 33, 31, 29, 25, 24, 22, 21, 19},
         0, 1, 0, 29, 32, 3200},
        {"atsc3_l1_detail", 5, true, 6, 6312,
         {2, 4, 5, 17, 9, 7, 1, 6, 15, 8, 10, 14, 16, 0, 11, 13, 12, 3},
         {19, 37, 33, 26, 40, 43, 22, 29, 24, 35, 44, 31, 27, 20,
          21, 39, 25, 42, 34, 18, 32, 38, 23, 30, 28, 36, 41},
         0, 1, 0, 3, 4, 4284},
        {"atsc3_l1_detail", 6, true, 8, 6312,
         {0, 15, 5, 16, 17, 1, 6, 13, 11, 4, 7, 12, 8, 14, 2, 3, 9, 10},
         {20, 35, 42, 39, 26, 23, 30, 18, 28, 37, 32, 27, 44, 43,
          41, 40, 38, 36, 34, 33, 31, 29, 25, 24, 22, 21, 19},
         0, 1, 0, 11, 16, 4900},
        {"atsc3_l1_detail", 7, true, 8, 6312,
         {15, 7, 8, 11, 5, 10, 16, 4, 12, 3, 0, 6, 9, 1, 14, 17, 2, 13},
         {44, 23, 29, 33, 24, 28, 21, 27, 42, 18, 22, 31, 32, 37,
          43, 30, 25, 35, 20, 34, 39, 36, 19, 41, 40, 26, 38},
         0, 1, 0, 49, 256, 8246},
    };
}

std::vector<U8> EncodeMediumCode(const std::vector<U8>& info) {
    std::vector<U8> parity(kMediumParityBits, 0);
    for (U64 index = 0; index < kMediumInfoBits; ++index) {
        if (info[index] == 0) {
            continue;
        }
        const U64 row = index / kGroupBits;
        const U64 offset = index % kGroupBits;
        for (const U64 address : kMediumCodeAddresses[row]) {
            parity[(address + offset * kMediumParityStep) % kMediumParityBits] ^= 1;
        }
    }
    for (U64 index = 1; index < kMediumParityBits; ++index) {
        parity[index] ^= parity[index - 1];
    }

    std::vector<U8> codeword(info);
    codeword.resize(kMediumInfoBits + kMediumParityBits, 0);
    for (U64 group = 0; group < kGroupBits; ++group) {
        for (U64 step = 0; step < kMediumParityStep; ++step) {
            codeword[kMediumInfoBits + kGroupBits * step + group] = parity[kMediumParityStep * group + step];
        }
    }

    return codeword;
}

std::vector<U8> EncodeShortCode(const std::vector<U8>& info) {
    std::vector<U8> parity(kParityBits, 0);
    const auto accumulate = [&parity](const U64 row, const U64 offset, const U8 bit) {
        if (bit == 0) {
            return;
        }
        for (const U64 address : kShortCodeAddresses[row]) {
            const U64 target = (address < kFirstParityBits)
                ? (address + offset * kFirstParityStep) % kFirstParityBits
                : kFirstParityBits + (address - kFirstParityBits + offset * kSecondParityStep) % kSecondParityBits;
            parity[target] ^= 1;
        }
    };

    for (U64 index = 0; index < kInfoBits; ++index) {
        accumulate(index / kGroupBits, index % kGroupBits, info[index]);
    }
    for (U64 index = 1; index < kFirstParityBits; ++index) {
        parity[index] ^= parity[index - 1];
    }

    std::vector<U8> codeword(info);
    codeword.resize(kInfoBits + kParityBits, 0);
    for (U64 group = 0; group < kGroupBits; ++group) {
        for (U64 step = 0; step < kFirstParityStep; ++step) {
            codeword[kInfoBits + kGroupBits * step + group] = parity[kFirstParityStep * group + step];
        }
    }
    for (U64 index = 0; index < kFirstParityBits; ++index) {
        accumulate(kInfoGroups + index / kGroupBits, index % kGroupBits, codeword[kInfoBits + index]);
    }
    for (U64 group = 0; group < kGroupBits; ++group) {
        for (U64 step = 0; step < kSecondParityStep; ++step) {
            codeword[kInfoBits + kFirstParityBits + kGroupBits * step + group] =
                parity[kFirstParityBits + kSecondParityStep * group + step];
        }
    }

    return codeword;
}

std::vector<F32> TransmitSignaling(const SignalingMode& mode, const std::vector<U8>& outer, const U32 seed) {
    const U64 infoBits = mode.mediumRate ? kMediumInfoBits : kInfoBits;
    const U64 parityBits = mode.mediumRate ? kMediumParityBits : kParityBits;
    const U64 outerBits = outer.size();
    const U64 shortened = infoBits - outerBits;
    const U64 paddedGroups = shortened / kGroupBits;

    std::vector<bool> padded(infoBits, false);
    for (U64 index = 0; index < paddedGroups; ++index) {
        std::fill_n(padded.begin() + mode.shorteningOrder[index] * kGroupBits, kGroupBits, true);
    }
    if (shortened % kGroupBits != 0) {
        std::fill_n(padded.begin() + mode.shorteningOrder[paddedGroups] * kGroupBits, shortened % kGroupBits, true);
    }

    std::vector<U8> info(infoBits, 0);
    U64 cursor = 0;
    for (U64 index = 0; index < infoBits; ++index) {
        if (!padded[index]) {
            info[index] = outer[cursor++];
        }
    }
    const std::vector<U8> codeword = mode.mediumRate ? EncodeMediumCode(info) : EncodeShortCode(info);

    std::vector<U8> permutedParity;
    for (const U32 group : mode.parityOrder) {
        permutedParity.insert(permutedParity.end(), codeword.begin() + group * kGroupBits,
                              codeword.begin() + (group + 1) * kGroupBits);
    }

    const U64 repeated = static_cast<U64>(2 * static_cast<I64>((mode.repetitionNumerator * outerBits) /
                                                               mode.repetitionDenominator) + mode.repetitionOffset);
    const U64 puncturedTemporary = (mode.puncturingNumerator * shortened) / mode.puncturingDenominator +
                                   mode.puncturingOffset;
    const U64 encodedTemporary = outerBits + parityBits - puncturedTemporary;
    const U64 encoded = (encodedTemporary + mode.modulationBits - 1) / mode.modulationBits * mode.modulationBits;
    const U64 punctured = puncturedTemporary - (encoded - encodedTemporary);

    std::vector<U8> stream(outer);
    for (U64 index = 0; index < repeated; ++index) {
        stream.push_back(permutedParity[index % parityBits]);
    }
    stream.insert(stream.end(), permutedParity.begin(),
                  permutedParity.begin() + static_cast<std::ptrdiff_t>(parityBits - punctured));

    const F32 amplitude = mode.mediumRate ? kMediumSignalingAmplitude : kSignalingAmplitude;
    const U64 rows = stream.size() / mode.modulationBits;
    std::vector<F32> llrs(stream.size());
    for (U64 row = 0; row < rows; ++row) {
        for (U64 lane = 0; lane < mode.modulationBits; ++lane) {
            const U64 column = (mode.modulationBits == 2) ? lane : (row + lane) % mode.modulationBits;
            llrs[row * mode.modulationBits + lane] =
                stream[column * rows + row] ? -amplitude : amplitude;
        }
    }

    const U64 flipSpacing = mode.mediumRate ? kMediumSignalingFlipSpacing : kSignalingFlipSpacing;
    const F32 flipScale = mode.mediumRate ? kMediumSignalingFlipScale : -0.5f;
    std::mt19937 generator(seed);
    std::uniform_int_distribution<U64> position(0, llrs.size() - 1);
    for (U64 flip = 0; flip < llrs.size() / flipSpacing; ++flip) {
        llrs[position(generator)] *= flipScale;
    }

    return llrs;
}

std::vector<U8> RandomBits(const U64 count, const U32 seed) {
    std::mt19937 generator(seed);
    std::vector<U8> bits(count);
    for (U8& bit : bits) {
        bit = static_cast<U8>(generator() & 1u);
    }

    return bits;
}

void RequirePackedBits(const Tensor& bits, const std::vector<U8>& expected) {
    for (U64 index = 0; index < bits.size() * 8; ++index) {
        const U8 bit = (bits.data<U8>()[index / 8] >> (7 - index % 8)) & 1u;
        REQUIRE(bit == ((index < expected.size()) ? expected[index] : 0));
    }
}

void FillNoisyZeroCodeword(F32* row,
                           const U64 codewordBits,
                           const U64 flippedBits,
                           const U32 seed) {
    for (U64 index = 0; index < codewordBits; ++index) {
        row[index] = kZeroBitLlr;
    }

    std::mt19937 generator(seed);
    std::uniform_int_distribution<U64> position(0, codewordBits - 1);
    for (U64 flip = 0; flip < flippedBits; ++flip) {
        row[position(generator)] = kFlippedBitLlr;
    }
}

void FillRandomSigns(F32* row,
                     const U64 codewordBits,
                     const U32 seed) {
    std::mt19937 generator(seed);
    for (U64 index = 0; index < codewordBits; ++index) {
        row[index] = (generator() & 1u) ? -1.0f : 1.0f;
    }
}

void RequireZeroBytes(const Tensor& bits,
                      const U64 row,
                      const U64 infoBytes) {
    for (U64 index = 0; index < infoBytes; ++index) {
        REQUIRE(bits.data<U8>()[row * infoBytes + index] == 0);
    }
}

void RequireLdpcValidationError(const Registry::ModuleRegistration& impl,
                                const Modules::LdpcDecoder& config,
                                const Tensor& llrs) {
    TensorMap inputs;
    inputs["llrs"].requested("test", "llrs");
    inputs["llrs"].tensor = llrs;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("ldpc_decoder", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("LdpcDecoder - 64K 10/15 corrects flipped bits", "[modules][ldpc_decoder][64k]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    Tensor llrs;
    REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {kBatches, kLongCodewordBits}) == Result::SUCCESS);
    for (U64 row = 0; row < kBatches; ++row) {
        FillNoisyZeroCodeword(llrs.data<F32>() + row * kLongCodewordBits, kLongCodewordBits, kLongFlippedBits, 7 + row);
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);

            Modules::LdpcDecoder config;
            config.profile = "atsc3_64k_10_15";
            config.maxIterations = 15;
            ctx.setConfig(config);
            ctx.setInput("llrs", llrs);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& bits = ctx.output("bits");
            const Tensor& failedChecks = ctx.output("failedChecks");
            REQUIRE(bits.shape() == Shape{kBatches, kLongInfoBytes});
            REQUIRE(failedChecks.shape() == Shape{kBatches});
            for (U64 row = 0; row < kBatches; ++row) {
                REQUIRE(failedChecks.at<U32>(row) == 0);
                RequireZeroBytes(bits, row, kLongInfoBytes);
            }
        }
    }
}

TEST_CASE("LdpcDecoder - 16K 3/15 corrects flipped bits", "[modules][ldpc_decoder][16k]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    Tensor llrs;
    REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {kBatches, kShortCodewordBits}) == Result::SUCCESS);
    for (U64 row = 0; row < kBatches; ++row) {
        FillNoisyZeroCodeword(llrs.data<F32>() + row * kShortCodewordBits, kShortCodewordBits, kShortFlippedBits, 17 + row);
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);

            Modules::LdpcDecoder config;
            config.profile = "atsc3_16k_3_15";
            config.maxIterations = 15;
            ctx.setConfig(config);
            ctx.setInput("llrs", llrs);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& bits = ctx.output("bits");
            const Tensor& failedChecks = ctx.output("failedChecks");
            REQUIRE(bits.shape() == Shape{kBatches, kShortInfoBytes});
            for (U64 row = 0; row < kBatches; ++row) {
                REQUIRE(failedChecks.at<U32>(row) == 0);
                RequireZeroBytes(bits, row, kShortInfoBytes);
            }
        }
    }
}

TEST_CASE("LdpcDecoder - Undecodable rows report failed checks", "[modules][ldpc_decoder][failed]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    Tensor llrs;
    REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {kBatches, kShortCodewordBits}) == Result::SUCCESS);
    FillNoisyZeroCodeword(llrs.data<F32>(), kShortCodewordBits, kRecoverableFlippedBits, 3);
    FillRandomSigns(llrs.data<F32>() + kShortCodewordBits, kShortCodewordBits, 11);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);

            Modules::LdpcDecoder config;
            config.profile = "atsc3_16k_3_15";
            config.maxIterations = 5;
            ctx.setConfig(config);
            ctx.setInput("llrs", llrs);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& failedChecks = ctx.output("failedChecks");
            REQUIRE(failedChecks.at<U32>(0) == 0);
            REQUIRE(failedChecks.at<U32>(1) > 0);
            RequireZeroBytes(ctx.output("bits"), 0, kShortInfoBytes);
        }
    }
}

TEST_CASE("LdpcDecoder - Mixed codewords retain exact bits and failed checks across batches",
          "[modules][ldpc_decoder][64k][failed]") {
    constexpr U64 kRows = 35;
    constexpr U64 kPatternRows = 3;
    constexpr U32 kFirstColumnDegree = 14;
    const auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    Tensor pattern;
    REQUIRE(pattern.create(DeviceType::CPU, DataType::F32, {kPatternRows, kLongCodewordBits}) == Result::SUCCESS);
    FillNoisyZeroCodeword(pattern.data<F32>(), kLongCodewordBits, kRecoverableFlippedBits, 7);
    std::fill_n(pattern.data<F32>() + kLongCodewordBits, kLongCodewordBits, 0.0f);
    pattern.at<F32>(1, 0) = kFlippedBitLlr;
    FillRandomSigns(pattern.data<F32>() + 2 * kLongCodewordBits, kLongCodewordBits, 11);

    Modules::LdpcDecoder config;
    config.profile = "atsc3_64k_10_15";
    config.maxIterations = 5;
    config.scaleFactor = 1.0f;

    TestContext reference("ldpc_decoder", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    reference.setConfig(config);
    reference.setInput("llrs", pattern);
    REQUIRE(reference.run() == Result::SUCCESS);
    const Tensor& expectedBits = reference.output("bits");
    const Tensor& expectedChecks = reference.output("failedChecks");
    REQUIRE(expectedChecks.at<U32>(0) == 0);
    REQUIRE(expectedChecks.at<U32>(1) == kFirstColumnDegree);
    REQUIRE(expectedChecks.at<U32>(2) > kFirstColumnDegree);

    Tensor llrs;
    REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {kRows, kLongCodewordBits}) == Result::SUCCESS);
    for (U64 row = 0; row < kRows; ++row) {
        std::copy_n(pattern.data<F32>() + (row % kPatternRows) * kLongCodewordBits,
                    kLongCodewordBits,
                    llrs.data<F32>() + row * kLongCodewordBits);
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(config);
            ctx.setInput("llrs", llrs);
            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& bits = ctx.output("bits");
            const Tensor& failedChecks = ctx.output("failedChecks");
            REQUIRE(bits.shape() == Shape{kRows, kLongInfoBytes});
            REQUIRE(failedChecks.shape() == Shape{kRows});
            for (U64 row = 0; row < kRows; ++row) {
                INFO(row);
                const U64 patternRow = row % kPatternRows;
                const U8* expected = expectedBits.data<U8>() + patternRow * kLongInfoBytes;
                REQUIRE(failedChecks.at<U32>(row) == expectedChecks.at<U32>(patternRow));
                REQUIRE(std::equal(expected, expected + kLongInfoBytes, bits.data<U8>() + row * kLongInfoBytes));
            }
        }
    }
}

TEST_CASE("LdpcDecoder - Ties, erasures and strong signs decode across the check degree boundary",
          "[modules][ldpc_decoder][64k][offset]") {
    constexpr U64 kRows = 5;
    constexpr U64 kIterations = 3;
    constexpr F32 kLlrStep = 0.25f;
    constexpr F32 kStrongLlr = 32.0f;
    const auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    Tensor storage;
    REQUIRE(storage.create(DeviceType::CPU, DataType::F32, {kRows + 1, kLongCodewordBits}) == Result::SUCCESS);
    std::fill_n(storage.data<F32>(), storage.size(), kStrongLlr);
    std::mt19937 generator(71);
    for (U64 bit = 0; bit < kLongCodewordBits; ++bit) {
        const F32 sign = (generator() & 1u) ? -1.0f : 1.0f;
        storage.at<F32>(1, bit) = sign * kLlrStep;
        storage.at<F32>(2, bit) = sign * kLlrStep * (generator() % 4);
        storage.at<F32>(3, bit) = sign * kLlrStep * (1 + generator() % 8);
    }
    storage.at<F32>(4, 0) = -kStrongLlr;
    storage.at<F32>(5, kLongCodewordBits - 1) = -(kStrongLlr - kLlrStep);

    Tensor llrs = storage.clone();
    REQUIRE(llrs.slice({Token(U64{1}, kRows + 1), Token()}) == Result::SUCCESS);
    REQUIRE(llrs.offset() == kLongCodewordBits);

    for (const auto* profile : {"atsc3_64k_10_15", "atsc3_64k_11_15"}) {
        Modules::LdpcDecoder config;
        config.profile = profile;
        config.maxIterations = kIterations;
        config.scaleFactor = 1.0f;

        TestContext reference("ldpc_decoder", DeviceType::CPU, RuntimeType::NATIVE, "generic");
        reference.setConfig(config);
        reference.setInput("llrs", llrs);
        REQUIRE(reference.run() == Result::SUCCESS);
        const Tensor& expectedBits = reference.output("bits");
        const Tensor& expectedChecks = reference.output("failedChecks");
        REQUIRE(expectedChecks.at<U32>(0) > 0);
        REQUIRE(expectedChecks.at<U32>(3) == 0);
        REQUIRE(expectedChecks.at<U32>(4) == 0);

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Profile: " << profile
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);
                ctx.setConfig(config);
                ctx.setInput("llrs", llrs);
                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& bits = ctx.output("bits");
                const Tensor& failedChecks = ctx.output("failedChecks");
                REQUIRE(bits.shape() == expectedBits.shape());
                REQUIRE(failedChecks.shape() == Shape{kRows});
                for (U64 row = 0; row < kRows; ++row) {
                    INFO(row);
                    const U64 offset = row * bits.shape(1);
                    const U8* expected = expectedBits.data<U8>() + offset;
                    REQUIRE(failedChecks.at<U32>(row) == expectedChecks.at<U32>(row));
                    REQUIRE(std::equal(expected, expected + bits.shape(1), bits.data<U8>() + offset));
                }
            }
        }
    }
}

TEST_CASE("LdpcDecoder - Offset input views decode the viewed row", "[modules][ldpc_decoder][offset]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);

            Modules::LdpcDecoder config;
            config.profile = "atsc3_16k_3_15";
            config.maxIterations = 10;
            ctx.setConfig(config);

            Tensor storage;
            REQUIRE(storage.create(DeviceType::CPU, DataType::F32, {kBatches, kShortCodewordBits}) == Result::SUCCESS);
            FillRandomSigns(storage.data<F32>(), kShortCodewordBits, 5);
            FillNoisyZeroCodeword(storage.data<F32>() + kShortCodewordBits, kShortCodewordBits, kRecoverableFlippedBits, 9);

            Tensor llrs = storage.clone();
            REQUIRE(llrs.slice({Token(1), Token()}) == Result::SUCCESS);
            REQUIRE(llrs.offset() != 0);
            ctx.setInput("llrs", llrs);

            REQUIRE(ctx.run() == Result::SUCCESS);

            REQUIRE(ctx.output("bits").shape() == Shape{kShortInfoBytes});
            REQUIRE(ctx.output("failedChecks").at<U32>(0) == 0);
            RequireZeroBytes(ctx.output("bits"), 0, kShortInfoBytes);
        }
    }
}

TEST_CASE("LdpcDecoder - Validation rejects invalid settings and shapes",
          "[modules][ldpc_decoder][validation]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Tensor llrs;
            REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {kShortCodewordBits}) == Result::SUCCESS);

            Modules::LdpcDecoder shortProfile;
            shortProfile.profile = "atsc3_16k_3_15";

            Modules::LdpcDecoder unknownProfile = shortProfile;
            unknownProfile.profile = "dvbs2_64k_1_2";
            RequireLdpcValidationError(impl, unknownProfile, llrs);

            Modules::LdpcDecoder zeroIterations = shortProfile;
            zeroIterations.maxIterations = 0;
            RequireLdpcValidationError(impl, zeroIterations, llrs);

            Modules::LdpcDecoder tooManyIterations = shortProfile;
            tooManyIterations.maxIterations = 501;
            RequireLdpcValidationError(impl, tooManyIterations, llrs);

            Modules::LdpcDecoder zeroScale = shortProfile;
            zeroScale.scaleFactor = 0.0f;
            RequireLdpcValidationError(impl, zeroScale, llrs);

            Modules::LdpcDecoder largeScale = shortProfile;
            largeScale.scaleFactor = 1.5f;
            RequireLdpcValidationError(impl, largeScale, llrs);

            Modules::LdpcDecoder nanScale = shortProfile;
            nanScale.scaleFactor = std::nanf("");
            RequireLdpcValidationError(impl, nanScale, llrs);

            Modules::LdpcDecoder longProfile;
            RequireLdpcValidationError(impl, longProfile, llrs);

            Tensor wrongType;
            REQUIRE(wrongType.create(DeviceType::CPU, DataType::CF32, {kShortCodewordBits}) == Result::SUCCESS);
            RequireLdpcValidationError(impl, shortProfile, wrongType);

            Modules::LdpcDecoder basic;
            basic.profile = "atsc3_l1_basic";
            RequireLdpcValidationError(impl, basic, llrs);

            Tensor basicLlrs;
            REQUIRE(basicLlrs.create(DeviceType::CPU, DataType::F32, {7640}) == Result::SUCCESS);
            Modules::LdpcDecoder basicModeZero = basic;
            basicModeZero.signalingMode = 0;
            RequireLdpcValidationError(impl, basicModeZero, basicLlrs);

            Modules::LdpcDecoder basicModeEight = basic;
            basicModeEight.signalingMode = 8;
            RequireLdpcValidationError(impl, basicModeEight, basicLlrs);

            Modules::LdpcDecoder detailModeZero;
            detailModeZero.profile = "atsc3_l1_detail";
            detailModeZero.signalingMode = 0;
            RequireLdpcValidationError(impl, detailModeZero, llrs);

            Modules::LdpcDecoder detailModeEight;
            detailModeEight.profile = "atsc3_l1_detail";
            detailModeEight.signalingMode = 8;
            RequireLdpcValidationError(impl, detailModeEight, llrs);
        }
    }
}

TEST_CASE("LdpcDecoder - L1-Basic modes recover the outer bits", "[modules][ldpc_decoder][signaling]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    for (const auto& mode : BasicModes()) {
        const std::vector<U8> outer = RandomBits(kBasicSignalingBits + kBchCheckBits, 100 + mode.mode);
        const std::vector<F32> stream = TransmitSignaling(mode, outer, 200 + mode.mode);

        Tensor llrs;
        REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {stream.size()}) == Result::SUCCESS);
        std::copy(stream.begin(), stream.end(), llrs.data<F32>());

        for (const auto& impl : implementations) {
            DYNAMIC_SECTION("Mode: " << mode.mode
                            << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);

                Modules::LdpcDecoder config;
                config.profile = mode.profile;
                config.signalingMode = mode.mode;
                config.maxIterations = kSignalingIterations;
                ctx.setConfig(config);
                ctx.setInput("llrs", llrs);

                REQUIRE(ctx.run() == Result::SUCCESS);

                const Tensor& bits = ctx.output("bits");
                REQUIRE(bits.shape() == Shape{kBasicOuterBytes});
                REQUIRE(ctx.output("failedChecks").at<U32>(0) == 0);
                RequirePackedBits(bits, outer);
            }
        }
    }
}

TEST_CASE("LdpcDecoder - L1-Detail modes follow the signaling size attribute",
          "[modules][ldpc_decoder][signaling]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    constexpr std::array<U64, 5> kDetailSizes = {200, 600, 1192, 2352, 4096};
    for (const auto& mode : DetailModes()) {
        for (const U64 signalingBits : kDetailSizes) {
            if (signalingBits > mode.maximumSignalingBits || (mode.mode == 7 && signalingBits < 600)) {
                continue;
            }
            const std::vector<U8> outer = RandomBits(signalingBits + kBchCheckBits, 300 + signalingBits);
            const std::vector<F32> stream = TransmitSignaling(mode, outer, 400 + signalingBits);
            const U64 capacity = stream.size() + 64;

            Tensor llrs;
            REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {capacity}) == Result::SUCCESS);
            std::fill_n(llrs.data<F32>(), capacity, 0.0f);
            std::copy(stream.begin(), stream.end(), llrs.data<F32>());
            REQUIRE(llrs.setAttribute("signalingBits", signalingBits) == Result::SUCCESS);

            for (const auto& impl : implementations) {
                DYNAMIC_SECTION("Mode: " << mode.mode
                                << " Bits: " << signalingBits
                                << " Device: " << impl.device
                                << " Runtime: " << impl.runtime
                                << " Provider: " << impl.provider) {
                    TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);

                    Modules::LdpcDecoder config;
                    config.profile = mode.profile;
                    config.signalingMode = mode.mode;
                    config.maxIterations = kSignalingIterations;
                    if (mode.mediumRate) {
                        config.scaleFactor = kMediumSignalingScaleFactor;
                    }
                    ctx.setConfig(config);
                    ctx.setInput("llrs", llrs);

                    REQUIRE(ctx.run() == Result::SUCCESS);

                    const Tensor& bits = ctx.output("bits");
                    REQUIRE(bits.shape() == Shape{(mode.maximumSignalingBits + kBchCheckBits) / 8});
                    REQUIRE(ctx.output("failedChecks").at<U32>(0) == 0);
                    RequirePackedBits(bits, outer);
                }
            }
        }
    }
}

TEST_CASE("LdpcDecoder - Short L1-Detail mode 7 messages keep their bits while the parity tail is open",
          "[modules][ldpc_decoder][signaling]") {
    constexpr U64 kShortSignalingBits = 200;
    const auto modes = DetailModes();
    const auto& mode = modes.back();
    REQUIRE(mode.mode == 7);
    const std::vector<U8> outer = RandomBits(kShortSignalingBits + kBchCheckBits, 500);
    const std::vector<F32> stream = TransmitSignaling(mode, outer, 600);

    Tensor llrs;
    REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {stream.size()}) == Result::SUCCESS);
    std::copy(stream.begin(), stream.end(), llrs.data<F32>());
    REQUIRE(llrs.setAttribute("signalingBits", kShortSignalingBits) == Result::SUCCESS);

    for (const auto& impl : Registry::ListAvailableModules("ldpc_decoder")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);
            Modules::LdpcDecoder config;
            config.profile = mode.profile;
            config.signalingMode = mode.mode;
            config.maxIterations = kSignalingIterations;
            config.scaleFactor = kMediumSignalingScaleFactor;
            ctx.setConfig(config);
            ctx.setInput("llrs", llrs);
            REQUIRE(ctx.run() == Result::SUCCESS);
            RequirePackedBits(ctx.output("bits"), outer);
        }
    }
}

TEST_CASE("LdpcDecoder - L1-Detail without a valid size reports every check failed",
          "[modules][ldpc_decoder][signaling]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (const std::optional<U64> signalingBits : {std::optional<U64>{}, std::optional<U64>{U64{0}},
                                                           std::optional<U64>{U64{2400}}}) {
                Tensor llrs;
                REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {kShortCodewordBits}) == Result::SUCCESS);
                FillRandomSigns(llrs.data<F32>(), kShortCodewordBits, 21);
                if (signalingBits) {
                    REQUIRE(llrs.setAttribute("signalingBits", *signalingBits) == Result::SUCCESS);
                }

                TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);
                Modules::LdpcDecoder config;
                config.profile = "atsc3_l1_detail";
                ctx.setConfig(config);
                ctx.setInput("llrs", llrs);

                REQUIRE(ctx.run() == Result::SUCCESS);
                REQUIRE(ctx.output("failedChecks").at<U32>(0) == kParityBits);
                RequirePackedBits(ctx.output("bits"), {});
            }
        }
    }
}

TEST_CASE("LdpcDecoder - 64K profiles decode noisy codewords and match first-column degrees",
          "[modules][ldpc_decoder][64k]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    struct ProfileExpectation {
        const char* profile;
        U64 infoBytes;
        U32 firstColumnDegree;
    };
    constexpr std::array<ProfileExpectation, 9> kProfiles = {{
        {"atsc3_64k_2_15", 1080, 19},
        {"atsc3_64k_3_15", 1620, 15},
        {"atsc3_64k_4_15", 2160, 13},
        {"atsc3_64k_5_15", 2700, 11},
        {"atsc3_64k_6_15", 3240, 27},
        {"atsc3_64k_7_15", 3780, 9},
        {"atsc3_64k_8_15", 4320, 19},
        {"atsc3_64k_9_15", 4860, 19},
        {"atsc3_64k_11_15", 5940, 15},
    }};
    constexpr F32 kStrongOneBitLlr = -100.0f;
    constexpr F32 kMinimalScaleFactor = 1e-4f;

    Tensor noisy;
    REQUIRE(noisy.create(DeviceType::CPU, DataType::F32, {kLongCodewordBits}) == Result::SUCCESS);
    FillNoisyZeroCodeword(noisy.data<F32>(), kLongCodewordBits, kLongFlippedBits, 31);

    Tensor singleError;
    REQUIRE(singleError.create(DeviceType::CPU, DataType::F32, {kLongCodewordBits}) == Result::SUCCESS);
    std::fill_n(singleError.data<F32>(), kLongCodewordBits, kZeroBitLlr);
    singleError.at<F32>(0) = kStrongOneBitLlr;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (const auto& expected : kProfiles) {
                INFO(expected.profile);

                TestContext decodeContext("ldpc_decoder", impl.device, impl.runtime, impl.provider);
                Modules::LdpcDecoder decodeConfig;
                decodeConfig.profile = expected.profile;
                decodeConfig.maxIterations = 15;
                decodeContext.setConfig(decodeConfig);
                decodeContext.setInput("llrs", noisy);

                REQUIRE(decodeContext.run() == Result::SUCCESS);
                REQUIRE(decodeContext.output("bits").shape() == Shape{expected.infoBytes});
                REQUIRE(decodeContext.output("failedChecks").at<U32>(0) == 0);
                RequireZeroBytes(decodeContext.output("bits"), 0, expected.infoBytes);

                TestContext degreeContext("ldpc_decoder", impl.device, impl.runtime, impl.provider);
                Modules::LdpcDecoder degreeConfig;
                degreeConfig.profile = expected.profile;
                degreeConfig.maxIterations = 1;
                degreeConfig.scaleFactor = kMinimalScaleFactor;
                degreeContext.setConfig(degreeConfig);
                degreeContext.setInput("llrs", singleError);

                REQUIRE(degreeContext.run() == Result::SUCCESS);
                REQUIRE(degreeContext.output("failedChecks").at<U32>(0) == expected.firstColumnDegree);
            }
        }
    }
}

TEST_CASE("LdpcDecoder - 64K 7/15 checks above 32 edges keep the previous message sign",
          "[modules][ldpc_decoder][64k]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    Tensor llrs;
    REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {kLongCodewordBits}) == Result::SUCCESS);
    std::fill_n(llrs.data<F32>(), kLongCodewordBits, kZeroBitLlr);
    llrs.at<F32>(11673) = -28.0f;
    llrs.at<F32>(31320) = -8.0f;

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);
            Modules::LdpcDecoder config;
            config.profile = "atsc3_64k_7_15";
            config.maxIterations = 2;
            ctx.setConfig(config);
            ctx.setInput("llrs", llrs);

            REQUIRE(ctx.run() == Result::SUCCESS);
            REQUIRE(ctx.output("failedChecks").at<U32>(0) == 0);
        }
    }
}

TEST_CASE("LdpcDecoder - Codeword output recovers systematic and parity bits",
          "[modules][ldpc_decoder][codeword]") {
    auto implementations = Registry::ListAvailableModules("ldpc_decoder");
    REQUIRE(!implementations.empty());

    const std::vector<U8> info = RandomBits(kInfoBits, 55);
    const std::vector<U8> encoded = EncodeShortCode(info);
    REQUIRE(encoded.size() == kShortCodewordBits);

    Tensor llrs;
    REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {kBatches, kShortCodewordBits}) == Result::SUCCESS);
    for (U64 row = 0; row < kBatches; ++row) {
        for (U64 bit = 0; bit < kShortCodewordBits; ++bit) {
            llrs.at<F32>(row, bit) = encoded[bit] ? -kZeroBitLlr : kZeroBitLlr;
        }
        llrs.at<F32>(row, 17 + row) *= -0.5f;
        llrs.at<F32>(row, kInfoBits + 23 + row) *= -0.5f;
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("ldpc_decoder", impl.device, impl.runtime, impl.provider);
            Modules::LdpcDecoder config;
            config.profile = "atsc3_16k_3_15";
            config.maxIterations = 15;
            config.outputCodeword = true;
            ctx.setConfig(config);
            ctx.setInput("llrs", llrs);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& codeword = ctx.output("codeword");
            REQUIRE(codeword.shape() == Shape{kBatches, kShortCodewordBits});
            REQUIRE(codeword.dtype() == DataType::U8);
            for (U64 row = 0; row < kBatches; ++row) {
                REQUIRE(ctx.output("failedChecks").at<U32>(row) == 0);
                for (U64 bit = 0; bit < kShortCodewordBits; ++bit) {
                    REQUIRE(codeword.at<U8>(row, bit) == encoded[bit]);
                }
            }

            Tensor basicLlrs;
            REQUIRE(basicLlrs.create(DeviceType::CPU, DataType::F32, {7640}) == Result::SUCCESS);
            Modules::LdpcDecoder basicWithCodeword;
            basicWithCodeword.profile = "atsc3_l1_basic";
            basicWithCodeword.outputCodeword = true;
            RequireLdpcValidationError(impl, basicWithCodeword, basicLlrs);
        }
    }
}
