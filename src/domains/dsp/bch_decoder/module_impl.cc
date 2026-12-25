#include "module_impl.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <vector>

#include <jetstream/memory/attributes.hh>

namespace Jetstream::Modules {

namespace {

constexpr U64 kWordBits = 32;
constexpr U64 kBitsPerByte = 8;
constexpr U64 kRegisterBits = 6 * kWordBits;
constexpr U64 kLongFieldBits = 16;
constexpr U64 kShortFieldBits = 14;
constexpr U64 kLongCheckBits = 192;
constexpr U64 kShortCheckBits = 168;
constexpr U32 kScramblerSeed = 0x018F;
constexpr U32 kScramblerFeedback = 0xD31C;
constexpr U32 kDvbs2ScramblerSeed = 0x4A80;

constexpr std::array<U32, 12> kLongMinimalPolynomials = {
    0x1002D, 0x10173, 0x10FBD, 0x15A55, 0x11F2F, 0x1F7B5,
    0x1AF65, 0x17367, 0x10EA1, 0x175A7, 0x13A2D, 0x11AE3,
};

constexpr std::array<U32, 12> kShortMinimalPolynomials = {
    0x0402B, 0x04941, 0x04647, 0x05591, 0x06B55, 0x06389,
    0x06CE5, 0x04F21, 0x0460F, 0x05A49, 0x05811, 0x065EF,
};

std::vector<U8> MultiplyMinimalPolynomials(const std::array<U32, 12>& polynomials, const U64 count) {
    std::vector<U8> product = {1};
    for (U64 index = 0; index < count; ++index) {
        const U32 polynomial = polynomials[index];
        const U64 degree = static_cast<U64>(std::bit_width(polynomial)) - 1;
        std::vector<U8> next(product.size() + degree, 0);
        for (U64 power = 0; power < product.size(); ++power) {
            if (product[power] == 0) {
                continue;
            }
            for (U64 term = 0; term <= degree; ++term) {
                next[power + term] ^= static_cast<U8>((polynomial >> term) & 1u);
            }
        }
        product = std::move(next);
    }

    return product;
}

void FillCheckTable(const std::array<U32, 12>& polynomials, const U64 count, U32* table) {
    std::array<U32, 6> generator = {};
    const std::vector<U8> product = MultiplyMinimalPolynomials(polynomials, count);
    const U64 degree = product.size() - 1;
    for (U64 power = 0; power < degree; ++power) {
        if (product[power] != 0) {
            const U64 position = kRegisterBits - degree + power;
            generator[generator.size() - 1 - position / kWordBits] |= 1u << (position % kWordBits);
        }
    }

    for (U64 pattern = 0; pattern < 256; ++pattern) {
        std::array<U32, 6> remainder = {};
        remainder[0] = static_cast<U32>(pattern) << (kWordBits - kBitsPerByte);
        for (U64 bit = 0; bit < kBitsPerByte; ++bit) {
            const bool carry = (remainder[0] >> (kWordBits - 1)) != 0;
            for (U64 word = 0; word + 1 < remainder.size(); ++word) {
                remainder[word] = (remainder[word] << 1) | (remainder[word + 1] >> (kWordBits - 1));
            }
            remainder.back() <<= 1;
            if (carry) {
                for (U64 word = 0; word < remainder.size(); ++word) {
                    remainder[word] ^= generator[word];
                }
            }
        }
        std::copy(remainder.begin(), remainder.end(), table + pattern * remainder.size());
    }
}

void FillRandomizer(U8* randomizer, const U64 count) {
    U32 state = kScramblerSeed;
    for (U64 index = 0; index < count; ++index) {
        randomizer[index] = static_cast<U8>(((state & 0x0004) << 5) |
                                            ((state & 0x0008) << 3) |
                                            ((state & 0x0010) << 1) |
                                            ((state & 0x0020) >> 1) |
                                            ((state & 0x0200) >> 6) |
                                            ((state & 0x1000) >> 10) |
                                            ((state & 0x2000) >> 12) |
                                            ((state & 0x8000) >> 15));
        state = (state & 1u) ? ((state >> 1) ^ kScramblerFeedback) : (state >> 1);
    }
}

void FillDvbs2Randomizer(U8* randomizer, const U64 count) {
    U32 state = kDvbs2ScramblerSeed;
    for (U64 index = 0; index < count; ++index) {
        U8 byte = 0;
        for (U64 bit = 0; bit < kBitsPerByte; ++bit) {
            const U32 next = (state ^ (state >> 1)) & 1u;
            byte = static_cast<U8>((byte << 1) | next);
            state = (state >> 1) | (next << 14);
        }
        randomizer[index] = byte;
    }
}

}  // namespace

Result BchDecoderImpl::validate() {
    validatedFieldBits = 0;
    validatedCheckBits = 0;
    validatedCodewordBytes = 0;

    const auto& config = *candidate();

    if (config.profile == "atsc3_64k" || config.profile == "dvbs2_normal_t12") {
        validatedFieldBits = kLongFieldBits;
        validatedCheckBits = kLongCheckBits;
    } else if (config.profile == "atsc3_16k" || config.profile == "dvbs2_short") {
        validatedFieldBits = kShortFieldBits;
        validatedCheckBits = kShortCheckBits;
    } else if (config.profile == "dvbs2_normal_t10") {
        validatedFieldBits = kLongFieldBits;
        validatedCheckBits = 10 * kLongFieldBits;
    } else if (config.profile == "dvbs2_normal_t8") {
        validatedFieldBits = kLongFieldBits;
        validatedCheckBits = 8 * kLongFieldBits;
    } else {
        JST_ERROR("[MODULE_BCH_DECODER] Invalid profile '{}'.", config.profile);
        return Result::ERROR;
    }

    if (!inputs().contains("bits")) {
        return Result::SUCCESS;
    }

    const Tensor& bitsTensor = inputs().at("bits").tensor;
    if (!bitsTensor.validShape() || bitsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (bitsTensor.rank() == 0) {
        JST_ERROR("[MODULE_BCH_DECODER] Input 'bits' must have at least one axis.");
        return Result::ERROR;
    }

    const U64 candidateCodewordBytes = bitsTensor.shape(bitsTensor.rank() - 1);
    const U64 checkBytes = validatedCheckBits / kBitsPerByte;
    if (candidateCodewordBytes <= checkBytes) {
        JST_ERROR("[MODULE_BCH_DECODER] Input 'bits' last axis ({}) must be above {} for profile '{}'.",
                  candidateCodewordBytes, checkBytes, config.profile);
        return Result::ERROR;
    }

    const U64 fieldOrderCandidate = (U64{1} << validatedFieldBits) - 1;
    if (candidateCodewordBytes * kBitsPerByte > fieldOrderCandidate) {
        JST_ERROR("[MODULE_BCH_DECODER] Input 'bits' last axis ({} bytes, {} bits) must be at most {} bits for profile '{}'.",
                  candidateCodewordBytes, candidateCodewordBytes * kBitsPerByte, fieldOrderCandidate, config.profile);
        return Result::ERROR;
    }

    validatedCodewordBytes = candidateCodewordBytes;

    return Result::SUCCESS;
}

Result BchDecoderImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("bits"));
    JST_CHECK(defineInterfaceOutput("payload"));
    JST_CHECK(defineInterfaceOutput("valid"));

    return Result::SUCCESS;
}

Result BchDecoderImpl::create() {
    input = inputs().at("bits").tensor;
    fieldBits = validatedFieldBits;
    fieldOrder = (U64{1} << fieldBits) - 1;
    checkBits = validatedCheckBits;
    codewordBytes = validatedCodewordBytes;
    payloadBytes = codewordBytes - checkBits / kBitsPerByte;
    batchCount = input.size() / codewordBytes;

    const auto& polynomials = (fieldBits == kLongFieldBits) ? kLongMinimalPolynomials : kShortMinimalPolynomials;

    JST_CHECK(checkTableCpu.create(DeviceType::CPU, DataType::U32, {kBytePatterns, kRegisterWords}));
    FillCheckTable(polynomials, checkBits / fieldBits, checkTableCpu.data<U32>());

    JST_CHECK(randomizerCpu.create(DeviceType::CPU, DataType::U8, {payloadBytes}));
    U8* randomizer = randomizerCpu.data<U8>();
    std::fill(randomizer, randomizer + payloadBytes, U8{0});
    if (descramble) {
        if (profile.starts_with("dvbs2_")) {
            FillDvbs2Randomizer(randomizer, payloadBytes);
        } else {
            FillRandomizer(randomizer, payloadBytes);
        }
    }

    JST_CHECK(exponentCpu.create(DeviceType::CPU, DataType::U32, {2 * fieldOrder}));
    JST_CHECK(logarithmCpu.create(DeviceType::CPU, DataType::U32, {fieldOrder + 1}));
    U32* exponent = exponentCpu.data<U32>();
    U32* logarithm = logarithmCpu.data<U32>();
    logarithm[0] = 0;
    U32 value = 1;
    for (U64 power = 0; power < fieldOrder; ++power) {
        exponent[power] = value;
        exponent[power + fieldOrder] = value;
        logarithm[value] = static_cast<U32>(power);
        value <<= 1;
        if (value & (1u << fieldBits)) {
            value ^= polynomials[0];
        }
    }

    Shape payloadShape = input.shape();
    payloadShape.back() = payloadBytes;
    JST_CHECK(payload.create(device(), DataType::U8, payloadShape));
    JST_CHECK(payload.propagateAttributes(input));
    outputs()["payload"].produced(name(), "payload", payload);

    JST_CHECK(valid.create(device(), DataType::U8, {batchCount}));
    outputs()["valid"].produced(name(), "valid", valid);

    return Result::SUCCESS;
}

Result BchDecoderImpl::readActiveCount(U64& activeCount) const {
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(input, "packetCount", packetCount));
    activeCount = packetCount.has_value() ? std::min(*packetCount, batchCount) : batchCount;

    return Result::SUCCESS;
}

Result BchDecoderImpl::readFrameLength(FrameLength& length) const {
    length = {codewordBytes, payloadBytes, true};

    std::optional<U64> signalingBits;
    JST_CHECK(ReadAttribute(input, "signalingBits", signalingBits));
    if (!signalingBits.has_value()) {
        return Result::SUCCESS;
    }

    const U64 checkBytes = checkBits / kBitsPerByte;
    const U64 signalingBytes = *signalingBits / kBitsPerByte;
    const U64 usedCodewordBytes = signalingBytes + checkBytes;
    if (*signalingBits % kBitsPerByte != 0 || signalingBytes == 0 || usedCodewordBytes > codewordBytes) {
        length = {0, 0, false};
        return Result::SUCCESS;
    }

    length.codewordBytes = usedCodewordBytes;
    length.payloadBytes = signalingBytes;

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
