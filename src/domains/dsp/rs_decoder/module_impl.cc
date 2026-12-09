#include "module_impl.hh"

#include <algorithm>
#include <optional>
#include <vector>

#include <jetstream/memory/attributes.hh>

namespace Jetstream::Modules {

namespace {

constexpr U64 kMinimumFieldPolynomial = 0x100;
constexpr U64 kMaximumFieldPolynomial = 0x1FF;

bool IsPrimitive(const U64 polynomial) {
    std::vector<bool> seen(256, false);
    U64 value = 1;
    for (U64 power = 0; power < 255; ++power) {
        if (seen[value]) {
            return false;
        }
        seen[value] = true;
        value <<= 1;
        if (value & 0x100) {
            value ^= polynomial;
        }
    }

    return value == 1;
}

}  // namespace

Result RsDecoderImpl::validate() {
    validatedCodewordBytes = 0;

    const auto& config = *candidate();

    if (config.parityBytes < 2 || config.parityBytes % 2 != 0) {
        JST_ERROR("[MODULE_RS_DECODER] Parity bytes ({}) must be an even number of at least 2.", config.parityBytes);
        return Result::ERROR;
    }

    if (config.parityBytes >= kFieldOrder) {
        JST_ERROR("[MODULE_RS_DECODER] Parity bytes ({}) must be below {}.", config.parityBytes, kFieldOrder);
        return Result::ERROR;
    }

    if (config.fieldPolynomial < kMinimumFieldPolynomial || config.fieldPolynomial > kMaximumFieldPolynomial) {
        JST_ERROR("[MODULE_RS_DECODER] Field polynomial ({}) must have degree 8.", config.fieldPolynomial);
        return Result::ERROR;
    }

    if (!IsPrimitive(config.fieldPolynomial)) {
        JST_ERROR("[MODULE_RS_DECODER] Field polynomial ({}) is not primitive.", config.fieldPolynomial);
        return Result::ERROR;
    }

    if (!inputs().contains("codewords")) {
        return Result::SUCCESS;
    }

    const Tensor& codewordsTensor = inputs().at("codewords").tensor;
    if (!codewordsTensor.validShape() || codewordsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (codewordsTensor.rank() == 0) {
        JST_ERROR("[MODULE_RS_DECODER] Input 'codewords' must have at least one axis.");
        return Result::ERROR;
    }

    const U64 candidateCodewordBytes = codewordsTensor.shape(codewordsTensor.rank() - 1);
    if (candidateCodewordBytes > kFieldOrder) {
        JST_ERROR("[MODULE_RS_DECODER] Codeword length ({}) must be at most {} bytes.",
                  candidateCodewordBytes, kFieldOrder);
        return Result::ERROR;
    }

    if (candidateCodewordBytes <= config.parityBytes) {
        JST_ERROR("[MODULE_RS_DECODER] Codeword length ({}) must be above the parity bytes ({}).",
                  candidateCodewordBytes, config.parityBytes);
        return Result::ERROR;
    }

    validatedCodewordBytes = candidateCodewordBytes;

    return Result::SUCCESS;
}

Result RsDecoderImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("codewords"));
    JST_CHECK(defineInterfaceOutput("payload"));
    JST_CHECK(defineInterfaceOutput("valid"));

    return Result::SUCCESS;
}

Result RsDecoderImpl::create() {
    input = inputs().at("codewords").tensor;
    codewordBytes = validatedCodewordBytes;
    payloadBytes = codewordBytes - parityBytes;
    batchCount = input.size() / codewordBytes;

    Shape payloadShape = input.shape();
    payloadShape.back() = payloadBytes;
    JST_CHECK(payload.create(device(), DataType::U8, payloadShape));
    JST_CHECK(payload.propagateAttributes(input));
    outputs()["payload"].produced(name(), "payload", payload);

    JST_CHECK(valid.create(device(), DataType::U8, {batchCount}));
    outputs()["valid"].produced(name(), "valid", valid);

    return Result::SUCCESS;
}

Result RsDecoderImpl::readActiveCount(U64& activeCount) const {
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(input, "packetCount", packetCount));
    activeCount = packetCount.has_value() ? std::min(*packetCount, batchCount) : batchCount;

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
