#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct RsDecoderImplNativeCpu : public RsDecoderImpl,
                                public NativeCpuRuntimeContext,
                                public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    U8 multiply(U8 a, U8 b) const;
    U8 inverse(U8 value) const;
    U8 power(U64 exponent) const;

    bool computeSyndromes(const U8* codeword);
    U64 findErrorLocator();
    bool decode(U8* codeword);

    std::array<U8, 2 * kFieldOrder> exponent = {};
    std::array<U8, kFieldOrder + 1> logarithm = {};
    std::vector<U8> rootProducts;

    std::vector<U8> syndromes;
    std::vector<U8> locator;
    std::vector<U8> previousLocator;
    std::vector<U8> snapshot;
    std::vector<U8> evaluator;
    std::vector<U64> errorPositions;
    std::vector<U8> corrected;
};

Result RsDecoderImplNativeCpu::validate() {
    JST_CHECK(RsDecoderImpl::validate());

    if (!inputs().contains("codewords")) {
        return Result::SUCCESS;
    }

    const Tensor& codewordsTensor = inputs().at("codewords").tensor;
    if (codewordsTensor.validShape() && codewordsTensor.size() > 0 && codewordsTensor.dtype() != DataType::U8) {
        JST_ERROR("[MODULE_RS_DECODER_NATIVE_CPU] Unsupported 'codewords' data type: {}.", codewordsTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result RsDecoderImplNativeCpu::create() {
    JST_CHECK(RsDecoderImpl::create());

    U64 value = 1;
    for (U64 index = 0; index < kFieldOrder; ++index) {
        exponent[index] = static_cast<U8>(value);
        exponent[index + kFieldOrder] = static_cast<U8>(value);
        logarithm[value] = static_cast<U8>(index);
        value <<= 1;
        if (value & 0x100) {
            value ^= fieldPolynomial;
        }
    }

    rootProducts.assign(parityBytes * 256, 0);
    for (U64 root = 0; root < parityBytes; ++root) {
        for (U64 symbol = 0; symbol < 256; ++symbol) {
            rootProducts[root * 256 + symbol] = multiply(static_cast<U8>(symbol), power(root));
        }
    }

    syndromes.assign(parityBytes, 0);
    locator.assign(parityBytes + 1, 0);
    previousLocator.assign(parityBytes + 1, 0);
    snapshot.assign(parityBytes + 1, 0);
    evaluator.assign(parityBytes, 0);
    errorPositions.assign(parityBytes / 2, 0);
    corrected.assign(codewordBytes, 0);

    return Result::SUCCESS;
}

U8 RsDecoderImplNativeCpu::multiply(const U8 a, const U8 b) const {
    if (a == 0 || b == 0) {
        return 0;
    }

    return exponent[logarithm[a] + logarithm[b]];
}

U8 RsDecoderImplNativeCpu::inverse(const U8 value) const {
    return exponent[kFieldOrder - logarithm[value]];
}

U8 RsDecoderImplNativeCpu::power(const U64 exponentValue) const {
    return exponent[exponentValue % kFieldOrder];
}

bool RsDecoderImplNativeCpu::computeSyndromes(const U8* codeword) {
    bool clean = true;
    for (U64 root = 0; root < parityBytes; ++root) {
        const U8* products = rootProducts.data() + root * 256;
        U8 value = 0;
        for (U64 index = 0; index < codewordBytes; ++index) {
            value = products[value] ^ codeword[index];
        }
        syndromes[root] = value;
        clean = clean && value == 0;
    }

    return clean;
}

U64 RsDecoderImplNativeCpu::findErrorLocator() {
    std::fill(locator.begin(), locator.end(), U8{0});
    std::fill(previousLocator.begin(), previousLocator.end(), U8{0});
    locator[0] = 1;
    previousLocator[0] = 1;

    U64 degree = 0;
    U64 shift = 1;
    U8 previousDiscrepancy = 1;
    for (U64 step = 0; step < parityBytes; ++step) {
        U8 discrepancy = syndromes[step];
        for (U64 index = 1; index <= degree; ++index) {
            discrepancy ^= multiply(locator[index], syndromes[step - index]);
        }

        if (discrepancy == 0) {
            ++shift;
            continue;
        }

        snapshot = locator;
        const U8 scale = multiply(discrepancy, inverse(previousDiscrepancy));
        for (U64 index = shift; index < locator.size(); ++index) {
            locator[index] ^= multiply(scale, previousLocator[index - shift]);
        }

        if (2 * degree <= step) {
            degree = step + 1 - degree;
            previousLocator = snapshot;
            previousDiscrepancy = discrepancy;
            shift = 1;
        } else {
            ++shift;
        }
    }

    return degree;
}

bool RsDecoderImplNativeCpu::decode(U8* codeword) {
    if (computeSyndromes(codeword)) {
        return true;
    }

    const U64 degree = findErrorLocator();
    if (degree > parityBytes / 2) {
        return false;
    }

    U64 errorCount = 0;
    for (U64 position = 0; position < codewordBytes; ++position) {
        const U8 inverseLocation = power(kFieldOrder - (codewordBytes - 1 - position));
        U8 value = locator[0];
        U8 term = inverseLocation;
        for (U64 index = 1; index <= degree; ++index) {
            value ^= multiply(locator[index], term);
            term = multiply(term, inverseLocation);
        }
        if (value != 0) {
            continue;
        }
        if (errorCount == degree) {
            return false;
        }
        errorPositions[errorCount++] = position;
    }

    if (errorCount != degree) {
        return false;
    }

    std::fill(evaluator.begin(), evaluator.end(), U8{0});
    for (U64 index = 0; index < parityBytes; ++index) {
        for (U64 term = 0; term <= std::min(index, degree); ++term) {
            evaluator[index] ^= multiply(locator[term], syndromes[index - term]);
        }
    }

    for (U64 error = 0; error < errorCount; ++error) {
        const U64 position = errorPositions[error];
        const U64 locationPower = codewordBytes - 1 - position;
        const U8 location = power(locationPower);
        const U8 inverseLocation = power(kFieldOrder - locationPower);

        U8 numerator = 0;
        U8 term = 1;
        for (const U8 coefficient : evaluator) {
            numerator ^= multiply(coefficient, term);
            term = multiply(term, inverseLocation);
        }

        U8 denominator = 0;
        term = 1;
        const U8 inverseSquared = multiply(inverseLocation, inverseLocation);
        for (U64 index = 1; index <= degree; index += 2) {
            denominator ^= multiply(locator[index], term);
            term = multiply(term, inverseSquared);
        }

        if (denominator == 0) {
            return false;
        }
        codeword[position] ^= multiply(location, multiply(numerator, inverse(denominator)));
    }

    return computeSyndromes(codeword);
}

Result RsDecoderImplNativeCpu::computeSubmit() {
    U64 activeCount = 0;
    JST_CHECK(readActiveCount(activeCount));

    const U8* allCodewords = input.data<U8>();
    U8* allPayloads = payload.data<U8>();
    U8* allValid = valid.data<U8>();

    for (U64 row = 0; row < batchCount; ++row) {
        const U8* codeword = allCodewords + row * codewordBytes;
        U8* rowPayload = allPayloads + row * payloadBytes;

        if (row >= activeCount) {
            std::copy(codeword, codeword + payloadBytes, rowPayload);
            allValid[row] = 0;
            continue;
        }

        std::copy(codeword, codeword + codewordBytes, corrected.begin());
        const bool passed = decode(corrected.data());
        std::copy(corrected.begin(), corrected.begin() + static_cast<std::ptrdiff_t>(payloadBytes), rowPayload);
        allValid[row] = passed ? 1 : 0;
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(RsDecoderImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
