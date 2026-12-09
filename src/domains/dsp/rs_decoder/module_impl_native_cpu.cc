#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kFieldSize = 256;
constexpr U64 kSyndromeBlock8 = 8;
constexpr U64 kSyndromeBlock4 = 4;

inline U8 MultiplyGf(const U8* exponent, const U8* logarithm, const U8 a, const U8 b) {
    if (a == 0 || b == 0) {
        return 0;
    }

    return exponent[static_cast<U64>(logarithm[a]) + static_cast<U64>(logarithm[b])];
}

inline U8 InverseGf(const U8* exponent, const U8* logarithm, const U64 fieldOrder, const U8 value) {
    return exponent[fieldOrder - static_cast<U64>(logarithm[value])];
}

inline U8 PowerGf(const U8* exponent, const U64 fieldOrder, const U64 value) {
    return exponent[value % fieldOrder];
}

}  // namespace

struct RsDecoderImplNativeCpu : public RsDecoderImpl,
                                public NativeCpuRuntimeContext,
                                public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    bool computeSyndromes(const U8* codeword);
    U64 findErrorLocator();
    bool decodeWithSyndromes(U8* codeword);

    std::array<U8, 2 * kFieldOrder> exponent = {};
    std::array<U8, kFieldOrder + 1> logarithm = {};
    std::vector<U8> rootProducts;

    std::vector<U8> syndromes;
    std::vector<U8> locator;
    std::vector<U8> previousLocator;
    std::vector<U8> snapshot;
    std::vector<U8> chienRegisters;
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
        if (value & kFieldSize) {
            value ^= fieldPolynomial;
        }
    }

    const U8* exponentData = exponent.data();
    const U8* logarithmData = logarithm.data();
    rootProducts.assign(parityBytes * kFieldSize, 0);
    for (U64 root = 0; root < parityBytes; ++root) {
        const U8 rootPower = PowerGf(exponentData, kFieldOrder, root);
        U8* products = rootProducts.data() + root * kFieldSize;
        for (U64 symbol = 0; symbol < kFieldSize; ++symbol) {
            products[symbol] = MultiplyGf(exponentData, logarithmData, static_cast<U8>(symbol), rootPower);
        }
    }

    syndromes.assign(parityBytes, 0);
    locator.assign(parityBytes + 1, 0);
    previousLocator.assign(parityBytes + 1, 0);
    snapshot.assign(parityBytes + 1, 0);
    chienRegisters.assign(parityBytes / 2 + 1, 0);
    evaluator.assign(parityBytes, 0);
    errorPositions.assign(parityBytes / 2, 0);
    corrected.assign(codewordBytes, 0);

    return Result::SUCCESS;
}

bool RsDecoderImplNativeCpu::computeSyndromes(const U8* codeword) {
    const U8* productsBase = rootProducts.data();
    U8* syndromeData = syndromes.data();
    const U64 count = parityBytes;
    const U64 length = codewordBytes;
    U8 anyNonZero = 0;

    U64 root = 0;
    if (count >= kSyndromeBlock8) {
        const U8* products1 = productsBase + 1 * kFieldSize;
        const U8* products2 = productsBase + 2 * kFieldSize;
        const U8* products3 = productsBase + 3 * kFieldSize;
        const U8* products4 = productsBase + 4 * kFieldSize;
        const U8* products5 = productsBase + 5 * kFieldSize;
        const U8* products6 = productsBase + 6 * kFieldSize;
        const U8* products7 = productsBase + 7 * kFieldSize;
        U8 value0 = 0;
        U8 value1 = 0;
        U8 value2 = 0;
        U8 value3 = 0;
        U8 value4 = 0;
        U8 value5 = 0;
        U8 value6 = 0;
        U8 value7 = 0;
        for (U64 index = 0; index < length; ++index) {
            const U8 byte = codeword[index];
            value0 ^= byte;
            value1 = products1[value1] ^ byte;
            value2 = products2[value2] ^ byte;
            value3 = products3[value3] ^ byte;
            value4 = products4[value4] ^ byte;
            value5 = products5[value5] ^ byte;
            value6 = products6[value6] ^ byte;
            value7 = products7[value7] ^ byte;
        }
        syndromeData[0] = value0;
        syndromeData[1] = value1;
        syndromeData[2] = value2;
        syndromeData[3] = value3;
        syndromeData[4] = value4;
        syndromeData[5] = value5;
        syndromeData[6] = value6;
        syndromeData[7] = value7;
        anyNonZero |= value0 | value1 | value2 | value3 | value4 | value5 | value6 | value7;
        root = kSyndromeBlock8;
    }

    for (; root + kSyndromeBlock8 <= count; root += kSyndromeBlock8) {
        const U8* products0 = productsBase + (root + 0) * kFieldSize;
        const U8* products1 = productsBase + (root + 1) * kFieldSize;
        const U8* products2 = productsBase + (root + 2) * kFieldSize;
        const U8* products3 = productsBase + (root + 3) * kFieldSize;
        const U8* products4 = productsBase + (root + 4) * kFieldSize;
        const U8* products5 = productsBase + (root + 5) * kFieldSize;
        const U8* products6 = productsBase + (root + 6) * kFieldSize;
        const U8* products7 = productsBase + (root + 7) * kFieldSize;
        U8 value0 = 0;
        U8 value1 = 0;
        U8 value2 = 0;
        U8 value3 = 0;
        U8 value4 = 0;
        U8 value5 = 0;
        U8 value6 = 0;
        U8 value7 = 0;
        for (U64 index = 0; index < length; ++index) {
            const U8 byte = codeword[index];
            value0 = products0[value0] ^ byte;
            value1 = products1[value1] ^ byte;
            value2 = products2[value2] ^ byte;
            value3 = products3[value3] ^ byte;
            value4 = products4[value4] ^ byte;
            value5 = products5[value5] ^ byte;
            value6 = products6[value6] ^ byte;
            value7 = products7[value7] ^ byte;
        }
        syndromeData[root + 0] = value0;
        syndromeData[root + 1] = value1;
        syndromeData[root + 2] = value2;
        syndromeData[root + 3] = value3;
        syndromeData[root + 4] = value4;
        syndromeData[root + 5] = value5;
        syndromeData[root + 6] = value6;
        syndromeData[root + 7] = value7;
        anyNonZero |= value0 | value1 | value2 | value3 | value4 | value5 | value6 | value7;
    }

    for (; root + kSyndromeBlock4 <= count; root += kSyndromeBlock4) {
        const U8* products0 = productsBase + (root + 0) * kFieldSize;
        const U8* products1 = productsBase + (root + 1) * kFieldSize;
        const U8* products2 = productsBase + (root + 2) * kFieldSize;
        const U8* products3 = productsBase + (root + 3) * kFieldSize;
        U8 value0 = 0;
        U8 value1 = 0;
        U8 value2 = 0;
        U8 value3 = 0;
        for (U64 index = 0; index < length; ++index) {
            const U8 byte = codeword[index];
            value0 = products0[value0] ^ byte;
            value1 = products1[value1] ^ byte;
            value2 = products2[value2] ^ byte;
            value3 = products3[value3] ^ byte;
        }
        syndromeData[root + 0] = value0;
        syndromeData[root + 1] = value1;
        syndromeData[root + 2] = value2;
        syndromeData[root + 3] = value3;
        anyNonZero |= value0 | value1 | value2 | value3;
    }

    for (; root < count; ++root) {
        const U8* products = productsBase + root * kFieldSize;
        U8 value = 0;
        for (U64 index = 0; index < length; ++index) {
            value = products[value] ^ codeword[index];
        }
        syndromeData[root] = value;
        anyNonZero |= value;
    }

    return anyNonZero == 0;
}

U64 RsDecoderImplNativeCpu::findErrorLocator() {
    const U8* exponentData = exponent.data();
    const U8* logarithmData = logarithm.data();
    const U8* syndromeData = syndromes.data();
    U8* locatorData = locator.data();
    U8* previousLocatorData = previousLocator.data();
    U8* snapshotData = snapshot.data();
    const U64 locatorSize = parityBytes + 1;

    std::memset(locatorData, 0, locatorSize);
    std::memset(previousLocatorData, 0, locatorSize);
    locatorData[0] = 1;
    previousLocatorData[0] = 1;

    U64 degree = 0;
    U64 shift = 1;
    U8 previousDiscrepancy = 1;
    for (U64 step = 0; step < parityBytes; ++step) {
        U8 discrepancy = syndromeData[step];
        for (U64 index = 1; index <= degree; ++index) {
            discrepancy ^= MultiplyGf(exponentData, logarithmData, locatorData[index], syndromeData[step - index]);
        }

        if (discrepancy == 0) {
            ++shift;
            continue;
        }

        std::memcpy(snapshotData, locatorData, locatorSize);
        const U8 scale = MultiplyGf(exponentData, logarithmData, discrepancy,
                                    InverseGf(exponentData, logarithmData, kFieldOrder, previousDiscrepancy));
        for (U64 index = shift; index < locatorSize; ++index) {
            locatorData[index] ^= MultiplyGf(exponentData, logarithmData, scale, previousLocatorData[index - shift]);
        }

        if (2 * degree <= step) {
            degree = step + 1 - degree;
            std::memcpy(previousLocatorData, snapshotData, locatorSize);
            previousDiscrepancy = discrepancy;
            shift = 1;
        } else {
            ++shift;
        }
    }

    return degree;
}

bool RsDecoderImplNativeCpu::decodeWithSyndromes(U8* codeword) {
    const U64 degree = findErrorLocator();
    if (degree == 0 || degree > parityBytes / 2) {
        return false;
    }

    const U8* exponentData = exponent.data();
    const U8* logarithmData = logarithm.data();
    const U8* productsBase = rootProducts.data();
    const U8* locatorData = locator.data();
    const U8* syndromeData = syndromes.data();
    U8* registerData = chienRegisters.data();
    U64* errorPositionData = errorPositions.data();

    const U64 initialExponent = kFieldOrder - (codewordBytes - 1);
    for (U64 index = 1; index <= degree; ++index) {
        registerData[index] = MultiplyGf(exponentData, logarithmData, locatorData[index],
                                         PowerGf(exponentData, kFieldOrder, index * initialExponent));
    }

    const U8 locator0 = locatorData[0];
    U64 errorCount = 0;
    for (U64 position = 0; position < codewordBytes; ++position) {
        U8 value = locator0;
        for (U64 index = 1; index <= degree; ++index) {
            const U8 term = registerData[index];
            value ^= term;
            registerData[index] = productsBase[index * kFieldSize + term];
        }
        if (value != 0) {
            continue;
        }
        if (errorCount == degree) {
            return false;
        }
        errorPositionData[errorCount++] = position;
    }

    if (errorCount != degree) {
        return false;
    }

    U8* evaluatorData = evaluator.data();
    std::memset(evaluatorData, 0, parityBytes);
    for (U64 index = 0; index < parityBytes; ++index) {
        U8 sum = 0;
        const U64 limit = std::min(index, degree);
        for (U64 term = 0; term <= limit; ++term) {
            sum ^= MultiplyGf(exponentData, logarithmData, locatorData[term], syndromeData[index - term]);
        }
        evaluatorData[index] = sum;
    }

    for (U64 error = 0; error < errorCount; ++error) {
        const U64 position = errorPositionData[error];
        const U64 locationPower = codewordBytes - 1 - position;
        const U8 location = PowerGf(exponentData, kFieldOrder, locationPower);
        const U8 inverseLocation = PowerGf(exponentData, kFieldOrder, kFieldOrder - locationPower);

        U8 numerator = 0;
        U8 term = 1;
        for (U64 index = 0; index < parityBytes; ++index) {
            numerator ^= MultiplyGf(exponentData, logarithmData, evaluatorData[index], term);
            term = MultiplyGf(exponentData, logarithmData, term, inverseLocation);
        }

        U8 denominator = 0;
        term = 1;
        const U8 inverseSquared = MultiplyGf(exponentData, logarithmData, inverseLocation, inverseLocation);
        for (U64 index = 1; index <= degree; index += 2) {
            denominator ^= MultiplyGf(exponentData, logarithmData, locatorData[index], term);
            term = MultiplyGf(exponentData, logarithmData, term, inverseSquared);
        }

        if (denominator == 0) {
            return false;
        }
        codeword[position] ^= MultiplyGf(exponentData, logarithmData, location,
                                         MultiplyGf(exponentData, logarithmData, numerator,
                                                    InverseGf(exponentData, logarithmData, kFieldOrder, denominator)));
    }

    return computeSyndromes(codeword);
}

Result RsDecoderImplNativeCpu::computeSubmit() {
    U64 activeCount = 0;
    JST_CHECK(readActiveCount(activeCount));

    const U8* allCodewords = input.data<U8>();
    U8* allPayloads = payload.data<U8>();
    U8* allValid = valid.data<U8>();
    U8* correctedData = corrected.data();

    for (U64 row = 0; row < batchCount; ++row) {
        const U8* codeword = allCodewords + row * codewordBytes;
        U8* rowPayload = allPayloads + row * payloadBytes;

        if (row >= activeCount) {
            std::memcpy(rowPayload, codeword, payloadBytes);
            allValid[row] = 0;
            continue;
        }

        if (computeSyndromes(codeword)) {
            std::memcpy(rowPayload, codeword, payloadBytes);
            allValid[row] = 1;
            continue;
        }

        std::memcpy(correctedData, codeword, codewordBytes);
        const bool passed = decodeWithSyndromes(correctedData);
        std::memcpy(rowPayload, correctedData, payloadBytes);
        allValid[row] = passed ? 1 : 0;
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(RsDecoderImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
