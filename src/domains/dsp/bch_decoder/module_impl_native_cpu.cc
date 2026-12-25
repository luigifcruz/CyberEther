#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kWordBits = 32;
constexpr U64 kBitsPerByte = 8;

}  // namespace

struct BchDecoderImplNativeCpu : public BchDecoderImpl,
                                 public NativeCpuRuntimeContext,
                                 public Scheduler::Context {
 public:
    Result validate() final;

    Result computeSubmit() override;

 private:
    using Register = std::array<U32, kRegisterWords>;
    using Polynomial = std::array<U32, kSyndromeCount + 1>;

    U32 multiply(U32 a, U32 b) const;
    U32 divide(U32 a, U32 b) const;

    Register remainderOf(const U8* codeword, U64 length) const;
    U64 findErrorLocator(const Register& remainder, Polynomial& locator) const;
    bool correct(const Register& remainder, U64 codewordBits, U64 payloadBits, U8* rowPayload) const;
};

Result BchDecoderImplNativeCpu::validate() {
    JST_CHECK(BchDecoderImpl::validate());

    if (!inputs().contains("bits")) {
        return Result::SUCCESS;
    }

    const Tensor& bitsTensor = inputs().at("bits").tensor;
    if (bitsTensor.validShape() && bitsTensor.size() > 0 && bitsTensor.dtype() != DataType::U8) {
        JST_ERROR("[MODULE_BCH_DECODER_NATIVE_CPU] Unsupported 'bits' data type: {}.", bitsTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

U32 BchDecoderImplNativeCpu::multiply(const U32 a, const U32 b) const {
    if (a == 0 || b == 0) {
        return 0;
    }

    const U32* exponent = exponentCpu.data<U32>();
    const U32* logarithm = logarithmCpu.data<U32>();
    return exponent[logarithm[a] + logarithm[b]];
}

U32 BchDecoderImplNativeCpu::divide(const U32 a, const U32 b) const {
    if (a == 0) {
        return 0;
    }

    const U32* exponent = exponentCpu.data<U32>();
    const U32* logarithm = logarithmCpu.data<U32>();
    return exponent[logarithm[a] + fieldOrder - logarithm[b]];
}

BchDecoderImplNativeCpu::Register BchDecoderImplNativeCpu::remainderOf(const U8* codeword, const U64 length) const {
    const U32* checkTable = checkTableCpu.data<U32>();

    Register remainder = {};
    for (U64 index = 0; index < length; ++index) {
        const U32 pattern = (remainder[0] >> (kWordBits - kBitsPerByte)) ^ codeword[index];
        const U32* row = checkTable + pattern * kRegisterWords;
        for (U64 word = 0; word + 1 < kRegisterWords; ++word) {
            remainder[word] = ((remainder[word] << kBitsPerByte) |
                               (remainder[word + 1] >> (kWordBits - kBitsPerByte))) ^ row[word];
        }
        remainder.back() = (remainder.back() << kBitsPerByte) ^ row[kRegisterWords - 1];
    }

    return remainder;
}

U64 BchDecoderImplNativeCpu::findErrorLocator(const Register& remainder, Polynomial& locator) const {
    const U32* exponent = exponentCpu.data<U32>();

    std::array<U32, kSyndromeCount> syndromes = {};
    const U64 syndromeCount = 2 * (checkBits / fieldBits);
    for (U64 bit = 0; bit < checkBits; ++bit) {
        if (((remainder[bit / kWordBits] >> (kWordBits - 1 - bit % kWordBits)) & 1u) == 0) {
            continue;
        }
        const U64 power = checkBits - 1 - bit;
        for (U64 index = 0; index < syndromeCount; ++index) {
            const U64 root = index + 1;
            syndromes[index] ^= exponent[(root * (power + fieldOrder - checkBits % fieldOrder)) % fieldOrder];
        }
    }

    Polynomial previous = {};
    locator = {};
    locator[0] = 1;
    previous[0] = 1;

    U64 degree = 0;
    U64 shift = 1;
    U32 previousDiscrepancy = 1;
    for (U64 step = 0; step < syndromeCount; ++step) {
        U32 discrepancy = syndromes[step];
        for (U64 index = 1; index <= degree; ++index) {
            discrepancy ^= multiply(locator[index], syndromes[step - index]);
        }

        if (discrepancy == 0) {
            ++shift;
            continue;
        }

        const Polynomial snapshot = locator;
        const U32 scale = divide(discrepancy, previousDiscrepancy);
        for (U64 index = shift; index < locator.size(); ++index) {
            locator[index] ^= multiply(scale, previous[index - shift]);
        }

        if (2 * degree <= step) {
            degree = step + 1 - degree;
            previous = snapshot;
            previousDiscrepancy = discrepancy;
            shift = 1;
        } else {
            ++shift;
        }
    }

    return degree;
}

bool BchDecoderImplNativeCpu::correct(const Register& remainder,
                                      const U64 codewordBits,
                                      const U64 payloadBits,
                                      U8* rowPayload) const {
    Polynomial locator = {};
    const U64 degree = findErrorLocator(remainder, locator);
    if (degree == 0 || degree > checkBits / fieldBits) {
        return false;
    }

    const U32* exponent = exponentCpu.data<U32>();
    const U32* logarithm = logarithmCpu.data<U32>();

    std::array<U64, kCorrectableErrors + 1> logs = {};
    for (U64 index = 1; index <= degree; ++index) {
        logs[index] = (locator[index] == 0) ? fieldOrder : logarithm[locator[index]];
    }

    std::array<U64, kCorrectableErrors> positions = {};
    U64 found = 0;
    for (U64 power = 0; power < codewordBits; ++power) {
        U32 value = locator[0];
        for (U64 index = 1; index <= degree; ++index) {
            if (logs[index] == fieldOrder) {
                continue;
            }
            const U64 shiftPower = (index * power) % fieldOrder;
            value ^= exponent[logs[index] + fieldOrder - shiftPower];
        }
        if (value != 0) {
            continue;
        }
        if (found == degree) {
            return false;
        }
        positions[found++] = codewordBits - 1 - power;
    }

    if (found != degree) {
        return false;
    }

    for (U64 error = 0; error < found; ++error) {
        const U64 bit = positions[error];
        if (bit < payloadBits) {
            rowPayload[bit / kBitsPerByte] ^= static_cast<U8>(0x80u >> (bit % kBitsPerByte));
        }
    }

    return true;
}

Result BchDecoderImplNativeCpu::computeSubmit() {
    U64 activeCount = 0;
    JST_CHECK(readActiveCount(activeCount));
    FrameLength length;
    JST_CHECK(readFrameLength(length));

    const U8* allCodewords = input.data<U8>();
    const U8* randomizer = randomizerCpu.data<U8>();
    U8* allPayloads = payload.data<U8>();
    U8* allValid = valid.data<U8>();

    for (U64 row = 0; row < batchCount; ++row) {
        const U8* codeword = allCodewords + row * codewordBytes;
        U8* rowPayload = allPayloads + row * payloadBytes;

        for (U64 index = 0; index < payloadBytes; ++index) {
            rowPayload[index] = (index < length.payloadBytes) ? (codeword[index] ^ randomizer[index]) : U8{0};
        }

        if (row >= activeCount || !length.fits) {
            allValid[row] = 0;
            continue;
        }

        const Register remainder = remainderOf(codeword, length.codewordBytes);
        bool passed = std::all_of(remainder.begin(), remainder.end(), [](const U32 word) { return word == 0; });
        if (!passed) {
            passed = correct(remainder, length.codewordBytes * kBitsPerByte, length.payloadBytes * kBitsPerByte,
                             rowPayload);
        }
        allValid[row] = passed ? 1 : 0;
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(BchDecoderImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
