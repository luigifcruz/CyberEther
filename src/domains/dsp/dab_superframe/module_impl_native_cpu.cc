#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/memory/attributes.hh>

#include <algorithm>
#include <array>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kFieldOrder = 255;
constexpr U32 kFieldPolynomial = 0x11D;
constexpr U32 kFieldOverflow = 0x100;
constexpr U64 kCodewordBytes = 120;
constexpr U64 kPayloadBytes = 110;
constexpr U64 kParityBytes = kCodewordBytes - kPayloadBytes;
constexpr U64 kCorrectableErrors = kParityBytes / 2;
constexpr U64 kKbpsPerCodeword = 8;
constexpr U64 kHeaderBytes = 11;
constexpr U64 kFireCodeBytes = 2;
constexpr U16 kFireCodePolynomial = 0x782F;
constexpr U16 kCrcPolynomial = 0x1021;
constexpr U64 kCrcBytes = 2;
constexpr U64 kStartBits = 12;
constexpr U64 kFirstStartByte = 3;
constexpr U32 kLoasSync = 0x2B7;
constexpr U64 kLoasMaximumBytes = 8191;
constexpr U32 kAacLowComplexity = 2;
constexpr U32 kSpectralBandReplication = 5;
constexpr U32 kParametricStereo = 29;
constexpr U16 kEnergyDispersalSeed = 0x01FF;

struct GaloisField {
    std::array<U8, 2 * kFieldOrder> exponent = {};
    std::array<U8, kFieldOrder + 1> logarithm = {};
};

constexpr GaloisField BuildGaloisField() {
    GaloisField field;
    U32 value = 1;
    for (U64 power = 0; power < kFieldOrder; ++power) {
        field.exponent[power] = static_cast<U8>(value);
        field.exponent[power + kFieldOrder] = static_cast<U8>(value);
        field.logarithm[value] = static_cast<U8>(power);
        value <<= 1;
        if (value & kFieldOverflow) {
            value ^= kFieldPolynomial;
        }
    }

    return field;
}

constexpr GaloisField kField = BuildGaloisField();

U8 Multiply(const U8 a, const U8 b) {
    if (a == 0 || b == 0) {
        return 0;
    }

    return kField.exponent[kField.logarithm[a] + kField.logarithm[b]];
}

U8 Inverse(const U8 value) {
    return kField.exponent[kFieldOrder - kField.logarithm[value]];
}

U8 Power(const U64 exponent) {
    return kField.exponent[exponent % kFieldOrder];
}

using Codeword = std::array<U8, kCodewordBytes>;
using Syndromes = std::array<U8, kParityBytes>;
using Locator = std::array<U8, kParityBytes + 1>;

bool ComputeSyndromes(const Codeword& codeword, Syndromes& syndromes) {
    bool clean = true;
    for (U64 index = 0; index < kParityBytes; ++index) {
        const U8 root = Power(index);
        U8 value = 0;
        for (const U8 symbol : codeword) {
            value = Multiply(value, root) ^ symbol;
        }
        syndromes[index] = value;
        clean = clean && value == 0;
    }

    return clean;
}

U64 FindErrorLocator(const Syndromes& syndromes, Locator& locator) {
    Locator previous = {};
    locator = {};
    locator[0] = 1;
    previous[0] = 1;

    U64 degree = 0;
    U64 shift = 1;
    U8 previousDiscrepancy = 1;
    for (U64 step = 0; step < kParityBytes; ++step) {
        U8 discrepancy = syndromes[step];
        for (U64 index = 1; index <= degree; ++index) {
            discrepancy ^= Multiply(locator[index], syndromes[step - index]);
        }

        if (discrepancy == 0) {
            ++shift;
            continue;
        }

        const Locator snapshot = locator;
        const U8 scale = Multiply(discrepancy, Inverse(previousDiscrepancy));
        for (U64 index = shift; index < locator.size(); ++index) {
            locator[index] ^= Multiply(scale, previous[index - shift]);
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

bool DecodeReedSolomon(Codeword& codeword) {
    Syndromes syndromes = {};
    if (ComputeSyndromes(codeword, syndromes)) {
        return true;
    }

    Locator locator = {};
    const U64 degree = FindErrorLocator(syndromes, locator);
    if (degree > kCorrectableErrors) {
        return false;
    }

    std::array<U64, kCorrectableErrors> errorPositions = {};
    U64 errorCount = 0;
    for (U64 position = 0; position < codeword.size(); ++position) {
        const U8 inverseLocation = Power(kFieldOrder - (codeword.size() - 1 - position));
        U8 value = locator[0];
        U8 term = inverseLocation;
        for (U64 index = 1; index <= degree; ++index) {
            value ^= Multiply(locator[index], term);
            term = Multiply(term, inverseLocation);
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

    Syndromes evaluator = {};
    for (U64 index = 0; index < kParityBytes; ++index) {
        for (U64 term = 0; term <= std::min(index, degree); ++term) {
            evaluator[index] ^= Multiply(locator[term], syndromes[index - term]);
        }
    }

    for (U64 error = 0; error < errorCount; ++error) {
        const U64 position = errorPositions[error];
        const U64 power = codeword.size() - 1 - position;
        const U8 location = Power(power);
        const U8 inverseLocation = Power(kFieldOrder - power);

        U8 numerator = 0;
        U8 term = 1;
        for (const U8 coefficient : evaluator) {
            numerator ^= Multiply(coefficient, term);
            term = Multiply(term, inverseLocation);
        }

        U8 denominator = 0;
        term = 1;
        const U8 inverseSquared = Multiply(inverseLocation, inverseLocation);
        for (U64 index = 1; index <= degree; index += 2) {
            denominator ^= Multiply(locator[index], term);
            term = Multiply(term, inverseSquared);
        }

        if (denominator == 0) {
            return false;
        }
        codeword[position] ^= Multiply(location, Multiply(numerator, Inverse(denominator)));
    }

    return ComputeSyndromes(codeword, syndromes);
}

U16 Remainder(const U8* data, const U64 length, const U16 polynomial, U16 remainder) {
    for (U64 index = 0; index < length; ++index) {
        remainder ^= static_cast<U16>(data[index]) << 8;
        for (U64 bit = 0; bit < 8; ++bit) {
            remainder = (remainder & 0x8000u) ? static_cast<U16>((remainder << 1) ^ polynomial)
                                              : static_cast<U16>(remainder << 1);
        }
    }

    return remainder;
}

bool FireCodePasses(const U8* header) {
    if (std::all_of(header, header + kHeaderBytes, [](const U8 value) { return value == 0; })) {
        return false;
    }

    const U16 received = static_cast<U16>((header[0] << 8) | header[1]);
    return Remainder(header + kFireCodeBytes, kHeaderBytes - kFireCodeBytes, kFireCodePolynomial, 0) == received;
}

bool UnitCrcPasses(const U8* unit, const U64 length) {
    const U64 body = length - kCrcBytes;
    const U16 received = static_cast<U16>((unit[body] << 8) | unit[body + 1]);
    return static_cast<U16>(~Remainder(unit, body, kCrcPolynomial, 0xFFFF)) == received;
}

struct BitWriter {
    std::vector<U8> bytes;
    U8 current = 0;
    U64 used = 0;

    void write(const U32 value, const U64 bits) {
        for (U64 bit = bits; bit-- > 0;) {
            current = static_cast<U8>((current << 1) | ((value >> bit) & 1u));
            if (++used == 8) {
                bytes.push_back(current);
                current = 0;
                used = 0;
            }
        }
    }

    void flush() {
        if (used > 0) {
            bytes.push_back(static_cast<U8>(current << (8 - used)));
            current = 0;
            used = 0;
        }
    }
};

struct AudioFormat {
    bool fullRate = false;
    bool replication = false;
    bool stereo = false;
    bool parametric = false;
};

}  // namespace

struct DabSuperframeImplNativeCpu : public DabSuperframeImpl,
                                    public NativeCpuRuntimeContext,
                                    public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    void reset();
    void append(const U8* data, U64 length);
    void handleAacFrame(const U8* frame, U64 length);
    bool decodeSuperframe();
    void writeAccessUnit(const AudioFormat& format, const U8* unit, U64 length);

    U64 bitrate = 0;
    bool aac = false;
    bool synced = false;
    std::deque<std::vector<U8>> window;
    std::vector<U8> superframe;
    std::vector<U8> payload;
    U8* output = nullptr;
    U64 written = 0;
    U64 deliveredCount = 0;
    U64 failedCount = 0;
    std::vector<U8> dispersal;
    std::vector<U8> cleared;
};

Result DabSuperframeImplNativeCpu::validate() {
    JST_CHECK(DabSuperframeImpl::validate());

    for (const char* key : {"frames"}) {
        if (!inputs().contains(key)) {
            continue;
        }
        const Tensor& tensor = inputs().at(key).tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != DataType::U8) {
            JST_ERROR("[MODULE_DAB_SUPERFRAME_NATIVE_CPU] Unsupported '{}' data type: {}.", key, tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result DabSuperframeImplNativeCpu::create() {
    JST_CHECK(DabSuperframeImpl::create());

    bitrate = 0;
    aac = false;
    reset();
    deliveredCount = 0;
    failedCount = 0;

    dispersal.assign(rowBytes, 0);
    U16 dispersalState = kEnergyDispersalSeed;
    for (U8& value : dispersal) {
        for (U64 bit = 0; bit < 8; ++bit) {
            const U16 feedback = ((dispersalState >> 8) ^ (dispersalState >> 4)) & 1u;
            value = static_cast<U8>((value << 1) | feedback);
            dispersalState = static_cast<U16>(((dispersalState << 1) | feedback) & kEnergyDispersalSeed);
        }
    }
    cleared.assign(rowBytes, 0);

    return Result::SUCCESS;
}

void DabSuperframeImplNativeCpu::reset() {
    synced = false;
    window.clear();
}

void DabSuperframeImplNativeCpu::append(const U8* data, const U64 length) {
    if (written + length > stream.size()) {
        ++failedCount;
        return;
    }

    std::copy_n(data, length, output + written);
    written += length;
}

void DabSuperframeImplNativeCpu::writeAccessUnit(const AudioFormat& format, const U8* unit, const U64 length) {
    const U32 coreRate = format.fullRate ? (format.replication ? 6u : 3u) : (format.replication ? 8u : 5u);
    const U32 outputRate = format.fullRate ? 3u : 5u;
    const U32 channels = format.stereo ? 2u : 1u;

    BitWriter mux;
    mux.write(0, 1);
    mux.write(0, 1);
    mux.write(1, 1);
    mux.write(0, 6);
    mux.write(0, 4);
    mux.write(0, 3);
    if (format.replication) {
        mux.write(format.parametric ? kParametricStereo : kSpectralBandReplication, 5);
        mux.write(coreRate, 4);
        mux.write(channels, 4);
        mux.write(outputRate, 4);
        mux.write(kAacLowComplexity, 5);
    } else {
        mux.write(kAacLowComplexity, 5);
        mux.write(coreRate, 4);
        mux.write(channels, 4);
    }
    mux.write(1, 1);
    mux.write(0, 1);
    mux.write(0, 1);
    mux.write(0, 3);
    mux.write(0xFF, 8);
    mux.write(0, 1);
    mux.write(0, 1);
    U64 remaining = length;
    while (remaining >= 255) {
        mux.write(255, 8);
        remaining -= 255;
    }
    mux.write(static_cast<U32>(remaining), 8);
    for (U64 index = 0; index < length; ++index) {
        mux.write(unit[index], 8);
    }
    mux.flush();

    if (mux.bytes.size() > kLoasMaximumBytes) {
        ++failedCount;
        return;
    }

    BitWriter loas;
    loas.write(kLoasSync, 11);
    loas.write(static_cast<U32>(mux.bytes.size()), 13);
    append(loas.bytes.data(), loas.bytes.size());
    append(mux.bytes.data(), mux.bytes.size());
}

bool DabSuperframeImplNativeCpu::decodeSuperframe() {
    const U64 codewords = bitrate / kKbpsPerCodeword;
    superframe.clear();
    for (const auto& frame : window) {
        superframe.insert(superframe.end(), frame.begin(), frame.end());
    }
    if (codewords == 0 || superframe.size() != codewords * kCodewordBytes) {
        return false;
    }

    payload.assign(codewords * kPayloadBytes, 0);
    for (U64 column = 0; column < codewords; ++column) {
        Codeword codeword;
        for (U64 row = 0; row < kCodewordBytes; ++row) {
            codeword[row] = superframe[row * codewords + column];
        }
        if (!DecodeReedSolomon(codeword)) {
            return false;
        }
        for (U64 row = 0; row < kPayloadBytes; ++row) {
            payload[row * codewords + column] = codeword[row];
        }
    }

    if (!FireCodePasses(payload.data())) {
        return false;
    }

    const U8 flags = payload[kFireCodeBytes];
    AudioFormat format;
    format.fullRate = ((flags >> 6) & 1u) != 0;
    format.replication = ((flags >> 5) & 1u) != 0;
    format.stereo = ((flags >> 4) & 1u) != 0;
    format.parametric = ((flags >> 3) & 1u) != 0;
    const U64 unitCount = format.fullRate ? (format.replication ? 3 : 6) : (format.replication ? 2 : 4);

    std::vector<U64> starts = {kFirstStartByte + ((unitCount - 1) * kStartBits + 7) / 8};
    for (U64 unit = 1; unit < unitCount; ++unit) {
        const U64 bit = (unit - 1) * kStartBits;
        const U64 byte = kFirstStartByte + bit / 8;
        const U64 field = (static_cast<U64>(payload[byte]) << 8) | payload[byte + 1];
        starts.push_back((bit % 8 == 0) ? (field >> 4) : (field & 0x0FFF));
    }
    starts.push_back(payload.size());

    for (U64 unit = 0; unit < unitCount; ++unit) {
        const U64 begin = starts[unit];
        const U64 end = starts[unit + 1];
        if (begin < starts.front() || end <= begin + kCrcBytes || end > payload.size() ||
            !UnitCrcPasses(payload.data() + begin, end - begin)) {
            ++failedCount;
            continue;
        }
        writeAccessUnit(format, payload.data() + begin, end - begin - kCrcBytes);
        ++deliveredCount;
    }

    const std::string codec = format.parametric ? "HE-AAC v2" : (format.replication ? "HE-AAC" : "AAC-LC");
    audio.publish(jst::fmt::format("{}, {} kHz, {}", codec, format.fullRate ? 48 : 32,
                                   (format.stereo || format.parametric) ? "stereo" : "mono"));

    return true;
}

void DabSuperframeImplNativeCpu::handleAacFrame(const U8* frame, const U64 length) {
    window.emplace_back(frame, frame + length);
    if (window.size() > kFramesPerSuperframe) {
        window.pop_front();
    }
    if (window.size() < kFramesPerSuperframe) {
        return;
    }

    const bool decoded = decodeSuperframe();
    if (decoded) {
        synced = true;
        window.clear();
        return;
    }

    if (synced) {
        ++failedCount;
        synced = false;
    }
}

Result DabSuperframeImplNativeCpu::computeSubmit() {
    std::optional<U64> bitCount;
    std::optional<U64> rate;
    std::optional<bool> aacAudio;
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(frames, "bitCount", bitCount));
    JST_CHECK(ReadAttribute(frames, "bitrate", rate));
    JST_CHECK(ReadAttribute(frames, "aacAudio", aacAudio));
    JST_CHECK(ReadAttribute(frames, "packetCount", packetCount));

    if (rate.value_or(0) != bitrate || aacAudio.value_or(false) != aac) {
        bitrate = rate.value_or(0);
        aac = aacAudio.value_or(false);
        reset();
        audio.publish(std::string(aac ? "N/A" : "MPEG Audio Layer II"));
    }

    output = stream.data<U8>();
    written = 0;
    const U64 rows = std::min(packetCount.value_or(rowCount), rowCount);
    const U64 frameBytes = std::min(bitCount.value_or(0) / 8, rowBytes);
    for (U64 row = 0; row < rows && frameBytes > 0; ++row) {
        const U8* source = frames.data<U8>() + row * rowBytes;
        for (U64 index = 0; index < frameBytes; ++index) {
            cleared[index] = source[index] ^ dispersal[index];
        }
        const U8* frame = cleared.data();
        if (aac) {
            handleAacFrame(frame, frameBytes);
        } else {
            append(frame, frameBytes);
            ++deliveredCount;
        }
    }

    state->byteCount.store(written, std::memory_order_relaxed);
    accessUnits.publish(deliveredCount);
    failedUnits.publish(failedCount);

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(DabSuperframeImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
