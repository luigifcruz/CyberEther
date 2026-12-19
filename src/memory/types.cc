#include "jetstream/memory/types.hh"

#include <algorithm>
#include <bit>
#include <complex>

namespace Jetstream {

namespace {

constexpr U32 kF16SignShiftFromF32 = 16;
constexpr U32 kF16SignShiftFromF64 = 48;
constexpr U16 kF16SignMask = 0x8000u;
constexpr U32 kF16ExpShift = 10;
constexpr U32 kF16ExpMask = 0x1Fu;
constexpr U32 kF16FracMask = 0x03FFu;
constexpr I32 kF16Bias = 15;
constexpr I32 kF16MinNormalExp = -14;
constexpr I32 kF16MaxNormalExp = 15;
constexpr I32 kF16MinSubnormalExp = -25;
constexpr U16 kF16InfBits = 0x7C00u;
constexpr U16 kF16QuietNaNBits = 0x7E00u;
constexpr U32 kF16FracOverflow = 0x0400u;

constexpr U32 kF32ExpShift = 23;
constexpr U32 kF32InfBits = 0x7F800000u;
constexpr U32 kF32QuietNaNBits = 0x7FC00000u;
constexpr U32 kF32FracShift = 13;
constexpr U32 kF32BiasDelta = 112u;
constexpr U32 kF32SubnormalBaseExp = 113u;
constexpr U32 kF32SubnormalLeadingBit = 21u;

constexpr U32 kF64ExpShift = 52;
constexpr U64 kF64ExpMask = 0x7FFu;
constexpr U64 kF64FracMask = 0x000FFFFFFFFFFFFFull;
constexpr U64 kF64ImplicitBit = 0x0010000000000000ull;
constexpr I32 kF64Bias = 1023;
constexpr U32 kF64FracShift = 42;
constexpr U64 kF64RoundMask = (U64{1} << kF64FracShift) - 1u;
constexpr U64 kF64RoundHalf = U64{1} << (kF64FracShift - 1u);

const std::unordered_map<std::string, DeviceType>& DeviceNames() {
    static const std::unordered_map<std::string, DeviceType> deviceNames = {
        {"none",   DeviceType::None},
        {"cpu",    DeviceType::CPU},
        {"cuda",   DeviceType::CUDA},
        {"metal",  DeviceType::Metal},
        {"vulkan", DeviceType::Vulkan},
        {"webgpu", DeviceType::WebGPU}
    };
    return deviceNames;
}

std::string NormalizeDeviceName(const std::string& device) {
    std::string normalized = device;
    std::transform(normalized.begin(), normalized.end(), normalized.begin(), ::tolower);
    return normalized;
}

}  // namespace

F16::F16(const F32 value) : F16(static_cast<F64>(value)) {}

F16::F16(const F64 value) {
    const U64 raw = std::bit_cast<U64>(value);
    const U16 sign = static_cast<U16>((raw >> kF16SignShiftFromF64) & kF16SignMask);
    const U64 exponent = (raw >> kF64ExpShift) & kF64ExpMask;
    const U64 fraction = raw & kF64FracMask;

    if (exponent == kF64ExpMask) {
        if (fraction == 0u) {
            bits = static_cast<U16>(sign | kF16InfBits);
        } else {
            const U16 payload = static_cast<U16>(fraction >> kF64FracShift);
            bits = static_cast<U16>(sign | kF16QuietNaNBits | payload);
        }
        return;
    }

    const I32 unbiased = static_cast<I32>(exponent) - kF64Bias;
    if (unbiased > kF16MaxNormalExp) {
        bits = static_cast<U16>(sign | kF16InfBits);
        return;
    }

    if (unbiased < kF16MinNormalExp) {
        if (unbiased < kF16MinSubnormalExp) {
            bits = sign;
            return;
        }
        const U64 mantissa = kF64ImplicitBit | fraction;
        const U32 shift = static_cast<U32>(kF16MinNormalExp - unbiased) + kF64FracShift;
        const U64 half = U64{1} << (shift - 1u);
        const U64 remainder = mantissa & ((U64{1} << shift) - 1u);
        U64 subnormal = mantissa >> shift;
        if (remainder > half || (remainder == half && (subnormal & 1u) != 0u)) {
            subnormal += 1u;
        }
        bits = static_cast<U16>(sign | static_cast<U16>(subnormal));
        return;
    }

    U32 halfExponent = static_cast<U32>(unbiased + kF16Bias);
    const U64 remainder = fraction & kF64RoundMask;
    U32 halfFraction = static_cast<U32>(fraction >> kF64FracShift);
    if (remainder > kF64RoundHalf || (remainder == kF64RoundHalf && (halfFraction & 1u) != 0u)) {
        halfFraction += 1u;
        if (halfFraction == kF16FracOverflow) {
            halfFraction = 0u;
            halfExponent += 1u;
        }
    }

    if (halfExponent >= kF16ExpMask) {
        bits = static_cast<U16>(sign | kF16InfBits);
        return;
    }

    bits = static_cast<U16>(sign | (halfExponent << kF16ExpShift) | halfFraction);
}

F16::operator F32() const {
    const U32 sign = static_cast<U32>(bits & kF16SignMask) << kF16SignShiftFromF32;
    const U32 exponent = (static_cast<U32>(bits) >> kF16ExpShift) & kF16ExpMask;
    const U32 fraction = static_cast<U32>(bits) & kF16FracMask;

    if (exponent == 0u) {
        if (fraction == 0u) {
            return std::bit_cast<F32>(sign);
        }
        const U32 shift = static_cast<U32>(std::countl_zero(fraction)) - kF32SubnormalLeadingBit;
        const U32 normalizedFraction = (fraction << shift) & kF16FracMask;
        const U32 f32Exponent = (kF32SubnormalBaseExp - shift) << kF32ExpShift;
        return std::bit_cast<F32>(sign | f32Exponent | (normalizedFraction << kF32FracShift));
    }

    if (exponent == kF16ExpMask) {
        if (fraction == 0u) {
            return std::bit_cast<F32>(sign | kF32InfBits);
        }
        return std::bit_cast<F32>(sign | kF32QuietNaNBits | (fraction << kF32FracShift));
    }

    const U32 f32Exponent = (exponent + kF32BiasDelta) << kF32ExpShift;
    return std::bit_cast<F32>(sign | f32Exponent | (fraction << kF32FracShift));
}

const char* GetDeviceName(const DeviceType& device) {
    static const std::unordered_map<DeviceType, const char*> deviceNames = {
        {DeviceType::None,   "none"},
        {DeviceType::CPU,    "cpu"},
        {DeviceType::CUDA,   "cuda"},
        {DeviceType::Metal,  "metal"},
        {DeviceType::Vulkan, "vulkan"},
        {DeviceType::WebGPU, "webgpu"}
    };
    return deviceNames.at(device);
}

const char* GetDevicePrettyName(const DeviceType& device) {
    static const std::unordered_map<DeviceType, const char*> deviceNames = {
        {DeviceType::None,   "None"},
        {DeviceType::CPU,    "CPU"},
        {DeviceType::CUDA,   "CUDA"},
        {DeviceType::Metal,  "Metal"},
        {DeviceType::Vulkan, "Vulkan"},
        {DeviceType::WebGPU, "WebGPU"}
    };
    if (!deviceNames.contains(device)) {
        return "None";
    }
    return deviceNames.at(device);
}

bool IsDeviceName(const std::string& device) {
    return DeviceNames().contains(NormalizeDeviceName(device));
}

DeviceType StringToDevice(const std::string& device) {
    const auto normalized = NormalizeDeviceName(device);
    if (!DeviceNames().contains(normalized)) {
        return DeviceType::None;
    }
    return DeviceNames().at(normalized);
}

std::string_view LocationName(const Location& loc) {
    static const std::unordered_map<Location, std::string_view> names = {
        {Location::None, "None"},
        {Location::Host, "Host"},
        {Location::Device, "Device"},
        {Location::Unified, "Unified"},
    };

    if (!names.contains(loc)) {
        return "None";
    }
    return names.at(loc);
}

const char* GetResidencyName(const Residency& residency) {
    switch (residency) {
        case Residency::Device: return "device";
        case Residency::Shared: return "shared";
        case Residency::Host:   return "host";
    }
    return "device";
}

bool IsResidencyName(const std::string& residency) {
    const auto normalized = NormalizeDeviceName(residency);
    return normalized == "device" || normalized == "shared" || normalized == "host";
}

Residency StringToResidency(const std::string& residency) {
    const auto normalized = NormalizeDeviceName(residency);
    if (normalized == "shared") {
        return Residency::Shared;
    }
    if (normalized == "host") {
        return Residency::Host;
    }
    return Residency::Device;
}

std::size_t DataTypeSize(const DataType& type) {
    switch (type) {
        case DataType::F16:  return sizeof(F16);
        case DataType::F32:  return sizeof(F32);
        case DataType::F64:  return sizeof(F64);
        case DataType::I8:   return sizeof(I8);
        case DataType::I16:  return sizeof(I16);
        case DataType::I32:  return sizeof(I32);
        case DataType::I64:  return sizeof(I64);
        case DataType::U8:   return sizeof(U8);
        case DataType::U16:  return sizeof(U16);
        case DataType::U32:  return sizeof(U32);
        case DataType::U64:  return sizeof(U64);
        case DataType::CF16: return sizeof(CF16);
        case DataType::CF32: return sizeof(CF32);
        case DataType::CF64: return sizeof(CF64);
        case DataType::CI8:  return sizeof(CI8);
        case DataType::CI16: return sizeof(CI16);
        case DataType::CI32: return sizeof(CI32);
        case DataType::CI64: return sizeof(CI64);
        case DataType::CU8:  return sizeof(CU8);
        case DataType::CU16: return sizeof(CU16);
        case DataType::CU32: return sizeof(CU32);
        case DataType::CU64: return sizeof(CU64);
        case DataType::None:
        default:
            return 0;
    }
}

bool IsDataTypeComplex(const DataType& type) {
    switch (type) {
        case DataType::CF16:
        case DataType::CF32:
        case DataType::CF64:
        case DataType::CI8:
        case DataType::CI16:
        case DataType::CI32:
        case DataType::CI64:
        case DataType::CU8:
        case DataType::CU16:
        case DataType::CU32:
        case DataType::CU64:
            return true;
        default:
            return false;
    }
}

std::string_view DataTypeToName(const DataType& type) {
    static const std::unordered_map<DataType, std::string_view> names = {
        {DataType::None, "NONE"},
        {DataType::F16,  "F16"},
        {DataType::F32,  "F32"},
        {DataType::F64,  "F64"},
        {DataType::I8,   "I8"},
        {DataType::I16,  "I16"},
        {DataType::I32,  "I32"},
        {DataType::I64,  "I64"},
        {DataType::U8,   "U8"},
        {DataType::U16,  "U16"},
        {DataType::U32,  "U32"},
        {DataType::U64,  "U64"},
        {DataType::CF16, "CF16"},
        {DataType::CF32, "CF32"},
        {DataType::CF64, "CF64"},
        {DataType::CI8,  "CI8"},
        {DataType::CI16, "CI16"},
        {DataType::CI32, "CI32"},
        {DataType::CI64, "CI64"},
        {DataType::CU8,  "CU8"},
        {DataType::CU16, "CU16"},
        {DataType::CU32, "CU32"},
        {DataType::CU64, "CU64"},
    };

    if (!names.contains(type)) {
        return "None";
    }
    return names.at(type);
}

DataType NameToDataType(const std::string_view& name) {
    static const std::unordered_map<std::string_view, DataType> names = {
        {"NONE", DataType::None},
        {"F16",  DataType::F16},
        {"F32",  DataType::F32},
        {"F64",  DataType::F64},
        {"I8",   DataType::I8},
        {"I16",  DataType::I16},
        {"I32",  DataType::I32},
        {"I64",  DataType::I64},
        {"U8",   DataType::U8},
        {"U16",  DataType::U16},
        {"U32",  DataType::U32},
        {"U64",  DataType::U64},
        {"CF16", DataType::CF16},
        {"CF32", DataType::CF32},
        {"CF64", DataType::CF64},
        {"CI8",  DataType::CI8},
        {"CI16", DataType::CI16},
        {"CI32", DataType::CI32},
        {"CI64", DataType::CI64},
        {"CU8",  DataType::CU8},
        {"CU16", DataType::CU16},
        {"CU32", DataType::CU32},
        {"CU64", DataType::CU64},
    };

    if (!names.contains(name)) {
        return DataType::None;
    }
    return names.at(name);
}

}  // namespace Jetstream
