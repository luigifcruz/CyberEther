#include "samurai/ptx/context.hh"

#include <bit>
#include <charconv>
#include <locale>

#include "jetstream/logger.hh"

namespace Jetstream::detail::samurai::Ptx {

namespace {

constexpr U32 kDefaultSmVersion = 80;
constexpr U32 kMinHalfSmVersion = 53;

}  // namespace

U32 ParseSmVersion(const std::string& arch) {
    if (arch.rfind("sm_", 0) != 0 || arch.size() <= 3) {
        return kDefaultSmVersion;
    }
    U32 version = 0;
    const char* first = arch.data() + 3;
    const char* last = arch.data() + arch.size();
    const auto [end, error] = std::from_chars(first, last, version);
    if (error != std::errc() || end == first) {
        return kDefaultSmVersion;
    }
    return version;
}

Context::Context(const KernelIR& ir, std::string targetArch, const bool optimize)
    : kernelIr(ir),
      arch(targetArch.empty() ? "sm_80" : std::move(targetArch)),
      optimizeEnabled(optimize) {
    stream.imbue(std::locale::classic());
    smVer = ParseSmVersion(arch);
    if (smVer >= 121) {
        ptxVer = "8.8";
    } else if (smVer >= 120) {
        ptxVer = "8.7";
    } else if (smVer >= 110) {
        ptxVer = "9.0";
    } else if (smVer >= 103) {
        ptxVer = "8.8";
    } else if (smVer >= 100) {
        ptxVer = "8.7";
    } else {
        ptxVer = "8.0";
    }
}

std::string Context::reg(const ValueId id) const {
    return "%v" + std::to_string(id);
}

std::string Context::regType(const IRType t) {
    switch (t) {
        case IRType::Bool: return ".pred";
        case IRType::I8:
        case IRType::I16:
        case IRType::I32:  return ".s32";
        case IRType::I64:  return ".s64";
        case IRType::U8:
        case IRType::U16:
        case IRType::U32:  return ".u32";
        case IRType::U64:  return ".u64";
        case IRType::F16:  return ".b16";
        case IRType::F16x2: return ".b32";
        case IRType::F32:  return ".f32";
        case IRType::F64:  return ".f64";
        default:
            return unsupported("register", t);
    }
}

std::string Context::unsupported(const char* kind, const IRType t) {
    if (!unsupportedType) {
        JST_ERROR("[SAMURAI] Unsupported PTX {} type '{}' for target '{}'.", kind, IRTypeName(t), arch);
    }
    unsupportedType = true;
    return {};
}

Result Context::status() const {
    return unsupportedType ? Result::ERROR : Result::SUCCESS;
}

std::string Context::ParamType(const IRType t) {
    switch (t) {
        case IRType::I8:   return ".s8";
        case IRType::I16:  return ".s16";
        case IRType::I32:  return ".s32";
        case IRType::I64:  return ".s64";
        case IRType::U8:   return ".u8";
        case IRType::U16:  return ".u16";
        case IRType::U32:  return ".u32";
        case IRType::U64:  return ".u64";
        case IRType::F32:  return ".f32";
        case IRType::F64:  return ".f64";
        default:           return ".u64";
    }
}

std::string Context::memSuffix(const IRType t) {
    switch (t) {
        case IRType::I8:   return ".s8";
        case IRType::I16:  return ".s16";
        case IRType::I32:  return ".s32";
        case IRType::I64:  return ".s64";
        case IRType::U8:   return ".u8";
        case IRType::U16:  return ".u16";
        case IRType::U32:  return ".u32";
        case IRType::U64:  return ".u64";
        case IRType::F16:  return ".b16";
        case IRType::F32:  return ".f32";
        case IRType::F64:  return ".f64";
        default:
            return unsupported("memory", t);
    }
}

std::string Context::arithSuffix(const IRType t) {
    switch (t) {
        case IRType::Bool: return ".pred";
        case IRType::I8:
        case IRType::I16:
        case IRType::I32:  return ".s32";
        case IRType::I64:  return ".s64";
        case IRType::U8:
        case IRType::U16:
        case IRType::U32:  return ".u32";
        case IRType::U64:  return ".u64";
        case IRType::F32:  return ".f32";
        case IRType::F64:  return ".f64";
        case IRType::F16:
        case IRType::F16x2:
            if (!supportsSm(kMinHalfSmVersion)) {
                return unsupported("arithmetic", t);
            }
            return t == IRType::F16 ? ".f16" : ".f16x2";
        default:
            return unsupported("arithmetic", t);
    }
}

std::string Context::BitSuffix(const IRType t) {
    if (t == IRType::F16) {
        return ".b16";
    }
    switch (IRTypeSize(t)) {
        case 1:
        case 2:
        case 4:  return ".b32";
        case 8:  return ".b64";
        default: return ".b32";
    }
}

std::string Context::HexF32(const F32 f) {
    return jst::fmt::format("0f{:08X}", std::bit_cast<U32>(f));
}

std::string Context::HexF64(const F64 d) {
    return jst::fmt::format("0d{:016X}", std::bit_cast<U64>(d));
}

}  // namespace Jetstream::detail::samurai::Ptx
