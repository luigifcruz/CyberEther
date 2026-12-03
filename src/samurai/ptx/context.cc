#include "samurai/ptx/context.hh"

#include <bit>
#include <charconv>
#include <cstdio>

#include "jetstream/logger.hh"

namespace Jetstream::detail::samurai::Ptx {

namespace {

constexpr U32 kDefaultSmVersion = 80;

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

}  // namespace

PtxContext::PtxContext(const KernelIR& ir, std::string targetArch)
    : kernelIr(ir),
      arch(targetArch.empty() ? "sm_80" : std::move(targetArch)) {
    smVer = ParseSmVersion(arch);
    if (smVer >= 121) {
        ptxVer = "8.8";
    } else if (smVer >= 100) {
        ptxVer = "8.7";
    } else {
        ptxVer = "8.0";
    }
}

std::string PtxContext::reg(const ValueId id) const {
    return "%v" + std::to_string(id);
}

std::string PtxContext::regType(const IRType t) {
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
        default:
            return unsupported("register", t);
    }
}

std::string PtxContext::unsupported(const char* kind, const IRType t) {
    if (!unsupportedType) {
        JST_ERROR("[SAMURAI] Unsupported PTX {} type ({}).", kind, static_cast<U32>(t));
    }
    unsupportedType = true;
    return {};
}

Result PtxContext::status() const {
    return unsupportedType ? Result::ERROR : Result::SUCCESS;
}

std::string PtxContext::ParamType(const IRType t) {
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

std::string PtxContext::memSuffix(const IRType t) {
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
        default:
            return unsupported("memory", t);
    }
}

std::string PtxContext::arithSuffix(const IRType t) {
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
        default:
            return unsupported("arithmetic", t);
    }
}

std::string PtxContext::BitSuffix(const IRType t) {
    switch (IRTypeSize(t)) {
        case 1:
        case 2:
        case 4:  return ".b32";
        case 8:  return ".b64";
        default: return ".b32";
    }
}

std::string PtxContext::HexF32(const F32 f) {
    const U32 bits = std::bit_cast<U32>(f);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0f%08X", bits);
    return buf;
}

std::string PtxContext::HexF64(const F64 d) {
    const U64 bits = std::bit_cast<U64>(d);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0d%016llX", static_cast<unsigned long long>(bits));
    return buf;
}

}  // namespace Jetstream::detail::samurai::Ptx
