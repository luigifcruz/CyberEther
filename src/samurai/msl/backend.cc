#include "samurai/msl/backend.hh"

#include <bit>
#include <cstdint>
#include <locale>
#include <set>
#include <sstream>
#include <string>
#include <utility>

#include "jetstream/logger.hh"
#include "jetstream/macros.hh"

namespace Jetstream::detail::samurai::Msl {

namespace {

// Software IEEE-754 binary64 helpers (Metal Shading Language lacks native double).
// Emitted only when a kernel uses F64 operations or storage.
constexpr const char* kSoftF64Helpers = R"msl(
constant uint64_t kF64SignMask = 0x8000000000000000ULL;
constant uint64_t kF64ExpMask  = 0x7FF0000000000000ULL;
constant uint64_t kF64FracMask = 0x000FFFFFFFFFFFFFULL;
constant uint64_t kF64QuietNaN = 0x7FF8000000000000ULL;
constant uint64_t kF64Implicit = 0x0010000000000000ULL;
constant uint32_t kF64FracBits = 52u;
constant int32_t  kF64ExpBias  = 1023;
constant int32_t  kF64ExpInf   = 0x7FF;
constant uint64_t kF64OneBits  = 0x3FF0000000000000ULL;

inline bool samurai_f64_isnan(uint64_t a) {
    return (a & ~kF64SignMask) > kF64ExpMask;
}

inline bool samurai_f64_isinf(uint64_t a) {
    return (a & ~kF64SignMask) == kF64ExpMask;
}

inline bool samurai_f64_isfinite(uint64_t a) {
    return (a & kF64ExpMask) != kF64ExpMask;
}

inline uint64_t samurai_f64_neg(uint64_t a) {
    return a ^ kF64SignMask;
}

inline uint64_t samurai_f64_abs(uint64_t a) {
    return a & ~kF64SignMask;
}

inline bool samurai_f64_eq(uint64_t a, uint64_t b) {
    if (samurai_f64_isnan(a) || samurai_f64_isnan(b)) { return false; }
    if (((a | b) & ~kF64SignMask) == 0ULL) { return true; }
    return a == b;
}

inline bool samurai_f64_ne(uint64_t a, uint64_t b) {
    return !samurai_f64_eq(a, b);
}

inline bool samurai_f64_lt(uint64_t a, uint64_t b) {
    if (samurai_f64_isnan(a) || samurai_f64_isnan(b)) { return false; }
    if (((a | b) & ~kF64SignMask) == 0ULL) { return false; }
    bool sa = (a & kF64SignMask) != 0ULL;
    bool sb = (b & kF64SignMask) != 0ULL;
    if (sa != sb) { return sa; }
    return sa ? (a > b) : (a < b);
}

inline bool samurai_f64_le(uint64_t a, uint64_t b) {
    if (samurai_f64_isnan(a) || samurai_f64_isnan(b)) { return false; }
    return samurai_f64_lt(a, b) || samurai_f64_eq(a, b);
}

inline bool samurai_f64_gt(uint64_t a, uint64_t b) {
    return samurai_f64_lt(b, a);
}

inline bool samurai_f64_ge(uint64_t a, uint64_t b) {
    return samurai_f64_le(b, a);
}

inline uint64_t samurai_f64_min(uint64_t a, uint64_t b) {
    if (samurai_f64_isnan(a)) { return b; }
    if (samurai_f64_isnan(b)) { return a; }
    if (((a | b) & ~kF64SignMask) == 0ULL) { return a | b; }
    return samurai_f64_lt(a, b) ? a : b;
}

inline uint64_t samurai_f64_max(uint64_t a, uint64_t b) {
    if (samurai_f64_isnan(a)) { return b; }
    if (samurai_f64_isnan(b)) { return a; }
    if (((a | b) & ~kF64SignMask) == 0ULL) { return a & b; }
    return samurai_f64_gt(a, b) ? a : b;
}

// Pack normalized or unnormalized significand `sig` where bit 62 corresponds to 1.0 * 2^(exp - 1023),
// with extra low bits in `sticky`. Rounds to nearest even.
inline uint64_t samurai_f64_pack(uint64_t sign, int32_t exp, uint64_t sig, uint64_t sticky) {
    if (sig == 0ULL && sticky == 0ULL) {
        return sign;
    }
    if ((sig & 0x8000000000000000ULL) != 0ULL) {
        sticky |= (sig & 1ULL);
        sig >>= 1;
        exp += 1;
    } else if (sig != 0ULL) {
        uint32_t lz = clz(sig);
        if (lz > 1u) {
            uint32_t shift = lz - 1u;
            sig <<= shift;
            exp -= int32_t(shift);
        }
    }
    if (exp >= 0x7FF) {
        return sign | kF64ExpMask;
    }
    if (exp <= 0) {
        int32_t rshift = 1 - exp;
        if (rshift >= 64) {
            return sign;
        }
        uint64_t lost = sig & ((1ULL << rshift) - 1ULL);
        sticky |= lost;
        sig >>= rshift;
        exp = 0;
    }
    // sig bit 62..10 holds 53-bit significand (bit 62 = implicit 1, bits 61..10 = frac).
    uint64_t rem = sig & 0x3FFULL;
    uint64_t frac = sig >> 10;
    bool roundUp = (rem > 0x200ULL) || (rem == 0x200ULL && (sticky != 0ULL || (frac & 1ULL) != 0ULL));
    if (roundUp) {
        frac += 1ULL;
        if (exp == 0 && frac == kF64Implicit) {
            exp = 1;
        } else if (frac >= (kF64Implicit << 1)) {
            frac >>= 1;
            exp += 1;
            if (exp >= 0x7FF) {
                return sign | kF64ExpMask;
            }
        }
    }
    if (exp == 0) {
        return sign | (frac & kF64FracMask);
    }
    return sign | (uint64_t(exp) << 52) | (frac & kF64FracMask);
}

inline uint64_t samurai_f64_add(uint64_t a, uint64_t b) {
    if (samurai_f64_isnan(a) || samurai_f64_isnan(b)) { return kF64QuietNaN; }
    uint64_t sa = a & kF64SignMask;
    uint64_t sb = b & kF64SignMask;
    int32_t ea = int32_t((a >> 52) & 0x7FFULL);
    int32_t eb = int32_t((b >> 52) & 0x7FFULL);
    uint64_t ma = a & kF64FracMask;
    uint64_t mb = b & kF64FracMask;
    if (ea == 0x7FF || eb == 0x7FF) {
        if (ea == 0x7FF && eb == 0x7FF && sa != sb) { return kF64QuietNaN; }
        return (ea == 0x7FF) ? a : b;
    }
    if (ea == 0 && ma == 0ULL) {
        if (eb == 0 && mb == 0ULL) { return sa & sb; }
        return b;
    }
    if (eb == 0 && mb == 0ULL) { return a; }

    uint64_t siga = (ea == 0) ? (ma << 10) : ((kF64Implicit | ma) << 10);
    uint64_t sigb = (eb == 0) ? (mb << 10) : ((kF64Implicit | mb) << 10);
    if (ea == 0) { ea = 1; }
    if (eb == 0) { eb = 1; }

    if (ea < eb || (ea == eb && siga < sigb)) {
        uint64_t ts = sa; sa = sb; sb = ts;
        int32_t te = ea; ea = eb; eb = te;
        uint64_t tm = siga; siga = sigb; sigb = tm;
    }
    int32_t diff = ea - eb;
    uint64_t sticky = 0ULL;
    if (diff >= 64) {
        sticky = (sigb != 0ULL) ? 1ULL : 0ULL;
        sigb = 0ULL;
    } else if (diff > 0) {
        sticky = (sigb & ((1ULL << diff) - 1ULL)) != 0ULL ? 1ULL : 0ULL;
        sigb >>= diff;
    }
    if (sa == sb) {
        uint64_t sum = siga + sigb;
        return samurai_f64_pack(sa, ea, sum, sticky);
    }
    if (siga == sigb && sticky == 0ULL) {
        return 0ULL;
    }
    uint64_t res = siga - sigb;
    if (sticky != 0ULL) {
        res -= 1ULL;
    }
    return samurai_f64_pack(sa, ea, res, sticky);
}

inline uint64_t samurai_f64_sub(uint64_t a, uint64_t b) {
    return samurai_f64_add(a, b ^ kF64SignMask);
}

inline uint64_t samurai_f64_mul(uint64_t a, uint64_t b) {
    if (samurai_f64_isnan(a) || samurai_f64_isnan(b)) { return kF64QuietNaN; }
    uint64_t sign = (a ^ b) & kF64SignMask;
    int32_t ea = int32_t((a >> 52) & 0x7FFULL);
    int32_t eb = int32_t((b >> 52) & 0x7FFULL);
    uint64_t ma = a & kF64FracMask;
    uint64_t mb = b & kF64FracMask;
    bool za = (ea == 0 && ma == 0ULL);
    bool zb = (eb == 0 && mb == 0ULL);
    if (ea == 0x7FF || eb == 0x7FF) {
        if (za || zb) { return kF64QuietNaN; }
        return sign | kF64ExpMask;
    }
    if (za || zb) { return sign; }

    uint64_t siga = (ea == 0) ? ma : (kF64Implicit | ma);
    uint64_t sigb = (eb == 0) ? mb : (kF64Implicit | mb);
    if (ea == 0) { ea = 1; }
    if (eb == 0) { eb = 1; }

    uint32_t lza = clz(siga) - 11u;
    siga <<= lza;
    ea -= int32_t(lza);
    uint32_t lzb = clz(sigb) - 11u;
    sigb <<= lzb;
    eb -= int32_t(lzb);

    // Shift both to bit 63 (siga << 11, sigb << 11) so mulhi gives bits 127..64.
    uint64_t ua = siga << 11;
    uint64_t ub = sigb << 11;
    uint64_t hi = mulhi(ua, ub);
    uint64_t lo = ua * ub;
    int32_t exp = ea + eb - 1023;
    // Product of [1, 2) * [1, 2) is in [1, 4): bit 63 set means [2, 4), bit 62 set means [1, 2).
    // samurai_f64_pack normalizes bit 63 when set.
    uint64_t sticky = (lo != 0ULL) ? 1ULL : 0ULL;
    return samurai_f64_pack(sign, exp, hi, sticky);
}

inline uint64_t samurai_f64_div(uint64_t a, uint64_t b) {
    if (samurai_f64_isnan(a) || samurai_f64_isnan(b)) { return kF64QuietNaN; }
    uint64_t sign = (a ^ b) & kF64SignMask;
    int32_t ea = int32_t((a >> 52) & 0x7FFULL);
    int32_t eb = int32_t((b >> 52) & 0x7FFULL);
    uint64_t ma = a & kF64FracMask;
    uint64_t mb = b & kF64FracMask;
    bool za = (ea == 0 && ma == 0ULL);
    bool zb = (eb == 0 && mb == 0ULL);
    if (ea == 0x7FF) {
        if (eb == 0x7FF) { return kF64QuietNaN; }
        return sign | kF64ExpMask;
    }
    if (eb == 0x7FF) { return sign; }
    if (zb) {
        if (za) { return kF64QuietNaN; }
        return sign | kF64ExpMask;
    }
    if (za) { return sign; }

    uint64_t siga = (ea == 0) ? ma : (kF64Implicit | ma);
    uint64_t sigb = (eb == 0) ? mb : (kF64Implicit | mb);
    if (ea == 0) { ea = 1; }
    if (eb == 0) { eb = 1; }

    uint32_t lza = clz(siga) - 11u;
    siga <<= lza;
    ea -= int32_t(lza);
    uint32_t lzb = clz(sigb) - 11u;
    sigb <<= lzb;
    eb -= int32_t(lzb);

    int32_t exp = ea - eb + 1023;
    if (siga < sigb) {
        siga <<= 1;
        exp -= 1;
    }
    uint64_t q = 0ULL;
    uint64_t rem = siga;
    for (int32_t i = 0; i < 55; ++i) {
        q <<= 1;
        if (rem >= sigb) {
            rem -= sigb;
            q |= 1ULL;
        }
        rem <<= 1;
    }
    // q has 55 bits (bit 54 = implicit 1). Shift left by 8 so bit 62 = implicit 1.
    return samurai_f64_pack(sign, exp, q << 8, rem != 0ULL ? 1ULL : 0ULL);
}

inline uint64_t samurai_f64_sqrt(uint64_t a) {
    if (samurai_f64_isnan(a)) { return kF64QuietNaN; }
    if ((a & ~kF64SignMask) == 0ULL) { return a; }
    if ((a & kF64SignMask) != 0ULL) { return kF64QuietNaN; }
    int32_t ea = int32_t((a >> 52) & 0x7FFULL);
    if (ea == 0x7FF) { return a; }
    uint64_t ma = a & kF64FracMask;
    uint64_t siga = (ea == 0) ? ma : (kF64Implicit | ma);
    if (ea == 0) { ea = 1; }
    uint32_t lza = clz(siga) - 11u;
    siga <<= lza;
    ea -= int32_t(lza);

    int32_t unbiased = ea - 1023;
    if ((unbiased & 1) != 0) {
        siga <<= 1;
        unbiased -= 1;
    }
    int32_t exp = (unbiased >> 1) + 1023;
    // Digit-by-digit binary square root for 55 bits.
    uint64_t root = 0ULL;
    uint64_t rem = 0ULL;
    for (int32_t i = 54; i >= 0; --i) {
        int32_t shift = (i - 28) * 2;
        uint64_t bits = 0ULL;
        if (shift >= 0 && shift < 64) {
            bits = (siga >> shift) & 3ULL;
        }
        rem = (rem << 2) | bits;
        uint64_t cand = (root << 2) | 1ULL;
        root <<= 1;
        if (rem >= cand) {
            rem -= cand;
            root |= 1ULL;
        }
    }
    return samurai_f64_pack(0ULL, exp, root << 8, rem != 0ULL ? 1ULL : 0ULL);
}

inline uint64_t samurai_f64_floor(uint64_t a) {
    uint64_t sign = a & kF64SignMask;
    int32_t exp = int32_t((a >> kF64FracBits) & uint64_t(kF64ExpInf));
    uint64_t frac = a & kF64FracMask;
    if (exp == kF64ExpInf) { return (frac != 0ULL) ? (a | kF64QuietNaN) : a; }
    if (exp >= kF64ExpBias + int32_t(kF64FracBits)) { return a; }
    if (exp < kF64ExpBias) {
        if (exp == 0 && frac == 0ULL) { return a; }
        return (sign != 0ULL) ? (kF64SignMask | kF64OneBits) : 0ULL;
    }
    uint32_t fracBits = uint32_t(kF64ExpBias + int32_t(kF64FracBits) - exp);
    uint64_t mask = (1ULL << fracBits) - 1ULL;
    uint64_t rem = a & mask;
    uint64_t base = a & ~mask;
    if (sign != 0ULL && rem != 0ULL) {
        base += (1ULL << fracBits);
    }
    return base;
}

inline uint64_t samurai_f64_rint(uint64_t a) {
    uint64_t sign = a & kF64SignMask;
    int32_t exp = int32_t((a >> 52) & 0x7FFULL);
    uint64_t frac = a & kF64FracMask;
    if (exp == 0x7FF) { return (frac != 0ULL) ? (a | kF64QuietNaN) : a; }
    if (exp >= 1023 + 52) { return a; }
    if (exp < 1022) { return sign; }
    if (exp == 1022) {
        return (frac != 0ULL) ? (sign | 0x3FF0000000000000ULL) : sign;
    }
    uint32_t fracBits = uint32_t(1023 + 52 - exp);
    uint64_t mask = (1ULL << fracBits) - 1ULL;
    uint64_t halfBit = 1ULL << (fracBits - 1u);
    uint64_t rem = a & mask;
    uint64_t base = a & ~mask;
    if (rem > halfBit || (rem == halfBit && ((base >> fracBits) & 1ULL) != 0ULL)) {
        base += (1ULL << fracBits);
    }
    return base;
}

inline uint64_t samurai_f64_from_f32(float f) {
    uint32_t u = as_type<uint32_t>(f);
    uint64_t sign = uint64_t(u >> 31) << 63;
    uint32_t e = (u >> 23) & 0xFFu;
    uint32_t m = u & 0x7FFFFFu;
    if (e == 0xFFu) {
        if (m != 0u) { return sign | kF64QuietNaN | (uint64_t(m) << 29); }
        return sign | kF64ExpMask;
    }
    if (e == 0u) {
        if (m == 0u) { return sign; }
        uint32_t lz = clz(m) - 8u;
        m <<= lz;
        uint32_t exp64 = 897u - lz;
        return sign | (uint64_t(exp64) << 52) | (uint64_t(m & 0x7FFFFFu) << 29);
    }
    return sign | (uint64_t(e + 896u) << 52) | (uint64_t(m) << 29);
}

inline float samurai_f64_to_f32(uint64_t a) {
    uint32_t sign = uint32_t(a >> 32) & 0x80000000u;
    int32_t exp = int32_t((a >> 52) & 0x7FFULL);
    uint64_t frac = a & kF64FracMask;
    if (exp == 0x7FF) {
        if (frac != 0ULL) { return as_type<float>(sign | 0x7FC00000u | uint32_t(frac >> 29)); }
        return as_type<float>(sign | 0x7F800000u);
    }
    if (exp == 0) { return as_type<float>(sign); }
    int32_t e32 = exp - 896;
    if (e32 >= 255) { return as_type<float>(sign | 0x7F800000u); }
    if (e32 <= 0) {
        int32_t shift = 29 + (1 - e32);
        if (shift >= 54) { return as_type<float>(sign); }
        uint64_t full = kF64Implicit | frac;
        uint64_t halfBit = 1ULL << (shift - 1);
        uint64_t mask = (1ULL << shift) - 1ULL;
        uint64_t rem = full & mask;
        uint32_t q = uint32_t(full >> shift);
        if (rem > halfBit || (rem == halfBit && (q & 1u) != 0u)) { q += 1u; }
        return as_type<float>(sign | q);
    }
    uint64_t rem = frac & 0x1FFFFFFFULL;
    uint32_t m32 = uint32_t(frac >> 29);
    if (rem > 0x10000000ULL || (rem == 0x10000000ULL && (m32 & 1u) != 0u)) {
        m32 += 1u;
        if (m32 >= 0x800000u) {
            m32 = 0u;
            e32 += 1;
            if (e32 >= 255) { return as_type<float>(sign | 0x7F800000u); }
        }
    }
    return as_type<float>(sign | (uint32_t(e32) << 23) | m32);
}

inline half samurai_f64_to_f16(uint64_t a) {
    uint16_t sign = uint16_t((a >> 48) & 0x8000ULL);
    int32_t exp = int32_t((a >> 52) & 0x7FFULL);
    uint64_t frac = a & kF64FracMask;
    if (exp == 0x7FF) {
        if (frac != 0ULL) { return as_type<half>(uint16_t(sign | 0x7E00u | uint16_t(frac >> 42))); }
        return as_type<half>(uint16_t(sign | 0x7C00u));
    }
    if (exp == 0) { return as_type<half>(sign); }
    int32_t e16 = exp - 1008;
    if (e16 >= 31) { return as_type<half>(uint16_t(sign | 0x7C00u)); }
    if (e16 <= 0) {
        int32_t shift = 42 + (1 - e16);
        if (shift >= 54) { return as_type<half>(sign); }
        uint64_t full = kF64Implicit | frac;
        uint64_t halfBit = 1ULL << (shift - 1);
        uint64_t mask = (1ULL << shift) - 1ULL;
        uint64_t rem = full & mask;
        uint16_t q = uint16_t(full >> shift);
        if (rem > halfBit || (rem == halfBit && (q & 1u) != 0u)) { q += 1u; }
        return as_type<half>(uint16_t(sign | q));
    }
    uint64_t rem = frac & 0x3FFFFFFFFFFULL;
    uint16_t m16 = uint16_t(frac >> 42);
    if (rem > 0x20000000000ULL || (rem == 0x20000000000ULL && (m16 & 1u) != 0u)) {
        m16 += 1u;
        if (m16 >= 0x400u) {
            m16 = 0u;
            e16 += 1;
            if (e16 >= 31) { return as_type<half>(uint16_t(sign | 0x7C00u)); }
        }
    }
    return as_type<half>(uint16_t(sign | (uint16_t(e16) << 10) | m16));
}

inline uint64_t samurai_f64_from_u64(uint64_t v) {
    if (v == 0ULL) { return 0ULL; }
    uint32_t lz = clz(v);
    int32_t exp = 1023 + (63 - int32_t(lz));
    uint64_t norm = v << lz;
    uint64_t sticky = (norm & 1ULL) != 0ULL ? 1ULL : 0ULL;
    return samurai_f64_pack(0ULL, exp, norm >> 1, sticky);
}

inline uint64_t samurai_f64_from_i64(int64_t v) {
    if (v == 0LL) { return 0ULL; }
    uint64_t sign = (v < 0LL) ? kF64SignMask : 0ULL;
    uint64_t mag = (v < 0LL) ? (0ULL - uint64_t(v)) : uint64_t(v);
    return sign | samurai_f64_from_u64(mag);
}

inline uint64_t samurai_f64_to_u64(uint64_t a) {
    if ((a & kF64SignMask) != 0ULL) { return 0ULL; }
    int32_t exp = int32_t((a >> 52) & 0x7FFULL) - 1023;
    if (exp < 0) { return 0ULL; }
    if (exp >= 64) { return 0xFFFFFFFFFFFFFFFFULL; }
    uint64_t sig = kF64Implicit | (a & kF64FracMask);
    if (exp >= 52) { return sig << (exp - 52); }
    return sig >> (52 - exp);
}

inline int64_t samurai_f64_to_i64(uint64_t a) {
    bool neg = (a & kF64SignMask) != 0ULL;
    int32_t exp = int32_t((a >> 52) & 0x7FFULL) - 1023;
    if (exp < 0) { return 0LL; }
    if (exp >= 63) {
        return neg ? as_type<int64_t>(0x8000000000000000ULL) : int64_t(0x7FFFFFFFFFFFFFFFULL);
    }
    uint64_t sig = kF64Implicit | (a & kF64FracMask);
    uint64_t mag = (exp >= 52) ? (sig << (exp - 52)) : (sig >> (52 - exp));
    return neg ? as_type<int64_t>(0ULL - mag) : int64_t(mag);
}
)msl";

std::string MslType(const IRType t) {
    switch (t) {
        case IRType::Void:  return "void";
        case IRType::Bool:  return "bool";
        case IRType::I8:    return "int8_t";
        case IRType::I16:   return "int16_t";
        case IRType::I32:   return "int32_t";
        case IRType::I64:   return "int64_t";
        case IRType::U8:    return "uint8_t";
        case IRType::U16:   return "uint16_t";
        case IRType::U32:   return "uint32_t";
        case IRType::U64:   return "uint64_t";
        case IRType::F16:   return "half";
        case IRType::F32:   return "float";
        case IRType::F64:   return "uint64_t";
        case IRType::U32x2: return "uint2";
        case IRType::U32x4: return "uint4";
        case IRType::F16x2: return "half2";
        case IRType::F32x2: return "float2";
        case IRType::F32x4: return "float4";
    }
    return "void";
}

constexpr U32 kMaxMetalBufferBindings = 31;

std::string EscapeMslString(const std::string& input) {
    std::string escaped;
    escaped.reserve(input.size());
    for (const char c : input) {
        if (c == '\\' || c == '"') {
            escaped.push_back('\\');
        }
        escaped.push_back(c);
    }
    return escaped;
}

const char* WrappingUnsignedMslType(const IRType t) {
    return (IRTypeSize(t) == 8) ? "uint64_t" : "uint32_t";
}

std::string FormatWrappingIntOp(const IRType t, const char* op, const std::string& lhs, const std::string& rhs) {
    const char* uType = WrappingUnsignedMslType(t);
    const std::string expr = jst::fmt::format("(static_cast<{}>({}) {} static_cast<{}>({}))",
                                              uType, lhs, op, uType, rhs);
    if (IRTypeSize(t) >= 4 && IsIRSigned(t)) {
        return jst::fmt::format("as_type<{}>({})", MslType(t), expr);
    }
    return jst::fmt::format("static_cast<{}>({})", MslType(t), expr);
}

const char* SimdFunction(const OpCode op) {
    switch (op) {
        case OpCode::SubgroupMin:          return "simd_min";
        case OpCode::SubgroupMax:          return "simd_max";
        case OpCode::SubgroupInclusiveAdd: return "simd_prefix_inclusive_sum";
        case OpCode::SubgroupExclusiveAdd: return "simd_prefix_exclusive_sum";
        default:                           return "simd_sum";
    }
}

std::string SimdHelperName(const OpCode op, const IRType type) {
    return jst::fmt::format("samurai_{}_{}", SimdFunction(op), IRTypeName(type));
}

std::string SimdCombine(const OpCode op, const IRType type) {
    if (op == OpCode::SubgroupMin || op == OpCode::SubgroupMax) {
        const char* fn = op == OpCode::SubgroupMin ? "min" : "max";
        if (type == IRType::F64) {
            return jst::fmt::format("samurai_f64_{}(acc, peer)", fn);
        }
        if (type == IRType::F32) {
            return jst::fmt::format("{}(acc, peer)", fn);
        }
        return op == OpCode::SubgroupMin ? "acc < peer ? acc : peer" : "acc > peer ? acc : peer";
    }
    if (type == IRType::F32) {
        return "acc + peer";
    }
    return type == IRType::F64 ? "samurai_f64_add(acc, peer)" : FormatWrappingIntOp(type, "+", "acc", "peer");
}

std::string SimdHelper(const OpCode op, const IRType type) {
    const std::string scalar = MslType(type);
    const std::string combine = SimdCombine(op, type);
    const bool scan = IsSubgroupScan(op);
    std::string helper = jst::fmt::format("\ninline {} {}({} v{}) {{\n",
                                          scalar,
                                          SimdHelperName(op, type),
                                          scalar,
                                          scan ? ", uint32_t lane" : "");
    if (scan) {
        helper += jst::fmt::format("    const bool exclusive = {};\n", op == OpCode::SubgroupExclusiveAdd);
    }
    helper += "    uint32_t mask = static_cast<uint32_t>(static_cast<simd_vote::vote_t>(simd_ballot(true)));";

    // In a divergent branch simd_min(float) can return the full group's minimum.
    // Use native F32 collectives only when all lanes participate.
    if (type == IRType::F32) {
        helper += jst::fmt::format(R"msl(
    if (mask == 0xffffffffu) {{
        return {}(v);
    }}
)msl",
                                   SimdFunction(op));
    } else if (scan) {
        helper += jst::fmt::format(R"msl(
    if ((mask & (mask + 1u)) == 0u) {{
        {0} acc = v;
        for (uint16_t delta = 1u; delta < 32u; delta <<= 1) {{
            {0} peer = as_type<{0}>(simd_shuffle_up(as_type<uint2>(acc), delta));
            if (lane >= delta) {{ acc = {1}; }}
        }}
        if (exclusive) {{
            uint2 previous = simd_shuffle_up(as_type<uint2>(acc), uint16_t(1));
            return lane == 0u ? {0}(0) : as_type<{0}>(previous);
        }}
        return acc;
    }}
)msl",
                                   scalar,
                                   combine);
    } else {
        helper += jst::fmt::format(R"msl(
    if (mask == 0xffffffffu) {{
        {0} acc = v;
        for (uint16_t delta = 16u; delta > 0u; delta >>= 1) {{
            {0} peer = as_type<{0}>(simd_shuffle_xor(as_type<uint2>(acc), delta));
            acc = {1};
        }}
        return acc;
    }}
)msl",
                                   scalar,
                                   combine);
    }

    // All active lanes shuffle every source, even after their prefix ends.
    const char* source = scan ? "source" : "static_cast<uint16_t>(ctz(mask))";
    const auto shuffle = type == IRType::F32 ? jst::fmt::format("simd_shuffle(v, {})", source) :
                                               jst::fmt::format("as_type<{}>(simd_shuffle(as_type<uint2>(v), {}))", scalar, source);
    if (scan) {
        helper += jst::fmt::format(R"msl(    {0} acc = 0;
    while (mask != 0u) {{
        uint16_t source = static_cast<uint16_t>(ctz(mask));
        {0} peer = {1};
        if (exclusive ? source < lane : source <= lane) {{ acc = {2}; }}
        mask &= mask - 1u;
    }}
    return acc;
}}
)msl",
                                   scalar,
                                   shuffle,
                                   combine);
    } else {
        helper += jst::fmt::format(R"msl(    {0} acc = {1};
    mask &= mask - 1u;
    while (mask != 0u) {{
        {0} peer = {1};
        acc = {2};
        mask &= mask - 1u;
    }}
    return acc;
}}
)msl",
                                   scalar,
                                   shuffle,
                                   combine);
    }
    return helper;
}

class Emitter {
 public:
    Result emit(const KernelIR& ir, std::string& mslOut) {
        kernelIr = &ir;
        out.str("");
        out.clear();
        out.imbue(std::locale::classic());

        const U32 totalBindings = static_cast<U32>(ir.bufParams.size()) +
                                  (ir.scalarParams.empty() ? 0u : 1u);
        if (totalBindings > kMaxMetalBufferBindings) {
            JST_ERROR("[SAMURAI] Kernel '{}' requires {} Metal buffer bindings, exceeding the limit ({}).",
                      ir.name, totalBindings, kMaxMetalBufferBindings);
            return Result::ERROR;
        }

        bool usesF64 = ir.usesFloat64;
        for (const auto& bp : ir.bufParams) {
            if (bp.elemType == IRType::F64) {
                usesF64 = true;
            }
        }
        for (const auto& sp : ir.scalarParams) {
            if (sp.type == IRType::F64) {
                usesF64 = true;
            }
        }
        for (const auto& sv : ir.sharedVars) {
            if (sv.elemType == IRType::F64) {
                usesF64 = true;
            }
        }
        for (const auto& lv : ir.localVars) {
            if (lv.type == IRType::F64) {
                usesF64 = true;
            }
        }

        simdHelpers.clear();
        floatQuotients.clear();

        if (!ir.scalarParams.empty()) {
            out << "\nstruct __attribute__((packed)) SamuraiPushConstants {\n";
            U32 curOffset = 0;
            U32 padIndex = 0;
            for (U32 i = 0; i < ir.scalarParams.size(); ++i) {
                const auto& sp = ir.scalarParams[i];
                if (sp.pushOffset > curOffset) {
                    out << "    uint8_t _pad" << padIndex++ << "[" << (sp.pushOffset - curOffset) << "];\n";
                    curOffset = sp.pushOffset;
                }
                out << "    " << MslType(sp.type) << " sp" << i << ";\n";
                curOffset += IRTypeSize(sp.type);
            }
            if (ir.pushConstantBytes > curOffset) {
                out << "    uint8_t _pad" << padIndex++ << "[" << (ir.pushConstantBytes - curOffset) << "];\n";
            }
            out << "};\n";
            out << "static_assert(sizeof(SamuraiPushConstants) == " << ir.pushConstantBytes
                << ", \"SamuraiPushConstants size mismatch\");\n";
            for (U32 i = 0; i < ir.scalarParams.size(); ++i) {
                out << "static_assert(__builtin_offsetof(SamuraiPushConstants, sp" << i << ") == "
                    << ir.scalarParams[i].pushOffset << ", \"SamuraiPushConstants offset mismatch\");\n";
            }
        }

        out << "\n[[host_name(\"" << EscapeMslString(ir.name) << "\")]]\n"
            << "kernel void _samurai_entry(\n";
        for (U32 i = 0; i < ir.bufParams.size(); ++i) {
            const auto& bp = ir.bufParams[i];
            out << "    " << (bp.isMut ? "device " : "const device ")
                << MslType(bp.elemType) << "* buf" << i
                << " [[buffer(" << bp.binding << ")]],\n";
        }
        if (!ir.scalarParams.empty()) {
            const U32 scalarBinding = static_cast<U32>(ir.bufParams.size());
            out << "    constant SamuraiPushConstants& pc [[buffer(" << scalarBinding << ")]],\n";
        }
        if (ir.usesSubgroupArith) {
            out << "    uint32_t _lane [[thread_index_in_simdgroup]],\n";
        }
        out << "    uint3 _gid [[thread_position_in_grid]],\n"
            << "    uint3 _lid [[thread_position_in_threadgroup]],\n"
            << "    uint3 _wid [[threadgroup_position_in_grid]])\n"
            << "{\n";

        for (U32 i = 0; i < ir.sharedVars.size(); ++i) {
            const auto& sv = ir.sharedVars[i];
            const U64 count = (sv.count == 0) ? 1 : sv.count;
            out << "    threadgroup " << MslType(sv.elemType)
                << " smem_" << i << "[" << count << "];\n";
        }
        for (U32 i = 0; i < ir.localVars.size(); ++i) {
            const auto& lv = ir.localVars[i];
            out << "    " << MslType(lv.type) << " lv_" << i << "{};\n";
        }

        JST_CHECK(emitBlock(ir.body, 1));

        out << "}\n";
        mslOut = "#include <metal_stdlib>\nusing namespace metal;\n";
        if (usesF64) {
            mslOut += kSoftF64Helpers;
        }
        for (const auto& [op, type] : simdHelpers) {
            mslOut += SimdHelper(op, type);
        }
        mslOut += out.str();

        return Result::SUCCESS;
    }

 private:
    const KernelIR* kernelIr = nullptr;
    std::ostringstream out;
    std::set<std::pair<OpCode, IRType>> simdHelpers;
    std::set<ValueId> floatQuotients;

    static std::string Indent(const U32 depth) {
        return std::string(depth * 4, ' ');
    }

    static std::string Val(const ValueId id) {
        return jst::fmt::format("v{}", id);
    }

    Result emitBlock(const Block& blk, const U32 depth) {
        const std::string ind = Indent(depth);
        for (const auto& stmt : blk) {
            switch (stmt.kind) {
                case Stmt::Kind::Inst:
                    JST_CHECK(emitInst(stmt.inst, ind));
                    break;
                case Stmt::Kind::If:
                    out << ind << "if (" << Val(stmt.cond) << ") {\n";
                    JST_CHECK(emitBlock(stmt.thenBlock, depth + 1));
                    if (!stmt.elseBlock.empty()) {
                        out << ind << "} else {\n";
                        JST_CHECK(emitBlock(stmt.elseBlock, depth + 1));
                    }
                    out << ind << "}\n";
                    break;
                case Stmt::Kind::While:
                    out << ind << "while (true) {\n";
                    JST_CHECK(emitBlock(stmt.condBlock, depth + 1));
                    out << Indent(depth + 1) << "if (!" << Val(stmt.whileCond) << ") { break; }\n";
                    JST_CHECK(emitBlock(stmt.bodyBlock, depth + 1));
                    out << ind << "}\n";
                    break;
                case Stmt::Kind::Return:
                    out << ind << "return;\n";
                    break;
            }
        }

        return Result::SUCCESS;
    }

    Result emitInst(const Inst& in, const std::string& ind) {
        std::string expr;

        switch (in.op) {
            case OpCode::ConstInt:
                switch (in.type) {
                    case IRType::I8:
                        expr = jst::fmt::format("int8_t({})", static_cast<I32>(static_cast<I8>(in.immU64)));
                        break;
                    case IRType::U8:
                        expr = jst::fmt::format("uint8_t({}u)", static_cast<U32>(static_cast<U8>(in.immU64)));
                        break;
                    case IRType::I16:
                        expr = jst::fmt::format("int16_t({})", static_cast<I32>(static_cast<I16>(in.immU64)));
                        break;
                    case IRType::U16:
                        expr = jst::fmt::format("uint16_t({}u)", static_cast<U32>(static_cast<U16>(in.immU64)));
                        break;
                    case IRType::I32:
                        expr = jst::fmt::format("as_type<int32_t>(uint32_t({:#x}u))", static_cast<U32>(in.immU64));
                        break;
                    case IRType::U32:
                        expr = jst::fmt::format("uint32_t({:#x}u)", static_cast<U32>(in.immU64));
                        break;
                    case IRType::I64:
                        expr = jst::fmt::format("as_type<int64_t>(uint64_t({:#x}ULL))", in.immU64);
                        break;
                    case IRType::U64:
                        expr = jst::fmt::format("uint64_t({:#x}ULL)", in.immU64);
                        break;
                    default:
                        JST_ERROR("[SAMURAI] Unsupported ConstInt type ({}) in MSL lowering.", IRTypeName(in.type));
                        return Result::ERROR;
                }
                break;

            case OpCode::ConstFloat:
                if (in.type == IRType::F32) {
                    const U32 bits = std::bit_cast<U32>(static_cast<F32>(in.immF64));
                    expr = jst::fmt::format("as_type<float>(uint32_t({:#010x}u))", bits);
                } else {
                    const U64 bits = std::bit_cast<U64>(in.immF64);
                    expr = jst::fmt::format("uint64_t({:#018x}ULL)", bits);
                }
                break;

            case OpCode::ConstBool:
                expr = in.immU64 ? "true" : "false";
                break;

            case OpCode::BuiltIn:
                switch (in.builtIn) {
                    case BuiltInKind::GidX:  expr = "uint64_t(_gid.x)"; break;
                    case BuiltInKind::GidY:  expr = "uint64_t(_gid.y)"; break;
                    case BuiltInKind::GidZ:  expr = "uint64_t(_gid.z)"; break;
                    case BuiltInKind::LidX:  expr = "uint64_t(_lid.x)"; break;
                    case BuiltInKind::LidY:  expr = "uint64_t(_lid.y)"; break;
                    case BuiltInKind::LidZ:  expr = "uint64_t(_lid.z)"; break;
                    case BuiltInKind::WidX:  expr = "uint64_t(_wid.x)"; break;
                    case BuiltInKind::WidY:  expr = "uint64_t(_wid.y)"; break;
                    case BuiltInKind::WidZ:  expr = "uint64_t(_wid.z)"; break;
                    case BuiltInKind::WdimX: expr = jst::fmt::format("uint64_t({}ULL)", kernelIr->wgX); break;
                    case BuiltInKind::WdimY: expr = jst::fmt::format("uint64_t({}ULL)", kernelIr->wgY); break;
                    case BuiltInKind::WdimZ: expr = jst::fmt::format("uint64_t({}ULL)", kernelIr->wgZ); break;
                }
                break;

            case OpCode::ScalarParam:
                expr = jst::fmt::format("pc.sp{}", in.paramIndex);
                break;

            case OpCode::Add:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_add({}, {})", Val(in.args[0]), Val(in.args[1]));
                } else if (IsIRInt(in.type)) {
                    expr = FormatWrappingIntOp(in.type, "+", Val(in.args[0]), Val(in.args[1]));
                } else {
                    expr = jst::fmt::format("({} + {})", Val(in.args[0]), Val(in.args[1]));
                }
                break;

            case OpCode::Sub:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_sub({}, {})", Val(in.args[0]), Val(in.args[1]));
                } else if (IsIRInt(in.type)) {
                    expr = FormatWrappingIntOp(in.type, "-", Val(in.args[0]), Val(in.args[1]));
                } else {
                    expr = jst::fmt::format("({} - {})", Val(in.args[0]), Val(in.args[1]));
                }
                break;

            case OpCode::Mul:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_mul({}, {})", Val(in.args[0]), Val(in.args[1]));
                } else if (IsIRInt(in.type)) {
                    expr = FormatWrappingIntOp(in.type, "*", Val(in.args[0]), Val(in.args[1]));
                } else {
                    expr = jst::fmt::format("({} * {})", Val(in.args[0]), Val(in.args[1]));
                }
                break;

            case OpCode::Div:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_div({}, {})", Val(in.args[0]), Val(in.args[1]));
                } else {
                    if (in.type == IRType::F32 && kernelIr->usesFloat16) {
                        floatQuotients.insert(in.id);
                    }
                    expr = jst::fmt::format("({} / {})", Val(in.args[0]), Val(in.args[1]));
                }
                break;

            case OpCode::Mod:
                expr = jst::fmt::format("({} % {})", Val(in.args[0]), Val(in.args[1]));
                break;

            case OpCode::Neg:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_neg({})", Val(in.args[0]));
                } else if (IsIRInt(in.type)) {
                    expr = FormatWrappingIntOp(in.type, "-", "0u", Val(in.args[0]));
                } else {
                    expr = jst::fmt::format("(-{})", Val(in.args[0]));
                }
                break;

            case OpCode::BitAnd:
                expr = jst::fmt::format("({} & {})", Val(in.args[0]), Val(in.args[1]));
                break;

            case OpCode::BitOr:
                expr = jst::fmt::format("({} | {})", Val(in.args[0]), Val(in.args[1]));
                break;

            case OpCode::BitXor:
                expr = jst::fmt::format("({} ^ {})", Val(in.args[0]), Val(in.args[1]));
                break;

            case OpCode::Shl: {
                const U32 bits = IRTypeSize(in.type) * 8u;
                const char* uType = WrappingUnsignedMslType(in.type);
                const std::string valExpr = Val(in.args[0]);
                const std::string rawSh = Val(in.args[1]);
                const std::string oob = IsIRSigned(kernelIr->typeOf(in.args[1]))
                    ? jst::fmt::format("({} < 0 || static_cast<uint64_t>({}) >= {}ULL)", rawSh, rawSh, bits)
                    : jst::fmt::format("(static_cast<uint64_t>({}) >= {}ULL)", rawSh, bits);
                const std::string safeSh = jst::fmt::format("({} ? 0u : static_cast<uint32_t>({}))", oob, rawSh);
                const std::string shifted = jst::fmt::format("(static_cast<{}>({}) << {})", uType, valExpr, safeSh);
                const std::string castBack = (IRTypeSize(in.type) >= 4 && IsIRSigned(in.type))
                                                 ? jst::fmt::format("as_type<{}>({})", MslType(in.type), shifted)
                                                 : jst::fmt::format("static_cast<{}>({})", MslType(in.type), shifted);
                expr = jst::fmt::format("({} ? static_cast<{}>(0) : {})", oob, MslType(in.type), castBack);
                break;
            }

            case OpCode::Shr: {
                const U32 bits = IRTypeSize(in.type) * 8u;
                const std::string valExpr = Val(in.args[0]);
                const std::string rawSh = Val(in.args[1]);
                const std::string oob = IsIRSigned(kernelIr->typeOf(in.args[1]))
                    ? jst::fmt::format("({} < 0 || static_cast<uint64_t>({}) >= {}ULL)", rawSh, rawSh, bits)
                    : jst::fmt::format("(static_cast<uint64_t>({}) >= {}ULL)", rawSh, bits);
                const std::string safeSh = jst::fmt::format("({} ? 0u : static_cast<uint32_t>({}))", oob, rawSh);
                const std::string shifted = jst::fmt::format("static_cast<{}>({} >> {})", MslType(in.type), valExpr, safeSh);
                if (IsIRSigned(in.type)) {
                    expr = jst::fmt::format("({} ? ({} < 0 ? static_cast<{}>(-1) : static_cast<{}>(0)) : {})",
                                            oob, valExpr, MslType(in.type), MslType(in.type), shifted);
                } else {
                    expr = jst::fmt::format("({} ? static_cast<{}>(0) : {})", oob, MslType(in.type), shifted);
                }
                break;
            }

            case OpCode::Popcount:
                expr = jst::fmt::format("static_cast<{}>(popcount({}))", MslType(in.type), Val(in.args[0]));
                break;

            case OpCode::LogNot:
                expr = jst::fmt::format("(!{})", Val(in.args[0]));
                break;

            case OpCode::LogAnd:
                expr = jst::fmt::format("({} && {})", Val(in.args[0]), Val(in.args[1]));
                break;

            case OpCode::LogOr:
                expr = jst::fmt::format("({} || {})", Val(in.args[0]), Val(in.args[1]));
                break;

            case OpCode::Eq:
            case OpCode::Ne:
            case OpCode::Lt:
            case OpCode::Le:
            case OpCode::Gt:
            case OpCode::Ge: {
                const IRType ot = kernelIr->typeOf(in.args[0]);
                if (ot == IRType::F64) {
                    const char* fn = (in.op == OpCode::Eq) ? "samurai_f64_eq" :
                                     (in.op == OpCode::Ne) ? "samurai_f64_ne" :
                                     (in.op == OpCode::Lt) ? "samurai_f64_lt" :
                                     (in.op == OpCode::Le) ? "samurai_f64_le" :
                                     (in.op == OpCode::Gt) ? "samurai_f64_gt" : "samurai_f64_ge";
                    expr = jst::fmt::format("{}({}, {})", fn, Val(in.args[0]), Val(in.args[1]));
                } else {
                    const char* op = (in.op == OpCode::Eq) ? "==" :
                                     (in.op == OpCode::Ne) ? "!=" :
                                     (in.op == OpCode::Lt) ? "<" :
                                     (in.op == OpCode::Le) ? "<=" :
                                     (in.op == OpCode::Gt) ? ">" : ">=";
                    expr = jst::fmt::format("({} {} {})", Val(in.args[0]), op, Val(in.args[1]));
                }
                break;
            }

            case OpCode::Select:
                expr = jst::fmt::format("({} ? {} : {})", Val(in.args[0]), Val(in.args[1]), Val(in.args[2]));
                break;

            case OpCode::Cast: {
                const IRType src = kernelIr->typeOf(in.args[0]);
                const IRType dst = in.type;
                if (src == dst) {
                    expr = Val(in.args[0]);
                } else if (dst == IRType::F16 && floatQuotients.contains(in.args[0])) {
                    // Without an observable float result, Metal can fold the widened division
                    // back to half and round the reciprocal before multiplying.
                    const auto quotient = jst::fmt::format("quotient_{}", in.id);
                    out << ind << "const volatile float " << quotient << " = " << Val(in.args[0]) << ";\n";
                    expr = jst::fmt::format("static_cast<half>({})", quotient);
                } else if (src == IRType::F64) {
                    if (dst == IRType::F16) {
                        expr = jst::fmt::format("samurai_f64_to_f16({})", Val(in.args[0]));
                    } else if (dst == IRType::F32) {
                        expr = jst::fmt::format("samurai_f64_to_f32({})", Val(in.args[0]));
                    } else if (dst == IRType::Bool) {
                        expr = jst::fmt::format("(({} & ~kF64SignMask) != 0ULL)", Val(in.args[0]));
                    } else if (dst == IRType::U64) {
                        expr = jst::fmt::format("samurai_f64_to_u64({})", Val(in.args[0]));
                    } else if (dst == IRType::I64) {
                        expr = jst::fmt::format("samurai_f64_to_i64({})", Val(in.args[0]));
                    } else if (IsIRUnsigned(dst)) {
                        const U64 maxVal = (dst == IRType::U8)  ? 0xFFULL :
                                           (dst == IRType::U16) ? 0xFFFFULL : 0xFFFFFFFFULL;
                        expr = jst::fmt::format("static_cast<{}>(min(samurai_f64_to_u64({}), uint64_t({}ULL)))",
                                                MslType(dst), Val(in.args[0]), maxVal);
                    } else {
                        const I64 minVal = (dst == IRType::I8)  ? -128LL :
                                           (dst == IRType::I16) ? -32768LL : -2147483648LL;
                        const I64 maxVal = (dst == IRType::I8)  ? 127LL :
                                           (dst == IRType::I16) ? 32767LL : 2147483647LL;
                        expr = jst::fmt::format("static_cast<{}>(clamp(samurai_f64_to_i64({}), int64_t({}LL), int64_t({}LL)))",
                                                MslType(dst), Val(in.args[0]), minVal, maxVal);
                    }
                } else if (dst == IRType::F64) {
                    if (src == IRType::F32) {
                        expr = jst::fmt::format("samurai_f64_from_f32({})", Val(in.args[0]));
                    } else if (IsIRUnsigned(src)) {
                        expr = jst::fmt::format("samurai_f64_from_u64(static_cast<uint64_t>({}))", Val(in.args[0]));
                    } else {
                        expr = jst::fmt::format("samurai_f64_from_i64(static_cast<int64_t>({}))", Val(in.args[0]));
                    }
                } else {
                    expr = jst::fmt::format("static_cast<{}>({})", MslType(dst), Val(in.args[0]));
                }
                break;
            }

            case OpCode::Bitcast:
                expr = jst::fmt::format("as_type<{}>({})", MslType(in.type), Val(in.args[0]));
                break;

            case OpCode::Abs:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_abs({})", Val(in.args[0]));
                } else if (IsIRFloat(in.type)) {
                    expr = jst::fmt::format("fabs({})", Val(in.args[0]));
                } else if (IsIRSigned(in.type)) {
                    expr = jst::fmt::format("abs({})", Val(in.args[0]));
                } else {
                    expr = Val(in.args[0]);
                }
                break;

            case OpCode::Sqrt:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_sqrt({})", Val(in.args[0]));
                } else {
                    expr = jst::fmt::format("sqrt({})", Val(in.args[0]));
                }
                break;

            case OpCode::Sin:
                expr = jst::fmt::format("sin({})", Val(in.args[0]));
                break;

            case OpCode::Cos:
                expr = jst::fmt::format("cos({})", Val(in.args[0]));
                break;

            case OpCode::Tanh:
                expr = jst::fmt::format("tanh({})", Val(in.args[0]));
                break;

            case OpCode::Log2:
                expr = jst::fmt::format("log2({})", Val(in.args[0]));
                break;

            case OpCode::Exp2:
                expr = jst::fmt::format("exp2({})", Val(in.args[0]));
                break;

            case OpCode::Pow:
                expr = jst::fmt::format("pow({}, {})", Val(in.args[0]), Val(in.args[1]));
                break;

            case OpCode::Floor:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_floor({})", Val(in.args[0]));
                } else {
                    expr = jst::fmt::format("floor({})", Val(in.args[0]));
                }
                break;

            case OpCode::Rint:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_rint({})", Val(in.args[0]));
                } else {
                    expr = jst::fmt::format("rint({})", Val(in.args[0]));
                }
                break;

            case OpCode::MulAdd:
                if (in.type == IRType::F16x2) {
                    expr = jst::fmt::format("fma({}, {}, {})", Val(in.args[0]), Val(in.args[1]), Val(in.args[2]));
                    break;
                }
                [[fallthrough]];
            case OpCode::Hypot:
            case OpCode::FrexpFrac:
            case OpCode::FrexpExp:
            case OpCode::Prmt:
            case OpCode::Dp4a:
                JST_ERROR("[SAMURAI] Unlegalized opcode ({}) reached MSL backend.", static_cast<U32>(in.op));
                return Result::ERROR;

            case OpCode::Min:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_min({}, {})", Val(in.args[0]), Val(in.args[1]));
                } else {
                    expr = jst::fmt::format("min({}, {})", Val(in.args[0]), Val(in.args[1]));
                }
                break;

            case OpCode::Max:
                if (in.type == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_max({}, {})", Val(in.args[0]), Val(in.args[1]));
                } else {
                    expr = jst::fmt::format("max({}, {})", Val(in.args[0]), Val(in.args[1]));
                }
                break;

            case OpCode::IsFinite:
                if (kernelIr->typeOf(in.args[0]) == IRType::F64) {
                    expr = jst::fmt::format("samurai_f64_isfinite({})", Val(in.args[0]));
                } else {
                    expr = jst::fmt::format("isfinite({})", Val(in.args[0]));
                }
                break;

            case OpCode::Shfl:
            case OpCode::ShflXor: {
                const char* fn = (in.op == OpCode::Shfl) ? "simd_shuffle" : "simd_shuffle_xor";
                if (in.type == IRType::Bool) {
                    expr = jst::fmt::format("({}(static_cast<uint32_t>({}), static_cast<uint16_t>({})) != 0u)",
                                            fn, Val(in.args[0]), Val(in.args[1]));
                } else if (IRTypeSize(in.type) == 8) {
                    expr = jst::fmt::format("as_type<{}>({}(as_type<uint2>({}), static_cast<uint16_t>({})))",
                                            MslType(in.type), fn, Val(in.args[0]), Val(in.args[1]));
                } else {
                    expr = jst::fmt::format("{}({}, static_cast<uint16_t>({}))",
                                            fn, Val(in.args[0]), Val(in.args[1]));
                }
                break;
            }

            case OpCode::Ballot:
                expr = jst::fmt::format("static_cast<uint32_t>(static_cast<simd_vote::vote_t>(simd_ballot({})))",
                                        Val(in.args[0]));
                break;

            case OpCode::SubgroupAdd:
            case OpCode::SubgroupMin:
            case OpCode::SubgroupMax:
            case OpCode::SubgroupInclusiveAdd:
            case OpCode::SubgroupExclusiveAdd:
                if (in.type == IRType::F32 || IRTypeSize(in.type) == 8) {
                    simdHelpers.emplace(in.op, in.type);
                    expr = jst::fmt::format("{}({}{})",
                                            SimdHelperName(in.op, in.type),
                                            Val(in.args[0]),
                                            IsSubgroupScan(in.op) ? ", _lane" : "");
                } else {
                    expr = jst::fmt::format("{}({})", SimdFunction(in.op), Val(in.args[0]));
                }
                break;

            case OpCode::VecMake: {
                std::vector<std::string> elems;
                elems.reserve(in.args.size());
                for (const ValueId a : in.args) {
                    elems.push_back(Val(a));
                }
                expr = jst::fmt::format("{}({})", MslType(in.type), jst::fmt::join(elems, ", "));
                break;
            }

            case OpCode::VecExtract:
                expr = jst::fmt::format("{}[{}]", Val(in.args[0]), in.immU64);
                break;

            case OpCode::BufLoad:
            case OpCode::BufLoadStreaming:
                expr = jst::fmt::format("buf{}[{}]", in.paramIndex, Val(in.args[0]));
                break;

            case OpCode::BufStore:
                out << ind << "buf" << in.paramIndex << "[" << Val(in.args[0]) << "] = " << Val(in.args[1]) << ";\n";
                return Result::SUCCESS;

            case OpCode::BufAtomicAdd: {
                if (!IsIRInt(in.type) || IRTypeSize(in.type) != 4) {
                    JST_ERROR("[SAMURAI] MSL atomic-add requires a 32-bit integer element type.");
                    return Result::ERROR;
                }
                const char* atomicType = IsIRSigned(in.type) ? "atomic_int" : "atomic_uint";
                expr = jst::fmt::format("atomic_fetch_add_explicit(reinterpret_cast<device {}*>(&buf{}[{}]), {}, memory_order_relaxed)",
                                        atomicType, in.paramIndex, Val(in.args[0]), Val(in.args[1]));
                break;
            }

            case OpCode::PtrLoad:
                expr = jst::fmt::format("reinterpret_cast<const device {}*>({})[{}]",
                                        MslType(in.type), Val(in.args[0]), Val(in.args[1]));
                break;

            case OpCode::PtrStore:
                out << ind << "reinterpret_cast<device " << MslType(kernelIr->typeOf(in.args[2]))
                    << "*>(" << Val(in.args[0]) << ")[" << Val(in.args[1]) << "] = " << Val(in.args[2]) << ";\n";
                return Result::SUCCESS;

            case OpCode::SharedLoad:
                expr = jst::fmt::format("smem_{}[{}]", in.paramIndex, Val(in.args[0]));
                break;

            case OpCode::SharedStore:
                out << ind << "smem_" << in.paramIndex << "[" << Val(in.args[0]) << "] = " << Val(in.args[1]) << ";\n";
                return Result::SUCCESS;

            case OpCode::Barrier:
                out << ind << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
                return Result::SUCCESS;

            case OpCode::LocalLoad:
                expr = jst::fmt::format("lv_{}", in.paramIndex);
                break;

            case OpCode::LocalStore:
                out << ind << "lv_" << in.paramIndex << " = " << Val(in.args[0]) << ";\n";
                return Result::SUCCESS;
        }

        if (in.id != kInvalidValue) {
            out << ind << "const " << MslType(in.type) << " " << Val(in.id) << " = " << expr << ";\n";
        } else {
            out << ind << expr << ";\n";
        }

        return Result::SUCCESS;
    }
};

}  // namespace

Result Backend::lower(const KernelIR& ir,
                      const Samurai::Options& /*options*/,
                      Samurai::Artifact& artifact) {
    Emitter emitter;
    JST_CHECK(emitter.emit(ir, artifact.msl));
    artifact.ptx.clear();
    artifact.spirv.clear();

    return Result::SUCCESS;
}

}  // namespace Jetstream::detail::samurai::Msl
