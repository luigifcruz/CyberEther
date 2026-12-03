#ifndef JETSTREAM_SRC_SAMURAI_TYPES_HH
#define JETSTREAM_SRC_SAMURAI_TYPES_HH

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "jetstream/samurai.hh"

namespace Jetstream::detail::samurai {

// Internal value type extending Jetstream::DataType with Void, Bool, and packed SIMD vectors.
enum class ValueType : U8 {
    Void = 0,
    Bool,
    I8, I16, I32, I64,
    U8, U16, U32, U64,
    F32, F64,
    CI8, CI16, CI32, CI64,
    CU8, CU16, CU32, CU64,
    CF32, CF64,
    U32x2, U32x4,
    F32x2, F32x4,
    CF32x2,
};

inline ValueType FromDataType(const DataType dt) {
    switch (dt) {
        case DataType::None: return ValueType::Void;
        case DataType::F32:  return ValueType::F32;
        case DataType::F64:  return ValueType::F64;
        case DataType::I8:   return ValueType::I8;
        case DataType::I16:  return ValueType::I16;
        case DataType::I32:  return ValueType::I32;
        case DataType::I64:  return ValueType::I64;
        case DataType::U8:   return ValueType::U8;
        case DataType::U16:  return ValueType::U16;
        case DataType::U32:  return ValueType::U32;
        case DataType::U64:  return ValueType::U64;
        case DataType::CF32: return ValueType::CF32;
        case DataType::CF64: return ValueType::CF64;
        case DataType::CI8:  return ValueType::CI8;
        case DataType::CI16: return ValueType::CI16;
        case DataType::CI32: return ValueType::CI32;
        case DataType::CI64: return ValueType::CI64;
        case DataType::CU8:  return ValueType::CU8;
        case DataType::CU16: return ValueType::CU16;
        case DataType::CU32: return ValueType::CU32;
        case DataType::CU64: return ValueType::CU64;
    }
    return ValueType::Void;
}

inline DataType ToDataType(const ValueType vt) {
    switch (vt) {
        case ValueType::F32:  return DataType::F32;
        case ValueType::F64:  return DataType::F64;
        case ValueType::I8:   return DataType::I8;
        case ValueType::I16:  return DataType::I16;
        case ValueType::I32:  return DataType::I32;
        case ValueType::I64:  return DataType::I64;
        case ValueType::U8:   return DataType::U8;
        case ValueType::U16:  return DataType::U16;
        case ValueType::U32:  return DataType::U32;
        case ValueType::U64:  return DataType::U64;
        case ValueType::CF32: return DataType::CF32;
        case ValueType::CF64: return DataType::CF64;
        case ValueType::CI8:  return DataType::CI8;
        case ValueType::CI16: return DataType::CI16;
        case ValueType::CI32: return DataType::CI32;
        case ValueType::CI64: return DataType::CI64;
        case ValueType::CU8:  return DataType::CU8;
        case ValueType::CU16: return DataType::CU16;
        case ValueType::CU32: return DataType::CU32;
        case ValueType::CU64: return DataType::CU64;
        default:              return DataType::None;
    }
}

inline bool IsComplex(const ValueType dt) {
    switch (dt) {
        case ValueType::CI8:  case ValueType::CI16: case ValueType::CI32: case ValueType::CI64:
        case ValueType::CU8:  case ValueType::CU16: case ValueType::CU32: case ValueType::CU64:
        case ValueType::CF32: case ValueType::CF64:
            return true;
        default:
            return false;
    }
}

inline ValueType ComplexScalar(const ValueType dt) {
    switch (dt) {
        case ValueType::CI8:  return ValueType::I8;
        case ValueType::CI16: return ValueType::I16;
        case ValueType::CI32: return ValueType::I32;
        case ValueType::CI64: return ValueType::I64;
        case ValueType::CU8:  return ValueType::U8;
        case ValueType::CU16: return ValueType::U16;
        case ValueType::CU32: return ValueType::U32;
        case ValueType::CU64: return ValueType::U64;
        case ValueType::CF32: return ValueType::F32;
        case ValueType::CF64: return ValueType::F64;
        default:              return dt;
    }
}

inline ValueType ToComplex(const ValueType dt) {
    switch (dt) {
        case ValueType::I8:  return ValueType::CI8;
        case ValueType::I16: return ValueType::CI16;
        case ValueType::I32: return ValueType::CI32;
        case ValueType::I64: return ValueType::CI64;
        case ValueType::U8:  return ValueType::CU8;
        case ValueType::U16: return ValueType::CU16;
        case ValueType::U32: return ValueType::CU32;
        case ValueType::U64: return ValueType::CU64;
        case ValueType::F32: return ValueType::CF32;
        case ValueType::F64: return ValueType::CF64;
        default:             return dt;
    }
}

inline bool IsFloat(const ValueType dt) {
    return dt == ValueType::F32 || dt == ValueType::F64;
}

inline bool IsSignedInt(const ValueType dt) {
    return dt == ValueType::I8 || dt == ValueType::I16 ||
           dt == ValueType::I32 || dt == ValueType::I64;
}

inline bool IsUnsignedInt(const ValueType dt) {
    return dt == ValueType::U8 || dt == ValueType::U16 ||
           dt == ValueType::U32 || dt == ValueType::U64;
}

inline bool IsInt(const ValueType dt) {
    return IsSignedInt(dt) || IsUnsignedInt(dt);
}

inline U32 ValueTypeSize(const ValueType dt) {
    switch (dt) {
        case ValueType::Void:   return 0;
        case ValueType::Bool:
        case ValueType::I8: case ValueType::U8: return 1;
        case ValueType::I16: case ValueType::U16:
        case ValueType::CI8: case ValueType::CU8: return 2;
        case ValueType::I32: case ValueType::U32: case ValueType::F32:
        case ValueType::CI16: case ValueType::CU16: return 4;
        case ValueType::I64: case ValueType::U64: case ValueType::F64:
        case ValueType::CI32: case ValueType::CU32: case ValueType::CF32:
        case ValueType::U32x2: case ValueType::F32x2: return 8;
        case ValueType::CI64: case ValueType::CU64: case ValueType::CF64:
        case ValueType::U32x4: case ValueType::F32x4: case ValueType::CF32x2: return 16;
    }
    return 0;
}

inline std::string ValueTypeName(const ValueType dt) {
    switch (dt) {
        case ValueType::Void:   return "Void";
        case ValueType::Bool:   return "Bool";
        case ValueType::I8:     return "I8";
        case ValueType::I16:    return "I16";
        case ValueType::I32:    return "I32";
        case ValueType::I64:    return "I64";
        case ValueType::U8:     return "U8";
        case ValueType::U16:    return "U16";
        case ValueType::U32:    return "U32";
        case ValueType::U64:    return "U64";
        case ValueType::F32:    return "F32";
        case ValueType::F64:    return "F64";
        case ValueType::CI8:    return "CI8";
        case ValueType::CI16:   return "CI16";
        case ValueType::CI32:   return "CI32";
        case ValueType::CI64:   return "CI64";
        case ValueType::CU8:    return "CU8";
        case ValueType::CU16:   return "CU16";
        case ValueType::CU32:   return "CU32";
        case ValueType::CU64:   return "CU64";
        case ValueType::CF32:   return "CF32";
        case ValueType::CF64:   return "CF64";
        case ValueType::U32x2:  return "U32x2";
        case ValueType::U32x4:  return "U32x4";
        case ValueType::F32x2:  return "F32x2";
        case ValueType::F32x4:  return "F32x4";
        case ValueType::CF32x2: return "CF32x2";
    }
    return "Unknown";
}

inline bool ParseValueType(const std::string& s, ValueType& out) {
    static const std::unordered_map<std::string, ValueType> kMap = {
        {"Void", ValueType::Void}, {"Bool", ValueType::Bool},
        {"I8", ValueType::I8}, {"I16", ValueType::I16}, {"I32", ValueType::I32}, {"I64", ValueType::I64},
        {"U8", ValueType::U8}, {"U16", ValueType::U16}, {"U32", ValueType::U32}, {"U64", ValueType::U64},
        {"F32", ValueType::F32}, {"F64", ValueType::F64},
        {"CI8", ValueType::CI8}, {"CI16", ValueType::CI16}, {"CI32", ValueType::CI32}, {"CI64", ValueType::CI64},
        {"CU8", ValueType::CU8}, {"CU16", ValueType::CU16}, {"CU32", ValueType::CU32}, {"CU64", ValueType::CU64},
        {"CF32", ValueType::CF32}, {"CF64", ValueType::CF64},
        {"U32x2", ValueType::U32x2}, {"U32x4", ValueType::U32x4},
        {"F32x2", ValueType::F32x2}, {"F32x4", ValueType::F32x4},
        {"CF32x2", ValueType::CF32x2},
    };
    const auto it = kMap.find(s);
    if (it == kMap.end()) {
        return false;
    }
    out = it->second;
    return true;
}

struct Type {
    enum class Kind : U8 {
        Data,
        Buf,
        Ptr,
        Tuple,
    };

    Kind kind = Kind::Data;
    ValueType dt = ValueType::Void;
    bool isMut = false;
    std::shared_ptr<Type> elem;
    std::vector<Type> tupleElems;

    static Type Data(const ValueType d) {
        Type t;
        t.kind = Kind::Data;
        t.dt = d;
        return t;
    }

    static Type Buf(Type e, const bool mut) {
        Type t;
        t.kind = Kind::Buf;
        t.isMut = mut;
        t.elem = std::make_shared<Type>(std::move(e));
        return t;
    }

    static Type Ptr(Type e, const bool mut) {
        Type t;
        t.kind = Kind::Ptr;
        t.isMut = mut;
        t.elem = std::make_shared<Type>(std::move(e));
        return t;
    }

    static Type Tuple(std::vector<Type> es) {
        Type t;
        t.kind = Kind::Tuple;
        t.tupleElems = std::move(es);
        return t;
    }

    bool operator==(const Type& o) const {
        if (kind != o.kind || dt != o.dt || isMut != o.isMut) {
            return false;
        }
        if (elem && o.elem && !(*elem == *o.elem)) {
            return false;
        }
        if (static_cast<bool>(elem) != static_cast<bool>(o.elem)) {
            return false;
        }
        return tupleElems == o.tupleElems;
    }
};

// Helpers to extract typed values from Samurai::SpecValue. Each returns false
// when the value holds a different kind, and the caller reports the error.
inline bool SpecAsBool(const Samurai::SpecValue& v, bool& out) {
    if (const auto* b = std::get_if<bool>(&v)) {
        out = *b;
        return true;
    }
    if (const auto* u = std::get_if<U64>(&v)) {
        out = *u != 0;
        return true;
    }
    if (const auto* i = std::get_if<I64>(&v)) {
        out = *i != 0;
        return true;
    }
    return false;
}

inline bool SpecAsI64(const Samurai::SpecValue& v, I64& out) {
    if (const auto* i = std::get_if<I64>(&v)) {
        out = *i;
        return true;
    }
    if (const auto* u = std::get_if<U64>(&v)) {
        out = static_cast<I64>(*u);
        return true;
    }
    if (const auto* b = std::get_if<bool>(&v)) {
        out = *b ? 1 : 0;
        return true;
    }
    return false;
}

inline bool SpecAsU64(const Samurai::SpecValue& v, U64& out) {
    if (const auto* u = std::get_if<U64>(&v)) {
        out = *u;
        return true;
    }
    if (const auto* i = std::get_if<I64>(&v)) {
        out = static_cast<U64>(*i);
        return true;
    }
    if (const auto* b = std::get_if<bool>(&v)) {
        out = *b ? 1 : 0;
        return true;
    }
    return false;
}

inline bool SpecAsF64(const Samurai::SpecValue& v, F64& out) {
    if (const auto* d = std::get_if<F64>(&v)) {
        out = *d;
        return true;
    }
    if (const auto* i = std::get_if<I64>(&v)) {
        out = static_cast<F64>(*i);
        return true;
    }
    if (const auto* u = std::get_if<U64>(&v)) {
        out = static_cast<F64>(*u);
        return true;
    }
    return false;
}

inline bool SpecAsValueType(const Samurai::SpecValue& v, ValueType& out) {
    if (const auto* dt = std::get_if<DataType>(&v)) {
        out = FromDataType(*dt);
        return true;
    }
    return false;
}

inline const std::vector<U64>* SpecAsU64Array(const Samurai::SpecValue& v) {
    return std::get_if<std::vector<U64>>(&v);
}

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SRC_SAMURAI_TYPES_HH
