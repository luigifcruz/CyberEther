#ifndef JETSTREAM_SAMURAI_IR_HH
#define JETSTREAM_SAMURAI_IR_HH

#include <cstdint>
#include <string>
#include <vector>

#include "samurai/types.hh"

namespace Jetstream::detail::samurai {

enum class IRType : U8 {
    Void = 0,
    Bool,
    I8, I16, I32, I64,
    U8, U16, U32, U64,
    F16, F32, F64,
    U32x2, U32x4,
    F16x2, F32x2, F32x4,
};

inline U32 IRTypeSize(const IRType t) {
    switch (t) {
        case IRType::Void:  return 0;
        case IRType::Bool:
        case IRType::I8: case IRType::U8:   return 1;
        case IRType::I16: case IRType::U16: case IRType::F16: return 2;
        case IRType::I32: case IRType::U32: case IRType::F32:
        case IRType::F16x2: return 4;
        case IRType::I64: case IRType::U64: case IRType::F64:
        case IRType::U32x2: case IRType::F32x2: return 8;
        case IRType::U32x4: case IRType::F32x4: return 16;
    }
    return 0;
}

inline U32 IRTypeAlign(const IRType t) {
    return IRTypeSize(t);
}

inline U32 AlignScalarOffset(const U32 offset, const U32 alignment) {
    return (offset + alignment - 1) & ~(alignment - 1);
}

inline bool IsIRFloat(const IRType t) { return t == IRType::F16 || t == IRType::F32 || t == IRType::F64; }
inline bool IsIRSigned(const IRType t) {
    return t == IRType::I8 || t == IRType::I16 || t == IRType::I32 || t == IRType::I64;
}
inline bool IsIRUnsigned(const IRType t) {
    return t == IRType::U8 || t == IRType::U16 || t == IRType::U32 || t == IRType::U64;
}
inline bool IsIRInt(const IRType t) { return IsIRSigned(t) || IsIRUnsigned(t); }
inline bool IsIRVector(const IRType t) {
    return t == IRType::U32x2 || t == IRType::U32x4 ||
           t == IRType::F32x2 || t == IRType::F32x4;
}

inline std::string IRTypeName(const IRType t) {
    switch (t) {
        case IRType::Void:  return "void";
        case IRType::Bool:  return "bool";
        case IRType::I8:    return "i8";
        case IRType::I16:   return "i16";
        case IRType::I32:   return "i32";
        case IRType::I64:   return "i64";
        case IRType::U8:    return "u8";
        case IRType::U16:   return "u16";
        case IRType::U32:   return "u32";
        case IRType::U64:   return "u64";
        case IRType::F16:   return "f16";
        case IRType::F32:   return "f32";
        case IRType::F64:   return "f64";
        case IRType::U32x2: return "u32x2";
        case IRType::U32x4: return "u32x4";
        case IRType::F16x2: return "f16x2";
        case IRType::F32x2: return "f32x2";
        case IRType::F32x4: return "f32x4";
    }
    return "?";
}

using ValueId = U32;
constexpr ValueId kInvalidValue = 0xFFFFFFFFu;

enum class BuiltInKind : U8 {
    GidX, GidY, GidZ,
    LidX, LidY, LidZ,
    WidX, WidY, WidZ,
    WdimX, WdimY, WdimZ,
};

enum class OpCode : U8 {
    ConstInt,
    ConstFloat,
    ConstBool,
    BuiltIn,
    ScalarParam,

    // Arithmetic / Bitwise / Logical
    Add, Sub, Mul, MulAdd, Div, Mod, Neg,
    BitAnd, BitOr, BitXor, Shl, Shr, Popcount,
    LogNot, LogAnd, LogOr,

    // Comparisons (result is Bool)
    Eq, Ne, Lt, Le, Gt, Ge,

    // Select & Conversions
    Select,
    Cast,
    Bitcast,

    // Math intrinsics
    Abs, Sqrt, Sin, Cos, Tanh, Log2, Exp2, Pow, Floor, Rint, Hypot, Min, Max,
    IsFinite, FrexpFrac, FrexpExp,

    // DSP / GPU hardware intrinsics
    Prmt,
    Dp4a,
    Shfl,
    ShflXor,
    Ballot,
    SubgroupAdd,
    SubgroupMin,
    SubgroupMax,
    SubgroupInclusiveAdd,
    SubgroupExclusiveAdd,

    // Vector construct / extract
    VecMake,
    VecExtract,

    // Global buffer memory
    BufLoad,
    BufLoadStreaming,
    BufStore,
    BufAtomicAdd,

    // Raw 64-bit device pointer memory
    PtrLoad,
    PtrStore,

    // Shared memory
    SharedLoad,
    SharedStore,
    Barrier,

    // Function-local mutable variable
    LocalLoad,
    LocalStore,
};

inline bool IsSubgroupScan(const OpCode op) {
    return op == OpCode::SubgroupInclusiveAdd || op == OpCode::SubgroupExclusiveAdd;
}

inline bool IsSubgroupArithmetic(const OpCode op) {
    return op == OpCode::SubgroupAdd || op == OpCode::SubgroupMin ||
           op == OpCode::SubgroupMax || IsSubgroupScan(op);
}

struct Inst {
    ValueId id = kInvalidValue;
    OpCode op = OpCode::ConstInt;
    IRType type = IRType::Void;
    std::vector<ValueId> args;
    U64 immU64 = 0;
    F64 immF64 = 0.0;
    U32 paramIndex = 0;
    BuiltInKind builtIn = BuiltInKind::GidX;
};

inline bool IsHalfArithmetic(const Inst& in) {
    return (in.type == IRType::F16 || in.type == IRType::F16x2) &&
           (in.op == OpCode::Add || in.op == OpCode::Sub || in.op == OpCode::Mul || in.op == OpCode::MulAdd);
}

struct Stmt;
using Block = std::vector<Stmt>;

struct Stmt {
    enum class Kind : U8 {
        Inst,
        If,
        While,
        Return,
    };

    Kind kind = Kind::Inst;

    Inst inst;

    ValueId cond = kInvalidValue;
    Block thenBlock;
    Block elseBlock;

    Block condBlock;
    ValueId whileCond = kInvalidValue;
    Block bodyBlock;
};

struct BufferParam {
    std::string name;
    DataType originalDataType = DataType::None;
    IRType elemType = IRType::F32;
    bool isMut = false;
    U32 binding = 0;
    U32 cudaArgIndex = 0;
};

struct ScalarParam {
    std::string name;
    DataType originalDataType = DataType::None;
    IRType type = IRType::U64;
    U32 pushOffset = 0;
    U32 cudaArgIndex = 0;
};

struct SharedVar {
    std::string name;
    IRType elemType = IRType::F32;
    U64 count = 0;
};

struct LocalVar {
    std::string name;
    IRType type = IRType::F32;
};

struct KernelIR {
    std::string name;
    U32 wgX = 256;
    U32 wgY = 1;
    U32 wgZ = 1;

    std::vector<BufferParam> bufParams;
    std::vector<ScalarParam> scalarParams;
    U32 totalCudaArgs = 0;
    U32 pushConstantBytes = 0;
    bool usesPtrMemory = false;
    bool usesInt8 = false;
    bool usesInt16 = false;
    bool usesInt64 = false;
    bool usesFloat16 = false;
    bool usesFloat64 = false;
    bool usesDp4a = false;
    bool usesShfl = false;
    bool usesBallot = false;
    bool usesSubgroupArith = false;

    std::vector<SharedVar> sharedVars;
    std::vector<LocalVar> localVars;

    Block body;
    U32 nextValueId = 1;
    std::vector<IRType> valueTypes = {IRType::Void};

    ValueId allocValue(const IRType t) {
        const ValueId id = nextValueId++;
        valueTypes.push_back(t);
        if (t == IRType::I8 || t == IRType::U8) usesInt8 = true;
        if (t == IRType::I16 || t == IRType::U16) usesInt16 = true;
        if (t == IRType::I64 || t == IRType::U64) usesInt64 = true;
        if (t == IRType::F16 || t == IRType::F16x2) usesFloat16 = true;
        if (t == IRType::F64) usesFloat64 = true;
        return id;
    }

    IRType typeOf(const ValueId id) const {
        return valueTypes.at(id);
    }

    ValueId emit(Block& blk, Inst inst) {
        if (inst.type != IRType::Void) {
            inst.id = allocValue(inst.type);
        }
        if (inst.op == OpCode::PtrLoad || inst.op == OpCode::PtrStore) usesPtrMemory = true;
        if (inst.op == OpCode::Dp4a) usesDp4a = true;
        if (inst.op == OpCode::Shfl || inst.op == OpCode::ShflXor) {
            usesShfl = true;
        }
        if (inst.op == OpCode::Ballot) usesBallot = true;
        if (IsSubgroupArithmetic(inst.op)) {
            usesSubgroupArith = true;
        }
        const ValueId id = inst.id;
        Stmt s;
        s.kind = Stmt::Kind::Inst;
        s.inst = std::move(inst);
        blk.push_back(std::move(s));
        return id;
    }

    U32 totalSharedBytes() const {
        U64 bytes = 0;
        for (const auto& sv : sharedVars) {
            bytes += sv.count * IRTypeSize(sv.elemType);
        }
        return static_cast<U32>(bytes);
    }
};

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_IR_HH
