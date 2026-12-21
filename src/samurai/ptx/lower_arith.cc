#include "samurai/ptx/lower.hh"

#include <bit>

namespace Jetstream::detail::samurai::Ptx {

namespace {

constexpr U64 kByteBits = 8;
constexpr U64 kU32BitWidth = 32;
constexpr U64 kU32MaxValue = 0xFFFFFFFFULL;

U64 ConstDivisor(const Context& ctx, const Analysis& analysis, const Inst& in) {
    if (!ctx.optimize() || (in.type != IRType::U32 && in.type != IRType::U64)) {
        return 0;
    }
    const U64 divisor = analysis.constantOrZero(in.args[1]);
    if (divisor == 0 || std::has_single_bit(divisor)) {
        return 0;
    }
    return divisor;
}

// Use the high half of a multiply by ceil(2^(bits + shift) / d).
// For divisors needing one more bit of precision, store only the low
// bits of the reciprocal and average the product high word with n.
void EmitConstDivMod(Context& ctx, const Inst& in, const U64 divisor) {
    const U64 bits = static_cast<U64>(IRTypeSize(in.type)) * kByteBits;
    const U64 shift = static_cast<U64>(std::bit_width(divisor) - 1);
    const U64 scale = U64{1} << shift;
    // Long division avoids a host dependency on 128-bit integers.
    U64 magic = 0;
    U64 remainder = scale;
    auto step = [&] {
        const bool carry = remainder >= divisor - remainder;
        magic = (magic << 1) | static_cast<U64>(carry);
        remainder = carry ? remainder - (divisor - remainder) : remainder + remainder;
    };
    for (U64 i = 0; i < bits; ++i) {
        step();
    }
    // With error e = ceil(2^(bits+shift)/d)*d - 2^(bits+shift),
    // e <= scale ensures n*e < 2^(bits+shift) for every numerator.
    // Otherwise an extra bit suffices since e < d < 2*scale.
    const bool extra = divisor - remainder > scale;
    if (extra) {
        step();
    }
    const U64 mask = bits == kU32BitWidth ? kU32MaxValue : ~U64{0};
    magic = (magic + 1) & mask;

    auto& out = ctx.out();
    const auto suffix = ctx.arithSuffix(in.type);
    const auto numerator = ctx.reg(in.args[0]);
    const auto dst = ctx.reg(in.id);
    const char* high = bits == kU32BitWidth ? "%tu0" : "%td0";
    const char* diff = bits == kU32BitWidth ? "%tu1" : "%td1";
    const std::string quotient = in.op == OpCode::Div ? dst : high;
    out << "    mul.hi" << suffix << " " << high << ", " << numerator << ", " << magic << ";\n";
    if (extra) {
        out << "    sub" << suffix << " " << diff << ", " << numerator << ", " << high << ";\n"
            << "    shr" << suffix << " " << diff << ", " << diff << ", 1;\n"
            << "    add" << suffix << " " << high << ", " << high << ", " << diff << ";\n";
    }
    out << "    shr" << suffix << " " << quotient << ", " << high << ", " << shift << ";\n";
    if (in.op == OpCode::Mod) {
        out << "    mad.lo" << suffix << " " << dst << ", " << quotient << ", "
            << ((U64{0} - divisor) & mask) << ", " << numerator << ";\n";
    }
}

}  // namespace

void EmitNarrowWrap(Context& ctx, const IRType type, const std::string& reg) {
    auto& out = ctx.out();
    if (type == IRType::U8) {
        out << "    and.b32 " << reg << ", " << reg << ", 255;\n";
    } else if (type == IRType::U16) {
        out << "    and.b32 " << reg << ", " << reg << ", 65535;\n";
    } else if (type == IRType::I8) {
        out << "    cvt.s32.s8 " << reg << ", " << reg << ";\n";
    } else if (type == IRType::I16) {
        out << "    cvt.s32.s16 " << reg << ", " << reg << ";\n";
    }
}

bool LowerArith(Context& ctx, const Analysis& analysis, const Inst& in) {
    auto& out = ctx.out();
    const auto& ir = ctx.ir();

    const bool floating = IsIRFloat(in.type) || in.type == IRType::F16x2;
    switch (in.op) {
        case OpCode::ConstInt:
            out << "    mov" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id) << ", ";
            if (IsIRSigned(in.type)) {
                out << static_cast<I64>(in.immU64);
            } else {
                out << in.immU64;
            }
            out << ";\n";
            return true;

        case OpCode::ConstFloat:
            if (in.type == IRType::F32) {
                out << "    mov.f32 " << ctx.reg(in.id) << ", "
                    << Context::HexF32(static_cast<F32>(in.immF64)) << ";\n";
            } else {
                out << "    mov.f64 " << ctx.reg(in.id) << ", "
                    << Context::HexF64(in.immF64) << ";\n";
            }
            return true;

        case OpCode::ConstBool:
            out << "    setp.ne.u32 " << ctx.reg(in.id) << ", " << (in.immU64 ? 1 : 0) << ", 0;\n";
            return true;

        case OpCode::BuiltIn: {
            auto emitDim = [&](const char* regName) {
                out << "    mov.u32 %tu0, " << regName << ";\n";
                out << "    cvt.u64.u32 " << ctx.reg(in.id) << ", %tu0;\n";
            };
            auto emitGid = [&](const char* cta, const char* ntid, const char* tid) {
                out << "    mov.u32 %tu0, " << cta << ";\n";
                out << "    mov.u32 %tu1, " << ntid << ";\n";
                out << "    mov.u32 %tu2, " << tid << ";\n";
                out << "    cvt.u64.u32 %td0, %tu0;\n";
                out << "    cvt.u64.u32 %td1, %tu1;\n";
                out << "    cvt.u64.u32 %td2, %tu2;\n";
                out << "    mad.lo.u64 " << ctx.reg(in.id) << ", %td0, %td1, %td2;\n";
            };
            switch (in.builtIn) {
                case BuiltInKind::GidX:  emitGid("%ctaid.x", "%ntid.x", "%tid.x"); break;
                case BuiltInKind::GidY:  emitGid("%ctaid.y", "%ntid.y", "%tid.y"); break;
                case BuiltInKind::GidZ:  emitGid("%ctaid.z", "%ntid.z", "%tid.z"); break;
                case BuiltInKind::LidX:  emitDim("%tid.x"); break;
                case BuiltInKind::LidY:  emitDim("%tid.y"); break;
                case BuiltInKind::LidZ:  emitDim("%tid.z"); break;
                case BuiltInKind::WidX:  emitDim("%ctaid.x"); break;
                case BuiltInKind::WidY:  emitDim("%ctaid.y"); break;
                case BuiltInKind::WidZ:  emitDim("%ctaid.z"); break;
                case BuiltInKind::WdimX: emitDim("%ntid.x"); break;
                case BuiltInKind::WdimY: emitDim("%ntid.y"); break;
                case BuiltInKind::WdimZ: emitDim("%ntid.z"); break;
            }
            return true;
        }

        case OpCode::ScalarParam:
            out << "    mov" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                << ", %sp" << in.paramIndex << ";\n";
            return true;

        // Explicit rounding keeps ptxas from contracting other products, in
        // particular the rounded intermediates used by compensated arithmetic.
        case OpCode::Add:
            out << (floating ? "    add.rn" : "    add") << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << analysis.immOrReg(ctx, in.args[1]) << ";\n";
            EmitNarrowWrap(ctx, in.type, ctx.reg(in.id));
            return true;

        case OpCode::Sub:
            out << (floating ? "    sub.rn" : "    sub") << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << analysis.immOrReg(ctx, in.args[0]) << ", " << analysis.immOrReg(ctx, in.args[1]) << ";\n";
            EmitNarrowWrap(ctx, in.type, ctx.reg(in.id));
            return true;

        case OpCode::Mul:
            if (floating) {
                out << "    mul.rn" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                    << ", " << ctx.reg(in.args[0]) << ", " << ctx.reg(in.args[1]) << ";\n";
            } else {
                out << "    mul.lo" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                    << ", " << ctx.reg(in.args[0]) << ", " << analysis.immOrReg(ctx, in.args[1]) << ";\n";
                EmitNarrowWrap(ctx, in.type, ctx.reg(in.id));
            }
            return true;

        case OpCode::MulAdd:
            out << "    fma.rn" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << ctx.reg(in.args[1])
                << ", " << ctx.reg(in.args[2]) << ";\n";
            return true;

        case OpCode::Div:
            if (IsIRFloat(in.type)) {
                out << "    div.rn" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                    << ", " << ctx.reg(in.args[0]) << ", " << ctx.reg(in.args[1]) << ";\n";
            } else if (const U64 divisor = ConstDivisor(ctx, analysis, in); divisor != 0) {
                EmitConstDivMod(ctx, in, divisor);
            } else if (in.type == IRType::U64 && !analysis.isIntConst(in.args[1])) {
                const U32 lbl = ctx.nextLabelId();
                const std::string aReg = ctx.reg(in.args[0]);
                const std::string bReg = ctx.reg(in.args[1]);
                const std::string dReg = ctx.reg(in.id);
                out << "    or.b64 %td0, " << aReg << ", " << bReg << ";\n"
                    << "    shr.u64 %td1, %td0, 32;\n"
                    << "    setp.ne.u64 %tp0, %td1, 0;\n"
                    << "    @%tp0 bra L_div64_" << lbl << ";\n"
                    << "    cvt.u32.u64 %tu0, " << aReg << ";\n"
                    << "    cvt.u32.u64 %tu1, " << bReg << ";\n"
                    << "    div.u32 %tu2, %tu0, %tu1;\n"
                    << "    cvt.u64.u32 " << dReg << ", %tu2;\n"
                    << "    bra L_divdone_" << lbl << ";\n"
                    << "L_div64_" << lbl << ":\n"
                    << "    div.u64 " << dReg << ", " << aReg << ", " << bReg << ";\n"
                    << "L_divdone_" << lbl << ":\n";
            } else {
                out << "    div" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                    << ", " << ctx.reg(in.args[0]) << ", " << analysis.immOrReg(ctx, in.args[1]) << ";\n";
                EmitNarrowWrap(ctx, in.type, ctx.reg(in.id));
            }
            return true;

        case OpCode::Mod:
            if (const U64 divisor = ConstDivisor(ctx, analysis, in); divisor != 0) {
                EmitConstDivMod(ctx, in, divisor);
            } else if (in.type == IRType::U64 && !analysis.isIntConst(in.args[1])) {
                const U32 lbl = ctx.nextLabelId();
                const std::string aReg = ctx.reg(in.args[0]);
                const std::string bReg = ctx.reg(in.args[1]);
                const std::string dReg = ctx.reg(in.id);
                out << "    or.b64 %td0, " << aReg << ", " << bReg << ";\n"
                    << "    shr.u64 %td1, %td0, 32;\n"
                    << "    setp.ne.u64 %tp0, %td1, 0;\n"
                    << "    @%tp0 bra L_rem64_" << lbl << ";\n"
                    << "    cvt.u32.u64 %tu0, " << aReg << ";\n"
                    << "    cvt.u32.u64 %tu1, " << bReg << ";\n"
                    << "    rem.u32 %tu2, %tu0, %tu1;\n"
                    << "    cvt.u64.u32 " << dReg << ", %tu2;\n"
                    << "    bra L_remdone_" << lbl << ";\n"
                    << "L_rem64_" << lbl << ":\n"
                    << "    rem.u64 " << dReg << ", " << aReg << ", " << bReg << ";\n"
                    << "L_remdone_" << lbl << ":\n";
            } else {
                out << "    rem" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                    << ", " << ctx.reg(in.args[0]) << ", " << analysis.immOrReg(ctx, in.args[1]) << ";\n";
            }
            return true;

        case OpCode::Neg:
            if (IsIRUnsigned(in.type)) {
                out << "    sub" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                    << ", 0, " << ctx.reg(in.args[0]) << ";\n";
            } else {
                out << "    neg" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                    << ", " << ctx.reg(in.args[0]) << ";\n";
            }
            EmitNarrowWrap(ctx, in.type, ctx.reg(in.id));
            return true;

        case OpCode::BitAnd:
            out << "    and" << Context::BitSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << analysis.immOrReg(ctx, in.args[1]) << ";\n";
            return true;

        case OpCode::BitOr:
            out << "    or" << Context::BitSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << analysis.immOrReg(ctx, in.args[1]) << ";\n";
            return true;

        case OpCode::BitXor:
            out << "    xor" << Context::BitSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << analysis.immOrReg(ctx, in.args[1]) << ";\n";
            return true;

        case OpCode::LogNot:
            out << "    not.pred " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;

        case OpCode::LogAnd:
            out << "    and.pred " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0])
                << ", " << ctx.reg(in.args[1]) << ";\n";
            return true;

        case OpCode::LogOr:
            out << "    or.pred " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0])
                << ", " << ctx.reg(in.args[1]) << ";\n";
            return true;

        case OpCode::Shl: {
            std::string amt = analysis.immOrReg(ctx, in.args[1]);
            if (!analysis.isIntConst(in.args[1]) && IRTypeSize(ir.typeOf(in.args[1])) == 8) {
                out << "    cvt.u32.u64 %tu0, " << amt << ";\n";
                amt = "%tu0";
            }
            out << "    shl" << Context::BitSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << amt << ";\n";
            EmitNarrowWrap(ctx, in.type, ctx.reg(in.id));
            return true;
        }

        case OpCode::Shr: {
            std::string amt = analysis.immOrReg(ctx, in.args[1]);
            if (!analysis.isIntConst(in.args[1]) && IRTypeSize(ir.typeOf(in.args[1])) == 8) {
                out << "    cvt.u32.u64 %tu0, " << amt << ";\n";
                amt = "%tu0";
            }
            out << "    shr" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << amt << ";\n";
            return true;
        }

        case OpCode::Eq:
        case OpCode::Ne:
        case OpCode::Lt:
        case OpCode::Le:
        case OpCode::Gt:
        case OpCode::Ge: {
            const IRType ot = ir.typeOf(in.args[0]);
            const char* cmp = (in.op == OpCode::Eq) ? "eq" :
                              (in.op == OpCode::Ne) ? (IsIRFloat(ot) ? "neu" : "ne") :
                              (in.op == OpCode::Lt) ? "lt" :
                              (in.op == OpCode::Le) ? "le" :
                              (in.op == OpCode::Gt) ? "gt" : "ge";
            out << "    setp." << cmp << ctx.arithSuffix(ot) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << analysis.immOrReg(ctx, in.args[1]) << ";\n";
            return true;
        }

        case OpCode::Select:
            if (in.type == IRType::Bool) {
                out << "    mov.pred " << ctx.reg(in.id) << ", " << ctx.reg(in.args[2]) << ";\n"
                    << "    @" << ctx.reg(in.args[0]) << " mov.pred " << ctx.reg(in.id)
                    << ", " << ctx.reg(in.args[1]) << ";\n";
                return true;
            }
            out << "    selp" << Context::BitSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << analysis.immOrReg(ctx, in.args[1])
                << ", " << analysis.immOrReg(ctx, in.args[2])
                << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;

        case OpCode::Cast: {
            const IRType src = ir.typeOf(in.args[0]);
            const IRType dst = in.type;
            if (src == IRType::F16 || dst == IRType::F16) {
                if (src == IRType::F16) {
                    out << "    cvt" << ctx.arithSuffix(dst) << ".f16 " << ctx.reg(in.id)
                        << ", " << ctx.reg(in.args[0]) << ";\n";
                } else {
                    out << "    cvt.rn.f16" << ctx.arithSuffix(src) << " " << ctx.reg(in.id)
                        << ", " << ctx.reg(in.args[0]) << ";\n";
                }
                return true;
            }
            const std::string sfx = ctx.arithSuffix(src);
            const std::string dfx = ctx.arithSuffix(dst);
            if (sfx == dfx) {
                if (dst == IRType::U8 && IRTypeSize(src) > 1) {
                    out << "    and.b32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ", 255;\n";
                } else if (dst == IRType::U16 && IRTypeSize(src) > 2) {
                    out << "    and.b32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ", 65535;\n";
                } else if (dst == IRType::I8 && IRTypeSize(src) > 1) {
                    out << "    cvt.s32.s8 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
                } else if (dst == IRType::I16 && IRTypeSize(src) > 2) {
                    out << "    cvt.s32.s16 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
                } else {
                    out << "    mov" << dfx << " " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
                }
            } else {
                std::string rnd;
                if (IsIRFloat(dst) && !IsIRFloat(src)) rnd = ".rn";
                else if (!IsIRFloat(dst) && IsIRFloat(src)) rnd = ".rzi";
                else if (dst == IRType::F32 && src == IRType::F64) rnd = ".rn";
                out << "    cvt" << rnd << dfx << sfx << " " << ctx.reg(in.id)
                    << ", " << ctx.reg(in.args[0]) << ";\n";
                if (src != dst) {
                    EmitNarrowWrap(ctx, dst, ctx.reg(in.id));
                }
            }
            return true;
        }

        case OpCode::Bitcast:
            out << "    mov" << Context::BitSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ";\n";
            EmitNarrowWrap(ctx, in.type, ctx.reg(in.id));
            return true;

        case OpCode::VecMake: {
            if (in.type == IRType::F16x2) {
                out << "    mov.b32 " << ctx.reg(in.id) << ", {" << ctx.reg(in.args[0])
                    << ", " << ctx.reg(in.args[1]) << "};\n";
                return true;
            }
            const char* sfx = (in.type == IRType::F32x4 || in.type == IRType::F32x2) ? ".f32" : ".u32";
            for (std::size_t l = 0; l < in.args.size(); ++l) {
                out << "    mov" << sfx << " %v" << in.id << "_" << l
                    << ", " << ctx.reg(in.args[l]) << ";\n";
            }
            return true;
        }

        case OpCode::VecExtract:
            if (in.type == IRType::F16) {
                const auto dst = ctx.reg(in.id);
                out << "    mov.b32 {" << (in.immU64 == 0 ? dst : "_") << ", "
                    << (in.immU64 == 1 ? dst : "_") << "}, " << ctx.reg(in.args[0]) << ";\n";
                return true;
            }
            out << "    mov" << ctx.arithSuffix(in.type)
                << " " << ctx.reg(in.id) << ", %v" << in.args[0] << "_" << in.immU64 << ";\n";
            return true;

        default:
            return false;
    }
}

}  // namespace Jetstream::detail::samurai::Ptx
