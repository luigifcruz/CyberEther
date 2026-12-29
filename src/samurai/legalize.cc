#include "samurai/legalize.hh"

#include <unordered_map>

namespace Jetstream::detail::samurai {

namespace {

constexpr U32 kF32MagnitudeMask = 0x7FFFFFFFu;
constexpr U32 kF32SignAndMantissaMask = 0x807FFFFFu;
constexpr U32 kF32HalfExponentBits = 0x3F000000u;
constexpr U32 kF32ExponentShift = 23u;
constexpr I32 kF32FrexpExponentBias = 126;

constexpr U32 kByteLaneCount = 4u;
constexpr U32 kNibbleBits = 4u;
constexpr U32 kByteBits = 8u;
constexpr U32 kByteShiftLog2 = 3u;
constexpr U32 kNibbleMask = 0xFu;
constexpr U32 kPrmtIndexMask = 0x7u;
constexpr U32 kPrmtSourceThreshold = 4u;
constexpr U32 kPrmtSignBitMask = 0x8u;
constexpr U32 kByteIndexMask = 0x3u;
constexpr U32 kByteMask = 0xFFu;
constexpr U32 kByteSignMask = 0x80u;
constexpr U32 kSignExtendShift = 24u;

class Legalizer {
 public:
    Legalizer(KernelIR& ir, const TargetCaps& caps)
        : kernelIr(ir), targetCaps(caps) {}

    bool run() {
        kernelIr.body = legalizeBlock(kernelIr.body);
        if (!targetCaps.nativeDp4a) {
            kernelIr.usesDp4a = false;
        }
        return didChange;
    }

 private:
    ValueId resolve(const ValueId id) const {
        const auto it = remap.find(id);
        return (it != remap.end()) ? it->second : id;
    }

    ValueId emitConstU32(Block& blk, const U32 value) {
        Inst inst;
        inst.op = OpCode::ConstInt;
        inst.type = IRType::U32;
        inst.immU64 = static_cast<U64>(value);
        return kernelIr.emit(blk, std::move(inst));
    }

    ValueId emitConstI32(Block& blk, const I32 value) {
        Inst inst;
        inst.op = OpCode::ConstInt;
        inst.type = IRType::I32;
        inst.immU64 = static_cast<U64>(static_cast<I64>(value));
        return kernelIr.emit(blk, std::move(inst));
    }

    ValueId emitOp(Block& blk, const OpCode op, const IRType type, std::vector<ValueId> args) {
        Inst inst;
        inst.op = op;
        inst.type = type;
        inst.args = std::move(args);
        return kernelIr.emit(blk, std::move(inst));
    }

    ValueId lowerHalfMath(Block& blk, const Inst& in) {
        // Round the result before subsequent arithmetic can observe a wider value.
        auto args = in.args;
        for (auto& arg : args) {
            arg = emitOp(blk, OpCode::Cast, IRType::F32, {arg});
        }
        const ValueId wide = emitOp(blk, in.op, IRType::F32, std::move(args));
        return emitOp(blk, OpCode::Cast, IRType::F16, {wide});
    }

    ValueId lowerHypot(Block& blk, const Inst& in) {
        const IRType t = in.type;
        const ValueId a = in.args[0];
        const ValueId b = in.args[1];
        const ValueId aa = emitOp(blk, OpCode::Mul, t, {a, a});
        const ValueId bb = emitOp(blk, OpCode::Mul, t, {b, b});
        const ValueId sum = emitOp(blk, OpCode::Add, t, {aa, bb});
        return emitOp(blk, OpCode::Sqrt, t, {sum});
    }

    ValueId lowerFrexpFrac(Block& blk, const Inst& in) {
        const ValueId u = emitOp(blk, OpCode::Bitcast, IRType::U32, {in.args[0]});
        const ValueId mag = emitOp(blk, OpCode::BitAnd, IRType::U32, {u, emitConstU32(blk, kF32MagnitudeMask)});
        const ValueId isZero = emitOp(blk, OpCode::Eq, IRType::Bool, {mag, emitConstU32(blk, 0u)});
        const ValueId mant = emitOp(blk, OpCode::BitAnd, IRType::U32, {u, emitConstU32(blk, kF32SignAndMantissaMask)});
        const ValueId fracBits = emitOp(blk, OpCode::BitOr, IRType::U32, {mant, emitConstU32(blk, kF32HalfExponentBits)});
        const ValueId sel = emitOp(blk, OpCode::Select, IRType::U32, {isZero, emitConstU32(blk, 0u), fracBits});
        return emitOp(blk, OpCode::Bitcast, IRType::F32, {sel});
    }

    ValueId lowerFrexpExp(Block& blk, const Inst& in) {
        const ValueId u = emitOp(blk, OpCode::Bitcast, IRType::U32, {in.args[0]});
        const ValueId mag = emitOp(blk, OpCode::BitAnd, IRType::U32, {u, emitConstU32(blk, kF32MagnitudeMask)});
        const ValueId isZero = emitOp(blk, OpCode::Eq, IRType::Bool, {mag, emitConstU32(blk, 0u)});
        const ValueId shifted = emitOp(blk, OpCode::Shr, IRType::U32, {mag, emitConstU32(blk, kF32ExponentShift)});
        const ValueId shiftedI = emitOp(blk, OpCode::Bitcast, IRType::I32, {shifted});
        const ValueId exp = emitOp(blk, OpCode::Sub, IRType::I32,
                                   {shiftedI, emitConstI32(blk, kF32FrexpExponentBias)});
        return emitOp(blk, OpCode::Select, IRType::I32, {isZero, emitConstI32(blk, 0), exp});
    }

    ValueId lowerPrmt(Block& blk, const Inst& in) {
        const ValueId a = in.args[0];
        const ValueId b = in.args[1];
        const ValueId sel = in.args[2];
        ValueId acc = emitConstU32(blk, 0u);
        for (U32 lane = 0u; lane < kByteLaneCount; ++lane) {
            const ValueId shiftedSel = emitOp(blk, OpCode::Shr, IRType::U32, {sel, emitConstU32(blk, lane * kNibbleBits)});
            const ValueId rawNib = emitOp(blk, OpCode::BitAnd, IRType::U32, {shiftedSel, emitConstU32(blk, kNibbleMask)});
            const ValueId nib = emitOp(blk, OpCode::BitAnd, IRType::U32, {rawNib, emitConstU32(blk, kPrmtIndexMask)});
            const ValueId fromB = emitOp(blk, OpCode::Ge, IRType::Bool, {nib, emitConstU32(blk, kPrmtSourceThreshold)});
            const ValueId src = emitOp(blk, OpCode::Select, IRType::U32, {fromB, b, a});
            const ValueId byteIdx = emitOp(blk, OpCode::BitAnd, IRType::U32, {nib, emitConstU32(blk, kByteIndexMask)});
            const ValueId shift = emitOp(blk, OpCode::Shl, IRType::U32, {byteIdx, emitConstU32(blk, kByteShiftLog2)});
            const ValueId rawByte = emitOp(blk, OpCode::Shr, IRType::U32, {src, shift});
            const ValueId byteVal = emitOp(blk, OpCode::BitAnd, IRType::U32, {rawByte, emitConstU32(blk, kByteMask)});

            const ValueId signFlagBits = emitOp(blk, OpCode::BitAnd, IRType::U32, {rawNib, emitConstU32(blk, kPrmtSignBitMask)});
            const ValueId signReplicate = emitOp(blk, OpCode::Ne, IRType::Bool, {signFlagBits, emitConstU32(blk, 0u)});
            const ValueId msbBits = emitOp(blk, OpCode::BitAnd, IRType::U32, {byteVal, emitConstU32(blk, kByteSignMask)});
            const ValueId isNeg = emitOp(blk, OpCode::Ne, IRType::Bool, {msbBits, emitConstU32(blk, 0u)});
            const ValueId signByte = emitOp(blk, OpCode::Select, IRType::U32,
                                            {isNeg, emitConstU32(blk, kByteMask), emitConstU32(blk, 0u)});
            const ValueId outByte = emitOp(blk, OpCode::Select, IRType::U32, {signReplicate, signByte, byteVal});

            const ValueId placed = emitOp(blk, OpCode::Shl, IRType::U32, {outByte, emitConstU32(blk, lane * kByteBits)});
            acc = emitOp(blk, OpCode::BitOr, IRType::U32, {acc, placed});
        }
        return acc;
    }

    ValueId lowerDp4a(Block& blk, const Inst& in) {
        const ValueId a = in.args[0];
        const ValueId b = in.args[1];
        ValueId acc = in.args[2];
        for (U32 lane = 0u; lane < kByteLaneCount; ++lane) {
            const ValueId shL = emitConstU32(blk, (kByteLaneCount - 1u - lane) * kByteBits);
            const ValueId shR = emitConstU32(blk, kSignExtendShift);
            const ValueId aL = emitOp(blk, OpCode::Shl, IRType::U32, {a, shL});
            const ValueId aI = emitOp(blk, OpCode::Bitcast, IRType::I32, {aL});
            const ValueId aS = emitOp(blk, OpCode::Shr, IRType::I32, {aI, shR});
            const ValueId bL = emitOp(blk, OpCode::Shl, IRType::U32, {b, shL});
            const ValueId bI = emitOp(blk, OpCode::Bitcast, IRType::I32, {bL});
            const ValueId bS = emitOp(blk, OpCode::Shr, IRType::I32, {bI, shR});
            const ValueId prod = emitOp(blk, OpCode::Mul, IRType::I32, {aS, bS});
            acc = emitOp(blk, OpCode::Add, IRType::I32, {acc, prod});
        }
        return acc;
    }

    Block legalizeBlock(const Block& blk) {
        Block out;
        out.reserve(blk.size());

        for (const auto& stmt : blk) {
            switch (stmt.kind) {
                case Stmt::Kind::Inst: {
                    Inst in = stmt.inst;
                    for (ValueId& arg : in.args) {
                        arg = resolve(arg);
                    }

                    ValueId replacement = kInvalidValue;
                    if (in.type == IRType::F16 &&
                        (in.op == OpCode::Div || in.op == OpCode::Sqrt || in.op == OpCode::Floor ||
                         in.op == OpCode::Rint || in.op == OpCode::Min || in.op == OpCode::Max)) {
                        replacement = lowerHalfMath(out, in);
                    } else if (in.op == OpCode::Hypot && !targetCaps.nativeHypot) {
                        replacement = lowerHypot(out, in);
                    } else if (in.op == OpCode::FrexpFrac && !targetCaps.nativeFrexp) {
                        replacement = lowerFrexpFrac(out, in);
                    } else if (in.op == OpCode::FrexpExp && !targetCaps.nativeFrexp) {
                        replacement = lowerFrexpExp(out, in);
                    } else if (in.op == OpCode::Prmt && !targetCaps.nativePrmt) {
                        replacement = lowerPrmt(out, in);
                    } else if (in.op == OpCode::Dp4a && !targetCaps.nativeDp4a) {
                        replacement = lowerDp4a(out, in);
                    }

                    if (replacement != kInvalidValue) {
                        remap[in.id] = replacement;
                        didChange = true;
                    } else {
                        Stmt kept;
                        kept.kind = Stmt::Kind::Inst;
                        kept.inst = std::move(in);
                        out.push_back(std::move(kept));
                    }
                    break;
                }

                case Stmt::Kind::If: {
                    Stmt s;
                    s.kind = Stmt::Kind::If;
                    s.cond = resolve(stmt.cond);
                    s.thenBlock = legalizeBlock(stmt.thenBlock);
                    s.elseBlock = legalizeBlock(stmt.elseBlock);
                    out.push_back(std::move(s));
                    break;
                }

                case Stmt::Kind::While: {
                    Stmt s;
                    s.kind = Stmt::Kind::While;
                    s.condBlock = legalizeBlock(stmt.condBlock);
                    s.whileCond = resolve(stmt.whileCond);
                    s.bodyBlock = legalizeBlock(stmt.bodyBlock);
                    out.push_back(std::move(s));
                    break;
                }

                case Stmt::Kind::Return:
                    out.push_back(stmt);
                    break;
            }
        }

        return out;
    }

    KernelIR& kernelIr;
    TargetCaps targetCaps;
    std::unordered_map<ValueId, ValueId> remap;
    bool didChange = false;
};

}  // namespace

Result LegalizeIR(KernelIR& ir, const TargetCaps& caps, bool& changed) {
    Legalizer legalizer(ir, caps);
    changed = legalizer.run();
    return Result::SUCCESS;
}

}  // namespace Jetstream::detail::samurai
