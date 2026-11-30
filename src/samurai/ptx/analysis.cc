#include "samurai/ptx/analysis.hh"

namespace Jetstream::detail::samurai::Ptx {

PtxAnalysis::PtxAnalysis(const KernelIR& ir) {
    collectBlock(ir.body);
}

void PtxAnalysis::collectBlock(const Block& blk) {
    for (const auto& s : blk) {
        if (s.kind == Stmt::Kind::Inst) {
            const auto& in = s.inst;
            if (in.op == OpCode::ConstInt) {
                intConsts[in.id] = {in.immU64, in.type};
            } else if (in.op == OpCode::Add && IsIRInt(in.type) && in.args.size() == 2) {
                if (const auto it = intConsts.find(in.args[1]); it != intConsts.end()) {
                    addImms[in.id] = {in.args[0], static_cast<I64>(it->second.first)};
                } else if (const auto it0 = intConsts.find(in.args[0]); it0 != intConsts.end()) {
                    addImms[in.id] = {in.args[1], static_cast<I64>(it0->second.first)};
                }
            }
        } else if (s.kind == Stmt::Kind::If) {
            collectBlock(s.thenBlock);
            collectBlock(s.elseBlock);
        } else if (s.kind == Stmt::Kind::While) {
            collectBlock(s.condBlock);
            collectBlock(s.bodyBlock);
        }
    }
}

std::string PtxAnalysis::immOrReg(const PtxContext& ctx, const ValueId id) const {
    if (const auto it = intConsts.find(id); it != intConsts.end()) {
        if (IsIRSigned(it->second.second)) {
            return std::to_string(static_cast<I64>(it->second.first));
        }
        return std::to_string(it->second.first);
    }
    return ctx.reg(id);
}

std::pair<ValueId, I64> PtxAnalysis::splitAddrOffset(const ValueId idx, const U32 elemSize) const {
    if (const auto it = addImms.find(idx); it != addImms.end()) {
        const I64 bytes = it->second.second * static_cast<I64>(elemSize);
        if (bytes >= -32768 && bytes <= 32767) {
            return {it->second.first, bytes};
        }
    }
    return {idx, 0};
}

std::string PtxAnalysis::MemOperand(const char* baseReg, const I64 byteOff) {
    if (byteOff == 0) {
        return std::string("[") + baseReg + "]";
    }
    if (byteOff > 0) {
        return std::string("[") + baseReg + "+" + std::to_string(byteOff) + "]";
    }
    return std::string("[") + baseReg + std::to_string(byteOff) + "]";
}

}  // namespace Jetstream::detail::samurai::Ptx
