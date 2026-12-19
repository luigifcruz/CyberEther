#include "samurai/ptx/lower.hh"

#include "jetstream/logger.hh"
#include "jetstream/macros.hh"

namespace Jetstream::detail::samurai::Ptx {

namespace {

bool IsSubgroupOp(const OpCode op) {
    return op == OpCode::Shfl || op == OpCode::ShflXor ||
           op == OpCode::Ballot || op == OpCode::SubgroupAdd;
}

bool BlockHasSubgroupOp(const Block& blk) {
    for (const auto& s : blk) {
        if (s.kind == Stmt::Kind::Inst && IsSubgroupOp(s.inst.op)) {
            return true;
        }
        if (s.kind == Stmt::Kind::If &&
            (BlockHasSubgroupOp(s.thenBlock) || BlockHasSubgroupOp(s.elseBlock))) {
            return true;
        }
        if (s.kind == Stmt::Kind::While &&
            (BlockHasSubgroupOp(s.condBlock) || BlockHasSubgroupOp(s.bodyBlock))) {
            return true;
        }
    }
    return false;
}

bool BlockHasReturn(const Block& blk) {
    for (const auto& s : blk) {
        if (s.kind == Stmt::Kind::Return) {
            return true;
        }
        if (s.kind == Stmt::Kind::If &&
            (BlockHasReturn(s.thenBlock) || BlockHasReturn(s.elseBlock))) {
            return true;
        }
        if (s.kind == Stmt::Kind::While &&
            (BlockHasReturn(s.condBlock) || BlockHasReturn(s.bodyBlock))) {
            return true;
        }
    }
    return false;
}

bool BlockAlwaysReturns(const Block& blk) {
    for (const auto& s : blk) {
        if (s.kind == Stmt::Kind::Return) {
            return true;
        }
        if (s.kind == Stmt::Kind::If && !s.elseBlock.empty() &&
            BlockAlwaysReturns(s.thenBlock) && BlockAlwaysReturns(s.elseBlock)) {
            return true;
        }
    }
    return false;
}

}  // namespace

Result LowerInst(Context& ctx, const Analysis& analysis, const Inst& in) {
    if (in.op == OpCode::BufAtomicAdd && IRTypeSize(in.type) < 4) {
        JST_ERROR("[SAMURAI] PTX atomic-add requires a 32-bit or 64-bit element type.");
        return Result::ERROR;
    }
    if (LowerArith(ctx, analysis, in) ||
        LowerMemory(ctx, analysis, in) ||
        LowerWarp(ctx, analysis, in) ||
        LowerIntrinsic(ctx, analysis, in)) {
        return ctx.status();
    }
    JST_ERROR("[SAMURAI] Unhandled OpCode ({}) in PTX lowering.", static_cast<U32>(in.op));
    return Result::ERROR;
}

Result LowerBlock(Context& ctx, const Analysis& analysis, const Block& blk) {
    auto& out = ctx.out();

    for (const auto& stmt : blk) {
        switch (stmt.kind) {
            case Stmt::Kind::Inst:
                JST_CHECK(LowerInst(ctx, analysis, stmt.inst));
                break;

            case Stmt::Kind::If: {
                const U32 lid = ctx.nextLabelId();
                const std::string elseLbl = "L_else_" + std::to_string(lid);
                const std::string endLbl  = "L_endif_" + std::to_string(lid);
                const bool thenHasRet = BlockHasReturn(stmt.thenBlock);
                const bool elseHasRet = BlockHasReturn(stmt.elseBlock);
                const bool trackMask = ctx.usesWarpMask() &&
                                       (BlockHasSubgroupOp(stmt.thenBlock) || BlockHasSubgroupOp(stmt.elseBlock) ||
                                        thenHasRet || elseHasRet);
                const U32 parentDepth = ctx.currentWarpMaskDepth();
                const U32 childDepth = parentDepth + 1u;
                const std::string parentMask = ctx.warpMaskReg(parentDepth);
                const std::string childMask = ctx.warpMaskReg(childDepth);

                if (trackMask) {
                    out << "    vote.sync.ballot.b32 " << childMask << ", " << ctx.reg(stmt.cond)
                        << ", " << parentMask << ";\n";
                }

                if (stmt.elseBlock.empty()) {
                    out << "    @!" << ctx.reg(stmt.cond) << " bra " << endLbl << ";\n";
                    if (trackMask) {
                        ctx.setWarpMaskDepth(childDepth);
                    }
                    JST_CHECK(LowerBlock(ctx, analysis, stmt.thenBlock));
                    ctx.setWarpMaskDepth(parentDepth);
                    out << endLbl << ":\n";
                    if (trackMask && thenHasRet) {
                        if (BlockAlwaysReturns(stmt.thenBlock)) {
                            out << "    not.b32 %tu0, " << childMask << ";\n";
                            out << "    and.b32 " << parentMask << ", " << parentMask << ", %tu0;\n";
                        } else {
                            out << "    activemask.b32 " << parentMask << ";\n";
                        }
                    }
                } else {
                    const bool thenAlwaysRet = BlockAlwaysReturns(stmt.thenBlock);
                    const bool elseAlwaysRet = BlockAlwaysReturns(stmt.elseBlock);
                    out << "    @!" << ctx.reg(stmt.cond) << " bra " << elseLbl << ";\n";
                    if (trackMask) {
                        ctx.setWarpMaskDepth(childDepth);
                    }
                    JST_CHECK(LowerBlock(ctx, analysis, stmt.thenBlock));
                    out << "    bra " << endLbl << ";\n";
                    out << elseLbl << ":\n";
                    if (trackMask) {
                        out << "    not.b32 %tu0, " << childMask << ";\n";
                        out << "    and.b32 " << childMask << ", " << parentMask << ", %tu0;\n";
                    }
                    JST_CHECK(LowerBlock(ctx, analysis, stmt.elseBlock));
                    ctx.setWarpMaskDepth(parentDepth);
                    out << endLbl << ":\n";
                    if (trackMask && (thenHasRet || elseHasRet)) {
                        if ((thenAlwaysRet && !elseHasRet) || (elseAlwaysRet && !thenHasRet)) {
                            out << "    mov.b32 " << parentMask << ", " << childMask << ";\n";
                        } else if (!(thenAlwaysRet && elseAlwaysRet)) {
                            out << "    activemask.b32 " << parentMask << ";\n";
                        }
                    }
                }
                break;
            }

            case Stmt::Kind::While: {
                const U32 lid = ctx.nextLabelId();
                const std::string topLbl = "L_loop_" + std::to_string(lid);
                const std::string endLbl = "L_endloop_" + std::to_string(lid);
                const bool hasRet = BlockHasReturn(stmt.condBlock) || BlockHasReturn(stmt.bodyBlock);
                const bool trackMask = ctx.usesWarpMask() &&
                                       (BlockHasSubgroupOp(stmt.condBlock) || BlockHasSubgroupOp(stmt.bodyBlock) ||
                                        hasRet);
                const U32 parentDepth = ctx.currentWarpMaskDepth();
                const U32 childDepth = parentDepth + 1u;
                const std::string parentMask = ctx.warpMaskReg(parentDepth);
                const std::string childMask = ctx.warpMaskReg(childDepth);

                if (trackMask) {
                    out << "    mov.b32 " << childMask << ", " << parentMask << ";\n";
                    ctx.setWarpMaskDepth(childDepth);
                }
                out << topLbl << ":\n";
                JST_CHECK(LowerBlock(ctx, analysis, stmt.condBlock));
                if (trackMask) {
                    out << "    vote.sync.ballot.b32 " << childMask << ", " << ctx.reg(stmt.whileCond)
                        << ", " << childMask << ";\n";
                }
                out << "    @!" << ctx.reg(stmt.whileCond) << " bra " << endLbl << ";\n";
                JST_CHECK(LowerBlock(ctx, analysis, stmt.bodyBlock));
                out << "    bra " << topLbl << ";\n";
                out << endLbl << ":\n";
                ctx.setWarpMaskDepth(parentDepth);
                if (trackMask && hasRet) {
                    out << "    activemask.b32 " << parentMask << ";\n";
                }
                break;
            }

            case Stmt::Kind::Return:
                out << "    ret;\n";
                break;
        }
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream::detail::samurai::Ptx
