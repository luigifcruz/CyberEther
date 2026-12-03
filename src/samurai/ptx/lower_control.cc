#include "samurai/ptx/lower.hh"

#include "jetstream/logger.hh"
#include "jetstream/macros.hh"

namespace Jetstream::detail::samurai::Ptx {

Result LowerInst(PtxContext& ctx, const PtxAnalysis& analysis, const Inst& in) {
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

Result LowerBlock(PtxContext& ctx, const PtxAnalysis& analysis, const Block& blk) {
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
                if (stmt.elseBlock.empty()) {
                    out << "    @!" << ctx.reg(stmt.cond) << " bra " << endLbl << ";\n";
                    JST_CHECK(LowerBlock(ctx, analysis, stmt.thenBlock));
                    out << endLbl << ":\n";
                } else {
                    out << "    @!" << ctx.reg(stmt.cond) << " bra " << elseLbl << ";\n";
                    JST_CHECK(LowerBlock(ctx, analysis, stmt.thenBlock));
                    out << "    bra " << endLbl << ";\n";
                    out << elseLbl << ":\n";
                    JST_CHECK(LowerBlock(ctx, analysis, stmt.elseBlock));
                    out << endLbl << ":\n";
                }
                break;
            }

            case Stmt::Kind::While: {
                const U32 lid = ctx.nextLabelId();
                const std::string topLbl = "L_loop_" + std::to_string(lid);
                const std::string endLbl = "L_endloop_" + std::to_string(lid);
                out << topLbl << ":\n";
                JST_CHECK(LowerBlock(ctx, analysis, stmt.condBlock));
                out << "    @!" << ctx.reg(stmt.whileCond) << " bra " << endLbl << ";\n";
                JST_CHECK(LowerBlock(ctx, analysis, stmt.bodyBlock));
                out << "    bra " << topLbl << ";\n";
                out << endLbl << ":\n";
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
