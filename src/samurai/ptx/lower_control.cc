#include "samurai/ptx/lower.hh"

#include <stdexcept>

namespace Jetstream::detail::samurai::Ptx {

void LowerInst(PtxContext& ctx, const PtxAnalysis& analysis, const Inst& in) {
    if (LowerArith(ctx, analysis, in)) return;
    if (LowerMemory(ctx, analysis, in)) return;
    if (LowerWarp(ctx, analysis, in)) return;
    if (LowerIntrinsic(ctx, analysis, in)) return;
    throw std::runtime_error("Unhandled OpCode in Samurai PTX lowering");
}

void LowerBlock(PtxContext& ctx, const PtxAnalysis& analysis, const Block& blk) {
    auto& out = ctx.out();

    for (const auto& stmt : blk) {
        switch (stmt.kind) {
            case Stmt::Kind::Inst:
                LowerInst(ctx, analysis, stmt.inst);
                break;

            case Stmt::Kind::If: {
                const U32 lid = ctx.nextLabelId();
                const std::string elseLbl = "L_else_" + std::to_string(lid);
                const std::string endLbl  = "L_endif_" + std::to_string(lid);
                if (stmt.elseBlock.empty()) {
                    out << "    @!" << ctx.reg(stmt.cond) << " bra " << endLbl << ";\n";
                    LowerBlock(ctx, analysis, stmt.thenBlock);
                    out << endLbl << ":\n";
                } else {
                    out << "    @!" << ctx.reg(stmt.cond) << " bra " << elseLbl << ";\n";
                    LowerBlock(ctx, analysis, stmt.thenBlock);
                    out << "    bra " << endLbl << ";\n";
                    out << elseLbl << ":\n";
                    LowerBlock(ctx, analysis, stmt.elseBlock);
                    out << endLbl << ":\n";
                }
                break;
            }

            case Stmt::Kind::While: {
                const U32 lid = ctx.nextLabelId();
                const std::string topLbl = "L_loop_" + std::to_string(lid);
                const std::string endLbl = "L_endloop_" + std::to_string(lid);
                out << topLbl << ":\n";
                LowerBlock(ctx, analysis, stmt.condBlock);
                out << "    @!" << ctx.reg(stmt.whileCond) << " bra " << endLbl << ";\n";
                LowerBlock(ctx, analysis, stmt.bodyBlock);
                out << "    bra " << topLbl << ";\n";
                out << endLbl << ":\n";
                break;
            }

            case Stmt::Kind::Return:
                out << "    ret;\n";
                break;
        }
    }
}

}  // namespace Jetstream::detail::samurai::Ptx
