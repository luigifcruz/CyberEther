#include "samurai/ptx/lower.hh"

namespace Jetstream::detail::samurai::Ptx {

bool LowerWarp(PtxContext& ctx, const PtxAnalysis& /*analysis*/, const Inst& in) {
    auto& out = ctx.out();

    switch (in.op) {
        case OpCode::Shfl:
            out << "    shfl.sync.idx.b32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0])
                << ", " << ctx.reg(in.args[1]) << ", 31, 0xffffffff;\n";
            return true;

        case OpCode::Ballot:
            out << "    vote.sync.ballot.b32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0])
                << ", 0xffffffff;\n";
            return true;

        case OpCode::Popcount:
            out << "    popc.b32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;

        case OpCode::Barrier:
            out << "    bar.sync 0;\n";
            return true;

        default:
            return false;
    }
}

}  // namespace Jetstream::detail::samurai::Ptx
