#include "samurai/ptx/lower.hh"

#include <array>

namespace Jetstream::detail::samurai::Ptx {

namespace {

constexpr U32 kWarpClampMask = 31;
constexpr const char* kFullWarpMask = "0xffffffff";
constexpr std::array<U32, 5> kButterflyOffsets = {16, 8, 4, 2, 1};

void EmitWarpShuffle64(Context& ctx,
                       const std::string& dst,
                       const std::string& src,
                       const std::string& laneOrMask,
                       const char* mode,
                       const char* memberMask) {
    auto& out = ctx.out();
    out << "    mov.b64 {%tu0, %tu1}, " << src << ";\n";
    out << "    shfl.sync." << mode << ".b32 %tu2, %tu0, " << laneOrMask
        << ", " << kWarpClampMask << ", " << memberMask << ";\n";
    out << "    shfl.sync." << mode << ".b32 %tu3, %tu1, " << laneOrMask
        << ", " << kWarpClampMask << ", " << memberMask << ";\n";
    out << "    mov.b64 " << dst << ", {%tu2, %tu3};\n";
}

void EmitWarpShuffle(Context& ctx, const Inst& in, const char* mode) {
    auto& out = ctx.out();
    const std::string dst = ctx.reg(in.id);
    const std::string src = ctx.reg(in.args[0]);
    const std::string laneOrMask = ctx.reg(in.args[1]);
    const std::string activeMask = ctx.currentWarpMask();

    if (in.type == IRType::Bool) {
        out << "    selp.u32 %tu0, 1, 0, " << src << ";\n";
        out << "    shfl.sync." << mode << ".b32 %tu1, %tu0, " << laneOrMask
            << ", " << kWarpClampMask << ", " << activeMask << ";\n";
        out << "    setp.ne.u32 " << dst << ", %tu1, 0;\n";
    } else if (IRTypeSize(in.type) == 8) {
        EmitWarpShuffle64(ctx, dst, src, laneOrMask, mode, activeMask.c_str());
    } else {
        out << "    shfl.sync." << mode << ".b32 " << dst << ", " << src
            << ", " << laneOrMask << ", " << kWarpClampMask << ", " << activeMask << ";\n";
    }
}

void EmitSubgroupAddBroadcast(Context& ctx,
                              const IRType type,
                              const char* dst,
                              const std::string& src,
                              const char* laneReg,
                              const char* memberMask) {
    auto& out = ctx.out();
    if (IRTypeSize(type) == 8) {
        EmitWarpShuffle64(ctx, dst, src, laneReg, "idx", memberMask);
    } else {
        out << "    shfl.sync.idx.b32 " << dst << ", " << src
            << ", " << laneReg << ", " << kWarpClampMask << ", " << memberMask << ";\n";
    }
}

void EmitSubgroupAdd(Context& ctx, const Inst& in) {
    auto& out = ctx.out();
    const std::string dst = ctx.reg(in.id);
    const std::string src = ctx.reg(in.args[0]);
    const std::string activeMask = ctx.currentWarpMask();
    const U32 labelId = ctx.nextLabelId();
    const std::string slowLabel = "L_sg_slow_" + std::to_string(labelId);
    const std::string loopLabel = "L_sg_loop_" + std::to_string(labelId);
    const std::string doneLabel = "L_sg_done_" + std::to_string(labelId);

    const char* movSuffix = ".b32";
    const char* addOp = "add.u32";
    const char* accReg = "%tu8";
    const char* tmpReg = "%tu9";
    if (in.type == IRType::F32) {
        movSuffix = ".f32";
        addOp = "add.f32";
        accReg = "%tf0";
        tmpReg = "%tf1";
    } else if (in.type == IRType::F64) {
        movSuffix = ".f64";
        addOp = "add.f64";
        accReg = "%tdf0";
        tmpReg = "%tdf1";
    } else if (IRTypeSize(in.type) == 8) {
        movSuffix = ".b64";
        addOp = "add.u64";
        accReg = "%td0";
        tmpReg = "%td1";
    }

    out << "    setp.eq.u32 %tp0, " << activeMask << ", " << kFullWarpMask << ";\n";
    out << "    @!%tp0 bra " << slowLabel << ";\n";

    // Full-warp fast path: all 32 lanes are active.
    out << "    mov" << movSuffix << " " << accReg << ", " << src << ";\n";
    for (const U32 offset : kButterflyOffsets) {
        if (IRTypeSize(in.type) == 8) {
            EmitWarpShuffle64(ctx, tmpReg, accReg, std::to_string(offset), "bfly", kFullWarpMask);
        } else {
            out << "    shfl.sync.bfly.b32 " << tmpReg << ", " << accReg << ", " << offset
                << ", " << kWarpClampMask << ", " << kFullWarpMask << ";\n";
        }
        out << "    " << addOp << " " << accReg << ", " << accReg << ", " << tmpReg << ";\n";
    }
    out << "    bra " << doneLabel << ";\n";

    // Partial-warp / divergent fallback: reduce only lanes present in activeMask.
    out << slowLabel << ":\n";
    out << "    mov.b32 %tu5, " << activeMask << ";\n";
    out << "    brev.b32 %tu6, %tu5;\n";
    out << "    clz.b32 %tu6, %tu6;\n";
    EmitSubgroupAddBroadcast(ctx, in.type, accReg, src, "%tu6", activeMask.c_str());
    out << "    sub.u32 %tu7, %tu5, 1;\n";
    out << "    and.b32 %tu5, %tu5, %tu7;\n";
    out << loopLabel << ":\n";
    out << "    setp.eq.u32 %tp0, %tu5, 0;\n";
    out << "    @%tp0 bra " << doneLabel << ";\n";
    out << "    brev.b32 %tu6, %tu5;\n";
    out << "    clz.b32 %tu6, %tu6;\n";
    EmitSubgroupAddBroadcast(ctx, in.type, tmpReg, src, "%tu6", activeMask.c_str());
    out << "    " << addOp << " " << accReg << ", " << accReg << ", " << tmpReg << ";\n";
    out << "    sub.u32 %tu7, %tu5, 1;\n";
    out << "    and.b32 %tu5, %tu5, %tu7;\n";
    out << "    bra " << loopLabel << ";\n";
    out << doneLabel << ":\n";
    out << "    mov" << movSuffix << " " << dst << ", " << accReg << ";\n";
}

}  // namespace

bool LowerWarp(Context& ctx, const Analysis& /*analysis*/, const Inst& in) {
    auto& out = ctx.out();

    switch (in.op) {
        case OpCode::Shfl:
            EmitWarpShuffle(ctx, in, "idx");
            return true;

        case OpCode::ShflXor:
            EmitWarpShuffle(ctx, in, "bfly");
            return true;

        case OpCode::Ballot:
            out << "    vote.sync.ballot.b32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0])
                << ", " << ctx.currentWarpMask() << ";\n";
            return true;

        case OpCode::SubgroupAdd:
            EmitSubgroupAdd(ctx, in);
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
