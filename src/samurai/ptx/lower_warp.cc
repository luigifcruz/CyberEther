#include "samurai/ptx/lower.hh"

#include <array>
#include <string_view>

namespace Jetstream::detail::samurai::Ptx {

namespace {

constexpr U32 kMinReduxSmVersion = 80;
constexpr U32 kWarpClampMask = 31;
constexpr const char* kFullWarpMask = "0xffffffff";
constexpr std::array<U32, 5> kButterflyOffsets = {16, 8, 4, 2, 1};

void EmitShuffle(Context& ctx,
                 const IRType type,
                 const std::string& dst,
                 const std::string& src,
                 const std::string& laneOrMask,
                 const std::string_view mode,
                 const std::string& memberMask) {
    auto& out = ctx.out();
    // An upward shuffle reports whether the source lane is in range.
    const U32 clamp = mode == "up" ? 0 : kWarpClampMask;
    const char* predicate = mode == "up" ? "|%tp0" : "";
    if (IRTypeSize(type) == 8) {
        out << "    mov.b64 {%tu0, %tu1}, " << src << ";\n";
        out << "    shfl.sync." << mode << ".b32 %tu2, %tu0, " << laneOrMask
            << ", " << clamp << ", " << memberMask << ";\n";
        out << "    shfl.sync." << mode << ".b32 %tu3" << predicate << ", %tu1, " << laneOrMask
            << ", " << clamp << ", " << memberMask << ";\n";
        out << "    mov.b64 " << dst << ", {%tu2, %tu3};\n";
    } else {
        out << "    shfl.sync." << mode << ".b32 " << dst << predicate << ", " << src
            << ", " << laneOrMask << ", " << clamp << ", " << memberMask << ";\n";
    }
}

void EmitWarpShuffle(Context& ctx, const Inst& in, const char* mode) {
    auto& out = ctx.out();
    const std::string dst = ctx.reg(in.id);
    const std::string src = ctx.reg(in.args[0]);
    const std::string laneOrMask = ctx.reg(in.args[1]);
    const std::string activeMask = ctx.currentWarpMask();

    if (in.type == IRType::Bool) {
        out << "    selp.u32 %tu0, 1, 0, " << src << ";\n";
        EmitShuffle(ctx, IRType::U32, "%tu1", "%tu0", laneOrMask, mode, activeMask);
        out << "    setp.ne.u32 " << dst << ", %tu1, 0;\n";
    } else {
        EmitShuffle(ctx, in.type, dst, src, laneOrMask, mode, activeMask);
    }
}

void EmitSubgroupArithmetic(Context& ctx, const Inst& in) {
    auto& out = ctx.out();
    const std::string dst = ctx.reg(in.id);
    const std::string src = ctx.reg(in.args[0]);
    const std::string activeMask = ctx.currentWarpMask();
    const bool scan = IsSubgroupScan(in.op);
    const bool exclusive = in.op == OpCode::SubgroupExclusiveAdd;
    const char* operation = in.op == OpCode::SubgroupMin ? "min" :
                            in.op == OpCode::SubgroupMax ? "max" : "add";
    const std::string op = operation + ctx.arithSuffix(in.type);
    if (!scan && ctx.supportsSm(kMinReduxSmVersion) &&
        (in.type == IRType::I32 || in.type == IRType::U32)) {
        out << "    redux.sync." << op << " " << dst << ", " << src << ", " << activeMask << ";\n";
        return;
    }

    const U32 labelId = ctx.nextLabelId();
    const std::string slowLabel = "L_sg_slow_" + std::to_string(labelId);
    const std::string loopLabel = "L_sg_loop_" + std::to_string(labelId);
    const std::string doneLabel = "L_sg_done_" + std::to_string(labelId);
    const std::string movSuffix = Context::BitSuffix(in.type);
    const char* accReg = "%tu8";
    const char* tmpReg = "%tu9";
    if (in.type == IRType::F32) {
        accReg = "%tf0";
        tmpReg = "%tf1";
    } else if (in.type == IRType::F64) {
        accReg = "%tdf0";
        tmpReg = "%tdf1";
    } else if (IRTypeSize(in.type) == 8) {
        accReg = "%td0";
        tmpReg = "%td1";
    }

    if (scan) {
        // Upward shuffles also work for a contiguous prefix of a warp.
        out << "    add.u32 %tu5, " << activeMask << ", 1;\n";
        out << "    and.b32 %tu5, %tu5, " << activeMask << ";\n";
        out << "    setp.eq.u32 %tp0, %tu5, 0;\n";
    } else {
        out << "    setp.eq.u32 %tp0, " << activeMask << ", " << kFullWarpMask << ";\n";
    }
    out << "    @!%tp0 bra " << slowLabel << ";\n";
    out << "    mov" << movSuffix << " " << accReg << ", " << src << ";\n";
    if (scan) {
        for (U32 offset = 1; offset <= kWarpClampMask; offset <<= 1) {
            EmitShuffle(ctx, in.type, tmpReg, accReg, std::to_string(offset), "up", activeMask);
            out << "    @%tp0 " << op << " " << accReg << ", " << accReg << ", " << tmpReg << ";\n";
        }
        if (exclusive) {
            // Shift the prefix instead of subtracting the input, which loses precision.
            EmitShuffle(ctx, in.type, accReg, accReg, "1", "up", activeMask);
            out << "    @!%tp0 mov" << movSuffix << " " << accReg << ", 0;\n";
        }
    } else {
        for (const U32 offset : kButterflyOffsets) {
            EmitShuffle(ctx, in.type, tmpReg, accReg, std::to_string(offset), "bfly", kFullWarpMask);
            out << "    " << op << " " << accReg << ", " << accReg << ", " << tmpReg << ";\n";
        }
    }
    out << "    bra " << doneLabel << ";\n";

    // Every active lane must execute every shuffle, even after its prefix ends.
    out << slowLabel << ":\n";
    out << "    mov.b32 %tu5, " << activeMask << ";\n";
    if (scan) {
        out << "    mov.u32 %tu4, %laneid;\n";
        out << "    mov" << movSuffix << " " << accReg << ", 0;\n";
    } else {
        out << "    brev.b32 %tu6, %tu5;\n";
        out << "    clz.b32 %tu6, %tu6;\n";
        EmitShuffle(ctx, in.type, accReg, src, "%tu6", "idx", activeMask);
        out << "    sub.u32 %tu7, %tu5, 1;\n";
        out << "    and.b32 %tu5, %tu5, %tu7;\n";
    }
    out << loopLabel << ":\n";
    out << "    setp.eq.u32 %tp0, %tu5, 0;\n";
    out << "    @%tp0 bra " << doneLabel << ";\n";
    out << "    brev.b32 %tu6, %tu5;\n";
    out << "    clz.b32 %tu6, %tu6;\n";
    EmitShuffle(ctx, in.type, tmpReg, src, "%tu6", "idx", activeMask);
    if (scan) {
        out << "    setp." << (exclusive ? "lt" : "le") << ".u32 %tp0, %tu6, %tu4;\n";
    }
    out << "    " << (scan ? "@%tp0 " : "") << op << " " << accReg << ", " << accReg << ", " << tmpReg << ";\n";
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
        case OpCode::SubgroupMin:
        case OpCode::SubgroupMax:
        case OpCode::SubgroupInclusiveAdd:
        case OpCode::SubgroupExclusiveAdd:
            EmitSubgroupArithmetic(ctx, in);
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
