#include "samurai/ptx/backend.hh"

#include <algorithm>
#include <vector>

#include "jetstream/macros.hh"
#include "samurai/ptx/analysis.hh"
#include "samurai/ptx/context.hh"
#include "samurai/ptx/lower.hh"

namespace Jetstream::detail::samurai::Ptx {

namespace {

U32 MaxControlDepth(const Block& blk) {
    U32 maxDepth = 0;
    for (const auto& s : blk) {
        if (s.kind == Stmt::Kind::If) {
            const U32 child = std::max(MaxControlDepth(s.thenBlock), MaxControlDepth(s.elseBlock));
            maxDepth = std::max(maxDepth, 1u + child);
        } else if (s.kind == Stmt::Kind::While) {
            const U32 child = std::max(MaxControlDepth(s.condBlock), MaxControlDepth(s.bodyBlock));
            maxDepth = std::max(maxDepth, 1u + child);
        }
    }
    return maxDepth;
}

void EmitModuleHeader(Context& ctx) {
    auto& out = ctx.out();
    const auto& ir = ctx.ir();

    out << ".version " << ctx.ptxVersion() << "\n";
    out << ".target " << ctx.targetArch() << "\n";
    out << ".address_size 64\n\n";

    struct CudaArg {
        IRType type = IRType::U64;
    };
    std::vector<CudaArg> args(ir.totalCudaArgs);
    for (const auto& b : ir.bufParams) {
        args[b.cudaArgIndex] = {IRType::U64};
    }
    for (const auto& s : ir.scalarParams) {
        args[s.cudaArgIndex] = {s.type};
    }

    out << ".visible .entry " << ir.name << "(\n";
    for (std::size_t i = 0; i < args.size(); ++i) {
        out << "    .param " << Context::ParamType(args[i].type) << " param_" << i;
        if (i + 1 < args.size()) {
            out << ",";
        }
        out << "\n";
    }
    out << ")\n";
    out << ".reqntid " << ir.wgX << ", " << ir.wgY << ", " << ir.wgZ << "\n";
    out << "{\n";
}

void EmitDeclarations(Context& ctx) {
    auto& out = ctx.out();
    const auto& ir = ctx.ir();

    for (U32 i = 0; i < ir.sharedVars.size(); ++i) {
        const auto& sv = ir.sharedVars[i];
        U64 bytes = sv.count * IRTypeSize(sv.elemType);
        if (bytes == 0) {
            bytes = 16;
        }
        out << "    .shared .align 16 .b8 smem_" << i << "[" << bytes << "];\n";
    }

    for (ValueId id = 1; id < ir.nextValueId; ++id) {
        const IRType t = ir.valueTypes[id];
        if (t == IRType::Void) continue;
        if (t == IRType::U32x4) {
            for (int l = 0; l < 4; ++l) out << "    .reg .u32 %v" << id << "_" << l << ";\n";
        } else if (t == IRType::F32x4) {
            for (int l = 0; l < 4; ++l) out << "    .reg .f32 %v" << id << "_" << l << ";\n";
        } else if (t == IRType::U32x2) {
            for (int l = 0; l < 2; ++l) out << "    .reg .u32 %v" << id << "_" << l << ";\n";
        } else if (t == IRType::F16x2) {
            for (int l = 0; l < 2; ++l) out << "    .reg .b16 %v" << id << "_" << l << ";\n";
        } else if (t == IRType::F32x2) {
            for (int l = 0; l < 2; ++l) out << "    .reg .f32 %v" << id << "_" << l << ";\n";
        } else {
            out << "    .reg " << ctx.regType(t) << " %v" << id << ";\n";
        }
    }

    for (U32 i = 0; i < ir.localVars.size(); ++i) {
        const IRType t = ir.localVars[i].type;
        if (t == IRType::U32x4) {
            for (int l = 0; l < 4; ++l) out << "    .reg .u32 %lv" << i << "_" << l << ";\n";
        } else if (t == IRType::F32x4) {
            for (int l = 0; l < 4; ++l) out << "    .reg .f32 %lv" << i << "_" << l << ";\n";
        } else {
            out << "    .reg " << ctx.regType(t) << " %lv" << i << ";\n";
        }
    }

    for (U32 i = 0; i < ir.bufParams.size(); ++i) {
        out << "    .reg .u64 %buf" << i << ";\n";
    }
    for (U32 i = 0; i < ir.scalarParams.size(); ++i) {
        out << "    .reg " << ctx.regType(ir.scalarParams[i].type) << " %sp" << i << ";\n";
    }

    out << "    .reg .u32 %tu<16>;\n";
    out << "    .reg .s32 %ts<8>;\n";
    out << "    .reg .u64 %td<16>;\n";
    out << "    .reg .f32 %tf<8>;\n";
    out << "    .reg .f64 %tdf<4>;\n";
    out << "    .reg .pred %tp<8>;\n";
    if (ctx.usesWarpMask()) {
        out << "    .reg .u32 %wm<" << (MaxControlDepth(ir.body) + 1u) << ">;\n";
    }
    out << "\n";

    if (ctx.usesWarpMask()) {
        out << "    activemask.b32 %wm0;\n";
    }

    for (U32 i = 0; i < ir.bufParams.size(); ++i) {
        out << "    ld.param.u64 %buf" << i << ", [param_" << ir.bufParams[i].cudaArgIndex << "];\n";
    }
    for (U32 i = 0; i < ir.scalarParams.size(); ++i) {
        const auto& sp = ir.scalarParams[i];
        out << "    ld.param" << ctx.memSuffix(sp.type) << " %sp" << i
            << ", [param_" << sp.cudaArgIndex << "];\n";
    }
    out << "\n";
}

constexpr U32 kMinDp4aSmVersion = 61;

}  // namespace

TargetCaps Backend::caps(const Samurai::Options& options) const {
    return {
        .nativeDp4a = ParseSmVersion(options.arch) >= kMinDp4aSmVersion,
        .nativePrmt = true,
        .nativeHypot = true,
        .nativeFrexp = false,
        .nativeMulAdd = true,
    };
}

Result Backend::lower(const KernelIR& ir,
                         const Samurai::Options& options,
                         Samurai::Artifact& artifact) {
    Context ctx(ir, options.arch);
    Analysis analysis(ir);

    EmitModuleHeader(ctx);
    EmitDeclarations(ctx);
    JST_CHECK(ctx.status());
    JST_CHECK(LowerBlock(ctx, analysis, ir.body));

    ctx.out() << "    ret;\n";
    ctx.out() << "}\n";

    artifact.ptx = ctx.str();
    artifact.spirv.clear();
    artifact.msl.clear();

    return Result::SUCCESS;
}

}  // namespace Jetstream::detail::samurai::Ptx
