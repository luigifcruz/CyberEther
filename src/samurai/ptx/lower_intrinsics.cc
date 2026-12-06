#include "samurai/ptx/lower.hh"

namespace Jetstream::detail::samurai::Ptx {

bool LowerIntrinsic(Context& ctx, const Analysis& /*analysis*/, const Inst& in) {
    auto& out = ctx.out();

    switch (in.op) {
        case OpCode::Abs:
            out << "    abs" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;

        case OpCode::Sqrt:
            if (in.type == IRType::F32x2 || in.type == IRType::F32x4) {
                const U32 lanes = (in.type == IRType::F32x4) ? 4 : 2;
                for (U32 l = 0; l < lanes; ++l) {
                    out << "    sqrt.rn.f32 %v" << in.id << "_" << l
                        << ", %v" << in.args[0] << "_" << l << ";\n";
                }
            } else {
                out << "    sqrt.rn" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                    << ", " << ctx.reg(in.args[0]) << ";\n";
            }
            return true;

        case OpCode::Rint: {
            const std::string sfx = ctx.arithSuffix(in.type);
            out << "    cvt.rni" << sfx << sfx << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;
        }

        case OpCode::Max:
            out << "    max" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << ctx.reg(in.args[1]) << ";\n";
            return true;

        case OpCode::Min:
            out << "    min" << ctx.arithSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ", " << ctx.reg(in.args[1]) << ";\n";
            return true;

        case OpCode::Sin:
            out << "    sin.approx.f32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;

        case OpCode::Cos:
            out << "    cos.approx.f32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;

        case OpCode::Log2:
            out << "    lg2.approx.f32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;

        case OpCode::Exp2:
            out << "    ex2.approx.f32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;

        case OpCode::Tanh:
            if (ctx.supportsSm(75)) {
                out << "    tanh.approx.f32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ";\n";
            } else {
                // Portable sm_70 fallback: tanh(x) = x for |x| < 1e-4 (0 ULP in F32),
                // else sign(x) * (1 - e^{-2|x|}) / (1 + e^{-2|x|}).
                out << "    abs.f32 %tf0, " << ctx.reg(in.args[0]) << ";\n"
                    << "    setp.lt.f32 %tp0, %tf0, 0f38D1B717;\n"  // 1e-4f
                    << "    mul.f32 %tf1, %tf0, 0fC038AA3B;\n"      // -2 * log2(e)
                    << "    ex2.approx.f32 %tf2, %tf1;\n"
                    << "    sub.f32 %tf3, 0f3F800000, %tf2;\n"
                    << "    add.f32 %tf4, 0f3F800000, %tf2;\n"
                    << "    div.rn.f32 %tf5, %tf3, %tf4;\n"
                    << "    copysign.f32 %tf6, " << ctx.reg(in.args[0]) << ", %tf5;\n"
                    << "    selp.f32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0]) << ", %tf6, %tp0;\n";
            }
            return true;

        case OpCode::IsFinite: {
            const IRType ot = ctx.ir().typeOf(in.args[0]);
            out << "    testp.finite" << ctx.arithSuffix(ot) << " " << ctx.reg(in.id)
                << ", " << ctx.reg(in.args[0]) << ";\n";
            return true;
        }

        case OpCode::Hypot:
            if (in.type == IRType::F64) {
                out << "    mul.f64 %tdf0, " << ctx.reg(in.args[0]) << ", " << ctx.reg(in.args[0]) << ";\n";
                out << "    fma.rn.f64 %tdf1, " << ctx.reg(in.args[1]) << ", " << ctx.reg(in.args[1]) << ", %tdf0;\n";
                out << "    sqrt.rn.f64 " << ctx.reg(in.id) << ", %tdf1;\n";
            } else {
                out << "    mul.f32 %tf0, " << ctx.reg(in.args[0]) << ", " << ctx.reg(in.args[0]) << ";\n";
                out << "    fma.rn.f32 %tf1, " << ctx.reg(in.args[1]) << ", " << ctx.reg(in.args[1]) << ", %tf0;\n";
                out << "    sqrt.rn.f32 " << ctx.reg(in.id) << ", %tf1;\n";
            }
            return true;

        case OpCode::FrexpFrac:
            out << "    mov.b32 %tu0, " << ctx.reg(in.args[0]) << ";\n";
            out << "    and.b32 %tu1, %tu0, 0x7FFFFFFF;\n";
            out << "    setp.eq.u32 %tp0, %tu1, 0;\n";
            out << "    and.b32 %tu2, %tu0, 0x807FFFFF;\n";
            out << "    or.b32  %tu2, %tu2, 0x3F000000;\n";
            out << "    selp.b32 %tu3, 0, %tu2, %tp0;\n";
            out << "    mov.b32 " << ctx.reg(in.id) << ", %tu3;\n";
            return true;

        case OpCode::FrexpExp:
            out << "    mov.b32 %tu0, " << ctx.reg(in.args[0]) << ";\n";
            out << "    and.b32 %tu1, %tu0, 0x7FFFFFFF;\n";
            out << "    setp.eq.u32 %tp0, %tu1, 0;\n";
            out << "    shr.u32 %tu2, %tu1, 23;\n";
            out << "    sub.s32 %ts0, %tu2, 126;\n";
            out << "    selp.s32 " << ctx.reg(in.id) << ", 0, %ts0, %tp0;\n";
            return true;

        case OpCode::Prmt:
            out << "    prmt.b32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0])
                << ", " << ctx.reg(in.args[1]) << ", " << ctx.reg(in.args[2]) << ";\n";
            return true;

        case OpCode::Dp4a:
            out << "    dp4a.s32.s32 " << ctx.reg(in.id) << ", " << ctx.reg(in.args[0])
                << ", " << ctx.reg(in.args[1]) << ", " << ctx.reg(in.args[2]) << ";\n";
            return true;

        default:
            return false;
    }
}

}  // namespace Jetstream::detail::samurai::Ptx
