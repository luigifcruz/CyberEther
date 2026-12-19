#include "samurai/ptx/lower.hh"

#include <bit>

namespace Jetstream::detail::samurai::Ptx {

bool LowerMemory(Context& ctx, const Analysis& analysis, const Inst& in) {
    auto& out = ctx.out();
    const auto& ir = ctx.ir();

    switch (in.op) {
        case OpCode::BufLoad:
        case OpCode::BufLoadStreaming: {
            const U32 sz = IRTypeSize(in.type);
            const auto [baseIdx, byteOff] = analysis.splitAddrOffset(in.args[0], sz);
            if (sz == 1) {
                out << "    add.u64 %td1, %buf" << in.paramIndex << ", " << ctx.reg(baseIdx) << ";\n";
            } else {
                out << "    shl.b64 %td0, " << ctx.reg(baseIdx) << ", " << std::countr_zero(sz) << ";\n";
                out << "    add.u64 %td1, %buf" << in.paramIndex << ", %td0;\n";
            }
            const std::string m = Analysis::MemOperand("%td1", byteOff);
            const char* cache = (in.op == OpCode::BufLoadStreaming) ? ".cs" : "";
            if (in.type == IRType::U32x4) {
                out << "    ld.global" << cache << ".v4.u32 {"
                    << "%v" << in.id << "_0, %v" << in.id << "_1, %v" << in.id << "_2, %v" << in.id << "_3"
                    << "}, " << m << ";\n";
            } else if (in.type == IRType::F32x4) {
                out << "    ld.global" << cache << ".v4.f32 {"
                    << "%v" << in.id << "_0, %v" << in.id << "_1, %v" << in.id << "_2, %v" << in.id << "_3"
                    << "}, " << m << ";\n";
            } else if (in.type == IRType::F16x2) {
                out << "    ld.global" << cache << ".v2.b16 {%th0, %th1}, " << m << ";\n";
                out << "    mov.b32 " << ctx.reg(in.id) << ", {%th0, %th1};\n";
            } else if (in.type == IRType::F32x2) {
                out << "    ld.global" << cache << ".v2.f32 {"
                    << "%v" << in.id << "_0, %v" << in.id << "_1}, " << m << ";\n";
            } else if (in.type == IRType::U32x2) {
                out << "    ld.global" << cache << ".v2.u32 {"
                    << "%v" << in.id << "_0, %v" << in.id << "_1}, " << m << ";\n";
            } else {
                out << "    ld.global" << cache << ctx.memSuffix(in.type)
                    << " " << ctx.reg(in.id) << ", " << m << ";\n";
            }
            return true;
        }

        case OpCode::BufStore: {
            const IRType vt = ir.typeOf(in.args[1]);
            const U32 sz = IRTypeSize(vt);
            const auto [baseIdx, byteOff] = analysis.splitAddrOffset(in.args[0], sz);
            if (sz == 1) {
                out << "    add.u64 %td1, %buf" << in.paramIndex << ", " << ctx.reg(baseIdx) << ";\n";
            } else {
                out << "    shl.b64 %td0, " << ctx.reg(baseIdx) << ", " << std::countr_zero(sz) << ";\n";
                out << "    add.u64 %td1, %buf" << in.paramIndex << ", %td0;\n";
            }
            const std::string m = Analysis::MemOperand("%td1", byteOff);
            if (vt == IRType::F32x4) {
                out << "    st.global.v4.f32 " << m << ", {"
                    << "%v" << in.args[1] << "_0, %v" << in.args[1] << "_1, %v" << in.args[1] << "_2, %v" << in.args[1] << "_3"
                    << "};\n";
            } else if (vt == IRType::U32x4) {
                out << "    st.global.v4.u32 " << m << ", {"
                    << "%v" << in.args[1] << "_0, %v" << in.args[1] << "_1, %v" << in.args[1] << "_2, %v" << in.args[1] << "_3"
                    << "};\n";
            } else if (vt == IRType::F16x2) {
                out << "    mov.b32 {%th0, %th1}, " << ctx.reg(in.args[1]) << ";\n";
                out << "    st.global.v2.b16 " << m << ", {%th0, %th1};\n";
            } else if (vt == IRType::F32x2) {
                out << "    st.global.v2.f32 " << m << ", {%v" << in.args[1] << "_0, %v" << in.args[1] << "_1};\n";
            } else if (vt == IRType::U32x2) {
                out << "    st.global.v2.u32 " << m << ", {%v" << in.args[1] << "_0, %v" << in.args[1] << "_1};\n";
            } else {
                out << "    st.global" << ctx.memSuffix(vt) << " " << m << ", " << ctx.reg(in.args[1]) << ";\n";
            }
            return true;
        }

        case OpCode::BufAtomicAdd: {
            const U32 sz = IRTypeSize(in.type);
            out << "    shl.b64 %td0, " << ctx.reg(in.args[0]) << ", " << std::countr_zero(sz) << ";\n";
            out << "    add.u64 %td1, %buf" << in.paramIndex << ", %td0;\n";
            const std::string sfx = (in.type == IRType::I64) ? ".u64" : ctx.arithSuffix(in.type);
            out << "    atom.global.add" << sfx << " " << ctx.reg(in.id)
                << ", [%td1], " << ctx.reg(in.args[1]) << ";\n";
            return true;
        }

        case OpCode::PtrLoad: {
            const U32 sz = IRTypeSize(in.type);
            if (sz == 1) {
                out << "    add.u64 %td1, " << ctx.reg(in.args[0]) << ", " << ctx.reg(in.args[1]) << ";\n";
            } else {
                out << "    shl.b64 %td0, " << ctx.reg(in.args[1]) << ", " << std::countr_zero(sz) << ";\n";
                out << "    add.u64 %td1, " << ctx.reg(in.args[0]) << ", %td0;\n";
            }
            if (in.type == IRType::F16x2) {
                out << "    ld.global.v2.b16 {%th0, %th1}, [%td1];\n";
                out << "    mov.b32 " << ctx.reg(in.id) << ", {%th0, %th1};\n";
            } else if (in.type == IRType::F32x2) {
                out << "    ld.global.v2.f32 {%v" << in.id << "_0, %v" << in.id << "_1}, [%td1];\n";
            } else {
                out << "    ld.global" << ctx.memSuffix(in.type) << " " << ctx.reg(in.id) << ", [%td1];\n";
            }
            return true;
        }

        case OpCode::PtrStore: {
            const IRType vt = ir.typeOf(in.args[2]);
            const U32 sz = IRTypeSize(vt);
            if (sz == 1) {
                out << "    add.u64 %td1, " << ctx.reg(in.args[0]) << ", " << ctx.reg(in.args[1]) << ";\n";
            } else {
                out << "    shl.b64 %td0, " << ctx.reg(in.args[1]) << ", " << std::countr_zero(sz) << ";\n";
                out << "    add.u64 %td1, " << ctx.reg(in.args[0]) << ", %td0;\n";
            }
            if (vt == IRType::F16x2) {
                out << "    mov.b32 {%th0, %th1}, " << ctx.reg(in.args[2]) << ";\n";
                out << "    st.global.v2.b16 [%td1], {%th0, %th1};\n";
            } else if (vt == IRType::F32x2) {
                out << "    st.global.v2.f32 [%td1], {%v" << in.args[2] << "_0, %v" << in.args[2] << "_1};\n";
            } else {
                out << "    st.global" << ctx.memSuffix(vt) << " [%td1], " << ctx.reg(in.args[2]) << ";\n";
            }
            return true;
        }

        case OpCode::SharedLoad: {
            const U32 sz = IRTypeSize(in.type);
            const auto [baseIdx, byteOff] = analysis.splitAddrOffset(in.args[0], sz);
            out << "    mov.u32 %tu0, smem_" << in.paramIndex << ";\n";
            std::string idx32 = ctx.reg(baseIdx);
            if (IRTypeSize(ir.typeOf(baseIdx)) == 8) {
                out << "    cvt.u32.u64 %tu1, " << idx32 << ";\n";
                idx32 = "%tu1";
            }
            if (sz == 1) {
                out << "    add.u32 %tu2, %tu0, " << idx32 << ";\n";
            } else {
                out << "    shl.b32 %tu1, " << idx32 << ", " << std::countr_zero(sz) << ";\n";
                out << "    add.u32 %tu2, %tu0, %tu1;\n";
            }
            out << "    ld.shared" << ctx.memSuffix(in.type) << " " << ctx.reg(in.id)
                << ", " << Analysis::MemOperand("%tu2", byteOff) << ";\n";
            return true;
        }

        case OpCode::SharedStore: {
            const IRType vt = ir.typeOf(in.args[1]);
            const U32 sz = IRTypeSize(vt);
            const auto [baseIdx, byteOff] = analysis.splitAddrOffset(in.args[0], sz);
            out << "    mov.u32 %tu0, smem_" << in.paramIndex << ";\n";
            std::string idx32 = ctx.reg(baseIdx);
            if (IRTypeSize(ir.typeOf(baseIdx)) == 8) {
                out << "    cvt.u32.u64 %tu1, " << idx32 << ";\n";
                idx32 = "%tu1";
            }
            if (sz == 1) {
                out << "    add.u32 %tu2, %tu0, " << idx32 << ";\n";
            } else {
                out << "    shl.b32 %tu1, " << idx32 << ", " << std::countr_zero(sz) << ";\n";
                out << "    add.u32 %tu2, %tu0, %tu1;\n";
            }
            out << "    st.shared" << ctx.memSuffix(vt) << " "
                << Analysis::MemOperand("%tu2", byteOff) << ", " << ctx.reg(in.args[1]) << ";\n";
            return true;
        }

        case OpCode::LocalLoad:
            if (in.type == IRType::U32x4 || in.type == IRType::F32x4) {
                const char* sfx = (in.type == IRType::F32x4) ? ".f32" : ".u32";
                for (int l = 0; l < 4; ++l) {
                    out << "    mov" << sfx << " %v" << in.id << "_" << l
                        << ", %lv" << in.paramIndex << "_" << l << ";\n";
                }
            } else {
                out << "    mov" << ctx.regType(in.type) << " " << ctx.reg(in.id)
                    << ", %lv" << in.paramIndex << ";\n";
            }
            return true;

        case OpCode::LocalStore: {
            const IRType vt = ir.localVars[in.paramIndex].type;
            if (vt == IRType::U32x4 || vt == IRType::F32x4) {
                const char* sfx = (vt == IRType::F32x4) ? ".f32" : ".u32";
                for (int l = 0; l < 4; ++l) {
                    out << "    mov" << sfx << " %lv" << in.paramIndex << "_" << l
                        << ", %v" << in.args[0] << "_" << l << ";\n";
                }
            } else {
                out << "    mov" << ctx.regType(vt) << " %lv" << in.paramIndex
                    << ", " << ctx.reg(in.args[0]) << ";\n";
            }
            return true;
        }

        default:
            return false;
    }
}

}  // namespace Jetstream::detail::samurai::Ptx
