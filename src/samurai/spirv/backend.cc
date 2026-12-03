#include "samurai/spirv/backend.hh"

#include <bit>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "jetstream/logger.hh"
#include "jetstream/macros.hh"

namespace Jetstream::detail::samurai::Spirv {

namespace {

namespace spv {
constexpr U32 MagicNumber = 0x07230203u;
constexpr U32 Version15   = 0x00010500u;

constexpr U16 OpExtension = 10;
constexpr U16 OpExtInstImport = 11;
constexpr U16 OpExtInst = 12;
constexpr U16 OpMemoryModel = 14;
constexpr U16 OpEntryPoint = 15;
constexpr U16 OpExecutionMode = 16;
constexpr U16 OpCapability = 17;
constexpr U16 OpTypeVoid = 19;
constexpr U16 OpTypeBool = 20;
constexpr U16 OpTypeInt = 21;
constexpr U16 OpTypeFloat = 22;
constexpr U16 OpTypeVector = 23;
constexpr U16 OpTypeArray = 28;
constexpr U16 OpTypeRuntimeArray = 29;
constexpr U16 OpTypeStruct = 30;
constexpr U16 OpTypePointer = 32;
constexpr U16 OpTypeFunction = 33;
constexpr U16 OpConstantTrue = 41;
constexpr U16 OpConstantFalse = 42;
constexpr U16 OpConstant = 43;
constexpr U16 OpFunction = 54;
constexpr U16 OpFunctionEnd = 56;
constexpr U16 OpVariable = 59;
constexpr U16 OpLoad = 61;
constexpr U16 OpStore = 62;
constexpr U16 OpAccessChain = 65;
constexpr U16 OpDecorate = 71;
constexpr U16 OpMemberDecorate = 72;
constexpr U16 OpCompositeConstruct = 80;
constexpr U16 OpCompositeExtract = 81;
constexpr U16 OpConvertFToU = 109;
constexpr U16 OpConvertFToS = 110;
constexpr U16 OpConvertSToF = 111;
constexpr U16 OpConvertUToF = 112;
constexpr U16 OpUConvert = 113;
constexpr U16 OpSConvert = 114;
constexpr U16 OpFConvert = 115;
constexpr U16 OpConvertUToPtr = 120;
constexpr U16 OpBitcast = 124;
constexpr U16 OpSNegate = 126;
constexpr U16 OpFNegate = 127;
constexpr U16 OpIAdd = 128;
constexpr U16 OpFAdd = 129;
constexpr U16 OpISub = 130;
constexpr U16 OpFSub = 131;
constexpr U16 OpIMul = 132;
constexpr U16 OpFMul = 133;
constexpr U16 OpUDiv = 134;
constexpr U16 OpSDiv = 135;
constexpr U16 OpFDiv = 136;
constexpr U16 OpUMod = 137;
constexpr U16 OpSRem = 138;
constexpr U16 OpSelect = 169;
constexpr U16 OpLogicalOr = 166;
constexpr U16 OpLogicalAnd = 167;
constexpr U16 OpLogicalNot = 168;
constexpr U16 OpIsNan = 156;
constexpr U16 OpIsInf = 157;
constexpr U16 OpIEqual = 170;
constexpr U16 OpINotEqual = 171;
constexpr U16 OpUGreaterThan = 172;
constexpr U16 OpSGreaterThan = 173;
constexpr U16 OpUGreaterThanEqual = 174;
constexpr U16 OpSGreaterThanEqual = 175;
constexpr U16 OpULessThan = 176;
constexpr U16 OpSLessThan = 177;
constexpr U16 OpULessThanEqual = 178;
constexpr U16 OpSLessThanEqual = 179;
constexpr U16 OpFOrdEqual = 180;
constexpr U16 OpFOrdNotEqual = 182;
constexpr U16 OpFUnordNotEqual = 183;
constexpr U16 OpFOrdLessThan = 184;
constexpr U16 OpFOrdGreaterThan = 186;
constexpr U16 OpFOrdLessThanEqual = 188;
constexpr U16 OpFOrdGreaterThanEqual = 190;
constexpr U16 OpShiftRightLogical = 194;
constexpr U16 OpShiftRightArithmetic = 195;
constexpr U16 OpShiftLeftLogical = 196;
constexpr U16 OpBitwiseOr = 197;
constexpr U16 OpBitwiseXor = 198;
constexpr U16 OpBitwiseAnd = 199;
constexpr U16 OpBitCount = 205;
constexpr U16 OpControlBarrier = 224;
constexpr U16 OpAtomicIAdd = 234;
constexpr U16 OpLoopMerge = 246;
constexpr U16 OpSelectionMerge = 247;
constexpr U16 OpLabel = 248;
constexpr U16 OpBranch = 249;
constexpr U16 OpBranchConditional = 250;
constexpr U16 OpReturn = 253;
constexpr U16 OpGroupNonUniformBallot = 339;
constexpr U16 OpGroupNonUniformShuffle = 345;

constexpr U32 CapShader = 1;
constexpr U32 CapFloat64 = 10;
constexpr U32 CapInt64 = 11;
constexpr U32 CapInt16 = 22;
constexpr U32 CapInt8 = 39;
constexpr U32 CapGroupNonUniform = 61;
constexpr U32 CapGroupNonUniformBallot = 64;
constexpr U32 CapGroupNonUniformShuffle = 65;
constexpr U32 CapStorageBuffer16BitAccess = 4433;
constexpr U32 CapStorageBuffer8BitAccess = 4448;
constexpr U32 CapPhysicalStorageBufferAddresses = 5347;

constexpr U32 AddrLogical = 0;
constexpr U32 AddrPhysicalStorageBuffer64 = 5348;
constexpr U32 MemGLSL450 = 1;

constexpr U32 ExecModelGLCompute = 5;
constexpr U32 ExecModeLocalSize = 17;

constexpr U32 SCInput = 1;
constexpr U32 SCWorkgroup = 4;
constexpr U32 SCFunction = 7;
constexpr U32 SCPushConstant = 9;
constexpr U32 SCStorageBuffer = 12;
constexpr U32 SCPhysicalStorageBuffer = 5349;

constexpr U32 DecBlock = 2;
constexpr U32 DecArrayStride = 6;
constexpr U32 DecBuiltIn = 11;
constexpr U32 DecBinding = 33;
constexpr U32 DecDescriptorSet = 34;
constexpr U32 DecOffset = 35;

constexpr U32 BIWorkgroupId = 26;
constexpr U32 BILocalInvocationId = 27;
constexpr U32 BIGlobalInvocationId = 28;

constexpr U32 GLSL_RoundEven = 2;
constexpr U32 GLSL_FAbs = 4;
constexpr U32 GLSL_SAbs = 5;
constexpr U32 GLSL_Sin  = 13;
constexpr U32 GLSL_Cos  = 14;
constexpr U32 GLSL_Tanh = 21;
constexpr U32 GLSL_Sqrt = 31;
constexpr U32 GLSL_FMin = 37;
constexpr U32 GLSL_UMin = 38;
constexpr U32 GLSL_SMin = 39;
constexpr U32 GLSL_FMax = 40;
constexpr U32 GLSL_UMax = 41;
constexpr U32 GLSL_SMax = 42;

constexpr U32 MemAligned = 0x2;

constexpr U32 ScopeDevice = 1;
constexpr U32 ScopeWorkgroup = 2;
constexpr U32 ScopeSubgroup = 3;
constexpr U32 SemAcquireReleaseWorkgroup = 0x108;
constexpr U32 SemNone = 0;
}  // namespace spv

class SpirvEmitter {
 public:
    Result emit(const KernelIR& ir, std::vector<U32>& mod) {
        kernelIr = &ir;
        nextId = 1;
        caps.clear();
        exts.clear();
        decs.clear();
        types.clear();
        globals.clear();
        fnBody.clear();
        typeIds.clear();
        ptrTypeIds.clear();
        constU32.clear();
        constI32.clear();
        constU64.clear();
        constF32.clear();
        valId.clear();
        u64AddArgs.clear();
        bufVarIds.clear();
        sharedVarIds.clear();
        localVarIds.clear();
        interfaceIds.clear();
        builtinVars.clear();
        pushConstVar = 0;

        pushOp(caps, spv::OpCapability, {spv::CapShader});
        if (ir.usesInt64 || ir.usesPtrMemory) pushOp(caps, spv::OpCapability, {spv::CapInt64});
        if (ir.usesFloat64) pushOp(caps, spv::OpCapability, {spv::CapFloat64});
        bool usesBuf8 = false;
        bool usesBuf16 = false;
        for (const auto& bp : ir.bufParams) {
            if (bp.elemType == IRType::I8 || bp.elemType == IRType::U8) usesBuf8 = true;
            if (bp.elemType == IRType::I16 || bp.elemType == IRType::U16) usesBuf16 = true;
        }
        if (ir.usesInt8) {
            pushOp(caps, spv::OpCapability, {spv::CapInt8});
        }
        if (usesBuf8) {
            pushOp(caps, spv::OpCapability, {spv::CapStorageBuffer8BitAccess});
            pushOpStr(exts, spv::OpExtension, "SPV_KHR_8bit_storage");
        }
        if (ir.usesInt16) {
            pushOp(caps, spv::OpCapability, {spv::CapInt16});
        }
        if (usesBuf16) {
            pushOp(caps, spv::OpCapability, {spv::CapStorageBuffer16BitAccess});
            pushOpStr(exts, spv::OpExtension, "SPV_KHR_16bit_storage");
        }
        if (ir.usesPtrMemory) {
            pushOp(caps, spv::OpCapability, {spv::CapPhysicalStorageBufferAddresses});
            pushOpStr(exts, spv::OpExtension, "SPV_KHR_physical_storage_buffer");
        }
        if (ir.usesShfl || ir.usesBallot) {
            pushOp(caps, spv::OpCapability, {spv::CapGroupNonUniform});
            if (ir.usesBallot) pushOp(caps, spv::OpCapability, {spv::CapGroupNonUniformBallot});
            if (ir.usesShfl)   pushOp(caps, spv::OpCapability, {spv::CapGroupNonUniformShuffle});
        }

        glslExt = allocId();
        const U32 mainFnId = allocId();

        tVoid = allocId();
        pushOp(types, spv::OpTypeVoid, {tVoid});
        tBool = allocId();
        pushOp(types, spv::OpTypeBool, {tBool});
        tFnVoid = allocId();
        pushOp(types, spv::OpTypeFunction, {tFnVoid, tVoid});

        tUvec3 = allocId();
        pushOp(types, spv::OpTypeVector, {tUvec3, getType(IRType::U32), 3});
        auto declBuiltin = [&](const U32 bi) -> U32 {
            const U32 pt = getPtrType(spv::SCInput, tUvec3);
            const U32 var = allocId();
            pushOp(globals, spv::OpVariable, {pt, var, spv::SCInput});
            pushOp(decs, spv::OpDecorate, {var, spv::DecBuiltIn, bi});
            interfaceIds.push_back(var);
            return var;
        };
        builtinVars[spv::BIGlobalInvocationId] = declBuiltin(spv::BIGlobalInvocationId);
        builtinVars[spv::BILocalInvocationId]  = declBuiltin(spv::BILocalInvocationId);
        builtinVars[spv::BIWorkgroupId]        = declBuiltin(spv::BIWorkgroupId);

        for (const auto& bp : ir.bufParams) {
            const U32 elemT = getType(bp.elemType);
            const U32 rArr = allocId();
            pushOp(types, spv::OpTypeRuntimeArray, {rArr, elemT});
            pushOp(decs, spv::OpDecorate, {rArr, spv::DecArrayStride, IRTypeSize(bp.elemType)});

            const U32 st = allocId();
            pushOp(types, spv::OpTypeStruct, {st, rArr});
            pushOp(decs, spv::OpDecorate, {st, spv::DecBlock});
            pushOp(decs, spv::OpMemberDecorate, {st, 0, spv::DecOffset, 0});

            const U32 ptrSt = getPtrType(spv::SCStorageBuffer, st);
            const U32 var = allocId();
            pushOp(globals, spv::OpVariable, {ptrSt, var, spv::SCStorageBuffer});
            pushOp(decs, spv::OpDecorate, {var, spv::DecDescriptorSet, 0});
            pushOp(decs, spv::OpDecorate, {var, spv::DecBinding, bp.binding});
            bufVarIds.push_back(var);
            interfaceIds.push_back(var);
        }

        if (!ir.scalarParams.empty()) {
            const U32 st = allocId();
            std::vector<U32> ops = {st};
            for (const auto& sp : ir.scalarParams) {
                ops.push_back(getType(sp.type));
            }
            pushOp(types, spv::OpTypeStruct, ops);
            pushOp(decs, spv::OpDecorate, {st, spv::DecBlock});
            for (U32 i = 0; i < ir.scalarParams.size(); ++i) {
                pushOp(decs, spv::OpMemberDecorate, {st, i, spv::DecOffset, ir.scalarParams[i].pushOffset});
            }
            const U32 ptrSt = getPtrType(spv::SCPushConstant, st);
            pushConstVar = allocId();
            pushOp(globals, spv::OpVariable, {ptrSt, pushConstVar, spv::SCPushConstant});
            interfaceIds.push_back(pushConstVar);
        }

        for (const auto& sv : ir.sharedVars) {
            const U32 elemT = getType(sv.elemType);
            const U32 lenC = getConstU32(static_cast<U32>(sv.count == 0 ? 1 : sv.count));
            const U32 arrT = allocId();
            pushOp(types, spv::OpTypeArray, {arrT, elemT, lenC});
            const U32 ptrArr = getPtrType(spv::SCWorkgroup, arrT);
            const U32 var = allocId();
            pushOp(globals, spv::OpVariable, {ptrArr, var, spv::SCWorkgroup});
            sharedVarIds.push_back(var);
            interfaceIds.push_back(var);
        }

        pushOp(fnBody, spv::OpFunction, {tVoid, mainFnId, 0, tFnVoid});
        const U32 entryLbl = allocId();
        pushOp(fnBody, spv::OpLabel, {entryLbl});

        for (const auto& lv : ir.localVars) {
            const U32 ptrT = getPtrType(spv::SCFunction, getType(lv.type));
            const U32 var = allocId();
            pushOp(fnBody, spv::OpVariable, {ptrT, var, spv::SCFunction});
            localVarIds.push_back(var);
        }

        JST_CHECK(emitBlock(ir.body));
        pushOp(fnBody, spv::OpReturn, {});
        pushOp(fnBody, spv::OpFunctionEnd, {});

        mod.clear();
        mod.push_back(spv::MagicNumber);
        mod.push_back(spv::Version15);
        mod.push_back(0);
        mod.push_back(nextId);
        mod.push_back(0);

        append(mod, caps);
        append(mod, exts);
        pushOpStr(mod, spv::OpExtInstImport, "GLSL.std.450", glslExt);
        pushOp(mod, spv::OpMemoryModel,
               {ir.usesPtrMemory ? spv::AddrPhysicalStorageBuffer64 : spv::AddrLogical, spv::MemGLSL450});

        {
            std::vector<U32> ep = {spv::ExecModelGLCompute, mainFnId};
            appendStringWords(ep, ir.name);
            for (const U32 id : interfaceIds) ep.push_back(id);
            pushOp(mod, spv::OpEntryPoint, ep);
        }
        pushOp(mod, spv::OpExecutionMode, {mainFnId, spv::ExecModeLocalSize, ir.wgX, ir.wgY, ir.wgZ});

        append(mod, decs);
        append(mod, types);
        append(mod, globals);
        append(mod, fnBody);

        return Result::SUCCESS;
    }

 private:
    const KernelIR* kernelIr = nullptr;
    U32 nextId = 1;
    U32 glslExt = 0;
    U32 tVoid = 0;
    U32 tBool = 0;
    U32 tFnVoid = 0;
    U32 tUvec3 = 0;
    U32 pushConstVar = 0;

    std::vector<U32> caps, exts, decs, types, globals, fnBody;
    std::unordered_map<U8, U32> typeIds;
    std::unordered_map<U64, U32> ptrTypeIds;
    std::unordered_map<U32, U32> constU32;
    std::unordered_map<I32, U32> constI32;
    std::unordered_map<U64, U32> constU64;
    std::unordered_map<U32, U32> constF32;
    std::unordered_map<ValueId, U32> valId;
    std::unordered_map<ValueId, std::pair<ValueId, ValueId>> u64AddArgs;
    std::unordered_map<U32, U32> builtinVars;
    std::vector<U32> bufVarIds, sharedVarIds, localVarIds, interfaceIds;

    U32 allocId() { return nextId++; }

    U32 emitIndexU32(const ValueId v) {
        std::unordered_map<ValueId, U32> memo;
        return emitIndexU32Impl(v, memo);
    }

    U32 emitIndexU32Impl(const ValueId v, std::unordered_map<ValueId, U32>& memo) {
        if (const auto mit = memo.find(v); mit != memo.end()) {
            return mit->second;
        }
        U32 out = 0;
        if (kernelIr->typeOf(v) == IRType::U32) {
            out = val(v);
        } else if (const auto it = u64AddArgs.find(v); it != u64AddArgs.end()) {
            const U32 a32 = emitIndexU32Impl(it->second.first, memo);
            const U32 b32 = emitIndexU32Impl(it->second.second, memo);
            out = emitOp(spv::OpIAdd, getType(IRType::U32), {a32, b32});
        } else {
            out = emitOp(spv::OpUConvert, getType(IRType::U32), {val(v)});
        }
        memo[v] = out;
        return out;
    }

    static void append(std::vector<U32>& dst, const std::vector<U32>& src) {
        dst.insert(dst.end(), src.begin(), src.end());
    }

    static void pushOp(std::vector<U32>& dst, const U16 op, const std::vector<U32>& ops) {
        const U32 wc = static_cast<U32>(ops.size() + 1);
        dst.push_back((wc << 16) | op);
        for (const U32 w : ops) dst.push_back(w);
    }

    static void appendStringWords(std::vector<U32>& dst, const std::string& s) {
        const std::size_t len = s.size() + 1;
        const std::size_t words = (len + 3) / 4;
        for (std::size_t w = 0; w < words; ++w) {
            U32 v = 0;
            for (std::size_t b = 0; b < 4; ++b) {
                const std::size_t idx = w * 4 + b;
                if (idx < s.size()) {
                    v |= static_cast<U32>(static_cast<U8>(s[idx])) << (b * 8);
                }
            }
            dst.push_back(v);
        }
    }

    static void pushOpStr(std::vector<U32>& dst, const U16 op, const std::string& s, const U32 prefixId = 0) {
        std::vector<U32> ops;
        if (prefixId != 0) ops.push_back(prefixId);
        appendStringWords(ops, s);
        pushOp(dst, op, ops);
    }

    U32 getType(const IRType t) {
        if (t == IRType::Void) return tVoid;
        if (t == IRType::Bool) return tBool;
        const auto it = typeIds.find(static_cast<U8>(t));
        if (it != typeIds.end()) return it->second;

        const U32 id = allocId();
        typeIds[static_cast<U8>(t)] = id;
        switch (t) {
            case IRType::I8:    pushOp(types, spv::OpTypeInt, {id, 8, 1}); break;
            case IRType::U8:    pushOp(types, spv::OpTypeInt, {id, 8, 0}); break;
            case IRType::I16:   pushOp(types, spv::OpTypeInt, {id, 16, 1}); break;
            case IRType::U16:   pushOp(types, spv::OpTypeInt, {id, 16, 0}); break;
            case IRType::I32:   pushOp(types, spv::OpTypeInt, {id, 32, 1}); break;
            case IRType::U32:   pushOp(types, spv::OpTypeInt, {id, 32, 0}); break;
            case IRType::I64:   pushOp(types, spv::OpTypeInt, {id, 64, 1}); break;
            case IRType::U64:   pushOp(types, spv::OpTypeInt, {id, 64, 0}); break;
            case IRType::F32:   pushOp(types, spv::OpTypeFloat, {id, 32}); break;
            case IRType::F64:   pushOp(types, spv::OpTypeFloat, {id, 64}); break;
            case IRType::U32x2: pushOp(types, spv::OpTypeVector, {id, getType(IRType::U32), 2}); break;
            case IRType::U32x4: pushOp(types, spv::OpTypeVector, {id, getType(IRType::U32), 4}); break;
            case IRType::F32x2: pushOp(types, spv::OpTypeVector, {id, getType(IRType::F32), 2}); break;
            case IRType::F32x4: pushOp(types, spv::OpTypeVector, {id, getType(IRType::F32), 4}); break;
            default: break;
        }
        return id;
    }

    U32 getPtrType(const U32 sc, const U32 pointeeType) {
        const U64 key = (static_cast<U64>(sc) << 32) | pointeeType;
        if (const auto it = ptrTypeIds.find(key); it != ptrTypeIds.end()) return it->second;
        const U32 id = allocId();
        pushOp(types, spv::OpTypePointer, {id, sc, pointeeType});
        ptrTypeIds[key] = id;
        return id;
    }

    U32 getConstU32(const U32 v) {
        if (const auto it = constU32.find(v); it != constU32.end()) return it->second;
        const U32 id = allocId();
        pushOp(types, spv::OpConstant, {getType(IRType::U32), id, v});
        constU32[v] = id;
        return id;
    }

    U32 getConstI32(const I32 v) {
        if (const auto it = constI32.find(v); it != constI32.end()) return it->second;
        const U32 id = allocId();
        pushOp(types, spv::OpConstant, {getType(IRType::I32), id, static_cast<U32>(v)});
        constI32[v] = id;
        return id;
    }

    U32 getConstU64(const U64 v) {
        if (const auto it = constU64.find(v); it != constU64.end()) return it->second;
        const U32 id = allocId();
        pushOp(types, spv::OpConstant, {getType(IRType::U64), id,
                                         static_cast<U32>(v & 0xFFFFFFFFu),
                                         static_cast<U32>(v >> 32)});
        constU64[v] = id;
        return id;
    }

    U32 getConstF32(const F32 f) {
        const U32 bits = std::bit_cast<U32>(f);
        if (const auto it = constF32.find(bits); it != constF32.end()) return it->second;
        const U32 id = allocId();
        pushOp(types, spv::OpConstant, {getType(IRType::F32), id, bits});
        constF32[bits] = id;
        return id;
    }

    U32 val(const ValueId id) const { return valId.at(id); }

    U32 emitOp(const U16 op, const U32 resType, const std::vector<U32>& args) {
        const U32 id = allocId();
        std::vector<U32> ops = {resType, id};
        ops.insert(ops.end(), args.begin(), args.end());
        pushOp(fnBody, op, ops);
        return id;
    }

    Result emitBlock(const Block& blk) {
        for (const auto& stmt : blk) {
            switch (stmt.kind) {
                case Stmt::Kind::Inst:
                    JST_CHECK(emitInst(stmt.inst));
                    break;
                case Stmt::Kind::If: {
                    const U32 thenLbl  = allocId();
                    const U32 mergeLbl = allocId();
                    if (stmt.elseBlock.empty()) {
                        pushOp(fnBody, spv::OpSelectionMerge, {mergeLbl, 0});
                        pushOp(fnBody, spv::OpBranchConditional, {val(stmt.cond), thenLbl, mergeLbl});
                        pushOp(fnBody, spv::OpLabel, {thenLbl});
                        JST_CHECK(emitBlock(stmt.thenBlock));
                        pushOp(fnBody, spv::OpBranch, {mergeLbl});
                        pushOp(fnBody, spv::OpLabel, {mergeLbl});
                    } else {
                        const U32 elseLbl = allocId();
                        pushOp(fnBody, spv::OpSelectionMerge, {mergeLbl, 0});
                        pushOp(fnBody, spv::OpBranchConditional, {val(stmt.cond), thenLbl, elseLbl});
                        pushOp(fnBody, spv::OpLabel, {thenLbl});
                        JST_CHECK(emitBlock(stmt.thenBlock));
                        pushOp(fnBody, spv::OpBranch, {mergeLbl});
                        pushOp(fnBody, spv::OpLabel, {elseLbl});
                        JST_CHECK(emitBlock(stmt.elseBlock));
                        pushOp(fnBody, spv::OpBranch, {mergeLbl});
                        pushOp(fnBody, spv::OpLabel, {mergeLbl});
                    }
                    break;
                }
                case Stmt::Kind::While: {
                    const U32 hdrLbl   = allocId();
                    const U32 bodyLbl  = allocId();
                    const U32 contLbl  = allocId();
                    const U32 mergeLbl = allocId();
                    pushOp(fnBody, spv::OpBranch, {hdrLbl});
                    pushOp(fnBody, spv::OpLabel, {hdrLbl});
                    JST_CHECK(emitBlock(stmt.condBlock));
                    pushOp(fnBody, spv::OpLoopMerge, {mergeLbl, contLbl, 0});
                    pushOp(fnBody, spv::OpBranchConditional, {val(stmt.whileCond), bodyLbl, mergeLbl});
                    pushOp(fnBody, spv::OpLabel, {bodyLbl});
                    JST_CHECK(emitBlock(stmt.bodyBlock));
                    pushOp(fnBody, spv::OpBranch, {contLbl});
                    pushOp(fnBody, spv::OpLabel, {contLbl});
                    pushOp(fnBody, spv::OpBranch, {hdrLbl});
                    pushOp(fnBody, spv::OpLabel, {mergeLbl});
                    break;
                }
                case Stmt::Kind::Return:
                    pushOp(fnBody, spv::OpReturn, {});
                    break;
            }
        }

        return Result::SUCCESS;
    }

    Result emitInst(const Inst& in) {
        U32 res = 0;
        switch (in.op) {
            case OpCode::ConstInt: {
                if (in.type == IRType::U32) res = getConstU32(static_cast<U32>(in.immU64));
                else if (in.type == IRType::I32) res = getConstI32(static_cast<I32>(in.immU64));
                else if (in.type == IRType::U64) res = getConstU64(in.immU64);
                else if (in.type == IRType::I64) {
                    res = allocId();
                    pushOp(types, spv::OpConstant, {getType(IRType::I64), res,
                                                     static_cast<U32>(in.immU64 & 0xFFFFFFFFu),
                                                     static_cast<U32>(in.immU64 >> 32)});
                } else {
                    res = allocId();
                    pushOp(types, spv::OpConstant, {getType(in.type), res, static_cast<U32>(in.immU64)});
                }
                break;
            }
            case OpCode::ConstFloat: {
                if (in.type == IRType::F32) res = getConstF32(static_cast<F32>(in.immF64));
                else {
                    const U64 bits = std::bit_cast<U64>(in.immF64);
                    res = allocId();
                    pushOp(types, spv::OpConstant, {getType(IRType::F64), res,
                                                     static_cast<U32>(bits & 0xFFFFFFFFu),
                                                     static_cast<U32>(bits >> 32)});
                }
                break;
            }
            case OpCode::ConstBool: {
                res = allocId();
                pushOp(types, in.immU64 ? spv::OpConstantTrue : spv::OpConstantFalse, {tBool, res});
                break;
            }
            case OpCode::BuiltIn: {
                if (in.builtIn == BuiltInKind::WdimX) { res = getConstU64(kernelIr->wgX); break; }
                if (in.builtIn == BuiltInKind::WdimY) { res = getConstU64(kernelIr->wgY); break; }
                if (in.builtIn == BuiltInKind::WdimZ) { res = getConstU64(kernelIr->wgZ); break; }
                U32 bi = spv::BIGlobalInvocationId;
                U32 lane = 0;
                switch (in.builtIn) {
                    case BuiltInKind::GidX: bi = spv::BIGlobalInvocationId; lane = 0; break;
                    case BuiltInKind::GidY: bi = spv::BIGlobalInvocationId; lane = 1; break;
                    case BuiltInKind::GidZ: bi = spv::BIGlobalInvocationId; lane = 2; break;
                    case BuiltInKind::LidX: bi = spv::BILocalInvocationId;  lane = 0; break;
                    case BuiltInKind::LidY: bi = spv::BILocalInvocationId;  lane = 1; break;
                    case BuiltInKind::LidZ: bi = spv::BILocalInvocationId;  lane = 2; break;
                    case BuiltInKind::WidX: bi = spv::BIWorkgroupId;        lane = 0; break;
                    case BuiltInKind::WidY: bi = spv::BIWorkgroupId;        lane = 1; break;
                    case BuiltInKind::WidZ: bi = spv::BIWorkgroupId;        lane = 2; break;
                    default: break;
                }
                const U32 vec = emitOp(spv::OpLoad, tUvec3, {builtinVars.at(bi)});
                const U32 u32v = emitOp(spv::OpCompositeExtract, getType(IRType::U32), {vec, lane});
                res = emitOp(spv::OpUConvert, getType(IRType::U64), {u32v});
                break;
            }
            case OpCode::ScalarParam: {
                const U32 ptrT = getPtrType(spv::SCPushConstant, getType(in.type));
                const U32 ptr = emitOp(spv::OpAccessChain, ptrT, {pushConstVar, getConstU32(in.paramIndex)});
                res = emitOp(spv::OpLoad, getType(in.type), {ptr});
                break;
            }
            case OpCode::Add:
                res = emitOp(IsIRFloat(in.type) ? spv::OpFAdd : spv::OpIAdd,
                             getType(in.type), {val(in.args[0]), val(in.args[1])});
                if (in.type == IRType::U64 && in.id != kInvalidValue) {
                    u64AddArgs[in.id] = {in.args[0], in.args[1]};
                }
                break;
            case OpCode::Sub:
                res = emitOp(IsIRFloat(in.type) ? spv::OpFSub : spv::OpISub,
                             getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::Mul:
                res = emitOp(IsIRFloat(in.type) ? spv::OpFMul : spv::OpIMul,
                             getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::Div: {
                const U16 op = IsIRFloat(in.type) ? spv::OpFDiv :
                               (IsIRSigned(in.type) ? spv::OpSDiv : spv::OpUDiv);
                res = emitOp(op, getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            }
            case OpCode::Mod:
                res = emitOp(IsIRSigned(in.type) ? spv::OpSRem : spv::OpUMod,
                             getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::Neg:
                res = emitOp(IsIRFloat(in.type) ? spv::OpFNegate : spv::OpSNegate,
                             getType(in.type), {val(in.args[0])});
                break;
            case OpCode::BitAnd:
                res = emitOp(spv::OpBitwiseAnd, getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::BitOr:
                res = emitOp(spv::OpBitwiseOr, getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::BitXor:
                res = emitOp(spv::OpBitwiseXor, getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::Shl:
                res = emitOp(spv::OpShiftLeftLogical, getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::Shr:
                res = emitOp(IsIRSigned(in.type) ? spv::OpShiftRightArithmetic : spv::OpShiftRightLogical,
                             getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::Popcount:
                res = emitOp(spv::OpBitCount, getType(in.type), {val(in.args[0])});
                break;
            case OpCode::LogNot:
                res = emitOp(spv::OpLogicalNot, tBool, {val(in.args[0])});
                break;
            case OpCode::LogAnd:
                res = emitOp(spv::OpLogicalAnd, tBool, {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::LogOr:
                res = emitOp(spv::OpLogicalOr, tBool, {val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::Eq: case OpCode::Ne: case OpCode::Lt:
            case OpCode::Le: case OpCode::Gt: case OpCode::Ge: {
                const IRType ot = kernelIr->typeOf(in.args[0]);
                U16 op = spv::OpIEqual;
                if (IsIRFloat(ot)) {
                    op = (in.op == OpCode::Eq) ? spv::OpFOrdEqual :
                         (in.op == OpCode::Ne) ? spv::OpFUnordNotEqual :
                         (in.op == OpCode::Lt) ? spv::OpFOrdLessThan :
                         (in.op == OpCode::Le) ? spv::OpFOrdLessThanEqual :
                         (in.op == OpCode::Gt) ? spv::OpFOrdGreaterThan : spv::OpFOrdGreaterThanEqual;
                } else if (IsIRSigned(ot)) {
                    op = (in.op == OpCode::Eq) ? spv::OpIEqual :
                         (in.op == OpCode::Ne) ? spv::OpINotEqual :
                         (in.op == OpCode::Lt) ? spv::OpSLessThan :
                         (in.op == OpCode::Le) ? spv::OpSLessThanEqual :
                         (in.op == OpCode::Gt) ? spv::OpSGreaterThan : spv::OpSGreaterThanEqual;
                } else {
                    op = (in.op == OpCode::Eq) ? spv::OpIEqual :
                         (in.op == OpCode::Ne) ? spv::OpINotEqual :
                         (in.op == OpCode::Lt) ? spv::OpULessThan :
                         (in.op == OpCode::Le) ? spv::OpULessThanEqual :
                         (in.op == OpCode::Gt) ? spv::OpUGreaterThan : spv::OpUGreaterThanEqual;
                }
                res = emitOp(op, tBool, {val(in.args[0]), val(in.args[1])});
                break;
            }
            case OpCode::Select:
                res = emitOp(spv::OpSelect, getType(in.type),
                             {val(in.args[0]), val(in.args[1]), val(in.args[2])});
                break;
            case OpCode::Cast: {
                const IRType src = kernelIr->typeOf(in.args[0]);
                const IRType dst = in.type;
                const U32 v = val(in.args[0]);
                if (src == dst) { res = v; break; }
                const U32 dt = getType(dst);
                if (IsIRFloat(src) && IsIRFloat(dst)) res = emitOp(spv::OpFConvert, dt, {v});
                else if (IsIRSigned(src) && IsIRFloat(dst)) res = emitOp(spv::OpConvertSToF, dt, {v});
                else if (IsIRUnsigned(src) && IsIRFloat(dst)) res = emitOp(spv::OpConvertUToF, dt, {v});
                else if (IsIRFloat(src) && IsIRSigned(dst)) res = emitOp(spv::OpConvertFToS, dt, {v});
                else if (IsIRFloat(src) && IsIRUnsigned(dst)) res = emitOp(spv::OpConvertFToU, dt, {v});
                else if (IRTypeSize(src) == IRTypeSize(dst)) res = emitOp(spv::OpBitcast, dt, {v});
                else if (IsIRSigned(src) && IsIRSigned(dst)) res = emitOp(spv::OpSConvert, dt, {v});
                else if (IsIRUnsigned(src) && IsIRUnsigned(dst)) res = emitOp(spv::OpUConvert, dt, {v});
                else if (IsIRSigned(src) && IsIRUnsigned(dst)) {
                    const IRType sameSigned = (dst == IRType::U8) ? IRType::I8 :
                                              (dst == IRType::U16) ? IRType::I16 :
                                              (dst == IRType::U32) ? IRType::I32 : IRType::I64;
                    const U32 tmp = emitOp(spv::OpSConvert, getType(sameSigned), {v});
                    res = emitOp(spv::OpBitcast, dt, {tmp});
                } else {
                    const IRType sameUnsigned = (dst == IRType::I8) ? IRType::U8 :
                                                (dst == IRType::I16) ? IRType::U16 :
                                                (dst == IRType::I32) ? IRType::U32 : IRType::U64;
                    const U32 tmp = emitOp(spv::OpUConvert, getType(sameUnsigned), {v});
                    res = emitOp(spv::OpBitcast, dt, {tmp});
                }
                break;
            }
            case OpCode::Bitcast:
                res = emitOp(spv::OpBitcast, getType(in.type), {val(in.args[0])});
                break;
            case OpCode::Abs:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, IsIRFloat(in.type) ? spv::GLSL_FAbs : spv::GLSL_SAbs, val(in.args[0])});
                break;
            case OpCode::Sqrt:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, spv::GLSL_Sqrt, val(in.args[0])});
                break;
            case OpCode::Rint:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, spv::GLSL_RoundEven, val(in.args[0])});
                break;
            case OpCode::Max: {
                const bool isFlt = IsIRFloat(in.type) || in.type == IRType::F32x2 || in.type == IRType::F32x4;
                const U32 op = isFlt ? spv::GLSL_FMax :
                               (IsIRSigned(in.type) ? spv::GLSL_SMax : spv::GLSL_UMax);
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, op, val(in.args[0]), val(in.args[1])});
                break;
            }
            case OpCode::Min: {
                const bool isFlt = IsIRFloat(in.type) || in.type == IRType::F32x2 || in.type == IRType::F32x4;
                const U32 op = isFlt ? spv::GLSL_FMin :
                               (IsIRSigned(in.type) ? spv::GLSL_SMin : spv::GLSL_UMin);
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, op, val(in.args[0]), val(in.args[1])});
                break;
            }
            case OpCode::Sin:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, spv::GLSL_Sin, val(in.args[0])});
                break;
            case OpCode::Cos:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, spv::GLSL_Cos, val(in.args[0])});
                break;
            case OpCode::Tanh:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, spv::GLSL_Tanh, val(in.args[0])});
                break;
            case OpCode::IsFinite: {
                const U32 isNan = emitOp(spv::OpIsNan, tBool, {val(in.args[0])});
                const U32 isInf = emitOp(spv::OpIsInf, tBool, {val(in.args[0])});
                const U32 bad = emitOp(spv::OpLogicalOr, tBool, {isNan, isInf});
                res = emitOp(spv::OpLogicalNot, tBool, {bad});
                break;
            }
            case OpCode::Hypot: {
                const U32 t = getType(in.type);
                const U32 aa = emitOp(spv::OpFMul, t, {val(in.args[0]), val(in.args[0])});
                const U32 bb = emitOp(spv::OpFMul, t, {val(in.args[1]), val(in.args[1])});
                const U32 s = emitOp(spv::OpFAdd, t, {aa, bb});
                res = emitOp(spv::OpExtInst, t, {glslExt, spv::GLSL_Sqrt, s});
                break;
            }
            case OpCode::FrexpFrac: {
                const U32 tU = getType(IRType::U32);
                const U32 tF = getType(IRType::F32);
                const U32 u = emitOp(spv::OpBitcast, tU, {val(in.args[0])});
                const U32 mag = emitOp(spv::OpBitwiseAnd, tU, {u, getConstU32(0x7FFFFFFFu)});
                const U32 isZ = emitOp(spv::OpIEqual, tBool, {mag, getConstU32(0)});
                const U32 m = emitOp(spv::OpBitwiseAnd, tU, {u, getConstU32(0x807FFFFFu)});
                const U32 fbits = emitOp(spv::OpBitwiseOr, tU, {m, getConstU32(0x3F000000u)});
                const U32 sel = emitOp(spv::OpSelect, tU, {isZ, getConstU32(0), fbits});
                res = emitOp(spv::OpBitcast, tF, {sel});
                break;
            }
            case OpCode::FrexpExp: {
                const U32 tU = getType(IRType::U32);
                const U32 tI = getType(IRType::I32);
                const U32 u = emitOp(spv::OpBitcast, tU, {val(in.args[0])});
                const U32 mag = emitOp(spv::OpBitwiseAnd, tU, {u, getConstU32(0x7FFFFFFFu)});
                const U32 isZ = emitOp(spv::OpIEqual, tBool, {mag, getConstU32(0)});
                const U32 shr = emitOp(spv::OpShiftRightLogical, tU, {mag, getConstU32(23)});
                const U32 shrI = emitOp(spv::OpBitcast, tI, {shr});
                const U32 exp = emitOp(spv::OpISub, tI, {shrI, getConstI32(126)});
                res = emitOp(spv::OpSelect, tI, {isZ, getConstI32(0), exp});
                break;
            }
            case OpCode::Prmt: {
                const U32 tU = getType(IRType::U32);
                const U32 a = val(in.args[0]);
                const U32 b = val(in.args[1]);
                const U32 sel = val(in.args[2]);
                U32 acc = getConstU32(0);
                for (U32 lane = 0; lane < 4; ++lane) {
                    const U32 nib = emitOp(spv::OpBitwiseAnd, tU,
                                           {emitOp(spv::OpShiftRightLogical, tU, {sel, getConstU32(lane * 4)}),
                                            getConstU32(7)});
                    const U32 fromB = emitOp(spv::OpUGreaterThanEqual, tBool, {nib, getConstU32(4)});
                    const U32 src = emitOp(spv::OpSelect, tU, {fromB, b, a});
                    const U32 bIdx = emitOp(spv::OpBitwiseAnd, tU, {nib, getConstU32(3)});
                    const U32 sh = emitOp(spv::OpShiftLeftLogical, tU, {bIdx, getConstU32(3)});
                    const U32 byteVal = emitOp(spv::OpBitwiseAnd, tU,
                                               {emitOp(spv::OpShiftRightLogical, tU, {src, sh}),
                                                getConstU32(0xFFu)});
                    const U32 placed = emitOp(spv::OpShiftLeftLogical, tU, {byteVal, getConstU32(lane * 8)});
                    acc = emitOp(spv::OpBitwiseOr, tU, {acc, placed});
                }
                res = acc;
                break;
            }
            case OpCode::Dp4a: {
                const U32 tU = getType(IRType::U32);
                const U32 tI = getType(IRType::I32);
                const U32 a = val(in.args[0]);
                const U32 b = val(in.args[1]);
                U32 acc = val(in.args[2]);
                for (U32 lane = 0; lane < 4; ++lane) {
                    const U32 shL = getConstU32((3 - lane) * 8);
                    const U32 shR = getConstU32(24);
                    const U32 aS = emitOp(spv::OpShiftRightArithmetic, tI,
                                          {emitOp(spv::OpBitcast, tI,
                                                  {emitOp(spv::OpShiftLeftLogical, tU, {a, shL})}),
                                           shR});
                    const U32 bS = emitOp(spv::OpShiftRightArithmetic, tI,
                                          {emitOp(spv::OpBitcast, tI,
                                                  {emitOp(spv::OpShiftLeftLogical, tU, {b, shL})}),
                                           shR});
                    const U32 prod = emitOp(spv::OpIMul, tI, {aS, bS});
                    acc = emitOp(spv::OpIAdd, tI, {acc, prod});
                }
                res = acc;
                break;
            }
            case OpCode::Shfl:
                res = emitOp(spv::OpGroupNonUniformShuffle, getType(in.type),
                             {getConstU32(spv::ScopeSubgroup), val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::Ballot: {
                const U32 v4 = emitOp(spv::OpGroupNonUniformBallot, getType(IRType::U32x4),
                                      {getConstU32(spv::ScopeSubgroup), val(in.args[0])});
                res = emitOp(spv::OpCompositeExtract, getType(IRType::U32), {v4, 0});
                break;
            }
            case OpCode::VecMake: {
                std::vector<U32> comps;
                for (const ValueId a : in.args) comps.push_back(val(a));
                res = emitOp(spv::OpCompositeConstruct, getType(in.type), comps);
                break;
            }
            case OpCode::VecExtract:
                res = emitOp(spv::OpCompositeExtract, getType(in.type),
                             {val(in.args[0]), static_cast<U32>(in.immU64)});
                break;
            case OpCode::BufLoad:
            case OpCode::BufLoadStreaming: {
                const U32 elemT = getType(in.type);
                const U32 ptrT = getPtrType(spv::SCStorageBuffer, elemT);
                const U32 idx32 = emitIndexU32(in.args[0]);
                const U32 ptr = emitOp(spv::OpAccessChain, ptrT,
                                       {bufVarIds[in.paramIndex], getConstU32(0), idx32});
                res = emitOp(spv::OpLoad, elemT, {ptr});
                break;
            }
            case OpCode::BufStore: {
                const IRType vt = kernelIr->typeOf(in.args[1]);
                const U32 elemT = getType(vt);
                const U32 ptrT = getPtrType(spv::SCStorageBuffer, elemT);
                const U32 idx32 = emitIndexU32(in.args[0]);
                const U32 ptr = emitOp(spv::OpAccessChain, ptrT,
                                       {bufVarIds[in.paramIndex], getConstU32(0), idx32});
                pushOp(fnBody, spv::OpStore, {ptr, val(in.args[1])});
                return Result::SUCCESS;
            }
            case OpCode::BufAtomicAdd: {
                if (!IsIRInt(in.type) || IRTypeSize(in.type) != 4) {
                    JST_ERROR("[SAMURAI] SPIR-V atomic-add requires a 32-bit integer element type.");
                    return Result::ERROR;
                }
                const U32 elemT = getType(in.type);
                const U32 ptrT = getPtrType(spv::SCStorageBuffer, elemT);
                const U32 idx32 = emitIndexU32(in.args[0]);
                const U32 ptr = emitOp(spv::OpAccessChain, ptrT,
                                       {bufVarIds[in.paramIndex], getConstU32(0), idx32});
                res = emitOp(spv::OpAtomicIAdd, elemT,
                             {ptr, getConstU32(spv::ScopeDevice), getConstU32(spv::SemNone), val(in.args[1])});
                break;
            }
            case OpCode::PtrLoad: {
                const U32 elemT = getType(in.type);
                const U32 sz = IRTypeSize(in.type);
                const U32 off = emitOp(spv::OpIMul, getType(IRType::U64), {val(in.args[1]), getConstU64(sz)});
                const U32 addr = emitOp(spv::OpIAdd, getType(IRType::U64), {val(in.args[0]), off});
                const U32 ptrT = getPtrType(spv::SCPhysicalStorageBuffer, elemT);
                const U32 ptr = emitOp(spv::OpConvertUToPtr, ptrT, {addr});
                res = emitOp(spv::OpLoad, elemT, {ptr, spv::MemAligned, IRTypeAlign(in.type)});
                break;
            }
            case OpCode::PtrStore: {
                const IRType vt = kernelIr->typeOf(in.args[2]);
                const U32 elemT = getType(vt);
                const U32 sz = IRTypeSize(vt);
                const U32 off = emitOp(spv::OpIMul, getType(IRType::U64), {val(in.args[1]), getConstU64(sz)});
                const U32 addr = emitOp(spv::OpIAdd, getType(IRType::U64), {val(in.args[0]), off});
                const U32 ptrT = getPtrType(spv::SCPhysicalStorageBuffer, elemT);
                const U32 ptr = emitOp(spv::OpConvertUToPtr, ptrT, {addr});
                pushOp(fnBody, spv::OpStore, {ptr, val(in.args[2]), spv::MemAligned, IRTypeAlign(vt)});
                return Result::SUCCESS;
            }
            case OpCode::SharedLoad: {
                const U32 elemT = getType(in.type);
                const U32 ptrT = getPtrType(spv::SCWorkgroup, elemT);
                const U32 idx32 = (kernelIr->typeOf(in.args[0]) == IRType::U32)
                                      ? val(in.args[0])
                                      : emitOp(spv::OpUConvert, getType(IRType::U32), {val(in.args[0])});
                const U32 ptr = emitOp(spv::OpAccessChain, ptrT, {sharedVarIds[in.paramIndex], idx32});
                res = emitOp(spv::OpLoad, elemT, {ptr});
                break;
            }
            case OpCode::SharedStore: {
                const IRType vt = kernelIr->typeOf(in.args[1]);
                const U32 elemT = getType(vt);
                const U32 ptrT = getPtrType(spv::SCWorkgroup, elemT);
                const U32 idx32 = (kernelIr->typeOf(in.args[0]) == IRType::U32)
                                      ? val(in.args[0])
                                      : emitOp(spv::OpUConvert, getType(IRType::U32), {val(in.args[0])});
                const U32 ptr = emitOp(spv::OpAccessChain, ptrT, {sharedVarIds[in.paramIndex], idx32});
                pushOp(fnBody, spv::OpStore, {ptr, val(in.args[1])});
                return Result::SUCCESS;
            }
            case OpCode::Barrier:
                pushOp(fnBody, spv::OpControlBarrier,
                       {getConstU32(spv::ScopeWorkgroup),
                        getConstU32(spv::ScopeWorkgroup),
                        getConstU32(spv::SemAcquireReleaseWorkgroup)});
                return Result::SUCCESS;
            case OpCode::LocalLoad:
                res = emitOp(spv::OpLoad, getType(in.type), {localVarIds[in.paramIndex]});
                break;
            case OpCode::LocalStore:
                pushOp(fnBody, spv::OpStore, {localVarIds[in.paramIndex], val(in.args[0])});
                return Result::SUCCESS;
            default:
                JST_ERROR("[SAMURAI] Unhandled OpCode ({}) in SPIR-V lowering.", static_cast<U32>(in.op));
                return Result::ERROR;
        }
        if (in.id != kInvalidValue) {
            valId[in.id] = res;
        }

        return Result::SUCCESS;
    }
};

}  // namespace

Result SpirvBackend::lower(const KernelIR& ir,
                           const Samurai::Options& /*options*/,
                           Samurai::Artifact& artifact) {
    SpirvEmitter emitter;
    JST_CHECK(emitter.emit(ir, artifact.spirv));
    artifact.ptx.clear();

    return Result::SUCCESS;
}

}  // namespace Jetstream::detail::samurai::Spirv
