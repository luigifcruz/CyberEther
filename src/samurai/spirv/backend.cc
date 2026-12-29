#include "samurai/spirv/backend.hh"
#include "samurai/spirv/constants.hh"

#include <bit>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "jetstream/logger.hh"
#include "jetstream/macros.hh"

namespace Jetstream::detail::samurai::Spirv {

namespace {

class Emitter {
 public:
    Result emit(const KernelIR& ir, const Samurai::Options& options, std::vector<U32>& mod) {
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
        u32IndexVal.clear();
        u32IndexShiftAmounts.clear();
        u32IndexNeeded.clear();
        instDefs.clear();
        u64LoadOrigins.clear();
        activeU64Guards.clear();
        bufVarIds.clear();
        sharedVarIds.clear();
        localVarIds.clear();
        interfaceIds.clear();
        builtinVars.clear();
        pushConstVar = 0;
        needsFloat16Rounding = false;

        pushOp(caps, spv::OpCapability, {spv::CapShader});
        if (ir.usesInt64 || ir.usesPtrMemory) pushOp(caps, spv::OpCapability, {spv::CapInt64});
        if (ir.usesFloat16) pushOp(caps, spv::OpCapability, {spv::CapFloat16});
        if (ir.usesFloat64) pushOp(caps, spv::OpCapability, {spv::CapFloat64});
        bool usesBuf8 = false;
        bool usesBuf16 = false;
        for (const auto& bp : ir.bufParams) {
            if (bp.elemType == IRType::I8 || bp.elemType == IRType::U8) usesBuf8 = true;
            if (bp.elemType == IRType::I16 || bp.elemType == IRType::U16 ||
                bp.elemType == IRType::F16 || bp.elemType == IRType::F16x2) {
                usesBuf16 = true;
            }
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
        if (ir.usesShfl || ir.usesBallot || ir.usesSubgroupArith) {
            pushOp(caps, spv::OpCapability, {spv::CapGroupNonUniform});
            if (ir.usesBallot) {
                pushOp(caps, spv::OpCapability, {spv::CapGroupNonUniformBallot});
            }
            if (ir.usesShfl) {
                pushOp(caps, spv::OpCapability, {spv::CapGroupNonUniformShuffle});
            }
            if (ir.usesSubgroupArith) {
                pushOp(caps, spv::OpCapability, {spv::CapGroupNonUniformArithmetic});
            }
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

        std::vector<bool> nestedLoopLoads(ir.bufParams.size());
        collectMemoryAccesses(ir, nestedLoopLoads);

        for (U32 i = 0; i < ir.bufParams.size(); ++i) {
            const auto& bp = ir.bufParams[i];
            const U32 elemT = getType(bp.elemType);
            const U32 rArr = allocId();
            pushOp(types, spv::OpTypeRuntimeArray, {rArr, elemT});
            pushOp(decs, spv::OpDecorate, {rArr, spv::DecArrayStride, IRTypeSize(bp.elemType)});

            // NVIDIA Vulkan 580.95.05 miscompiles NonWritable on narrow buffers (LDPC)
            // and can lose the device on nested loop loads (Olympica gridder).
            // Either the member or the variable decoration alone triggers the latter.
            constexpr U32 kMinNonWritableElemBytes = 4;
            const bool decorateNonWritable = !bp.isMut && IRTypeSize(bp.elemType) >= kMinNonWritableElemBytes &&
                                             !nestedLoopLoads[i];
            const U32 st = allocId();
            pushOp(types, spv::OpTypeStruct, {st, rArr});
            pushOp(decs, spv::OpDecorate, {st, spv::DecBlock});
            pushOp(decs, spv::OpMemberDecorate, {st, 0, spv::DecOffset, 0});
            if (decorateNonWritable) {
                pushOp(decs, spv::OpMemberDecorate, {st, 0, spv::DecNonWritable});
            }

            const U32 ptrSt = getPtrType(spv::SCStorageBuffer, st);
            const U32 var = allocId();
            pushOp(globals, spv::OpVariable, {ptrSt, var, spv::SCStorageBuffer});
            pushOp(decs, spv::OpDecorate, {var, spv::DecDescriptorSet, 0});
            pushOp(decs, spv::OpDecorate, {var, spv::DecBinding, bp.binding});
            if (decorateNonWritable) {
                pushOp(decs, spv::OpDecorate, {var, spv::DecNonWritable});
            }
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

        bool bodyTerminated = false;
        JST_CHECK(emitBlock(ir.body, bodyTerminated));
        if (!bodyTerminated) {
            pushOp(fnBody, spv::OpReturn, {});
        }
        pushOp(fnBody, spv::OpFunctionEnd, {});

        const bool preserveDenorms = needsFloat16Rounding && options.preserveFloat16Denorms;
        if (needsFloat16Rounding) {
            pushOp(caps, spv::OpCapability, {spv::CapRoundingModeRTE});
        }
        if (preserveDenorms) {
            pushOp(caps, spv::OpCapability, {spv::CapDenormPreserve});
        }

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
        if (needsFloat16Rounding) {
            pushOp(mod, spv::OpExecutionMode, {mainFnId, spv::ExecModeRoundingModeRTE, spv::Float16BitWidth});
        }
        if (preserveDenorms) {
            pushOp(mod, spv::OpExecutionMode, {mainFnId, spv::ExecModeDenormPreserve, spv::Float16BitWidth});
        }

        append(mod, decs);
        append(mod, types);
        append(mod, globals);
        append(mod, fnBody);

        return Result::SUCCESS;
    }

 private:
    struct U64RelGuard {
        ValueId larger = kInvalidValue;
        ValueId smaller = kInvalidValue;
    };

    const KernelIR* kernelIr = nullptr;
    U32 nextId = 1;
    U32 glslExt = 0;
    U32 tVoid = 0;
    U32 tBool = 0;
    U32 tFnVoid = 0;
    U32 tUvec3 = 0;
    U32 pushConstVar = 0;
    bool needsFloat16Rounding = false;

    std::vector<U32> caps, exts, decs, types, globals, fnBody;
    std::unordered_map<U8, U32> typeIds;
    std::unordered_map<U64, U32> ptrTypeIds;
    std::unordered_map<U32, U32> constU32;
    std::unordered_map<I32, U32> constI32;
    std::unordered_map<U64, U32> constU64;
    std::unordered_map<U32, U32> constF32;
    std::unordered_map<ValueId, U32> valId;
    std::unordered_map<ValueId, U32> u32IndexVal;
    std::unordered_map<ValueId, U32> u32IndexShiftAmounts;
    std::unordered_set<ValueId> u32IndexNeeded;
    std::unordered_map<ValueId, const Inst*> instDefs;
    std::unordered_map<ValueId, ValueId> u64LoadOrigins;
    std::vector<U64RelGuard> activeU64Guards;
    std::unordered_map<U32, U32> builtinVars;
    std::vector<U32> bufVarIds, sharedVarIds, localVarIds, interfaceIds;

    U32 allocId() { return nextId++; }

    static constexpr U64 kU32BitWidth = 32;
    static constexpr U64 kU32MaxValue = 0xFFFFFFFFULL;

    void collectMemoryAccesses(const KernelIR& ir, std::vector<bool>& nestedLoopLoads) {
        std::vector<ValueId> roots;
        using LocalLoads = std::unordered_map<U32, ValueId>;
        auto scan = [&](const auto& self, const Block& blk, const U32 loopDepth, LocalLoads& loads) -> void {
            for (const auto& s : blk) {
                if (s.kind == Stmt::Kind::Inst) {
                    const auto& in = s.inst;
                    if (in.id != kInvalidValue) {
                        instDefs[in.id] = &in;
                    }
                    // A saved comparison can outlive the value it tested. Only equate
                    // reads of the same local when no intervening path can change it.
                    if (in.op == OpCode::LocalLoad && in.type == IRType::U64) {
                        u64LoadOrigins[in.id] = loads.try_emplace(in.paramIndex, in.id).first->second;
                    } else if (in.op == OpCode::LocalStore) {
                        loads.erase(in.paramIndex);
                    }
                    const bool bufferLoad = in.op == OpCode::BufLoad || in.op == OpCode::BufLoadStreaming;
                    if (bufferLoad && loopDepth > 1) {
                        nestedLoopLoads[in.paramIndex] = true;
                    }
                    if (bufferLoad || in.op == OpCode::BufStore || in.op == OpCode::BufAtomicAdd ||
                        in.op == OpCode::SharedLoad || in.op == OpCode::SharedStore) {
                        if (!in.args.empty() && ir.typeOf(in.args[0]) == IRType::U64) {
                            roots.push_back(in.args[0]);
                        }
                    }
                } else if (s.kind == Stmt::Kind::If) {
                    auto thenLoads = loads;
                    self(self, s.thenBlock, loopDepth, thenLoads);
                    self(self, s.elseBlock, loopDepth, loads);
                    std::erase_if(loads, [&](const auto& entry) {
                        const auto it = thenLoads.find(entry.first);
                        return it == thenLoads.end() || it->second != entry.second;
                    });
                } else if (s.kind == Stmt::Kind::While) {
                    loads.clear();
                    self(self, s.condBlock, loopDepth + 1, loads);
                    self(self, s.bodyBlock, loopDepth + 1, loads);
                    loads.clear();
                }
            }
        };
        LocalLoads loads;
        scan(scan, ir.body, 0, loads);

        while (!roots.empty()) {
            const ValueId v = roots.back();
            roots.pop_back();
            if (!u32IndexNeeded.insert(v).second) {
                continue;
            }
            const auto it = instDefs.find(v);
            if (it == instDefs.end()) {
                continue;
            }
            const Inst& in = *it->second;
            if (in.op == OpCode::Add || in.op == OpCode::Sub || in.op == OpCode::Mul) {
                if (ir.typeOf(in.args[0]) == IRType::U64) {
                    roots.push_back(in.args[0]);
                }
                if (ir.typeOf(in.args[1]) == IRType::U64) {
                    roots.push_back(in.args[1]);
                }
            } else if (in.op == OpCode::Shl) {
                const auto cit = instDefs.find(in.args[1]);
                if (cit != instDefs.end() && cit->second->op == OpCode::ConstInt &&
                    cit->second->immU64 < kU32BitWidth && ir.typeOf(in.args[0]) == IRType::U64) {
                    u32IndexShiftAmounts[v] = static_cast<U32>(cit->second->immU64);
                    roots.push_back(in.args[0]);
                }
            }
        }
    }

    bool fitsInU32(const ValueId valueId) const {
        const auto it = instDefs.find(valueId);
        if (it == instDefs.end()) {
            return false;
        }
        const Inst& inst = *it->second;
        if (inst.op == OpCode::ConstInt) {
            return inst.immU64 <= kU32MaxValue;
        }
        if (inst.op == OpCode::BuiltIn) {
            return true;
        }
        if (inst.op == OpCode::Cast && !inst.args.empty()) {
            const IRType srcType = kernelIr->typeOf(inst.args[0]);
            return IsIRUnsigned(srcType) && IRTypeSize(srcType) <= sizeof(U32);
        }
        return false;
    }

    bool sameU64Operand(const ValueId a, const ValueId b) const {
        if (a == b) {
            return true;
        }
        const auto itA = instDefs.find(a);
        const auto itB = instDefs.find(b);
        if (itA == instDefs.end() || itB == instDefs.end()) {
            return false;
        }
        const Inst& instA = *itA->second;
        const Inst& instB = *itB->second;
        if (instA.op != instB.op) {
            return false;
        }
        if (instA.op == OpCode::LocalLoad) {
            return u64LoadOrigins.at(a) == u64LoadOrigins.at(b);
        }
        if (instA.op == OpCode::ScalarParam) {
            return instA.paramIndex == instB.paramIndex;
        }
        if (instA.op == OpCode::ConstInt) {
            return instA.immU64 == instB.immU64;
        }
        if (instA.op == OpCode::BuiltIn) {
            return instA.builtIn == instB.builtIn;
        }
        return false;
    }

    bool isConstZeroU64(const ValueId valueId) const {
        const auto it = instDefs.find(valueId);
        if (it == instDefs.end()) {
            return false;
        }
        return it->second->op == OpCode::ConstInt &&
               it->second->type == IRType::U64 &&
               it->second->immU64 == 0;
    }

    bool matchU64RelCondition(ValueId condId, U64RelGuard& guard) const {
        bool negated = false;
        while (true) {
            const auto it = instDefs.find(condId);
            if (it == instDefs.end()) {
                return false;
            }
            const Inst& inst = *it->second;
            if (inst.op == OpCode::LogNot && inst.args.size() == 1) {
                negated = !negated;
                condId = inst.args[0];
                continue;
            }
            if (inst.args.size() != 2 || kernelIr->typeOf(inst.args[0]) != IRType::U64) {
                return false;
            }
            const bool greater = inst.op == OpCode::Gt || inst.op == OpCode::Ge;
            if (!greater && inst.op != OpCode::Lt && inst.op != OpCode::Le) {
                return false;
            }
            // Strict and inclusive comparisons agree for subtraction at equality.
            guard = {inst.args[0], inst.args[1]};
            if (greater == negated) {
                std::swap(guard.larger, guard.smaller);
            }
            return true;
        }
    }

    bool needsInt64SelectMask(const IRType type, const ValueId a, const ValueId b) const {
        if (type != IRType::U64 && type != IRType::I64) {
            return false;
        }

        // The driver can propagate constants through locals and arithmetic.
        // Direct buffer and push-constant loads remain runtime values.
        const auto mayHaveWideConstant = [&](const ValueId id) {
            const auto op = instDefs.at(id)->op;
            return op != OpCode::BufLoad && op != OpCode::BufLoadStreaming &&
                   op != OpCode::ScalarParam && !fitsInU32(id);
        };
        return mayHaveWideConstant(a) || mayHaveWideConstant(b);
    }

    U32 emitMaskedInt64Select(const IRType type, const U32 cond, const U32 lhs, const U32 rhs) {
        // NVIDIA Vulkan 580.95.05 can replace a selected constant's high word
        // with zero or all ones. Apply the same predicate mask to both words.
        const U32 pairType = getType(IRType::U32x2);
        const U32 a = emitOp(spv::OpBitcast, pairType, {lhs});
        const U32 b = emitOp(spv::OpBitcast, pairType, {rhs});
        const U32 mask = emitOp(spv::OpSelect, getType(IRType::U32),
                                {cond, getConstU32(kU32MaxValue), getConstU32(0)});
        const U32 masks = emitOp(spv::OpCompositeConstruct, pairType, {mask, mask});
        const U32 diff = emitOp(spv::OpBitwiseXor, pairType, {a, b});
        const U32 bits = emitOp(spv::OpBitwiseAnd, pairType, {diff, masks});
        const U32 pair = emitOp(spv::OpBitwiseXor, pairType, {b, bits});
        return emitOp(spv::OpBitcast, getType(type), {pair});
    }

    U32 emitMinMax(const IRType type, const ValueId a, const ValueId b, const bool isMax) {
        if (needsInt64SelectMask(type, a, b)) {
            const U16 compare = IsIRSigned(type) ? spv::OpSLessThan : spv::OpULessThan;
            const U32 cond = emitOp(compare, tBool, {val(a), val(b)});
            return emitMaskedInt64Select(type, cond, val(isMax ? b : a), val(isMax ? a : b));
        }

        const bool isFlt = IsIRFloat(type) || type == IRType::F32x2 || type == IRType::F32x4;
        const U32 op = isFlt ? (isMax ? spv::GLSL_FMax : spv::GLSL_FMin) :
                       IsIRSigned(type) ? (isMax ? spv::GLSL_SMax : spv::GLSL_SMin) :
                                          (isMax ? spv::GLSL_UMax : spv::GLSL_UMin);
        return emitOp(spv::OpExtInst, getType(type), {glslExt, op, val(a), val(b)});
    }

    U32 tryEmitGuardedU64Sub(const Inst& sub, const U64RelGuard& guard) {
        // NVIDIA Vulkan 580.95.05 traps on (a < b ? b - a : 0). Substitute
        // max(a, b) for the larger operand, preserving even a wrapping a - b.
        const ValueId a = sub.args[0];
        const ValueId b = sub.args[1];
        const bool aLarger = sameU64Operand(a, guard.larger) && sameU64Operand(b, guard.smaller);
        if (!aLarger && !(sameU64Operand(a, guard.smaller) && sameU64Operand(b, guard.larger))) {
            return 0;
        }
        const U32 type = getType(IRType::U64);
        const U32 larger = emitMinMax(IRType::U64, a, b, true);
        return emitOp(spv::OpISub, type, {aLarger ? larger : val(a), aLarger ? val(b) : larger});
    }

    U32 emitU64FastDivMod(const ValueId dividendId, const ValueId divisorId, const bool isMod) {
        const U16 op = isMod ? spv::OpUMod : spv::OpUDiv;
        const U32 u32Type = getType(IRType::U32);
        const U32 u64Type = getType(IRType::U64);

        const auto divIt = instDefs.find(divisorId);
        const bool constDivisor = divIt != instDefs.end() && divIt->second->op == OpCode::ConstInt;
        if (constDivisor && (divIt->second->immU64 == 0 || divIt->second->immU64 > kU32MaxValue)) {
            return emitOp(op, u64Type, {val(dividendId), val(divisorId)});
        }

        if (fitsInU32(dividendId) && fitsInU32(divisorId)) {
            const U32 fastVal = emitOp(op, u32Type, {emitIndexU32(dividendId), emitIndexU32(divisorId)});
            return emitOp(spv::OpUConvert, u64Type, {fastVal});
        }

        const U32 dividend = val(dividendId);
        const U32 divisor = val(divisorId);
        const U32 checkVal = constDivisor
            ? dividend
            : emitOp(spv::OpBitwiseOr, u64Type, {dividend, divisor});
        const U32 highWord = emitOp(spv::OpShiftRightLogical, u64Type, {checkVal, getConstU64(kU32BitWidth)});
        const U32 fits32 = emitOp(spv::OpIEqual, tBool, {highWord, getConstU64(0)});

        const U32 fastLbl = allocId();
        const U32 slowLbl = allocId();
        const U32 mergeLbl = allocId();

        pushOp(fnBody, spv::OpSelectionMerge, {mergeLbl, 0});
        pushOp(fnBody, spv::OpBranchConditional, {fits32, fastLbl, slowLbl});

        pushOp(fnBody, spv::OpLabel, {fastLbl});
        const U32 a32 = emitIndexU32(dividendId);
        const U32 b32 = emitIndexU32(divisorId);
        const U32 q32 = emitOp(op, u32Type, {a32, b32});
        const U32 fastRes = emitOp(spv::OpUConvert, u64Type, {q32});
        pushOp(fnBody, spv::OpBranch, {mergeLbl});

        pushOp(fnBody, spv::OpLabel, {slowLbl});
        const U32 slowRes = emitOp(op, u64Type, {dividend, divisor});
        pushOp(fnBody, spv::OpBranch, {mergeLbl});

        pushOp(fnBody, spv::OpLabel, {mergeLbl});
        return emitOp(spv::OpPhi, u64Type, {fastRes, fastLbl, slowRes, slowLbl});
    }

    U32 emitIndexU32(const ValueId v) {
        if (kernelIr->typeOf(v) == IRType::U32) {
            return val(v);
        }
        if (const auto it = u32IndexVal.find(v); it != u32IndexVal.end()) {
            return it->second;
        }
        return emitOp(spv::OpUConvert, getType(IRType::U32), {val(v)});
    }

    // Workgroup indices use the low 32 bits. Compare base + offset modulo
    // 2^32 through unsigned adds, subtracts and U32/U64 conversions.
    std::pair<ValueId, U32> splitSharedIndex(ValueId index) const {
        U32 offset = 0;
        while (true) {
            const Inst& inst = *instDefs.at(index);
            if (inst.op == OpCode::Cast) {
                const IRType src = kernelIr->typeOf(inst.args[0]);
                if (src != IRType::U32 && src != IRType::U64) {
                    break;
                }
                index = inst.args[0];
                continue;
            }
            if (inst.op != OpCode::Add && inst.op != OpCode::Sub) {
                break;
            }
            ValueId base = inst.args[0];
            ValueId delta = inst.args[1];
            if (inst.op == OpCode::Add && instDefs.at(base)->op == OpCode::ConstInt) {
                std::swap(base, delta);
            }
            const Inst& constant = *instDefs.at(delta);
            if (constant.op != OpCode::ConstInt) {
                break;
            }
            const U32 value = static_cast<U32>(constant.immU64);
            offset = inst.op == OpCode::Add ? offset + value : offset - value;
            index = base;
        }
        return {index, offset};
    }

    static void append(std::vector<U32>& dst, const std::vector<U32>& src) {
        dst.insert(dst.end(), src.begin(), src.end());
    }

    static void pushOp(std::vector<U32>& dst, const U16 op, const std::vector<U32>& ops) {
        const U32 wc = static_cast<U32>(ops.size() + 1);
        dst.push_back((wc << spv::WordCountShift) | op);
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
            case IRType::F16:   pushOp(types, spv::OpTypeFloat, {id, 16}); break;
            case IRType::F32:   pushOp(types, spv::OpTypeFloat, {id, 32}); break;
            case IRType::F64:   pushOp(types, spv::OpTypeFloat, {id, 64}); break;
            case IRType::U32x2: pushOp(types, spv::OpTypeVector, {id, getType(IRType::U32), 2}); break;
            case IRType::U32x4: pushOp(types, spv::OpTypeVector, {id, getType(IRType::U32), 4}); break;
            case IRType::F16x2: pushOp(types, spv::OpTypeVector, {id, getType(IRType::F16), 2}); break;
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
        if (op == spv::OpFAdd || op == spv::OpFSub || op == spv::OpFMul) {
            pushOp(decs, spv::OpDecorate, {id, spv::DecNoContraction});
        }
        return id;
    }

    Result emitBlock(const Block& blk, bool& terminated) {
        terminated = false;
        const Inst* lastSharedStore = nullptr;
        for (const auto& stmt : blk) {
            if (terminated) {
                break;
            }
            if (stmt.kind != Stmt::Kind::Inst || stmt.inst.op == OpCode::Barrier) {
                lastSharedStore = nullptr;
            }
            switch (stmt.kind) {
                case Stmt::Kind::Inst:
                    JST_CHECK(emitInst(stmt.inst, lastSharedStore));
                    if (stmt.inst.op == OpCode::SharedStore) {
                        lastSharedStore = &stmt.inst;
                    }
                    break;
                case Stmt::Kind::If: {
                    const U32 thenLbl  = allocId();
                    const U32 mergeLbl = allocId();
                    const bool hasElse = !stmt.elseBlock.empty();
                    const U32 elseLbl = hasElse ? allocId() : mergeLbl;
                    pushOp(fnBody, spv::OpSelectionMerge, {mergeLbl, 0});
                    pushOp(fnBody, spv::OpBranchConditional, {val(stmt.cond), thenLbl, elseLbl});

                    U64RelGuard guard;
                    const bool hasGuard = matchU64RelCondition(stmt.cond, guard);
                    auto emitBranch = [&](const U32 label, const Block& branch, bool& branchTerminated) -> Result {
                        pushOp(fnBody, spv::OpLabel, {label});
                        if (hasGuard) {
                            activeU64Guards.push_back(guard);
                        }
                        JST_CHECK(emitBlock(branch, branchTerminated));
                        if (hasGuard) {
                            activeU64Guards.pop_back();
                        }
                        if (!branchTerminated) {
                            pushOp(fnBody, spv::OpBranch, {mergeLbl});
                        }

                        return Result::SUCCESS;
                    };
                    bool thenTerminated = false;
                    bool elseTerminated = false;
                    JST_CHECK(emitBranch(thenLbl, stmt.thenBlock, thenTerminated));
                    if (hasElse) {
                        std::swap(guard.larger, guard.smaller);
                        JST_CHECK(emitBranch(elseLbl, stmt.elseBlock, elseTerminated));
                    }
                    pushOp(fnBody, spv::OpLabel, {mergeLbl});
                    if (thenTerminated && elseTerminated) {
                        pushOp(fnBody, spv::OpUnreachable, {});
                        terminated = true;
                    }
                    break;
                }
                case Stmt::Kind::While: {
                    const U32 hdrLbl   = allocId();
                    const U32 condLbl  = allocId();
                    const U32 contLbl  = allocId();
                    const U32 mergeLbl = allocId();
                    pushOp(fnBody, spv::OpBranch, {hdrLbl});
                    pushOp(fnBody, spv::OpLabel, {hdrLbl});
                    // Keep OpLoopMerge directly in the loop header so condBlock can contain
                    // arbitrary structured control flow (e.g. If or fast U32 div/mod diamonds).
                    pushOp(fnBody, spv::OpLoopMerge, {mergeLbl, contLbl, 0});
                    pushOp(fnBody, spv::OpBranch, {condLbl});
                    pushOp(fnBody, spv::OpLabel, {condLbl});
                    bool condTerminated = false;
                    JST_CHECK(emitBlock(stmt.condBlock, condTerminated));
                    if (!condTerminated) {
                        const U32 bodyLbl = allocId();
                        pushOp(fnBody, spv::OpBranchConditional, {val(stmt.whileCond), bodyLbl, mergeLbl});
                        pushOp(fnBody, spv::OpLabel, {bodyLbl});
                        bool bodyTerminated = false;
                        JST_CHECK(emitBlock(stmt.bodyBlock, bodyTerminated));
                        if (!bodyTerminated) {
                            pushOp(fnBody, spv::OpBranch, {contLbl});
                        }
                    }
                    pushOp(fnBody, spv::OpLabel, {contLbl});
                    pushOp(fnBody, spv::OpBranch, {hdrLbl});
                    pushOp(fnBody, spv::OpLabel, {mergeLbl});
                    if (condTerminated) {
                        pushOp(fnBody, spv::OpUnreachable, {});
                        terminated = true;
                    }
                    break;
                }
                case Stmt::Kind::Return:
                    pushOp(fnBody, spv::OpReturn, {});
                    terminated = true;
                    break;
            }
        }

        return Result::SUCCESS;
    }

    Result emitInst(const Inst& in, const Inst* lastSharedStore) {
        U32 res = 0;
        const bool floating = IsIRFloat(in.type) || in.type == IRType::F16x2;
        needsFloat16Rounding |= IsHalfArithmetic(in);
        switch (in.op) {
            case OpCode::ConstInt: {
                if (in.type == IRType::U32) res = getConstU32(static_cast<U32>(in.immU64));
                else if (in.type == IRType::I32) res = getConstI32(static_cast<I32>(in.immU64));
                else if (in.type == IRType::U64) {
                    res = getConstU64(in.immU64);
                    if (in.id != kInvalidValue) {
                        u32IndexVal[in.id] = getConstU32(static_cast<U32>(in.immU64));
                    }
                }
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
                if (in.type == IRType::F32) {
                    res = getConstF32(static_cast<F32>(in.immF64));
                } else {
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
                if (in.id != kInvalidValue) {
                    u32IndexVal[in.id] = u32v;
                }
                break;
            }
            case OpCode::ScalarParam: {
                const U32 ptrT = getPtrType(spv::SCPushConstant, getType(in.type));
                const U32 ptr = emitOp(spv::OpAccessChain, ptrT, {pushConstVar, getConstU32(in.paramIndex)});
                res = emitOp(spv::OpLoad, getType(in.type), {ptr});
                break;
            }
            case OpCode::Add:
                res = emitOp(floating ? spv::OpFAdd : spv::OpIAdd,
                             getType(in.type), {val(in.args[0]), val(in.args[1])});
                if (in.type == IRType::U64 && in.id != kInvalidValue && u32IndexNeeded.contains(in.id)) {
                    u32IndexVal[in.id] = emitOp(spv::OpIAdd, getType(IRType::U32),
                                                {emitIndexU32(in.args[0]), emitIndexU32(in.args[1])});
                }
                break;
            case OpCode::Sub: {
                if (in.type == IRType::U64) {
                    for (auto it = activeU64Guards.rbegin(); it != activeU64Guards.rend(); ++it) {
                        res = tryEmitGuardedU64Sub(in, *it);
                        if (res != 0) {
                            break;
                        }
                    }
                }
                if (res == 0) {
                    res = emitOp(floating ? spv::OpFSub : spv::OpISub,
                                 getType(in.type), {val(in.args[0]), val(in.args[1])});
                }
                if (in.type == IRType::U64 && in.id != kInvalidValue && u32IndexNeeded.contains(in.id)) {
                    u32IndexVal[in.id] = emitOp(spv::OpISub, getType(IRType::U32),
                                                {emitIndexU32(in.args[0]), emitIndexU32(in.args[1])});
                }
                break;
            }
            case OpCode::Mul:
                res = emitOp(floating ? spv::OpFMul : spv::OpIMul,
                             getType(in.type), {val(in.args[0]), val(in.args[1])});
                if (in.type == IRType::U64 && in.id != kInvalidValue && u32IndexNeeded.contains(in.id)) {
                    u32IndexVal[in.id] = emitOp(spv::OpIMul, getType(IRType::U32),
                                                {emitIndexU32(in.args[0]), emitIndexU32(in.args[1])});
                }
                break;
            case OpCode::MulAdd:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, spv::GLSL_Fma, val(in.args[0]), val(in.args[1]), val(in.args[2])});
                break;
            case OpCode::Div: {
                if (in.type == IRType::U64) {
                    res = emitU64FastDivMod(in.args[0], in.args[1], false);
                    break;
                }
                const U16 op = IsIRFloat(in.type) ? spv::OpFDiv :
                               (IsIRSigned(in.type) ? spv::OpSDiv : spv::OpUDiv);
                res = emitOp(op, getType(in.type), {val(in.args[0]), val(in.args[1])});
                break;
            }
            case OpCode::Mod:
                if (in.type == IRType::U64) {
                    res = emitU64FastDivMod(in.args[0], in.args[1], true);
                    break;
                }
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
                if (in.type == IRType::U64 && in.id != kInvalidValue) {
                    if (const auto sit = u32IndexShiftAmounts.find(in.id); sit != u32IndexShiftAmounts.end()) {
                        u32IndexVal[in.id] = emitOp(spv::OpShiftLeftLogical, getType(IRType::U32),
                                                    {emitIndexU32(in.args[0]), getConstU32(sit->second)});
                    }
                }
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
            case OpCode::Select: {
                if (in.type == IRType::U64) {
                    const bool trueIsZero = isConstZeroU64(in.args[1]);
                    const bool falseIsZero = isConstZeroU64(in.args[2]);
                    if (trueIsZero != falseIsZero) {
                        const auto sub = instDefs.find(in.args[trueIsZero ? 2 : 1]);
                        U64RelGuard guard;
                        if (sub != instDefs.end() && sub->second->op == OpCode::Sub &&
                            sub->second->type == IRType::U64 && matchU64RelCondition(in.args[0], guard)) {
                            if (trueIsZero) {
                                std::swap(guard.larger, guard.smaller);
                            }
                            res = tryEmitGuardedU64Sub(*sub->second, guard);
                            if (res != 0) {
                                break;
                            }
                        }
                    }
                }
                if (needsInt64SelectMask(in.type, in.args[1], in.args[2])) {
                    res = emitMaskedInt64Select(in.type, val(in.args[0]), val(in.args[1]), val(in.args[2]));
                } else {
                    res = emitOp(spv::OpSelect, getType(in.type),
                                 {val(in.args[0]), val(in.args[1]), val(in.args[2])});
                }
                break;
            }
            case OpCode::Cast: {
                const IRType src = kernelIr->typeOf(in.args[0]);
                const IRType dst = in.type;
                const U32 v = val(in.args[0]);
                if (src == dst) { res = v; break; }
                const U32 dt = getType(dst);
                if (IsIRFloat(src) && IsIRFloat(dst)) {
                    res = emitOp(spv::OpFConvert, dt, {v});
                    if (dst == IRType::F16) {
                        // Preserve the rounding step even when the next use widens back to F32.
                        needsFloat16Rounding = true;
                        pushOp(decs, spv::OpDecorate, {res, spv::DecNoContraction});
                    }
                }
                else if (IsIRSigned(src) && IsIRFloat(dst)) res = emitOp(spv::OpConvertSToF, dt, {v});
                else if (IsIRUnsigned(src) && IsIRFloat(dst)) res = emitOp(spv::OpConvertUToF, dt, {v});
                else if (IsIRFloat(src) && IsIRSigned(dst)) res = emitOp(spv::OpConvertFToS, dt, {v});
                else if (IsIRFloat(src) && IsIRUnsigned(dst)) res = emitOp(spv::OpConvertFToU, dt, {v});
                else if (IRTypeSize(src) == IRTypeSize(dst)) res = emitOp(spv::OpBitcast, dt, {v});
                else if (IsIRSigned(src) && IsIRSigned(dst)) res = emitOp(spv::OpSConvert, dt, {v});
                else if (IsIRUnsigned(src) && IsIRUnsigned(dst)) {
                    res = emitOp(spv::OpUConvert, dt, {v});
                    if (dst == IRType::U64 && src == IRType::U32 && in.id != kInvalidValue) {
                        u32IndexVal[in.id] = v;
                    }
                }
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
            case OpCode::Floor:
                res = emitOp(spv::OpExtInst,
                             getType(in.type),
                             {glslExt, spv::GLSL_Floor, val(in.args[0])});
                break;
            case OpCode::Rint:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, spv::GLSL_RoundEven, val(in.args[0])});
                break;
            case OpCode::Max:
            case OpCode::Min:
                res = emitMinMax(in.type, in.args[0], in.args[1], in.op == OpCode::Max);
                break;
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
            case OpCode::Log2:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, spv::GLSL_Log2, val(in.args[0])});
                break;
            case OpCode::Exp2:
                res = emitOp(spv::OpExtInst, getType(in.type),
                             {glslExt, spv::GLSL_Exp2, val(in.args[0])});
                break;
            case OpCode::IsFinite: {
                const U32 isNan = emitOp(spv::OpIsNan, tBool, {val(in.args[0])});
                const U32 isInf = emitOp(spv::OpIsInf, tBool, {val(in.args[0])});
                const U32 bad = emitOp(spv::OpLogicalOr, tBool, {isNan, isInf});
                res = emitOp(spv::OpLogicalNot, tBool, {bad});
                break;
            }
            case OpCode::Hypot:
            case OpCode::FrexpFrac:
            case OpCode::FrexpExp:
            case OpCode::Prmt:
            case OpCode::Dp4a:
                JST_ERROR("[SAMURAI] Unlegalized opcode ({}) reached SPIR-V backend.", static_cast<U32>(in.op));
                return Result::ERROR;
            case OpCode::Shfl:
                res = emitOp(spv::OpGroupNonUniformShuffle, getType(in.type),
                             {getConstU32(spv::ScopeSubgroup), val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::ShflXor:
                res = emitOp(spv::OpGroupNonUniformShuffleXor, getType(in.type),
                             {getConstU32(spv::ScopeSubgroup), val(in.args[0]), val(in.args[1])});
                break;
            case OpCode::Ballot: {
                const U32 v4 = emitOp(spv::OpGroupNonUniformBallot, getType(IRType::U32x4),
                                      {getConstU32(spv::ScopeSubgroup), val(in.args[0])});
                res = emitOp(spv::OpCompositeExtract, getType(IRType::U32), {v4, 0});
                break;
            }
            case OpCode::SubgroupAdd:
            case OpCode::SubgroupMin:
            case OpCode::SubgroupMax:
            case OpCode::SubgroupInclusiveAdd:
            case OpCode::SubgroupExclusiveAdd: {
                U16 op = IsIRFloat(in.type) ? spv::OpGroupNonUniformFAdd : spv::OpGroupNonUniformIAdd;
                U32 operation = spv::GroupOpReduce;
                if (in.op == OpCode::SubgroupMin) {
                    op = IsIRFloat(in.type) ? spv::OpGroupNonUniformFMin :
                         IsIRSigned(in.type) ? spv::OpGroupNonUniformSMin : spv::OpGroupNonUniformUMin;
                } else if (in.op == OpCode::SubgroupMax) {
                    op = IsIRFloat(in.type) ? spv::OpGroupNonUniformFMax :
                         IsIRSigned(in.type) ? spv::OpGroupNonUniformSMax : spv::OpGroupNonUniformUMax;
                } else if (in.op == OpCode::SubgroupInclusiveAdd) {
                    operation = spv::GroupOpInclusiveScan;
                } else if (in.op == OpCode::SubgroupExclusiveAdd) {
                    operation = spv::GroupOpExclusiveScan;
                }
                res = emitOp(op,
                             getType(in.type),
                             {getConstU32(spv::ScopeSubgroup), operation, val(in.args[0])});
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
                // NVIDIA Vulkan 580.178.04 can read a stale predecessor in an
                // unrolled scan. Use the preceding store's index for the same address.
                ValueId index = in.args[0];
                if (lastSharedStore && lastSharedStore->paramIndex == in.paramIndex &&
                    index != lastSharedStore->args[0] &&
                    splitSharedIndex(index) == splitSharedIndex(lastSharedStore->args[0])) {
                    index = lastSharedStore->args[0];
                }
                const U32 idx32 = emitIndexU32(index);
                const U32 ptr = emitOp(spv::OpAccessChain, ptrT, {sharedVarIds[in.paramIndex], idx32});
                res = emitOp(spv::OpLoad, elemT, {ptr});
                break;
            }
            case OpCode::SharedStore: {
                const IRType vt = kernelIr->typeOf(in.args[1]);
                const U32 elemT = getType(vt);
                const U32 ptrT = getPtrType(spv::SCWorkgroup, elemT);
                const U32 idx32 = emitIndexU32(in.args[0]);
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

TargetCaps Backend::caps(const Samurai::Options& /*options*/) const {
    return {.nativeMulAdd = true};
}

Result Backend::lower(const KernelIR& ir,
                           const Samurai::Options& options,
                           Samurai::Artifact& artifact) {
    Emitter emitter;
    JST_CHECK(emitter.emit(ir, options, artifact.spirv));
    artifact.ptx.clear();
    artifact.msl.clear();

    return Result::SUCCESS;
}

}  // namespace Jetstream::detail::samurai::Spirv
