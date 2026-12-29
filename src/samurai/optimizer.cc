#include "samurai/optimizer.hh"

#include <algorithm>
#include <bit>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Jetstream::detail::samurai {

namespace {

constexpr U64 kMaxIfConvertInsts = 16;
constexpr U32 kReadScheduleWordBudget = 32;
constexpr U64 kReadScheduleLookahead = 512;
constexpr U32 kWordBytes = 4;

bool IsPureOp(const OpCode op) {
    switch (op) {
        case OpCode::ConstInt:
        case OpCode::ConstFloat:
        case OpCode::ConstBool:
        case OpCode::BuiltIn:
        case OpCode::ScalarParam:
        case OpCode::Add: case OpCode::Sub: case OpCode::Mul: case OpCode::MulAdd: case OpCode::Div:
        case OpCode::Mod: case OpCode::Neg:
        case OpCode::BitAnd: case OpCode::BitOr: case OpCode::BitXor:
        case OpCode::Shl: case OpCode::Shr: case OpCode::Popcount:
        case OpCode::LogNot: case OpCode::LogAnd: case OpCode::LogOr:
        case OpCode::Eq: case OpCode::Ne: case OpCode::Lt:
        case OpCode::Le: case OpCode::Gt: case OpCode::Ge:
        case OpCode::Select: case OpCode::Cast: case OpCode::Bitcast:
        case OpCode::Abs: case OpCode::Sqrt: case OpCode::Rint: case OpCode::Sin: case OpCode::Cos:
        case OpCode::Tanh: case OpCode::Log2: case OpCode::Exp2: case OpCode::Pow: case OpCode::Floor: case OpCode::Hypot:
        case OpCode::Min: case OpCode::Max: case OpCode::IsFinite:
        case OpCode::FrexpFrac: case OpCode::FrexpExp:
        case OpCode::Prmt: case OpCode::Dp4a:
        case OpCode::VecMake: case OpCode::VecExtract:
            return true;
        default:
            return false;
    }
}

bool IsConstOp(const OpCode op) {
    return op == OpCode::ConstInt || op == OpCode::ConstFloat || op == OpCode::ConstBool;
}

// Cheap pure ops that never trap and can be speculated during if-conversion.
bool IsSafeSpeculativeOp(const OpCode op) {
    switch (op) {
        case OpCode::ConstInt:
        case OpCode::ConstFloat:
        case OpCode::ConstBool:
        case OpCode::BuiltIn:
        case OpCode::ScalarParam:
        case OpCode::Add: case OpCode::Sub: case OpCode::Mul: case OpCode::Neg:
        case OpCode::BitAnd: case OpCode::BitOr: case OpCode::BitXor:
        case OpCode::Shl: case OpCode::Shr: case OpCode::Popcount:
        case OpCode::LogNot: case OpCode::LogAnd: case OpCode::LogOr:
        case OpCode::Eq: case OpCode::Ne: case OpCode::Lt:
        case OpCode::Le: case OpCode::Gt: case OpCode::Ge:
        case OpCode::Select: case OpCode::Cast: case OpCode::Bitcast:
        case OpCode::Abs: case OpCode::Min: case OpCode::Max: case OpCode::IsFinite:
        case OpCode::Prmt: case OpCode::Dp4a: case OpCode::VecExtract:
            return true;
        default:
            return false;
    }
}

struct ConstInfo {
    bool isInt = false;
    U64 u64 = 0;
    IRType type = IRType::Void;
};

struct AddConstInfo {
    ValueId base = kInvalidValue;
    U64 imm = 0;
};

struct CSEKey {
    OpCode op;
    IRType type;
    U64 immU64;
    U64 immF64Bits;
    U32 paramIndex;
    BuiltInKind builtIn;
    std::vector<ValueId> args;

    bool operator==(const CSEKey& o) const {
        return op == o.op && type == o.type && immU64 == o.immU64 &&
               immF64Bits == o.immF64Bits && paramIndex == o.paramIndex &&
               builtIn == o.builtIn && args == o.args;
    }
};

struct CSEKeyHash {
    std::size_t operator()(const CSEKey& k) const {
        std::size_t h = static_cast<std::size_t>(k.op) * 1315423911u ^
                        (static_cast<std::size_t>(k.type) << 8) ^
                        static_cast<std::size_t>(k.immU64) ^
                        static_cast<std::size_t>(k.immF64Bits) ^
                        (static_cast<std::size_t>(k.paramIndex) << 16) ^
                        (static_cast<std::size_t>(k.builtIn) << 24);
        for (const ValueId a : k.args) {
            h = h * 16777619u ^ a;
        }
        return h;
    }
};

U64 F64Bits(const F64 d) {
    U64 b = 0;
    std::memcpy(&b, &d, sizeof(b));
    return b;
}

U64 TruncateInt(const U64 v, const IRType t) {
    switch (t) {
        case IRType::U8:  return v & 0xFFULL;
        case IRType::U16: return v & 0xFFFFULL;
        case IRType::U32: return v & 0xFFFFFFFFULL;
        case IRType::I8:  return static_cast<U64>(static_cast<I64>(static_cast<I8>(v)));
        case IRType::I16: return static_cast<U64>(static_cast<I64>(static_cast<I16>(v)));
        case IRType::I32: return static_cast<U64>(static_cast<I64>(static_cast<I32>(v)));
        default:          return v;
    }
}

class Optimizer {
 public:
    void run(KernelIR& ir) {
        kernelIr = &ir;

        // Pass 1: Bottom-up if-conversion of pure side-effect-free branches into branchless Select.
        ifConvertBlock(ir.body);

        // Pass 2: Scoped local-variable register promotion (load forwarding + dead local store elimination).
        promoteLocals(ir.body);

        // Pass 3: Constant folding + strength reduction + index reassociation + div/mod fusion + U32 narrowing + CSE.
        runFoldAndCse(ir.body);

        // Pass 4: Loop-Invariant Code Motion (including constants, invariant LocalLoads, and condBlock invariants).
        licmBlock(ir.body);

        // Pass 5: Re-run local promotion and CSE after LICM exposes hoisted invariants and constants.
        promoteLocals(ir.body);
        runFoldAndCse(ir.body);

        // Pass 6: Dead Code Elimination (pure values and dead local stores).
        dce(ir);

        // Pass 7: Pair live half lanes and fold redundant extracts and repacks.
        if (ir.usesFloat16 && packHalfBlock(ir.body)) {
            runFoldAndCse(ir.body);
            dce(ir);
        }
    }

    void contractMulAdds(KernelIR& ir) {
        std::vector<U64> uses(ir.nextValueId);
        std::vector<bool> productValues(ir.nextValueId);
        std::vector<const Inst*> productInst(ir.nextValueId, nullptr);
        std::vector<U64> productRegion(ir.nextValueId, 0);
        U64 region = 1;
        collectUses(ir.body, uses);
        collectProducts(ir.body, productValues);
        if (contractMulAddsBlock(ir.body, uses, productValues, productInst, productRegion, region)) {
            dce(ir);
        }
    }

    void scheduleReads(KernelIR& ir) {
        std::vector<bool> delayed(ir.nextValueId);
        scheduleReadsBlock(ir.body, delayed);
    }

 private:
    struct CmpInfo {
        OpCode op;
        ValueId a;
        ValueId b;
    };

    KernelIR* kernelIr = nullptr;
    std::unordered_map<ValueId, ValueId> remap;
    std::unordered_map<ValueId, ConstInfo> consts;
    std::unordered_map<ValueId, bool> boolConsts;
    std::unordered_map<ValueId, CmpInfo> cmps;
    std::unordered_map<ValueId, AddConstInfo> addConsts;
    std::unordered_map<ValueId, ValueId> f16Promotions;
    std::unordered_map<ValueId, std::pair<ValueId, U64>> vecExtracts;

    static ValueId resolveMap(const std::unordered_map<ValueId, ValueId>& map, ValueId v) {
        while (true) {
            const auto it = map.find(v);
            if (it == map.end() || it->second == v) {
                return v;
            }
            v = it->second;
        }
    }

    ValueId resolve(const ValueId v) const {
        return resolveMap(remap, v);
    }

    void recordAddConst(const Inst& in) {
        if (in.id == kInvalidValue || in.op != OpCode::Add || !IsIRInt(in.type) ||
            IRTypeSize(in.type) < 4 || in.args.size() != 2) {
            return;
        }
        const auto c0 = consts.find(in.args[0]);
        const auto c1 = consts.find(in.args[1]);
        if (c1 != consts.end() && c0 == consts.end()) {
            addConsts[in.id] = {in.args[0], TruncateInt(c1->second.u64, in.type)};
        } else if (c0 != consts.end() && c1 == consts.end()) {
            addConsts[in.id] = {in.args[1], TruncateInt(c0->second.u64, in.type)};
        }
    }

    static bool isPow2(const U64 v) {
        return v != 0 && (v & (v - 1)) == 0;
    }

    static void collectWrittenLocals(const Block& blk, std::unordered_set<U32>& written) {
        for (const auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst && s.inst.op == OpCode::LocalStore) {
                written.insert(s.inst.paramIndex);
            } else if (s.kind == Stmt::Kind::If) {
                collectWrittenLocals(s.thenBlock, written);
                collectWrittenLocals(s.elseBlock, written);
            } else if (s.kind == Stmt::Kind::While) {
                collectWrittenLocals(s.condBlock, written);
                collectWrittenLocals(s.bodyBlock, written);
            }
        }
    }

    static void collectReadLocals(const Block& blk, std::unordered_set<U32>& read) {
        for (const auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst && s.inst.op == OpCode::LocalLoad) {
                read.insert(s.inst.paramIndex);
            } else if (s.kind == Stmt::Kind::If) {
                collectReadLocals(s.thenBlock, read);
                collectReadLocals(s.elseBlock, read);
            } else if (s.kind == Stmt::Kind::While) {
                collectReadLocals(s.condBlock, read);
                collectReadLocals(s.bodyBlock, read);
            }
        }
    }

    bool canIfConvertBranch(const Block& blk, std::vector<U32>& writtenOrder,
                            std::unordered_set<U32>& writtenSet) const {
        for (const auto& s : blk) {
            if (s.kind != Stmt::Kind::Inst) {
                return false;
            }
            const auto& in = s.inst;
            if (in.op == OpCode::LocalLoad || in.op == OpCode::LocalStore) {
                const IRType lt = kernelIr->localVars[in.paramIndex].type;
                if (IsIRVector(lt)) {
                    return false;
                }
                if (in.op == OpCode::LocalStore && writtenSet.insert(in.paramIndex).second) {
                    writtenOrder.push_back(in.paramIndex);
                }
                continue;
            }
            if (in.op == OpCode::Cast && !in.args.empty() &&
                IsIRFloat(kernelIr->typeOf(in.args[0])) && IsIRInt(in.type)) {
                return false;
            }
            if (!IsSafeSpeculativeOp(in.op)) {
                return false;
            }
        }
        return true;
    }

    void ifConvertBlock(Block& blk) {
        Block out;
        out.reserve(blk.size());

        for (auto& stmt : blk) {
            if (stmt.kind == Stmt::Kind::While) {
                ifConvertBlock(stmt.condBlock);
                ifConvertBlock(stmt.bodyBlock);
                out.push_back(std::move(stmt));
                continue;
            }
            if (stmt.kind != Stmt::Kind::If) {
                out.push_back(std::move(stmt));
                continue;
            }

            ifConvertBlock(stmt.thenBlock);
            ifConvertBlock(stmt.elseBlock);

            std::vector<U32> writtenOrder;
            std::unordered_set<U32> writtenSet;
            const bool smallEnough = (stmt.thenBlock.size() + stmt.elseBlock.size()) <= kMaxIfConvertInsts;
            if (!smallEnough ||
                !canIfConvertBranch(stmt.thenBlock, writtenOrder, writtenSet) ||
                !canIfConvertBranch(stmt.elseBlock, writtenOrder, writtenSet)) {
                out.push_back(std::move(stmt));
                continue;
            }

            if (writtenOrder.empty()) {
                // Pure branch with no local writes has no observable side effects.
                continue;
            }

            std::unordered_map<U32, ValueId> initialVal;
            for (const U32 lv : writtenOrder) {
                const IRType lt = kernelIr->localVars[lv].type;
                const ValueId initId = kernelIr->emit(out, Inst{kInvalidValue, OpCode::LocalLoad, lt, {}, 0, 0.0, lv});
                initialVal[lv] = initId;
            }

            auto emitBranch = [&](Block& branch, std::unordered_map<U32, ValueId>& branchVals) {
                std::unordered_map<ValueId, ValueId> localRemap;
                for (auto& bs : branch) {
                    Inst& in = bs.inst;
                    for (ValueId& a : in.args) {
                        a = resolveMap(localRemap, a);
                    }
                    if (in.op == OpCode::LocalLoad) {
                        if (const auto vit = branchVals.find(in.paramIndex); vit != branchVals.end()) {
                            localRemap[in.id] = vit->second;
                            continue;
                        }
                        out.push_back(std::move(bs));
                        continue;
                    }
                    if (in.op == OpCode::LocalStore) {
                        branchVals[in.paramIndex] = in.args[0];
                        continue;
                    }
                    out.push_back(std::move(bs));
                }
            };

            auto thenVals = initialVal;
            auto elseVals = initialVal;
            emitBranch(stmt.thenBlock, thenVals);
            emitBranch(stmt.elseBlock, elseVals);

            for (const U32 lv : writtenOrder) {
                const ValueId tv = thenVals[lv];
                const ValueId ev = elseVals[lv];
                if (tv == ev) {
                    if (tv != initialVal[lv]) {
                        kernelIr->emit(out, Inst{kInvalidValue, OpCode::LocalStore, IRType::Void, {tv}, 0, 0.0, lv});
                    }
                    continue;
                }
                const IRType lt = kernelIr->localVars[lv].type;
                const ValueId merged = kernelIr->emit(out, Inst{kInvalidValue, OpCode::Select, lt, {stmt.cond, tv, ev}});
                kernelIr->emit(out, Inst{kInvalidValue, OpCode::LocalStore, IRType::Void, {merged}, 0, 0.0, lv});
            }
        }

        blk = std::move(out);
    }

    void promoteLocals(Block& root) {
        remap.clear();
        std::unordered_map<U32, ValueId> known;
        forwardLocalsBlock(root, known);

        std::unordered_set<U32> liveAfter;
        eliminateDeadLocalStoresBlock(root, liveAfter);
    }

    void forwardLocalsBlock(Block& blk, std::unordered_map<U32, ValueId>& known) {
        Block out;
        out.reserve(blk.size());

        for (auto& stmt : blk) {
            if (stmt.kind == Stmt::Kind::If) {
                stmt.cond = resolve(stmt.cond);
                auto thenKnown = known;
                auto elseKnown = known;
                forwardLocalsBlock(stmt.thenBlock, thenKnown);
                forwardLocalsBlock(stmt.elseBlock, elseKnown);
                std::unordered_set<U32> written;
                collectWrittenLocals(stmt.thenBlock, written);
                collectWrittenLocals(stmt.elseBlock, written);
                for (const U32 lv : written) {
                    const auto tit = thenKnown.find(lv);
                    const auto eit = elseKnown.find(lv);
                    if (tit != thenKnown.end() && eit != elseKnown.end() &&
                        resolve(tit->second) == resolve(eit->second)) {
                        known[lv] = resolve(tit->second);
                    } else {
                        known.erase(lv);
                    }
                }
                out.push_back(std::move(stmt));
                continue;
            }
            if (stmt.kind == Stmt::Kind::While) {
                std::unordered_set<U32> written;
                collectWrittenLocals(stmt.condBlock, written);
                collectWrittenLocals(stmt.bodyBlock, written);
                for (const U32 lv : written) {
                    known.erase(lv);
                }
                auto condKnown = known;
                forwardLocalsBlock(stmt.condBlock, condKnown);
                stmt.whileCond = resolve(stmt.whileCond);
                auto bodyKnown = condKnown;
                forwardLocalsBlock(stmt.bodyBlock, bodyKnown);
                out.push_back(std::move(stmt));
                continue;
            }
            if (stmt.kind == Stmt::Kind::Return) {
                out.push_back(std::move(stmt));
                continue;
            }

            Inst& in = stmt.inst;
            for (ValueId& a : in.args) {
                a = resolve(a);
            }

            if (in.op == OpCode::LocalLoad) {
                if (const auto it = known.find(in.paramIndex); it != known.end()) {
                    remap[in.id] = resolve(it->second);
                    continue;
                }
                known[in.paramIndex] = in.id;
            } else if (in.op == OpCode::LocalStore) {
                if (const auto it = known.find(in.paramIndex); it != known.end() &&
                    resolve(it->second) == in.args[0]) {
                    continue;
                }
                known[in.paramIndex] = in.args[0];
            }

            out.push_back(std::move(stmt));
        }

        blk = std::move(out);
    }

    void eliminateDeadLocalStoresBlock(Block& blk, std::unordered_set<U32>& liveAfter) {
        std::vector<bool> keep(blk.size(), true);

        for (U64 idx = blk.size(); idx-- > 0;) {
            auto& stmt = blk[idx];
            if (stmt.kind == Stmt::Kind::Return) {
                liveAfter.clear();
                continue;
            }
            if (stmt.kind == Stmt::Kind::If) {
                auto thenLive = liveAfter;
                auto elseLive = liveAfter;
                eliminateDeadLocalStoresBlock(stmt.thenBlock, thenLive);
                eliminateDeadLocalStoresBlock(stmt.elseBlock, elseLive);
                liveAfter = std::move(thenLive);
                liveAfter.insert(elseLive.begin(), elseLive.end());
                continue;
            }
            if (stmt.kind == Stmt::Kind::While) {
                std::unordered_set<U32> loopReads;
                collectReadLocals(stmt.condBlock, loopReads);
                collectReadLocals(stmt.bodyBlock, loopReads);
                auto bodyLive = liveAfter;
                bodyLive.insert(loopReads.begin(), loopReads.end());
                eliminateDeadLocalStoresBlock(stmt.bodyBlock, bodyLive);

                auto condLive = liveAfter;
                condLive.insert(bodyLive.begin(), bodyLive.end());
                eliminateDeadLocalStoresBlock(stmt.condBlock, condLive);
                liveAfter = std::move(condLive);
                continue;
            }

            const Inst& in = stmt.inst;
            if (in.op == OpCode::LocalStore) {
                if (!liveAfter.contains(in.paramIndex)) {
                    keep[idx] = false;
                } else {
                    liveAfter.erase(in.paramIndex);
                }
            } else if (in.op == OpCode::LocalLoad) {
                liveAfter.insert(in.paramIndex);
            }
        }

        Block out;
        out.reserve(blk.size());
        for (U64 i = 0; i < blk.size(); ++i) {
            if (keep[i]) {
                out.push_back(std::move(blk[i]));
            }
        }
        blk = std::move(out);
    }

    void runFoldAndCse(Block& root) {
        remap.clear();
        consts.clear();
        boolConsts.clear();
        cmps.clear();
        addConsts.clear();
        f16Promotions.clear();
        vecExtracts.clear();
        std::unordered_map<CSEKey, ValueId, CSEKeyHash> cse;
        std::unordered_set<ValueId> fitsU32;
        std::unordered_map<ValueId, U64> u32Bounds;
        foldAndCseBlock(root, cse, fitsU32, u32Bounds);
    }

    ValueId emitOrCse(Block& out,
                      std::unordered_map<CSEKey, ValueId, CSEKeyHash>& cse,
                      std::unordered_set<ValueId>& fitsU32,
                      Inst inst) {
        if ((inst.op == OpCode::Add || inst.op == OpCode::Mul ||
             inst.op == OpCode::BitAnd || inst.op == OpCode::BitOr ||
             inst.op == OpCode::BitXor || inst.op == OpCode::Eq || inst.op == OpCode::Ne) &&
            inst.args.size() == 2 && inst.args[0] > inst.args[1]) {
            std::swap(inst.args[0], inst.args[1]);
        }
        const CSEKey key{inst.op, inst.type, inst.immU64, F64Bits(inst.immF64),
                         inst.paramIndex, inst.builtIn, inst.args};
        if (const auto it = cse.find(key); it != cse.end()) {
            return it->second;
        }
        inst.id = kernelIr->allocValue(inst.type);
        if (inst.op == OpCode::ConstInt) {
            consts[inst.id] = {true, inst.immU64, inst.type};
            if (inst.type == IRType::U64 && inst.immU64 <= 0xFFFFFFFFULL) {
                fitsU32.insert(inst.id);
            }
        } else if (inst.op == OpCode::ConstBool) {
            boolConsts[inst.id] = (inst.immU64 != 0);
        } else if (inst.op == OpCode::Cast && inst.type == IRType::U64) {
            const IRType st = kernelIr->typeOf(inst.args[0]);
            if (st == IRType::U8 || st == IRType::U16 || st == IRType::U32) {
                fitsU32.insert(inst.id);
            }
        } else {
            recordAddConst(inst);
        }
        cse[key] = inst.id;
        const ValueId id = inst.id;
        Stmt s;
        s.kind = Stmt::Kind::Inst;
        s.inst = std::move(inst);
        out.push_back(std::move(s));
        return id;
    }

    ValueId emitConstInt(Block& out,
                         std::unordered_map<CSEKey, ValueId, CSEKeyHash>& cse,
                         std::unordered_set<ValueId>& fitsU32,
                         const IRType type,
                         const U64 val) {
        Inst kInst{};
        kInst.op = OpCode::ConstInt;
        kInst.type = type;
        kInst.immU64 = val;
        return emitOrCse(out, cse, fitsU32, std::move(kInst));
    }

    void recordGuardFact(const ValueId condId,
                         std::unordered_set<ValueId>& targetFitsU32,
                         std::unordered_map<ValueId, U64>& targetU32Bounds) const {
        const auto cit = cmps.find(condId);
        if (cit == cmps.end()) {
            return;
        }
        const auto& c = cit->second;
        const IRType ta = kernelIr->typeOf(c.a);
        const IRType tb = kernelIr->typeOf(c.b);
        if (ta == IRType::U64 && tb == IRType::U64) {
            const auto cb = consts.find(c.b);
            if (c.op == OpCode::Lt) {
                if ((cb != consts.end() && cb->second.u64 <= 0x100000000ULL) ||
                    targetFitsU32.count(c.b)) {
                    targetFitsU32.insert(c.a);
                }
            } else if (c.op == OpCode::Le) {
                if ((cb != consts.end() && cb->second.u64 <= 0xFFFFFFFFULL) ||
                    targetFitsU32.count(c.b)) {
                    targetFitsU32.insert(c.a);
                }
            }
        } else if (ta == IRType::U32 && tb == IRType::U32) {
            const auto cb = consts.find(c.b);
            if (cb != consts.end()) {
                const U64 bound = TruncateInt(cb->second.u64, IRType::U32);
                U64 exclusive = 0;
                bool valid = false;
                if (c.op == OpCode::Lt) {
                    exclusive = bound;
                    valid = true;
                } else if (c.op == OpCode::Le && bound < 0xFFFFFFFFULL) {
                    exclusive = bound + 1ULL;
                    valid = true;
                }
                if (valid) {
                    const auto existing = targetU32Bounds.find(c.a);
                    if (existing == targetU32Bounds.end() || exclusive < existing->second) {
                        targetU32Bounds[c.a] = exclusive;
                    }
                }
            }
        }
    }

    void foldAndCseBlock(Block& blk,
                         std::unordered_map<CSEKey, ValueId, CSEKeyHash>& cse,
                         std::unordered_set<ValueId>& fitsU32,
                         std::unordered_map<ValueId, U64>& u32Bounds) {
        // Pre-scan for (x, d) pairs that have a Div(x, d) in this block so Mod(x, d)
        // appearing before Div(x, d) can still fuse into x - (x / d) * d.
        struct PairHash {
            std::size_t operator()(const std::pair<ValueId, ValueId>& p) const {
                const U64 key = (static_cast<U64>(p.first) << 32) | static_cast<U64>(p.second);
                return std::hash<U64>{}(key);
            }
        };
        std::unordered_set<std::pair<ValueId, ValueId>, PairHash> blockDivPairs;
        for (const auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst && s.inst.op == OpCode::Div &&
                IsIRUnsigned(s.inst.type) && s.inst.args.size() == 2) {
                blockDivPairs.insert({resolve(s.inst.args[0]), resolve(s.inst.args[1])});
            }
        }

        Block out;
        out.reserve(blk.size());

        for (auto& stmt : blk) {
            if (stmt.kind == Stmt::Kind::If) {
                stmt.cond = resolve(stmt.cond);
                auto thenCse = cse;
                auto elseCse = cse;
                auto thenFitsU32 = fitsU32;
                auto elseFitsU32 = fitsU32;
                auto thenU32Bounds = u32Bounds;
                auto elseU32Bounds = u32Bounds;
                recordGuardFact(stmt.cond, thenFitsU32, thenU32Bounds);
                foldAndCseBlock(stmt.thenBlock, thenCse, thenFitsU32, thenU32Bounds);
                foldAndCseBlock(stmt.elseBlock, elseCse, elseFitsU32, elseU32Bounds);
                out.push_back(std::move(stmt));
                continue;
            }
            if (stmt.kind == Stmt::Kind::While) {
                auto condCse = cse;
                auto condFitsU32 = fitsU32;
                auto condU32Bounds = u32Bounds;
                foldAndCseBlock(stmt.condBlock, condCse, condFitsU32, condU32Bounds);
                stmt.whileCond = resolve(stmt.whileCond);
                auto bodyCse = condCse;
                auto bodyFitsU32 = condFitsU32;
                auto bodyU32Bounds = condU32Bounds;
                recordGuardFact(stmt.whileCond, bodyFitsU32, bodyU32Bounds);
                foldAndCseBlock(stmt.bodyBlock, bodyCse, bodyFitsU32, bodyU32Bounds);
                out.push_back(std::move(stmt));
                continue;
            }
            if (stmt.kind == Stmt::Kind::Return) {
                out.push_back(std::move(stmt));
                continue;
            }

            Inst& in = stmt.inst;
            for (ValueId& a : in.args) {
                a = resolve(a);
            }

            if (in.op == OpCode::ConstInt) {
                consts[in.id] = {true, in.immU64, in.type};
                if (in.type == IRType::U64 && in.immU64 <= 0xFFFFFFFFULL) {
                    fitsU32.insert(in.id);
                }
            } else if (in.op == OpCode::ConstBool) {
                boolConsts[in.id] = (in.immU64 != 0);
            } else if (in.op == OpCode::Gt || in.op == OpCode::Ge ||
                       in.op == OpCode::Lt || in.op == OpCode::Le) {
                cmps[in.id] = {in.op, in.args[0], in.args[1]};
            }

            if (in.op == OpCode::Add && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                if (c0 != consts.end() && c1 != consts.end()) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(c0->second.u64 + c1->second.u64, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (c1 != consts.end() && TruncateInt(c1->second.u64, in.type) == 0) {
                    remap[in.id] = in.args[0];
                    continue;
                } else if (c0 != consts.end() && TruncateInt(c0->second.u64, in.type) == 0) {
                    remap[in.id] = in.args[1];
                    continue;
                } else if (c1 != consts.end()) {
                    if (const auto a0 = addConsts.find(in.args[0]); a0 != addConsts.end()) {
                        const U64 sum = TruncateInt(a0->second.imm + c1->second.u64, in.type);
                        if (sum == 0) {
                            remap[in.id] = a0->second.base;
                            continue;
                        }
                        in.args[0] = a0->second.base;
                        in.args[1] = emitConstInt(out, cse, fitsU32, in.type, sum);
                    }
                } else if (c0 != consts.end()) {
                    if (const auto a1 = addConsts.find(in.args[1]); a1 != addConsts.end()) {
                        const U64 sum = TruncateInt(c0->second.u64 + a1->second.imm, in.type);
                        if (sum == 0) {
                            remap[in.id] = a1->second.base;
                            continue;
                        }
                        in.args[0] = a1->second.base;
                        in.args[1] = emitConstInt(out, cse, fitsU32, in.type, sum);
                    }
                } else {
                    const auto a0 = addConsts.find(in.args[0]);
                    const auto a1 = addConsts.find(in.args[1]);
                    if (a0 != addConsts.end() && a1 != addConsts.end()) {
                        const ValueId sumBase = emitOrCse(out, cse, fitsU32,
                                                          Inst{kInvalidValue, OpCode::Add, in.type,
                                                               {a0->second.base, a1->second.base}});
                        const U64 sumImm = TruncateInt(a0->second.imm + a1->second.imm, in.type);
                        if (sumImm == 0) {
                            remap[in.id] = sumBase;
                            continue;
                        }
                        in.args[0] = sumBase;
                        in.args[1] = emitConstInt(out, cse, fitsU32, in.type, sumImm);
                    } else if (a0 != addConsts.end()) {
                        const ValueId sumBase = emitOrCse(out, cse, fitsU32,
                                                          Inst{kInvalidValue, OpCode::Add, in.type,
                                                               {a0->second.base, in.args[1]}});
                        in.args[0] = sumBase;
                        in.args[1] = emitConstInt(out, cse, fitsU32, in.type, a0->second.imm);
                    } else if (a1 != addConsts.end()) {
                        const ValueId sumBase = emitOrCse(out, cse, fitsU32,
                                                          Inst{kInvalidValue, OpCode::Add, in.type,
                                                               {in.args[0], a1->second.base}});
                        in.args[0] = sumBase;
                        in.args[1] = emitConstInt(out, cse, fitsU32, in.type, a1->second.imm);
                    }
                }
            } else if (in.op == OpCode::Sub && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                if (c0 != consts.end() && c1 != consts.end()) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(c0->second.u64 - c1->second.u64, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (c1 != consts.end() && TruncateInt(c1->second.u64, in.type) == 0) {
                    remap[in.id] = in.args[0];
                    continue;
                }
            } else if (in.op == OpCode::Mul && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                if (c0 != consts.end() && c1 != consts.end()) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(c0->second.u64 * c1->second.u64, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if ((c1 != consts.end() && TruncateInt(c1->second.u64, in.type) == 0) ||
                           (c0 != consts.end() && TruncateInt(c0->second.u64, in.type) == 0)) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = 0;
                    in.args.clear();
                    consts[in.id] = {true, 0, in.type};
                } else if (c1 != consts.end() && TruncateInt(c1->second.u64, in.type) == 1) {
                    remap[in.id] = in.args[0];
                    continue;
                } else if (c0 != consts.end() && TruncateInt(c0->second.u64, in.type) == 1) {
                    remap[in.id] = in.args[1];
                    continue;
                } else if (c1 != consts.end() || c0 != consts.end()) {
                    const ValueId varArg = (c1 != consts.end()) ? in.args[0] : in.args[1];
                    const U64 factor = TruncateInt((c1 != consts.end()) ? c1->second.u64 : c0->second.u64, in.type);
                    if (const auto ac = addConsts.find(varArg); ac != addConsts.end()) {
                        ValueId scaledBase = kInvalidValue;
                        if (isPow2(factor) && IsIRUnsigned(in.type)) {
                            const U64 shift = static_cast<U64>(std::countr_zero(factor));
                            const ValueId shiftConst = emitConstInt(out, cse, fitsU32, in.type, shift);
                            scaledBase = emitOrCse(out, cse, fitsU32,
                                                   Inst{kInvalidValue, OpCode::Shl, in.type, {ac->second.base, shiftConst}});
                        } else {
                            const ValueId factorConst = emitConstInt(out, cse, fitsU32, in.type, factor);
                            scaledBase = emitOrCse(out, cse, fitsU32,
                                                   Inst{kInvalidValue, OpCode::Mul, in.type, {ac->second.base, factorConst}});
                        }
                        const U64 scaledImm = TruncateInt(ac->second.imm * factor, in.type);
                        if (scaledImm == 0) {
                            remap[in.id] = scaledBase;
                            continue;
                        }
                        in.op = OpCode::Add;
                        in.args = {scaledBase, emitConstInt(out, cse, fitsU32, in.type, scaledImm)};
                    } else if (isPow2(factor) && IsIRUnsigned(in.type)) {
                        const U64 k = static_cast<U64>(std::countr_zero(factor));
                        in.op = OpCode::Shl;
                        in.args[0] = varArg;
                        in.args[1] = emitConstInt(out, cse, fitsU32, in.type, k);
                    }
                }
            } else if (in.op == OpCode::Shl && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                const U64 bits = static_cast<U64>(IRTypeSize(in.type)) * 8ULL;
                if (c1 != consts.end() && c1->second.u64 == 0) {
                    remap[in.id] = in.args[0];
                    continue;
                }
                if (c0 != consts.end() && c1 != consts.end() && c1->second.u64 < bits) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(c0->second.u64 << c1->second.u64, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (c1 != consts.end() && c1->second.u64 < bits) {
                    if (const auto ac = addConsts.find(in.args[0]); ac != addConsts.end()) {
                        const U64 shift = c1->second.u64;
                        const ValueId shiftConst = emitConstInt(out, cse, fitsU32, in.type, shift);
                        const ValueId shiftedBase = emitOrCse(out, cse, fitsU32,
                                                              Inst{kInvalidValue, OpCode::Shl, in.type,
                                                                   {ac->second.base, shiftConst}});
                        const U64 shiftedImm = TruncateInt(ac->second.imm << shift, in.type);
                        if (shiftedImm == 0) {
                            remap[in.id] = shiftedBase;
                            continue;
                        }
                        in.op = OpCode::Add;
                        in.args = {shiftedBase, emitConstInt(out, cse, fitsU32, in.type, shiftedImm)};
                    }
                }
            } else if (in.op == OpCode::Shr && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                const U64 bits = static_cast<U64>(IRTypeSize(in.type)) * 8ULL;
                if (c1 != consts.end() && c1->second.u64 == 0) {
                    remap[in.id] = in.args[0];
                    continue;
                }
                if (c0 != consts.end() && c1 != consts.end() && c1->second.u64 < bits && IsIRUnsigned(in.type)) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(TruncateInt(c0->second.u64, in.type) >> c1->second.u64, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                }
            } else if ((in.op == OpCode::BitOr || in.op == OpCode::BitXor) && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                if (c0 != consts.end() && c1 != consts.end()) {
                    const OpCode op = in.op;
                    const U64 a = TruncateInt(c0->second.u64, in.type);
                    const U64 b = TruncateInt(c1->second.u64, in.type);
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(op == OpCode::BitOr ? (a | b) : (a ^ b), in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (c1 != consts.end() && TruncateInt(c1->second.u64, in.type) == 0) {
                    remap[in.id] = in.args[0];
                    continue;
                } else if (c0 != consts.end() && TruncateInt(c0->second.u64, in.type) == 0) {
                    remap[in.id] = in.args[1];
                    continue;
                }
            } else if (in.op == OpCode::BitAnd && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                if (c0 != consts.end() && c1 != consts.end()) {
                    const U64 a = TruncateInt(c0->second.u64, in.type);
                    const U64 b = TruncateInt(c1->second.u64, in.type);
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(a & b, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if ((c1 != consts.end() && TruncateInt(c1->second.u64, in.type) == 0) ||
                           (c0 != consts.end() && TruncateInt(c0->second.u64, in.type) == 0)) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = 0;
                    in.args.clear();
                    consts[in.id] = {true, 0, in.type};
                }
            } else if ((in.op == OpCode::Eq || in.op == OpCode::Ne ||
                        in.op == OpCode::Lt || in.op == OpCode::Le ||
                        in.op == OpCode::Gt || in.op == OpCode::Ge) &&
                       in.args.size() == 2 && IsIRInt(kernelIr->typeOf(in.args[0]))) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                if (c0 != consts.end() && c1 != consts.end()) {
                    const IRType ot = kernelIr->typeOf(in.args[0]);
                    bool folded = false;
                    if (IsIRSigned(ot)) {
                        const I64 a = static_cast<I64>(TruncateInt(c0->second.u64, ot));
                        const I64 b = static_cast<I64>(TruncateInt(c1->second.u64, ot));
                        folded = (in.op == OpCode::Eq) ? (a == b) :
                                 (in.op == OpCode::Ne) ? (a != b) :
                                 (in.op == OpCode::Lt) ? (a < b) :
                                 (in.op == OpCode::Le) ? (a <= b) :
                                 (in.op == OpCode::Gt) ? (a > b) : (a >= b);
                    } else {
                        const U64 a = TruncateInt(c0->second.u64, ot);
                        const U64 b = TruncateInt(c1->second.u64, ot);
                        folded = (in.op == OpCode::Eq) ? (a == b) :
                                 (in.op == OpCode::Ne) ? (a != b) :
                                 (in.op == OpCode::Lt) ? (a < b) :
                                 (in.op == OpCode::Le) ? (a <= b) :
                                 (in.op == OpCode::Gt) ? (a > b) : (a >= b);
                    }
                    in.op = OpCode::ConstBool;
                    in.immU64 = folded ? 1 : 0;
                    in.args.clear();
                    boolConsts[in.id] = folded;
                }
            } else if ((in.op == OpCode::Min || in.op == OpCode::Max) &&
                       in.args.size() == 2 && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                if (in.args[0] == in.args[1]) {
                    remap[in.id] = in.args[0];
                    continue;
                }
                if (c0 != consts.end() && c1 != consts.end()) {
                    const OpCode op = in.op;
                    U64 folded = 0;
                    if (IsIRSigned(in.type)) {
                        const I64 a = static_cast<I64>(TruncateInt(c0->second.u64, in.type));
                        const I64 b = static_cast<I64>(TruncateInt(c1->second.u64, in.type));
                        folded = static_cast<U64>((op == OpCode::Min) ? std::min(a, b) : std::max(a, b));
                    } else {
                        const U64 a = TruncateInt(c0->second.u64, in.type);
                        const U64 b = TruncateInt(c1->second.u64, in.type);
                        folded = (op == OpCode::Min) ? std::min(a, b) : std::max(a, b);
                    }
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(folded, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (IsIRUnsigned(in.type)) {
                    const bool c0Zero = (c0 != consts.end() && TruncateInt(c0->second.u64, in.type) == 0);
                    const bool c1Zero = (c1 != consts.end() && TruncateInt(c1->second.u64, in.type) == 0);
                    if (in.op == OpCode::Max && c1Zero) {
                        remap[in.id] = in.args[0];
                        continue;
                    }
                    if (in.op == OpCode::Max && c0Zero) {
                        remap[in.id] = in.args[1];
                        continue;
                    }
                    if (in.op == OpCode::Min && (c0Zero || c1Zero)) {
                        in.op = OpCode::ConstInt;
                        in.immU64 = 0;
                        in.args.clear();
                        consts[in.id] = {true, 0, in.type};
                    }
                }
            } else if (in.op == OpCode::Select) {
                if (in.args[1] == in.args[2]) {
                    remap[in.id] = in.args[1];
                    continue;
                }
                if (const auto bc = boolConsts.find(in.args[0]); bc != boolConsts.end()) {
                    remap[in.id] = bc->second ? in.args[1] : in.args[2];
                    continue;
                }
            } else if (in.op == OpCode::Div && IsIRUnsigned(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                const U64 d1 = (c1 != consts.end()) ? TruncateInt(c1->second.u64, in.type) : 0;
                if (c0 != consts.end() && c1 != consts.end() && d1 != 0) {
                    const U64 d0 = TruncateInt(c0->second.u64, in.type);
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(d0 / d1, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (c1 != consts.end() && d1 == 1) {
                    remap[in.id] = in.args[0];
                    continue;
                } else if (c1 != consts.end() && isPow2(d1)) {
                    const U64 k = static_cast<U64>(std::countr_zero(d1));
                    in.op = OpCode::Shr;
                    in.args[1] = emitConstInt(out, cse, fitsU32, in.type, k);
                } else if (in.type == IRType::U64 &&
                           fitsU32.count(in.args[0]) && fitsU32.count(in.args[1])) {
                    const ValueId origA = in.args[0];
                    const ValueId origB = in.args[1];
                    const ValueId a32 = emitOrCse(out, cse, fitsU32,
                                                  Inst{kInvalidValue, OpCode::Cast, IRType::U32, {origA}});
                    const ValueId b32 = emitOrCse(out, cse, fitsU32,
                                                  Inst{kInvalidValue, OpCode::Cast, IRType::U32, {origB}});
                    const ValueId q32 = emitOrCse(out, cse, fitsU32,
                                                  Inst{kInvalidValue, OpCode::Div, IRType::U32, {a32, b32}});
                    in.op = OpCode::Cast;
                    in.args = {q32};
                    // Register Div(origA, origB) -> in.id only if not already present (preserving
                    // the surviving CSE leader when a duplicate narrowed Div is later eliminated).
                    const CSEKey origDivKey{OpCode::Div, IRType::U64, 0, 0, 0, BuiltInKind::GidX, {origA, origB}};
                    cse.emplace(origDivKey, in.id);
                }
            } else if (in.op == OpCode::Mod && IsIRUnsigned(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                const U64 d1 = (c1 != consts.end()) ? TruncateInt(c1->second.u64, in.type) : 0;
                if (c0 != consts.end() && c1 != consts.end() && d1 != 0) {
                    const U64 d0 = TruncateInt(c0->second.u64, in.type);
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(d0 % d1, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (c1 != consts.end() && d1 == 1) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = 0;
                    in.args.clear();
                    consts[in.id] = {true, 0, in.type};
                } else if (c1 != consts.end() && isPow2(d1)) {
                    in.op = OpCode::BitAnd;
                    in.args[1] = emitConstInt(out, cse, fitsU32, in.type, d1 - 1);
                } else {
                    // Div/Mod fusion: if Div(x, d) is already in scope or later in this block,
                    // rewrite Mod(x, d) -> x - (x / d) * d to avoid a second hardware division.
                    const ValueId x = in.args[0];
                    const ValueId d = in.args[1];
                    const CSEKey divKey{OpCode::Div, in.type, 0, 0, 0, BuiltInKind::GidX, {x, d}};
                    ValueId qId = kInvalidValue;
                    if (const auto dit = cse.find(divKey); dit != cse.end()) {
                        qId = resolve(dit->second);
                    } else if (blockDivPairs.count({x, d})) {
                        if (in.type == IRType::U64 && fitsU32.count(x) && fitsU32.count(d)) {
                            const ValueId a32 = emitOrCse(out, cse, fitsU32,
                                                          Inst{kInvalidValue, OpCode::Cast, IRType::U32, {x}});
                            const ValueId b32 = emitOrCse(out, cse, fitsU32,
                                                          Inst{kInvalidValue, OpCode::Cast, IRType::U32, {d}});
                            const ValueId q32 = emitOrCse(out, cse, fitsU32,
                                                          Inst{kInvalidValue, OpCode::Div, IRType::U32, {a32, b32}});
                            qId = emitOrCse(out, cse, fitsU32,
                                            Inst{kInvalidValue, OpCode::Cast, IRType::U64, {q32}});
                            cse[divKey] = qId;
                        } else {
                            qId = emitOrCse(out, cse, fitsU32,
                                            Inst{kInvalidValue, OpCode::Div, in.type, {x, d}});
                        }
                    }
                    if (qId != kInvalidValue) {
                        const ValueId prod = emitOrCse(out, cse, fitsU32,
                                                       Inst{kInvalidValue, OpCode::Mul, in.type, {qId, d}});
                        in.op = OpCode::Sub;
                        in.args = {x, prod};
                    } else if (in.type == IRType::U64 && fitsU32.count(x) && fitsU32.count(d)) {
                        const ValueId a32 = emitOrCse(out, cse, fitsU32,
                                                      Inst{kInvalidValue, OpCode::Cast, IRType::U32, {x}});
                        const ValueId b32 = emitOrCse(out, cse, fitsU32,
                                                      Inst{kInvalidValue, OpCode::Cast, IRType::U32, {d}});
                        const ValueId r32 = emitOrCse(out, cse, fitsU32,
                                                      Inst{kInvalidValue, OpCode::Mod, IRType::U32, {a32, b32}});
                        in.op = OpCode::Cast;
                        in.args = {r32};
                    }
                }
            } else if (in.op == OpCode::Cast && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                if (c0 != consts.end()) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(c0->second.u64, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (in.type == IRType::U64 && kernelIr->typeOf(in.args[0]) == IRType::U32) {
                    // When x < bound and bound + c <= 2^32, U64(x + c) == U64(x) + c with zero wrap,
                    // exposing constant offsets for address folding in unrolled U32-indexed loops.
                    if (const auto ac = addConsts.find(in.args[0]); ac != addConsts.end()) {
                        const auto bit = u32Bounds.find(ac->second.base);
                        if (bit != u32Bounds.end() &&
                            ac->second.imm <= 0x100000000ULL - bit->second) {
                            const ValueId widenedBase = emitOrCse(out, cse, fitsU32,
                                                                  Inst{kInvalidValue, OpCode::Cast, IRType::U64,
                                                                       {ac->second.base}});
                            const ValueId immU64 = emitConstInt(out, cse, fitsU32, IRType::U64, ac->second.imm);
                            in.op = OpCode::Add;
                            in.args = {widenedBase, immU64};
                        }
                    }
                }
            } else if (in.op == OpCode::Cast && in.type == IRType::F32 &&
                       kernelIr->typeOf(in.args[0]) == IRType::F16) {
                f16Promotions[in.id] = in.args[0];
            } else if (in.op == OpCode::Cast && in.type == IRType::F16 &&
                       kernelIr->typeOf(in.args[0]) == IRType::F32) {
                if (const auto pit = f16Promotions.find(in.args[0]); pit != f16Promotions.end()) {
                    remap[in.id] = pit->second;
                    continue;
                }
            } else if (in.op == OpCode::VecExtract) {
                vecExtracts[in.id] = {in.args[0], in.immU64};
            } else if (in.op == OpCode::VecMake && in.args.size() == 2) {
                const auto e0 = vecExtracts.find(in.args[0]);
                const auto e1 = vecExtracts.find(in.args[1]);
                if (e0 != vecExtracts.end() && e1 != vecExtracts.end() &&
                    e0->second.first == e1->second.first &&
                    e0->second.second == 0 && e1->second.second == 1 &&
                    kernelIr->typeOf(e0->second.first) == in.type) {
                    remap[in.id] = e0->second.first;
                    continue;
                }
            }

            // Record Add(base, const) relationships after algebraic rewrites.
            recordAddConst(in);

            // Track U64 values mathematically proven to fit in U32.
            if (in.id != kInvalidValue && in.type == IRType::U64) {
                if (in.op == OpCode::ConstInt && in.immU64 <= 0xFFFFFFFFULL) {
                    fitsU32.insert(in.id);
                } else if (in.op == OpCode::BuiltIn &&
                           (in.builtIn == BuiltInKind::LidX || in.builtIn == BuiltInKind::LidY ||
                            in.builtIn == BuiltInKind::LidZ || in.builtIn == BuiltInKind::WdimX ||
                            in.builtIn == BuiltInKind::WdimY || in.builtIn == BuiltInKind::WdimZ)) {
                    fitsU32.insert(in.id);
                } else if (in.op == OpCode::Cast) {
                    const IRType st = kernelIr->typeOf(in.args[0]);
                    if (st == IRType::U8 || st == IRType::U16 || st == IRType::U32) {
                        fitsU32.insert(in.id);
                    }
                } else if (in.op == OpCode::BitAnd || in.op == OpCode::Mod) {
                    if (fitsU32.count(in.args[0]) || fitsU32.count(in.args[1])) {
                        fitsU32.insert(in.id);
                    }
                } else if (in.op == OpCode::Div) {
                    if (fitsU32.count(in.args[0])) {
                        fitsU32.insert(in.id);
                    }
                } else if (in.op == OpCode::Shr) {
                    const auto cs = consts.find(in.args[1]);
                    if (fitsU32.count(in.args[0]) || (cs != consts.end() && cs->second.u64 >= 32)) {
                        fitsU32.insert(in.id);
                    }
                }
            }

            if (IsPureOp(in.op) && in.id != kInvalidValue) {
                if ((in.op == OpCode::Add || in.op == OpCode::Mul ||
                     in.op == OpCode::BitAnd || in.op == OpCode::BitOr ||
                     in.op == OpCode::BitXor || in.op == OpCode::Eq || in.op == OpCode::Ne) &&
                    in.args.size() == 2 && in.args[0] > in.args[1]) {
                    std::swap(in.args[0], in.args[1]);
                }
                const CSEKey key{in.op, in.type, in.immU64, F64Bits(in.immF64),
                                 in.paramIndex, in.builtIn, in.args};
                if (const auto it = cse.find(key); it != cse.end()) {
                    remap[in.id] = it->second;
                    continue;
                }
                cse[key] = in.id;
            }

            out.push_back(std::move(stmt));
        }

        blk = std::move(out);
    }

    static void collectDefinedIn(const Block& blk, std::unordered_set<ValueId>& defs) {
        for (const auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst && s.inst.id != kInvalidValue) {
                defs.insert(s.inst.id);
            } else if (s.kind == Stmt::Kind::If) {
                collectDefinedIn(s.thenBlock, defs);
                collectDefinedIn(s.elseBlock, defs);
            } else if (s.kind == Stmt::Kind::While) {
                collectDefinedIn(s.condBlock, defs);
                collectDefinedIn(s.bodyBlock, defs);
            }
        }
    }

    static void collectConstInts(const Block& blk, std::unordered_map<ValueId, U64>& knownConsts) {
        for (const auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst && s.inst.op == OpCode::ConstInt && s.inst.id != kInvalidValue) {
                knownConsts[s.inst.id] = s.inst.immU64;
            } else if (s.kind == Stmt::Kind::If) {
                collectConstInts(s.thenBlock, knownConsts);
                collectConstInts(s.elseBlock, knownConsts);
            } else if (s.kind == Stmt::Kind::While) {
                collectConstInts(s.condBlock, knownConsts);
                collectConstInts(s.bodyBlock, knownConsts);
            }
        }
    }

    void licmBlock(Block& blk) {
        std::unordered_map<ValueId, U64> knownConsts;
        collectConstInts(kernelIr->body, knownConsts);
        licmBlockImpl(blk, knownConsts);
    }

    void licmBlockImpl(Block& blk, const std::unordered_map<ValueId, U64>& knownConsts) {
        Block out;
        out.reserve(blk.size());

        for (auto& stmt : blk) {
            if (stmt.kind == Stmt::Kind::If) {
                licmBlockImpl(stmt.thenBlock, knownConsts);
                licmBlockImpl(stmt.elseBlock, knownConsts);
                out.push_back(std::move(stmt));
                continue;
            }
            if (stmt.kind == Stmt::Kind::While) {
                licmBlockImpl(stmt.condBlock, knownConsts);
                licmBlockImpl(stmt.bodyBlock, knownConsts);

                std::unordered_set<ValueId> loopDefs;
                collectDefinedIn(stmt.condBlock, loopDefs);
                collectDefinedIn(stmt.bodyBlock, loopDefs);

                std::unordered_set<U32> loopWrittenLocals;
                collectWrittenLocals(stmt.condBlock, loopWrittenLocals);
                collectWrittenLocals(stmt.bodyBlock, loopWrittenLocals);

                // Collect pure constants defined directly in condBlock or bodyBlock so they can be
                // hoisted on demand whenever a loop-invariant instruction references them.
                std::unordered_map<ValueId, Inst> topLevelConsts;
                for (const auto& cs : stmt.condBlock) {
                    if (cs.kind == Stmt::Kind::Inst && IsConstOp(cs.inst.op) && cs.inst.id != kInvalidValue) {
                        topLevelConsts[cs.inst.id] = cs.inst;
                    }
                }
                for (const auto& bs : stmt.bodyBlock) {
                    if (bs.kind == Stmt::Kind::Inst && IsConstOp(bs.inst.op) && bs.inst.id != kInvalidValue) {
                        topLevelConsts[bs.inst.id] = bs.inst;
                    }
                }

                std::unordered_set<ValueId> hoistedConsts;
                auto hoistFrom = [&](Block& region, const bool alwaysExecutes) -> bool {
                    bool movedAny = false;
                    Block remaining;
                    remaining.reserve(region.size());
                    for (auto& bs : region) {
                        bool canHoist = false;
                        if (bs.kind == Stmt::Kind::Inst && bs.inst.id != kInvalidValue &&
                            bs.inst.type != IRType::Bool) {
                            if (bs.inst.op == OpCode::LocalLoad) {
                                canHoist = !loopWrittenLocals.contains(bs.inst.paramIndex);
                            } else if (IsPureOp(bs.inst.op) && !IsConstOp(bs.inst.op)) {
                                if (bs.inst.op == OpCode::Div || bs.inst.op == OpCode::Mod) {
                                    if (alwaysExecutes) {
                                        canHoist = true;
                                    } else if (bs.inst.args.size() >= 2) {
                                        const auto kit = knownConsts.find(bs.inst.args[1]);
                                        if (kit != knownConsts.end()) {
                                            const U64 divisor = TruncateInt(kit->second, bs.inst.type);
                                            canHoist = divisor != 0 &&
                                                       (!IsIRSigned(bs.inst.type) || static_cast<I64>(divisor) != -1);
                                        }
                                    }
                                } else if (bs.inst.op == OpCode::Cast && !alwaysExecutes &&
                                           !bs.inst.args.empty() &&
                                           IsIRFloat(kernelIr->typeOf(bs.inst.args[0])) &&
                                           IsIRInt(bs.inst.type)) {
                                    canHoist = false;
                                } else {
                                    canHoist = true;
                                }
                            }
                        }
                        if (canHoist) {
                            bool inv = true;
                            for (const ValueId a : bs.inst.args) {
                                if (loopDefs.contains(a) && !topLevelConsts.contains(a)) {
                                    inv = false;
                                    break;
                                }
                            }
                            if (inv) {
                                // Hoist any top-level loop constants this instruction depends on so
                                // def-before-use dominance holds outside and inside the loop.
                                for (const ValueId a : bs.inst.args) {
                                    if (loopDefs.contains(a) && topLevelConsts.contains(a)) {
                                        Stmt cStmt;
                                        cStmt.kind = Stmt::Kind::Inst;
                                        cStmt.inst = topLevelConsts[a];
                                        out.push_back(std::move(cStmt));
                                        loopDefs.erase(a);
                                        topLevelConsts.erase(a);
                                        hoistedConsts.insert(a);
                                    }
                                }
                                loopDefs.erase(bs.inst.id);
                                out.push_back(std::move(bs));
                                movedAny = true;
                                continue;
                            }
                        }
                        remaining.push_back(std::move(bs));
                    }
                    region = std::move(remaining);
                    return movedAny;
                };

                bool changed = true;
                while (changed) {
                    changed = false;
                    changed |= hoistFrom(stmt.condBlock, true);
                    changed |= hoistFrom(stmt.bodyBlock, false);
                }

                // Strip any top-level constants that were hoisted earlier in this loop.
                auto stripHoisted = [&](Block& region) {
                    if (hoistedConsts.empty()) {
                        return;
                    }
                    Block cleaned;
                    cleaned.reserve(region.size());
                    for (auto& bs : region) {
                        if (bs.kind == Stmt::Kind::Inst && bs.inst.id != kInvalidValue &&
                            hoistedConsts.contains(bs.inst.id)) {
                            continue;
                        }
                        cleaned.push_back(std::move(bs));
                    }
                    region = std::move(cleaned);
                };
                stripHoisted(stmt.condBlock);
                stripHoisted(stmt.bodyBlock);

                out.push_back(std::move(stmt));
                continue;
            }
            out.push_back(std::move(stmt));
        }

        blk = std::move(out);
    }

    // Find a point where both sets of inputs are available and neither result
    // has been used. Only arithmetic moves, never the intervening loads or stores.
    static bool canPackHalf(const Block& blk, U64 lo, U64 hi, U64& at) {
        const auto& first = blk[lo].inst;
        const auto& second = blk[hi].inst;
        if (first.op != second.op || std::ranges::find(second.args, first.id) != second.args.end()) {
            return false;
        }

        at = lo + 1;
        U64 firstUse = hi;
        for (U64 i = at; i < hi; ++i) {
            const auto& in = blk[i].inst;
            if (std::ranges::find(in.args, first.id) != in.args.end()) {
                firstUse = std::min(firstUse, i);
            }
            if (std::ranges::find(second.args, in.id) != second.args.end()) {
                at = i + 1;
            }
        }
        return at <= firstUse;
    }

    bool packHalfBlock(Block& blk) {
        Block out;
        U64 start = 0;
        U64 pending = blk.size();
        bool changed = false;
        for (U64 i = 0; i < blk.size(); ++i) {
            auto& s = blk[i];
            if (s.kind != Stmt::Kind::Inst || s.inst.op == OpCode::Barrier) {
                pending = blk.size();
                if (s.kind == Stmt::Kind::If) {
                    changed |= packHalfBlock(s.thenBlock);
                    changed |= packHalfBlock(s.elseBlock);
                } else if (s.kind == Stmt::Kind::While) {
                    changed |= packHalfBlock(s.condBlock);
                    changed |= packHalfBlock(s.bodyBlock);
                }
                continue;
            }
            if (s.inst.type != IRType::F16 || !IsHalfArithmetic(s.inst)) {
                continue;
            }
            U64 at;
            if (pending == blk.size() || !canPackHalf(blk, pending, i, at)) {
                pending = i;
                continue;
            }

            auto& lo = blk[pending];
            for (U64 j = start; j < at; ++j) {
                if (j != pending) {
                    out.push_back(std::move(blk[j]));
                }
            }
            Inst pair{kInvalidValue, s.inst.op, IRType::F16x2};
            for (U64 j = 0; j < s.inst.args.size(); ++j) {
                Inst lanes{kInvalidValue, OpCode::VecMake, IRType::F16x2, {lo.inst.args[j], s.inst.args[j]}};
                pair.args.push_back(kernelIr->emit(out, std::move(lanes)));
            }
            const ValueId result = kernelIr->emit(out, std::move(pair));
            lo.inst = Inst{lo.inst.id, OpCode::VecExtract, IRType::F16, {result}, 0};
            s.inst = Inst{s.inst.id, OpCode::VecExtract, IRType::F16, {result}, 1};
            out.push_back(std::move(lo));
            out.push_back(std::move(s));
            for (U64 j = at; j < i; ++j) {
                out.push_back(std::move(blk[j]));
            }
            start = i + 1;
            pending = blk.size();
            changed = true;
        }
        if (start != 0) {
            for (U64 i = start; i < blk.size(); ++i) {
                out.push_back(std::move(blk[i]));
            }
            blk = std::move(out);
        }
        return changed;
    }

    // Record scalar F32/F64 Mul values (and their exact negations) across the kernel so
    // sums of two products stay uncontracted even when one product is reused, negated, or
    // defined in an outer block or before a barrier.
    static void collectProducts(const Block& blk, std::vector<bool>& productValues) {
        for (const auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst) {
                const auto& in = s.inst;
                if (in.id == kInvalidValue || in.id >= productValues.size() ||
                    (in.type != IRType::F32 && in.type != IRType::F64)) {
                    continue;
                }
                if (in.op == OpCode::Mul) {
                    productValues[in.id] = true;
                } else if (in.op == OpCode::Neg && !in.args.empty() &&
                           in.args[0] < productValues.size() && productValues[in.args[0]]) {
                    productValues[in.id] = true;
                }
            } else if (s.kind == Stmt::Kind::If) {
                collectProducts(s.thenBlock, productValues);
                collectProducts(s.elseBlock, productValues);
            } else if (s.kind == Stmt::Kind::While) {
                collectProducts(s.condBlock, productValues);
                collectProducts(s.bodyBlock, productValues);
            }
        }
    }

    // Only contract a product whose sole consumer is an add in the same straight-line
    // region. A second use anywhere in the kernel can observe the rounded product.
    // A sum of two products stays as it is. Rounding only one of them would leave a
    // remainder where they cancel, as in the imaginary part of a value times its conjugate.
    static bool contractMulAddsBlock(Block& blk,
                                     const std::vector<U64>& uses,
                                     const std::vector<bool>& productValues,
                                     std::vector<const Inst*>& productInst,
                                     std::vector<U64>& productRegion,
                                     U64& region) {
        U64 currentRegion = region++;
        bool changed = false;
        for (auto& s : blk) {
            if (s.kind != Stmt::Kind::Inst || s.inst.op == OpCode::Barrier) {
                if (s.kind == Stmt::Kind::If) {
                    changed |= contractMulAddsBlock(s.thenBlock, uses, productValues, productInst, productRegion, region);
                    changed |= contractMulAddsBlock(s.elseBlock, uses, productValues, productInst, productRegion, region);
                } else if (s.kind == Stmt::Kind::While) {
                    changed |= contractMulAddsBlock(s.condBlock, uses, productValues, productInst, productRegion, region);
                    changed |= contractMulAddsBlock(s.bodyBlock, uses, productValues, productInst, productRegion, region);
                }
                currentRegion = region++;
                continue;
            }

            auto& in = s.inst;
            if (in.type != IRType::F32 && in.type != IRType::F64) {
                continue;
            }
            if (in.op == OpCode::Mul && in.id != kInvalidValue && in.id < uses.size() &&
                uses[in.id] == 1 && in.args.size() == 2) {
                productInst[in.id] = &in;
                productRegion[in.id] = currentRegion;
            } else if (in.op == OpCode::Add && in.args.size() == 2) {
                for (U64 i = 0; i < 2; ++i) {
                    const ValueId candidate = in.args[i];
                    const ValueId other = in.args[1 - i];
                    if (candidate >= productInst.size() || productRegion[candidate] != currentRegion ||
                        (other < productValues.size() && productValues[other])) {
                        continue;
                    }
                    const auto& product = *productInst[candidate];
                    in.op = OpCode::MulAdd;
                    in.args = {product.args[0], product.args[1], other};
                    changed = true;
                    break;
                }
            }
        }

        return changed;
    }

    // Correctly rounded division and square root can expand into sequences with
    // conditional slow paths in target codegen. Expose independent global reads
    // before those branches so hardware can overlap their latency.
    static void scheduleReadsBlock(Block& blk, std::vector<bool>& delayed) {
        for (U64 i = 0; i < blk.size();) {
            auto& s = blk[i];
            if (s.kind == Stmt::Kind::If) {
                scheduleReadsBlock(s.thenBlock, delayed);
                scheduleReadsBlock(s.elseBlock, delayed);
            } else if (s.kind == Stmt::Kind::While) {
                scheduleReadsBlock(s.condBlock, delayed);
                scheduleReadsBlock(s.bodyBlock, delayed);
            }
            if (s.kind != Stmt::Kind::Inst ||
                s.inst.id == kInvalidValue ||
                s.inst.id >= delayed.size() ||
                (s.inst.op != OpCode::Sqrt && s.inst.op != OpCode::Hypot &&
                 !(s.inst.op == OpCode::Div && IsIRFloat(s.inst.type)))) {
                ++i;
                continue;
            }

            // Keep both partitions in program order. Stop at any store,
            // barrier, control edge, other memory operation or dependent read.
            // Bound both the work per window and the extra live load results.
            U32 words = 0;
            U64 end = i;
            for (; end < blk.size() && end - i < kReadScheduleLookahead && words < kReadScheduleWordBudget; ++end) {
                const auto& stmt = blk[end];
                if (stmt.kind != Stmt::Kind::Inst) {
                    break;
                }
                const auto& in = stmt.inst;
                if (in.id == kInvalidValue || in.id >= delayed.size()) {
                    break;
                }
                const bool read = in.op == OpCode::BufLoad;
                if (!read && !IsPureOp(in.op) && in.op != OpCode::LocalLoad) {
                    break;
                }
                const bool address = in.op == OpCode::ConstInt ||
                                     (in.type == IRType::U64 && in.op == OpCode::Add);
                const bool ready = (read || address) &&
                    std::none_of(in.args.begin(), in.args.end(), [&](const ValueId id) {
                        return id >= delayed.size() || delayed[id];
                    });
                if (read) {
                    const U32 cost = (IRTypeSize(in.type) + kWordBytes - 1) / kWordBytes;
                    if (!ready || words + cost > kReadScheduleWordBudget) {
                        break;
                    }
                    words += cost;
                }
                delayed[in.id] = !ready;
            }
            if (words != 0) {
                std::stable_partition(blk.begin() + static_cast<std::ptrdiff_t>(i),
                                      blk.begin() + static_cast<std::ptrdiff_t>(end),
                                      [&](const Stmt& stmt) {
                                          return !delayed[stmt.inst.id];
                                      });
            }
            for (; i < end; ++i) {
                delayed[blk[i].inst.id] = false;
            }
        }
    }

    static void collectUses(const Block& blk, std::vector<U64>& uses) {
        for (const auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst) {
                for (const ValueId a : s.inst.args) {
                    ++uses[a];
                }
            } else if (s.kind == Stmt::Kind::If) {
                ++uses[s.cond];
                collectUses(s.thenBlock, uses);
                collectUses(s.elseBlock, uses);
            } else if (s.kind == Stmt::Kind::While) {
                collectUses(s.condBlock, uses);
                if (s.whileCond != kInvalidValue) {
                    ++uses[s.whileCond];
                }
                collectUses(s.bodyBlock, uses);
            }
        }
    }

    static bool pruneUnused(Block& blk,
                            const std::vector<U64>& uses,
                            const std::unordered_set<U32>& readLocals) {
        bool removed = false;
        Block out;
        out.reserve(blk.size());
        for (auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst) {
                if (IsPureOp(s.inst.op) && s.inst.id != kInvalidValue && uses[s.inst.id] == 0) {
                    removed = true;
                    continue;
                }
                if (s.inst.op == OpCode::LocalLoad && s.inst.id != kInvalidValue && uses[s.inst.id] == 0) {
                    removed = true;
                    continue;
                }
                if (s.inst.op == OpCode::LocalStore && !readLocals.contains(s.inst.paramIndex)) {
                    removed = true;
                    continue;
                }
            }
            if (s.kind == Stmt::Kind::If) {
                removed |= pruneUnused(s.thenBlock, uses, readLocals);
                removed |= pruneUnused(s.elseBlock, uses, readLocals);
            } else if (s.kind == Stmt::Kind::While) {
                removed |= pruneUnused(s.condBlock, uses, readLocals);
                removed |= pruneUnused(s.bodyBlock, uses, readLocals);
            }
            out.push_back(std::move(s));
        }
        blk = std::move(out);
        return removed;
    }

    void dce(KernelIR& ir) {
        while (true) {
            std::vector<U64> uses(ir.nextValueId);
            std::unordered_set<U32> readLocals;
            collectUses(ir.body, uses);
            collectReadLocals(ir.body, readLocals);
            if (!pruneUnused(ir.body, uses, readLocals)) {
                break;
            }
        }
    }
};

}  // namespace

Result OptimizeIR(KernelIR& ir) {
    Optimizer opt;
    opt.run(ir);

    return Result::SUCCESS;
}

Result ContractMulAdds(KernelIR& ir) {
    Optimizer opt;
    opt.contractMulAdds(ir);

    return Result::SUCCESS;
}

Result ScheduleReads(KernelIR& ir) {
    Optimizer opt;
    opt.scheduleReads(ir);

    return Result::SUCCESS;
}

}  // namespace Jetstream::detail::samurai
