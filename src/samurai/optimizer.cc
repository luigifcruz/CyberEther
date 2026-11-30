#include "samurai/optimizer.hh"

#include <bit>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Jetstream::detail::samurai {

namespace {

bool IsPureOp(const OpCode op) {
    switch (op) {
        case OpCode::ConstInt:
        case OpCode::ConstFloat:
        case OpCode::ConstBool:
        case OpCode::BuiltIn:
        case OpCode::ScalarParam:
        case OpCode::Add: case OpCode::Sub: case OpCode::Mul: case OpCode::Div:
        case OpCode::Mod: case OpCode::Neg:
        case OpCode::BitAnd: case OpCode::BitOr: case OpCode::BitXor:
        case OpCode::Shl: case OpCode::Shr: case OpCode::Popcount:
        case OpCode::LogNot: case OpCode::LogAnd: case OpCode::LogOr:
        case OpCode::Eq: case OpCode::Ne: case OpCode::Lt:
        case OpCode::Le: case OpCode::Gt: case OpCode::Ge:
        case OpCode::Select: case OpCode::Cast: case OpCode::Bitcast:
        case OpCode::Abs: case OpCode::Sqrt: case OpCode::Sin: case OpCode::Cos:
        case OpCode::Tanh: case OpCode::Pow: case OpCode::Floor: case OpCode::Hypot:
        case OpCode::Min: case OpCode::Max: case OpCode::IsFinite:
        case OpCode::FrexpFrac: case OpCode::FrexpExp:
        case OpCode::Prmt: case OpCode::Dp4a:
        case OpCode::VecMake: case OpCode::VecExtract:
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

        // Pass 1: Constant folding + strength reduction + max/min peephole + scoped CSE.
        remap.clear();
        consts.clear();
        cmps.clear();
        std::unordered_map<CSEKey, ValueId, CSEKeyHash> cse;
        foldAndCseBlock(ir.body, cse);

        // Pass 2: Loop-Invariant Code Motion (LICM).
        licmBlock(ir.body);

        // Pass 3: Re-run CSE after LICM.
        remap.clear();
        consts.clear();
        cmps.clear();
        cse.clear();
        foldAndCseBlock(ir.body, cse);

        // Pass 4: Dead Code Elimination (DCE).
        dce(ir);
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
    std::unordered_map<ValueId, CmpInfo> cmps;

    ValueId resolve(ValueId v) const {
        while (true) {
            const auto it = remap.find(v);
            if (it == remap.end() || it->second == v) {
                return v;
            }
            v = it->second;
        }
    }

    static bool isPow2(const U64 v) {
        return v != 0 && (v & (v - 1)) == 0;
    }

    void foldAndCseBlock(Block& blk, std::unordered_map<CSEKey, ValueId, CSEKeyHash>& cse) {
        Block out;
        out.reserve(blk.size());

        for (auto& stmt : blk) {
            if (stmt.kind == Stmt::Kind::If) {
                stmt.cond = resolve(stmt.cond);
                auto thenCse = cse;
                auto elseCse = cse;
                foldAndCseBlock(stmt.thenBlock, thenCse);
                foldAndCseBlock(stmt.elseBlock, elseCse);
                out.push_back(std::move(stmt));
                continue;
            }
            if (stmt.kind == Stmt::Kind::While) {
                auto condCse = cse;
                foldAndCseBlock(stmt.condBlock, condCse);
                stmt.whileCond = resolve(stmt.whileCond);
                auto bodyCse = condCse;
                foldAndCseBlock(stmt.bodyBlock, bodyCse);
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
            } else if (in.op == OpCode::Gt || in.op == OpCode::Ge ||
                       in.op == OpCode::Lt || in.op == OpCode::Le) {
                cmps[in.id] = {in.op, in.args[0], in.args[1]};
            } else if (in.op == OpCode::Select && IsIRFloat(in.type)) {
                if (const auto cit = cmps.find(in.args[0]); cit != cmps.end()) {
                    const auto& c = cit->second;
                    const ValueId tVal = in.args[1];
                    const ValueId fVal = in.args[2];
                    if (((c.op == OpCode::Gt || c.op == OpCode::Ge) && c.a == tVal && c.b == fVal) ||
                        ((c.op == OpCode::Lt || c.op == OpCode::Le) && c.a == fVal && c.b == tVal)) {
                        in.op = OpCode::Max;
                        in.args = {tVal, fVal};
                    } else if (((c.op == OpCode::Lt || c.op == OpCode::Le) && c.a == tVal && c.b == fVal) ||
                               ((c.op == OpCode::Gt || c.op == OpCode::Ge) && c.a == fVal && c.b == tVal)) {
                        in.op = OpCode::Min;
                        in.args = {tVal, fVal};
                    }
                }
            }

            if (in.op == OpCode::Add && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                if (c0 != consts.end() && c1 != consts.end()) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(c0->second.u64 + c1->second.u64, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (c1 != consts.end() && c1->second.u64 == 0) {
                    remap[in.id] = in.args[0];
                    continue;
                } else if (c0 != consts.end() && c0->second.u64 == 0) {
                    remap[in.id] = in.args[1];
                    continue;
                }
            } else if (in.op == OpCode::Sub && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                const auto c1 = consts.find(in.args[1]);
                if (c0 != consts.end() && c1 != consts.end()) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(c0->second.u64 - c1->second.u64, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
                } else if (c1 != consts.end() && c1->second.u64 == 0) {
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
                } else if (c1 != consts.end() && c1->second.u64 == 1) {
                    remap[in.id] = in.args[0];
                    continue;
                } else if (c0 != consts.end() && c0->second.u64 == 1) {
                    remap[in.id] = in.args[1];
                    continue;
                } else if (c1 != consts.end() && isPow2(c1->second.u64) && IsIRUnsigned(in.type)) {
                    const U64 k = static_cast<U64>(std::countr_zero(c1->second.u64));
                    Inst kInst{};
                    kInst.op = OpCode::ConstInt;
                    kInst.type = in.type;
                    kInst.immU64 = k;
                    kInst.id = kernelIr->allocValue(in.type);
                    consts[kInst.id] = {true, k, in.type};

                    CSEKey kk{kInst.op, kInst.type, k, 0, 0, BuiltInKind::GidX, {}};
                    ValueId kId = kInst.id;
                    if (const auto it = cse.find(kk); it != cse.end()) {
                        kId = it->second;
                    } else {
                        cse[kk] = kId;
                        Stmt ks;
                        ks.kind = Stmt::Kind::Inst;
                        ks.inst = kInst;
                        out.push_back(std::move(ks));
                    }
                    in.op = OpCode::Shl;
                    in.args[1] = kId;
                }
            } else if (in.op == OpCode::Cast && IsIRInt(in.type)) {
                const auto c0 = consts.find(in.args[0]);
                if (c0 != consts.end()) {
                    in.op = OpCode::ConstInt;
                    in.immU64 = TruncateInt(c0->second.u64, in.type);
                    in.args.clear();
                    consts[in.id] = {true, in.immU64, in.type};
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

    void licmBlock(Block& blk) {
        Block out;
        out.reserve(blk.size());

        for (auto& stmt : blk) {
            if (stmt.kind == Stmt::Kind::If) {
                licmBlock(stmt.thenBlock);
                licmBlock(stmt.elseBlock);
                out.push_back(std::move(stmt));
                continue;
            }
            if (stmt.kind == Stmt::Kind::While) {
                licmBlock(stmt.bodyBlock);

                std::unordered_set<ValueId> loopDefs;
                collectDefinedIn(stmt.condBlock, loopDefs);
                collectDefinedIn(stmt.bodyBlock, loopDefs);

                bool changed = true;
                while (changed) {
                    changed = false;
                    Block newBody;
                    newBody.reserve(stmt.bodyBlock.size());
                    for (auto& bs : stmt.bodyBlock) {
                        // Do not hoist constants or Bool predicates (preserves physical predicate regs).
                        if (bs.kind == Stmt::Kind::Inst && IsPureOp(bs.inst.op) &&
                            bs.inst.op != OpCode::ConstInt &&
                            bs.inst.op != OpCode::ConstFloat &&
                            bs.inst.op != OpCode::ConstBool &&
                            bs.inst.type != IRType::Bool &&
                            bs.inst.id != kInvalidValue) {
                            bool inv = true;
                            for (const ValueId a : bs.inst.args) {
                                if (loopDefs.contains(a)) {
                                    inv = false;
                                    break;
                                }
                            }
                            if (inv) {
                                loopDefs.erase(bs.inst.id);
                                out.push_back(std::move(bs));
                                changed = true;
                                continue;
                            }
                        }
                        newBody.push_back(std::move(bs));
                    }
                    stmt.bodyBlock = std::move(newBody);
                }

                out.push_back(std::move(stmt));
                continue;
            }
            out.push_back(std::move(stmt));
        }

        blk = std::move(out);
    }

    static void collectUses(const Block& blk, std::unordered_set<ValueId>& uses) {
        for (const auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst) {
                for (const ValueId a : s.inst.args) {
                    uses.insert(a);
                }
            } else if (s.kind == Stmt::Kind::If) {
                uses.insert(s.cond);
                collectUses(s.thenBlock, uses);
                collectUses(s.elseBlock, uses);
            } else if (s.kind == Stmt::Kind::While) {
                collectUses(s.condBlock, uses);
                uses.insert(s.whileCond);
                collectUses(s.bodyBlock, uses);
            }
        }
    }

    static bool pruneUnused(Block& blk, const std::unordered_set<ValueId>& uses) {
        bool removed = false;
        Block out;
        out.reserve(blk.size());
        for (auto& s : blk) {
            if (s.kind == Stmt::Kind::Inst && IsPureOp(s.inst.op) &&
                s.inst.id != kInvalidValue && !uses.contains(s.inst.id)) {
                removed = true;
                continue;
            }
            if (s.kind == Stmt::Kind::If) {
                removed |= pruneUnused(s.thenBlock, uses);
                removed |= pruneUnused(s.elseBlock, uses);
            } else if (s.kind == Stmt::Kind::While) {
                removed |= pruneUnused(s.condBlock, uses);
                removed |= pruneUnused(s.bodyBlock, uses);
            }
            out.push_back(std::move(s));
        }
        blk = std::move(out);
        return removed;
    }

    void dce(KernelIR& ir) {
        while (true) {
            std::unordered_set<ValueId> uses;
            collectUses(ir.body, uses);
            if (!pruneUnused(ir.body, uses)) {
                break;
            }
        }
    }
};

}  // namespace

void OptimizeIR(KernelIR& ir) {
    Optimizer opt;
    opt.run(ir);
}

}  // namespace Jetstream::detail::samurai
