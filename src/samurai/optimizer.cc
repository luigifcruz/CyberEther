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

        // Pass 1: Constant folding + strength reduction + div/mod fusion + U32 narrowing + scoped CSE.
        remap.clear();
        consts.clear();
        cmps.clear();
        f16Promotions.clear();
        vecExtracts.clear();
        std::unordered_map<CSEKey, ValueId, CSEKeyHash> cse;
        std::unordered_set<ValueId> fitsU32;
        foldAndCseBlock(ir.body, cse, fitsU32);

        // Pass 2: Loop-Invariant Code Motion (LICM).
        licmBlock(ir.body);

        // Pass 3: Re-run CSE after LICM.
        remap.clear();
        consts.clear();
        cmps.clear();
        f16Promotions.clear();
        vecExtracts.clear();
        cse.clear();
        fitsU32.clear();
        foldAndCseBlock(ir.body, cse, fitsU32);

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
    std::unordered_map<ValueId, ValueId> f16Promotions;
    std::unordered_map<ValueId, std::pair<ValueId, U64>> vecExtracts;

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
        } else if (inst.op == OpCode::Cast && inst.type == IRType::U64) {
            const IRType st = kernelIr->typeOf(inst.args[0]);
            if (st == IRType::U8 || st == IRType::U16 || st == IRType::U32) {
                fitsU32.insert(inst.id);
            }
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

    void foldAndCseBlock(Block& blk,
                         std::unordered_map<CSEKey, ValueId, CSEKeyHash>& cse,
                         std::unordered_set<ValueId>& fitsU32) {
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
                if (const auto cit = cmps.find(stmt.cond); cit != cmps.end()) {
                    const auto& c = cit->second;
                    if (kernelIr->typeOf(c.a) == IRType::U64 &&
                        kernelIr->typeOf(c.b) == IRType::U64) {
                        const auto cb = consts.find(c.b);
                        if (c.op == OpCode::Lt) {
                            if ((cb != consts.end() && cb->second.u64 <= 0x100000000ULL) ||
                                fitsU32.count(c.b)) {
                                thenFitsU32.insert(c.a);
                            }
                        } else if (c.op == OpCode::Le) {
                            if ((cb != consts.end() && cb->second.u64 <= 0xFFFFFFFFULL) ||
                                fitsU32.count(c.b)) {
                                thenFitsU32.insert(c.a);
                            }
                        }
                    }
                }
                foldAndCseBlock(stmt.thenBlock, thenCse, thenFitsU32);
                foldAndCseBlock(stmt.elseBlock, elseCse, elseFitsU32);
                out.push_back(std::move(stmt));
                continue;
            }
            if (stmt.kind == Stmt::Kind::While) {
                auto condCse = cse;
                auto condFitsU32 = fitsU32;
                foldAndCseBlock(stmt.condBlock, condCse, condFitsU32);
                stmt.whileCond = resolve(stmt.whileCond);
                auto bodyCse = condCse;
                auto bodyFitsU32 = condFitsU32;
                foldAndCseBlock(stmt.bodyBlock, bodyCse, bodyFitsU32);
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
                    in.op = OpCode::Shl;
                    in.args[1] = emitConstInt(out, cse, fitsU32, in.type, k);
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

            // Track U64 values mathematically proven to fit in U32.
            if (in.id != kInvalidValue && in.type == IRType::U64) {
                if (in.op == OpCode::ConstInt && in.immU64 <= 0xFFFFFFFFULL) {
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

Result OptimizeIR(KernelIR& ir) {
    Optimizer opt;
    opt.run(ir);

    return Result::SUCCESS;
}

}  // namespace Jetstream::detail::samurai
