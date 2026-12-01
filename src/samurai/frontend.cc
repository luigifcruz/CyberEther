#include "samurai/frontend.hh"

#include <cctype>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "samurai/optimizer.hh"
#include "samurai/sexpr.hh"
#include "samurai/types.hh"

namespace Jetstream::detail::samurai {

namespace {

struct FrontendVal {
    Type type = Type::Data(ValueType::Void);
    std::vector<ValueId> vals;

    static FrontendVal Scalar(const ValueType dt, const ValueId v) {
        FrontendVal fv;
        fv.type = Type::Data(dt);
        fv.vals = {v};
        return fv;
    }

    static FrontendVal ComplexVal(const ValueType dt, const ValueId re, const ValueId im) {
        FrontendVal fv;
        fv.type = Type::Data(dt);
        fv.vals = {re, im};
        return fv;
    }

    static FrontendVal Cf32x2Val(const ValueId r0, const ValueId i0,
                                 const ValueId r1, const ValueId i1) {
        FrontendVal fv;
        fv.type = Type::Data(ValueType::CF32x2);
        fv.vals = {r0, i0, r1, i1};
        return fv;
    }

    static FrontendVal PtrVal(Type elem, const bool mut, const ValueId addrU64) {
        FrontendVal fv;
        fv.type = Type::Ptr(std::move(elem), mut);
        fv.vals = {addrU64};
        return fv;
    }

    static FrontendVal TupleVal(std::vector<Type> ts, std::vector<ValueId> vs) {
        FrontendVal fv;
        fv.type = Type::Tuple(std::move(ts));
        fv.vals = std::move(vs);
        return fv;
    }
};

struct FnDef {
    std::string name;
    std::vector<std::pair<std::string, SExpr>> params;
    SExpr retType;
    std::vector<SExpr> body;
};

class FrontendCompiler {
 public:
    KernelIR compile(const std::string& source,
                     const Samurai::SpecMap& specIn,
                     const bool optimize) {
        const auto forms = ParseSExprs(source);
        spec = specIn;
        fns.clear();

        const SExpr* kernelForm = nullptr;
        for (const auto& f : forms) {
            if (f.isHead("fn")) {
                registerFn(f);
            } else if (f.isHead("kernel")) {
                kernelForm = &f;
            } else {
                throw std::runtime_error("Unknown top-level form at " + f.loc());
            }
        }
        if (!kernelForm) {
            throw std::runtime_error("No (kernel ...) form found");
        }
        return compileKernel(*kernelForm, optimize);
    }

 private:
    struct LocalBinding {
        Type type;
        bool isSSA = false;
        std::vector<ValueId> ssaVals;
        std::vector<U32> localVarIds;
    };

    struct ArrayBinding {
        ValueType elemDt;
        std::vector<U64> dims;
        bool isShared = false;
        U32 sharedVarId = 0;
        std::vector<U32> localVarIds;
    };

    struct BufBinding {
        Type elemType;
        bool isMut = false;
        U32 bufParamIdx = 0;
    };

    Samurai::SpecMap spec;
    std::unordered_map<std::string, FnDef> fns;
    KernelIR ir;

    std::vector<std::unordered_map<std::string, LocalBinding>> scopes;
    std::unordered_map<std::string, ArrayBinding> arrays;
    std::unordered_map<std::string, BufBinding> bufs;
    std::unordered_map<std::string, std::pair<ValueType, U32>> scalarParamMap;
    std::unordered_map<std::string, I64> comptimeInts;

    static bool isVarMutatedIn(const SExpr& e, const std::string& name) {
        if (!e.isList() || e.list.empty()) {
            return false;
        }
        if ((e.isHead("set!") || e.isHead("+=")) &&
            e.list.size() >= 2 && e.list[1].isAtom(name.c_str())) {
            return true;
        }
        for (const auto& c : e.list) {
            if (isVarMutatedIn(c, name)) {
                return true;
            }
        }
        return false;
    }

    static bool isVarMutatedInRange(const std::vector<SExpr>& list,
                                    const std::size_t start,
                                    const std::string& name) {
        for (std::size_t i = start; i < list.size(); ++i) {
            if (isVarMutatedIn(list[i], name)) {
                return true;
            }
        }
        return false;
    }

    static IRType toIRScalar(const ValueType dt) {
        switch (dt) {
            case ValueType::Void:  return IRType::Void;
            case ValueType::Bool:  return IRType::Bool;
            case ValueType::I8:    return IRType::I8;
            case ValueType::I16:   return IRType::I16;
            case ValueType::I32:   return IRType::I32;
            case ValueType::I64:   return IRType::I64;
            case ValueType::U8:    return IRType::U8;
            case ValueType::U16:   return IRType::U16;
            case ValueType::U32:   return IRType::U32;
            case ValueType::U64:   return IRType::U64;
            case ValueType::F32:   return IRType::F32;
            case ValueType::F64:   return IRType::F64;
            case ValueType::U32x2: return IRType::U32x2;
            case ValueType::U32x4: return IRType::U32x4;
            case ValueType::F32x2: return IRType::F32x2;
            case ValueType::F32x4: return IRType::F32x4;
            default:
                throw std::runtime_error("Cannot lower non-scalar type directly: " + ValueTypeName(dt));
        }
    }

    static IRType bufferLoweredElem(const Type& elem) {
        if (elem.kind == Type::Kind::Ptr) {
            return IRType::U64;
        }
        if (elem.kind == Type::Kind::Data) {
            if (elem.dt == ValueType::CF32) return IRType::F32x2;
            if (IsComplex(elem.dt)) return toIRScalar(ComplexScalar(elem.dt));
            if (elem.dt == ValueType::CF32x2) return IRType::F32x4;
            return toIRScalar(elem.dt);
        }
        throw std::runtime_error("Unsupported buffer element type");
    }

    static U32 complexComponents(const ValueType dt) {
        if (IsComplex(dt)) return 2;
        if (dt == ValueType::CF32x2) return 4;
        return 1;
    }

    static IRType componentIRType(const ValueType dt) {
        if (IsComplex(dt)) return toIRScalar(ComplexScalar(dt));
        if (dt == ValueType::CF32x2) return IRType::F32;
        return toIRScalar(dt);
    }

    static ValueType irToValueType(const IRType t) {
        switch (t) {
            case IRType::Bool:  return ValueType::Bool;
            case IRType::I8:    return ValueType::I8;
            case IRType::I16:   return ValueType::I16;
            case IRType::I32:   return ValueType::I32;
            case IRType::I64:   return ValueType::I64;
            case IRType::U8:    return ValueType::U8;
            case IRType::U16:   return ValueType::U16;
            case IRType::U32:   return ValueType::U32;
            case IRType::U64:   return ValueType::U64;
            case IRType::F32:   return ValueType::F32;
            case IRType::F64:   return ValueType::F64;
            case IRType::U32x2: return ValueType::U32x2;
            case IRType::U32x4: return ValueType::U32x4;
            case IRType::F32x2: return ValueType::F32x2;
            case IRType::F32x4: return ValueType::F32x4;
            default:            return ValueType::Void;
        }
    }

    void registerFn(const SExpr& f) {
        if (f.list.size() < 5) {
            throw std::runtime_error("Invalid (fn ...) at " + f.loc());
        }
        FnDef def;
        def.name = f.list[1].atom;
        for (const auto& p : f.list[2].list) {
            if (p.list.size() != 2) {
                throw std::runtime_error("Invalid fn param at " + p.loc());
            }
            def.params.push_back({p.list[0].atom, p.list[1]});
        }
        def.retType = f.list[3];
        for (std::size_t i = 4; i < f.list.size(); ++i) {
            def.body.push_back(f.list[i]);
        }
        fns[def.name] = std::move(def);
    }

    Type resolveType(const SExpr& expr) {
        if (expr.isAtom()) {
            const auto it = spec.find(expr.atom);
            if (it != spec.end()) {
                return Type::Data(SpecAsValueType(it->second));
            }
            ValueType dt;
            if (ParseValueType(expr.atom, dt)) {
                return Type::Data(dt);
            }
            throw std::runtime_error("Unknown type '" + expr.atom + "' at " + expr.loc());
        }
        if (expr.isHead("Buf") && expr.list.size() == 2) {
            return Type::Buf(resolveType(expr.list[1]), false);
        }
        if (expr.isHead("MutBuf") && expr.list.size() == 2) {
            return Type::Buf(resolveType(expr.list[1]), true);
        }
        if (expr.isHead("Ptr") && expr.list.size() == 2) {
            return Type::Ptr(resolveType(expr.list[1]), false);
        }
        if (expr.isHead("MutPtr") && expr.list.size() == 2) {
            return Type::Ptr(resolveType(expr.list[1]), true);
        }
        if (expr.isHead("Complex") && expr.list.size() == 2) {
            const Type inner = resolveType(expr.list[1]);
            return Type::Data(ToComplex(inner.dt));
        }
        if (expr.isHead("Tuple")) {
            std::vector<Type> ts;
            for (std::size_t i = 1; i < expr.list.size(); ++i) {
                ts.push_back(resolveType(expr.list[i]));
            }
            return Type::Tuple(std::move(ts));
        }
        throw std::runtime_error("Invalid type expression at " + expr.loc());
    }

    I64 evalComptimeInt(const SExpr& expr) {
        if (expr.isAtom()) {
            const auto cit = comptimeInts.find(expr.atom);
            if (cit != comptimeInts.end()) return cit->second;
            if (findLocal(expr.atom) != nullptr || scalarParamMap.contains(expr.atom)) {
                throw std::runtime_error("Runtime variable cannot be evaluated at comptime at " + expr.loc());
            }
            const auto sit = spec.find(expr.atom);
            if (sit != spec.end()) return SpecAsI64(sit->second);
            return std::stoll(expr.atom, nullptr, 0);
        }
        if (expr.isHead("+")) {
            I64 acc = 0;
            for (std::size_t i = 1; i < expr.list.size(); ++i) {
                acc += evalComptimeInt(expr.list[i]);
            }
            return acc;
        }
        if (expr.isHead("-")) {
            if (expr.list.size() == 2) return -evalComptimeInt(expr.list[1]);
            return evalComptimeInt(expr.list[1]) - evalComptimeInt(expr.list[2]);
        }
        if (expr.isHead("*")) {
            I64 acc = 1;
            for (std::size_t i = 1; i < expr.list.size(); ++i) {
                acc *= evalComptimeInt(expr.list[i]);
            }
            return acc;
        }
        if (expr.isHead("/")) {
            if (expr.list.size() < 3) {
                throw std::runtime_error("Expected 2 arguments to comptime '/' at " + expr.loc());
            }
            const I64 rhs = evalComptimeInt(expr.list[2]);
            if (rhs == 0) {
                throw std::runtime_error("Comptime division by zero at " + expr.loc());
            }
            return evalComptimeInt(expr.list[1]) / rhs;
        }
        if (expr.isHead("%")) {
            if (expr.list.size() < 3) {
                throw std::runtime_error("Expected 2 arguments to comptime '%' at " + expr.loc());
            }
            const I64 rhs = evalComptimeInt(expr.list[2]);
            if (rhs == 0) {
                throw std::runtime_error("Comptime modulo by zero at " + expr.loc());
            }
            return evalComptimeInt(expr.list[1]) % rhs;
        }
        if (expr.isHead("at") && expr.list.size() == 3) {
            const auto& arr = SpecAsU64Array(spec.at(expr.list[1].atom));
            const I64 idx = evalComptimeInt(expr.list[2]);
            return static_cast<I64>(arr.at(static_cast<std::size_t>(idx)));
        }
        throw std::runtime_error("Cannot evaluate comptime int at " + expr.loc());
    }

    bool evalComptimeBool(const SExpr& expr) {
        if (expr.isAtom("true")) return true;
        if (expr.isAtom("false")) return false;
        if (expr.isAtom()) {
            const auto sit = spec.find(expr.atom);
            if (sit != spec.end()) return SpecAsBool(sit->second);
        }
        if (expr.isHead("==")) return evalComptimeInt(expr.list[1]) == evalComptimeInt(expr.list[2]);
        if (expr.isHead("!=")) return evalComptimeInt(expr.list[1]) != evalComptimeInt(expr.list[2]);
        if (expr.isHead("<"))  return evalComptimeInt(expr.list[1]) <  evalComptimeInt(expr.list[2]);
        if (expr.isHead(">"))  return evalComptimeInt(expr.list[1]) >  evalComptimeInt(expr.list[2]);
        throw std::runtime_error("Cannot evaluate comptime bool at " + expr.loc());
    }

    std::optional<I64> tryComptimeInt(const SExpr& expr) {
        try {
            return evalComptimeInt(expr);
        } catch (...) {
            return std::nullopt;
        }
    }

    KernelIR compileKernel(const SExpr& k, const bool optimize) {
        ir = KernelIR{};
        scopes.clear();
        arrays.clear();
        bufs.clear();
        scalarParamMap.clear();
        comptimeInts.clear();

        if (k.list.size() < 2 || !k.list[1].isAtom()) {
            throw std::runtime_error("Invalid (kernel ...) name at " + k.loc());
        }

        ir.name = k.list[1].atom;
        for (char& c : ir.name) {
            if (c == '-') c = '_';
        }

        std::size_t idx = 2;
        if (idx < k.list.size() && (k.list[idx].isHead("block") || k.list[idx].isHead("workgroup"))) {
            const auto& b = k.list[idx++];
            if (b.list.size() < 2) {
                throw std::runtime_error("Expected at least 1 dimension in (workgroup ...) at " + b.loc());
            }
            ir.wgX = static_cast<U32>(evalComptimeInt(b.list[1]));
            if (b.list.size() > 2) ir.wgY = static_cast<U32>(evalComptimeInt(b.list[2]));
            if (b.list.size() > 3) ir.wgZ = static_cast<U32>(evalComptimeInt(b.list[3]));
        }

        if (idx < k.list.size() && k.list[idx].isHead("spec")) {
            const auto& sp = k.list[idx++];
            for (std::size_t i = 1; i < sp.list.size(); ++i) {
                if (!sp.list[i].isList() || sp.list[i].list.size() < 2 || !sp.list[i].list[0].isAtom()) {
                    throw std::runtime_error("Invalid spec declaration at " + sp.list[i].loc());
                }
                const std::string& name = sp.list[i].list[0].atom;
                if (!spec.contains(name)) {
                    throw std::runtime_error("Missing required spec parameter: " + name);
                }
            }
        }

        if (idx < k.list.size() && (k.list[idx].isHead("args") || k.list[idx].isHead("params"))) {
            const auto& args = k.list[idx++];
            U32 binding = 0;
            U32 pushOffset = 0;
            U32 cudaArg = 0;

            for (std::size_t i = 1; i < args.list.size(); ++i) {
                const auto& a = args.list[i];
                if (!a.isList() || a.list.size() < 2 || !a.list[0].isAtom()) {
                    throw std::runtime_error("Invalid kernel parameter at " + a.loc());
                }
                const std::string& name = a.list[0].atom;
                const Type t = resolveType(a.list[1]);
                if (t.kind == Type::Kind::Buf) {
                    BufferParam bp;
                    bp.name = name;
                    bp.originalDataType = (t.elem->kind == Type::Kind::Data) ? ToDataType(t.elem->dt) : DataType::U64;
                    bp.elemType = bufferLoweredElem(*t.elem);
                    bp.isMut = t.isMut;
                    bp.binding = binding++;
                    bp.cudaArgIndex = cudaArg++;
                    if (bp.elemType == IRType::I8 || bp.elemType == IRType::U8) ir.usesInt8 = true;
                    if (bp.elemType == IRType::I16 || bp.elemType == IRType::U16) ir.usesInt16 = true;
                    if (bp.elemType == IRType::I64 || bp.elemType == IRType::U64) ir.usesInt64 = true;
                    if (bp.elemType == IRType::F64) ir.usesFloat64 = true;
                    const U32 bpIdx = static_cast<U32>(ir.bufParams.size());
                    ir.bufParams.push_back(bp);
                    bufs[name] = BufBinding{*t.elem, t.isMut, bpIdx};
                } else if (t.kind == Type::Kind::Data) {
                    const IRType irt = toIRScalar(t.dt);
                    const U32 align = IRTypeAlign(irt);
                    const U32 sz = IRTypeSize(irt);
                    pushOffset = (pushOffset + align - 1) & ~(align - 1);
                    ScalarParam sp;
                    sp.name = name;
                    sp.originalDataType = ToDataType(t.dt);
                    sp.type = irt;
                    sp.pushOffset = pushOffset;
                    sp.cudaArgIndex = cudaArg++;
                    if (irt == IRType::I64 || irt == IRType::U64) ir.usesInt64 = true;
                    if (irt == IRType::F64) ir.usesFloat64 = true;
                    if (irt == IRType::I16 || irt == IRType::U16) ir.usesInt16 = true;
                    if (irt == IRType::I8  || irt == IRType::U8)  ir.usesInt8  = true;
                    pushOffset += sz;
                    const U32 spIdx = static_cast<U32>(ir.scalarParams.size());
                    ir.scalarParams.push_back(sp);
                    scalarParamMap[name] = {t.dt, spIdx};
                } else {
                    throw std::runtime_error("Unsupported kernel arg type for " + name);
                }
            }
            ir.totalCudaArgs = cudaArg;
            ir.pushConstantBytes = (pushOffset + 3u) & ~3u;
        }

        scopes.emplace_back();
        for (; idx < k.list.size(); ++idx) {
            compileExpr(k.list[idx], ir.body);
        }
        scopes.pop_back();

        if (optimize) {
            OptimizeIR(ir);
        }
        return ir;
    }

    ValueId emitConstInt(Block& blk, const IRType t, const U64 v) {
        Inst inst;
        inst.op = OpCode::ConstInt;
        inst.type = t;
        inst.immU64 = v;
        return ir.emit(blk, std::move(inst));
    }

    ValueId emitConstFloat(Block& blk, const IRType t, const F64 v) {
        Inst inst;
        inst.op = OpCode::ConstFloat;
        inst.type = t;
        inst.immF64 = v;
        return ir.emit(blk, std::move(inst));
    }

    ValueId emitConstBool(Block& blk, const bool v) {
        Inst inst;
        inst.op = OpCode::ConstBool;
        inst.type = IRType::Bool;
        inst.immU64 = v ? 1 : 0;
        return ir.emit(blk, std::move(inst));
    }

    ValueId emitCast(Block& blk, const ValueId v, const IRType dst) {
        if (ir.typeOf(v) == dst) {
            return v;
        }
        Inst inst;
        inst.op = OpCode::Cast;
        inst.type = dst;
        inst.args = {v};
        return ir.emit(blk, std::move(inst));
    }

    ValueId emitBinary(Block& blk, const OpCode op, const ValueId a, const ValueId b, const IRType resType) {
        Inst inst;
        inst.op = op;
        inst.type = resType;
        inst.args = {a, b};
        return ir.emit(blk, std::move(inst));
    }

    std::pair<ValueId, ValueId> coercePair(Block& blk, const ValueId a, const ValueId b) {
        const IRType ta = ir.typeOf(a);
        const IRType tb = ir.typeOf(b);
        if (ta == tb) return {a, b};
        if (IsIRFloat(ta) && !IsIRFloat(tb)) return {a, emitCast(blk, b, ta)};
        if (!IsIRFloat(ta) && IsIRFloat(tb)) return {emitCast(blk, a, tb), b};
        if (IRTypeSize(ta) > IRTypeSize(tb)) return {a, emitCast(blk, b, ta)};
        if (IRTypeSize(tb) > IRTypeSize(ta)) return {emitCast(blk, a, tb), b};
        if (IsIRUnsigned(ta)) return {a, emitCast(blk, b, ta)};
        return {emitCast(blk, a, tb), b};
    }

    LocalBinding* findLocal(const std::string& name) {
        for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
            const auto f = it->find(name);
            if (f != it->end()) return &f->second;
        }
        return nullptr;
    }

    LocalBinding allocLocalBinding(const std::string& name, const Type& t) {
        LocalBinding lb;
        lb.type = t;
        if (t.kind == Type::Kind::Ptr) {
            const U32 id = static_cast<U32>(ir.localVars.size());
            ir.localVars.push_back({name, IRType::U64});
            lb.localVarIds.push_back(id);
        } else if (t.kind == Type::Kind::Data) {
            const U32 n = complexComponents(t.dt);
            const IRType ct = componentIRType(t.dt);
            for (U32 i = 0; i < n; ++i) {
                const U32 id = static_cast<U32>(ir.localVars.size());
                ir.localVars.push_back({name + "_" + std::to_string(i), ct});
                lb.localVarIds.push_back(id);
            }
        } else {
            throw std::runtime_error("Cannot bind local of this type: " + name);
        }
        return lb;
    }

    void storeToLocal(Block& blk, const LocalBinding& lb, const FrontendVal& val) {
        if (lb.type.kind == Type::Kind::Ptr && lb.type.isMut && !val.type.isMut) {
            throw std::runtime_error("Cannot assign read-only Ptr to mutable MutPtr local");
        }
        for (std::size_t i = 0; i < lb.localVarIds.size(); ++i) {
            const IRType dstT = ir.localVars[lb.localVarIds[i]].type;
            const ValueId v = emitCast(blk, val.vals.at(i), dstT);
            Inst st;
            st.op = OpCode::LocalStore;
            st.type = IRType::Void;
            st.paramIndex = lb.localVarIds[i];
            st.args = {v};
            ir.emit(blk, std::move(st));
        }
    }

    FrontendVal loadFromLocal(Block& blk, const LocalBinding& lb) {
        if (lb.isSSA) {
            FrontendVal fv;
            fv.type = lb.type;
            fv.vals = lb.ssaVals;
            return fv;
        }
        FrontendVal fv;
        fv.type = lb.type;
        for (const U32 id : lb.localVarIds) {
            Inst ld;
            ld.op = OpCode::LocalLoad;
            ld.type = ir.localVars[id].type;
            ld.paramIndex = id;
            fv.vals.push_back(ir.emit(blk, std::move(ld)));
        }
        return fv;
    }

    FrontendVal evalAtom(const SExpr& expr, Block& blk) {
        const std::string& s = expr.atom;

        static const std::unordered_map<std::string, BuiltInKind> kBuiltIns = {
            {"gid.x", BuiltInKind::GidX}, {"gid.y", BuiltInKind::GidY}, {"gid.z", BuiltInKind::GidZ},
            {"lid.x", BuiltInKind::LidX}, {"lid.y", BuiltInKind::LidY}, {"lid.z", BuiltInKind::LidZ},
            {"wid.x", BuiltInKind::WidX}, {"wid.y", BuiltInKind::WidY}, {"wid.z", BuiltInKind::WidZ},
            {"wdim.x", BuiltInKind::WdimX}, {"wdim.y", BuiltInKind::WdimY}, {"wdim.z", BuiltInKind::WdimZ},
        };
        if (const auto it = kBuiltIns.find(s); it != kBuiltIns.end()) {
            Inst inst;
            inst.op = OpCode::BuiltIn;
            inst.type = IRType::U64;
            inst.builtIn = it->second;
            return FrontendVal::Scalar(ValueType::U64, ir.emit(blk, std::move(inst)));
        }

        if (s == "true")  return FrontendVal::Scalar(ValueType::Bool, emitConstBool(blk, true));
        if (s == "false") return FrontendVal::Scalar(ValueType::Bool, emitConstBool(blk, false));

        if (const auto dot = s.find('.');
            dot != std::string::npos && !std::isdigit(static_cast<unsigned char>(s[0])) && s[0] != '-') {
            const std::string base = s.substr(0, dot);
            const std::string field = s.substr(dot + 1);
            if (auto* lb = findLocal(base)) {
                const FrontendVal fv = loadFromLocal(blk, *lb);
                if (fv.type.kind == Type::Kind::Data && IsComplex(fv.type.dt)) {
                    const ValueType sc = ComplexScalar(fv.type.dt);
                    if (field == "re") return FrontendVal::Scalar(sc, fv.vals[0]);
                    if (field == "im") return FrontendVal::Scalar(sc, fv.vals[1]);
                }
                if (fv.type.kind == Type::Kind::Data &&
                    (fv.type.dt == ValueType::U32x4 || fv.type.dt == ValueType::U32x2 ||
                     fv.type.dt == ValueType::F32x4 || fv.type.dt == ValueType::F32x2)) {
                    U64 lane = 0;
                    if (field == "x") lane = 0;
                    else if (field == "y") lane = 1;
                    else if (field == "z") lane = 2;
                    else if (field == "w") lane = 3;
                    else throw std::runtime_error("Unknown vector field: " + s);

                    const ValueType sc = (fv.type.dt == ValueType::U32x4 || fv.type.dt == ValueType::U32x2)
                                             ? ValueType::U32
                                             : ValueType::F32;
                    Inst ex;
                    ex.op = OpCode::VecExtract;
                    ex.type = toIRScalar(sc);
                    ex.args = {fv.vals[0]};
                    ex.immU64 = lane;
                    return FrontendVal::Scalar(sc, ir.emit(blk, std::move(ex)));
                }
            }
        }

        if (const auto it = comptimeInts.find(s); it != comptimeInts.end()) {
            return FrontendVal::Scalar(ValueType::U64, emitConstInt(blk, IRType::U64, static_cast<U64>(it->second)));
        }

        if (auto* lb = findLocal(s)) {
            return loadFromLocal(blk, *lb);
        }

        if (const auto it = scalarParamMap.find(s); it != scalarParamMap.end()) {
            Inst inst;
            inst.op = OpCode::ScalarParam;
            inst.type = toIRScalar(it->second.first);
            inst.paramIndex = it->second.second;
            return FrontendVal::Scalar(it->second.first, ir.emit(blk, std::move(inst)));
        }

        if (const auto it = spec.find(s); it != spec.end()) {
            const auto& v = it->second;
            if (const auto* b = std::get_if<bool>(&v)) {
                return FrontendVal::Scalar(ValueType::Bool, emitConstBool(blk, *b));
            }
            if (const auto* u = std::get_if<U64>(&v)) {
                return FrontendVal::Scalar(ValueType::U64, emitConstInt(blk, IRType::U64, *u));
            }
            if (const auto* i = std::get_if<I64>(&v)) {
                return FrontendVal::Scalar(ValueType::I64, emitConstInt(blk, IRType::I64, static_cast<U64>(*i)));
            }
            if (const auto* d = std::get_if<F64>(&v)) {
                return FrontendVal::Scalar(ValueType::F32, emitConstFloat(blk, IRType::F32, *d));
            }
        }

        if (std::isdigit(static_cast<unsigned char>(s[0])) ||
            (s[0] == '-' && s.size() > 1 && std::isdigit(static_cast<unsigned char>(s[1])))) {
            if (s.ends_with("u8")) {
                const U64 v = std::stoull(s.substr(0, s.size() - 2), nullptr, 0);
                return FrontendVal::Scalar(ValueType::U8, emitConstInt(blk, IRType::U8, v));
            }
            if (s.ends_with("u64")) {
                const U64 v = std::stoull(s.substr(0, s.size() - 3), nullptr, 0);
                return FrontendVal::Scalar(ValueType::U64, emitConstInt(blk, IRType::U64, v));
            }
            if (s.ends_with("u32")) {
                const U64 v = std::stoull(s.substr(0, s.size() - 3), nullptr, 0);
                return FrontendVal::Scalar(ValueType::U32, emitConstInt(blk, IRType::U32, v));
            }
            if (s.ends_with("i32")) {
                const I64 v = std::stoll(s.substr(0, s.size() - 3), nullptr, 0);
                return FrontendVal::Scalar(ValueType::I32, emitConstInt(blk, IRType::I32, static_cast<U64>(v)));
            }
            const bool isHex = (s.starts_with("0x") || s.starts_with("0X") ||
                                s.starts_with("-0x") || s.starts_with("-0X"));
            if (!isHex && s.ends_with("f")) {
                const F64 v = std::stod(s.substr(0, s.size() - 1));
                return FrontendVal::Scalar(ValueType::F32, emitConstFloat(blk, IRType::F32, v));
            }
            if (!isHex && (s.find('.') != std::string::npos ||
                           s.find('e') != std::string::npos ||
                           s.find('E') != std::string::npos)) {
                const F64 v = std::stod(s);
                return FrontendVal::Scalar(ValueType::F64, emitConstFloat(blk, IRType::F64, v));
            }
            if (s[0] == '-') {
                const I64 v = std::stoll(s, nullptr, 0);
                return FrontendVal::Scalar(ValueType::I64, emitConstInt(blk, IRType::I64, static_cast<U64>(v)));
            }
            const U64 v = std::stoull(s, nullptr, 0);
            return FrontendVal::Scalar(ValueType::U64, emitConstInt(blk, IRType::U64, v));
        }

        throw std::runtime_error("Unresolved identifier '" + s + "' at " + expr.loc());
    }

    ValueId computeFlatIndex(const std::vector<U64>& dims,
                             const SExpr& atExpr,
                             Block& blk) {
        if (atExpr.list.size() - 2 != dims.size()) {
            throw std::runtime_error("Array dimension mismatch at " + atExpr.loc());
        }
        ValueId flat = kInvalidValue;
        U32 stride = 1;
        for (int d = static_cast<int>(dims.size()) - 1; d >= 0; --d) {
            const FrontendVal idx = compileExpr(atExpr.list[2 + static_cast<std::size_t>(d)], blk);
            ValueId iv = emitCast(blk, idx.vals[0], IRType::U32);
            if (stride != 1) {
                iv = emitBinary(blk, OpCode::Mul, iv, emitConstInt(blk, IRType::U32, stride), IRType::U32);
            }
            flat = (flat == kInvalidValue) ? iv : emitBinary(blk, OpCode::Add, flat, iv, IRType::U32);
            stride *= static_cast<U32>(dims[static_cast<std::size_t>(d)]);
        }
        return flat == kInvalidValue ? emitConstInt(blk, IRType::U32, 0) : flat;
    }

    std::optional<U64> tryComptimeFlatIndex(const std::vector<U64>& dims,
                                            const SExpr& atExpr) {
        if (atExpr.list.size() < 2 || atExpr.list.size() - 2 != dims.size()) {
            throw std::runtime_error("Array dimension mismatch at " + atExpr.loc());
        }
        U64 flat = 0;
        U64 stride = 1;
        for (int d = static_cast<int>(dims.size()) - 1; d >= 0; --d) {
            const auto iv = tryComptimeInt(atExpr.list[2 + static_cast<std::size_t>(d)]);
            if (!iv) return std::nullopt;
            flat += static_cast<U64>(*iv) * stride;
            stride *= dims[static_cast<std::size_t>(d)];
        }
        return flat;
    }

    FrontendVal compileExpr(const SExpr& expr, Block& blk) {
        if (expr.isAtom()) return evalAtom(expr, blk);
        if (expr.list.empty()) return {};

        const std::string& head = expr.list[0].atom;

        if (head == "shared") {
            if (expr.list.size() < 3 || !expr.list[1].isAtom() ||
                !expr.list[2].isHead("Array") || expr.list[2].list.size() < 3) {
                throw std::runtime_error("Expected (shared name (Array T D0 ...)) at " + expr.loc());
            }
            const std::string& name = expr.list[1].atom;
            const auto& arrTy = expr.list[2];
            const ValueType elemDt = resolveType(arrTy.list[1]).dt;
            std::vector<U64> dims;
            U64 total = 1;
            for (std::size_t i = 2; i < arrTy.list.size(); ++i) {
                const I64 dSigned = evalComptimeInt(arrTy.list[i]);
                if (dSigned <= 0) {
                    throw std::runtime_error("Shared array dimension must be positive at " + arrTy.list[i].loc());
                }
                const U64 d = static_cast<U64>(dSigned);
                if (total > 0x7FFFFFFFULL / d) {
                    throw std::runtime_error("Shared array size exceeds 32-bit bound at " + expr.loc());
                }
                dims.push_back(d);
                total *= d;
            }
            const U32 comps = complexComponents(elemDt);
            SharedVar sv;
            sv.name = name;
            sv.elemType = componentIRType(elemDt);
            sv.count = total * comps;
            if (sv.elemType == IRType::I16 || sv.elemType == IRType::U16) ir.usesInt16 = true;
            if (sv.elemType == IRType::I8  || sv.elemType == IRType::U8)  ir.usesInt8  = true;
            const U32 svId = static_cast<U32>(ir.sharedVars.size());
            ir.sharedVars.push_back(sv);
            arrays[name] = ArrayBinding{elemDt, std::move(dims), true, svId, {}};
            return {};
        }

        if (head == "local") {
            if (expr.list.size() < 3 || !expr.list[1].isAtom() ||
                !expr.list[2].isHead("Array") || expr.list[2].list.size() < 3) {
                throw std::runtime_error("Expected (local name (Array T D0 ...)) at " + expr.loc());
            }
            const std::string& name = expr.list[1].atom;
            const auto& arrTy = expr.list[2];
            const ValueType elemDt = resolveType(arrTy.list[1]).dt;
            std::vector<U64> dims;
            U64 total = 1;
            for (std::size_t i = 2; i < arrTy.list.size(); ++i) {
                const I64 dSigned = evalComptimeInt(arrTy.list[i]);
                if (dSigned <= 0) {
                    throw std::runtime_error("Local array dimension must be positive at " + arrTy.list[i].loc());
                }
                const U64 d = static_cast<U64>(dSigned);
                if (total > 4096ULL / d) {
                    throw std::runtime_error("Local array exceeds maximum scalarized size (4096) at " + expr.loc());
                }
                dims.push_back(d);
                total *= d;
            }
            const U32 comps = complexComponents(elemDt);
            const IRType ct = componentIRType(elemDt);
            ArrayBinding ab{elemDt, std::move(dims), false, 0, {}};
            for (U64 i = 0; i < total * comps; ++i) {
                const U32 lvId = static_cast<U32>(ir.localVars.size());
                ir.localVars.push_back({name + "_" + std::to_string(i), ct});
                ab.localVarIds.push_back(lvId);
                const ValueId z = IsIRFloat(ct) ? emitConstFloat(blk, ct, 0.0) : emitConstInt(blk, ct, 0);
                Inst st;
                st.op = OpCode::LocalStore;
                st.type = IRType::Void;
                st.paramIndex = lvId;
                st.args = {z};
                ir.emit(blk, std::move(st));
            }
            arrays[name] = std::move(ab);
            return {};
        }

        if (head == "let") {
            scopes.emplace_back();
            for (const auto& binding : expr.list[1].list) {
                const FrontendVal val = compileExpr(binding.list[1], blk);
                if (binding.list[0].isAtom()) {
                    const std::string& vname = binding.list[0].atom;
                    if (!isVarMutatedInRange(expr.list, 2, vname)) {
                        LocalBinding lb;
                        lb.type = val.type;
                        lb.isSSA = true;
                        lb.ssaVals = val.vals;
                        scopes.back()[vname] = std::move(lb);
                    } else {
                        LocalBinding lb = allocLocalBinding(vname, val.type);
                        storeToLocal(blk, lb, val);
                        scopes.back()[vname] = std::move(lb);
                    }
                } else {
                    for (std::size_t i = 0; i < binding.list[0].list.size(); ++i) {
                        const std::string& vname = binding.list[0].list[i].atom;
                        const Type elemT = val.type.tupleElems.at(i);
                        if (!isVarMutatedInRange(expr.list, 2, vname)) {
                            LocalBinding lb;
                            lb.type = elemT;
                            lb.isSSA = true;
                            lb.ssaVals = {val.vals.at(i)};
                            scopes.back()[vname] = std::move(lb);
                        } else {
                            FrontendVal elemVal;
                            elemVal.type = elemT;
                            elemVal.vals = {val.vals.at(i)};
                            LocalBinding lb = allocLocalBinding(vname, elemT);
                            storeToLocal(blk, lb, elemVal);
                            scopes.back()[vname] = std::move(lb);
                        }
                    }
                }
            }
            FrontendVal result;
            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                result = compileExpr(expr.list[i], blk);
            }
            scopes.pop_back();
            return result;
        }

        if (head == "set!") {
            const FrontendVal val = compileExpr(expr.list[2], blk);
            assignTarget(expr.list[1], val, blk);
            return {};
        }

        if (head == "+=") {
            const FrontendVal cur = compileExpr(expr.list[1], blk);
            const FrontendVal rhs = compileExpr(expr.list[2], blk);
            const FrontendVal sum = emitAddVal(cur, rhs, blk);
            assignTarget(expr.list[1], sum, blk);
            return {};
        }

        if (head == "when") {
            const FrontendVal cond = compileExpr(expr.list[1], blk);
            Stmt s;
            s.kind = Stmt::Kind::If;
            s.cond = cond.vals[0];
            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                compileExpr(expr.list[i], s.thenBlock);
            }
            blk.push_back(std::move(s));
            return {};
        }

        if (head == "when-const") {
            if (evalComptimeBool(expr.list[1])) {
                for (std::size_t i = 2; i < expr.list.size(); ++i) {
                    compileExpr(expr.list[i], blk);
                }
            }
            return {};
        }

        if (head == "if") {
            const FrontendVal cond = compileExpr(expr.list[1], blk);
            Stmt s;
            s.kind = Stmt::Kind::If;
            s.cond = cond.vals[0];
            compileExpr(expr.list[2], s.thenBlock);
            if (expr.list.size() > 3) {
                compileExpr(expr.list[3], s.elseBlock);
            }
            blk.push_back(std::move(s));
            return {};
        }

        if (head == "unroll") {
            if (expr.list.size() < 2 || !expr.list[1].isList() || expr.list[1].list.size() < 3) {
                throw std::runtime_error("Invalid (unroll (var start end [step]) ...) at " + expr.loc());
            }
            const auto& hdr = expr.list[1].list;
            const std::string& var = hdr[0].atom;
            const I64 start = evalComptimeInt(hdr[1]);
            const I64 end = evalComptimeInt(hdr[2]);
            const I64 step = (hdr.size() > 3) ? evalComptimeInt(hdr[3]) : 1;
            if (step == 0) {
                throw std::runtime_error("Unroll step cannot be zero at " + expr.loc());
            }
            const auto prev = comptimeInts.find(var);
            std::optional<I64> saved;
            if (prev != comptimeInts.end()) saved = prev->second;

            for (I64 v = start; step > 0 ? (v < end) : (v > end); v += step) {
                comptimeInts[var] = v;
                for (std::size_t i = 2; i < expr.list.size(); ++i) {
                    compileExpr(expr.list[i], blk);
                }
            }
            if (saved) comptimeInts[var] = *saved;
            else comptimeInts.erase(var);
            return {};
        }

        if (head == "for") {
            if (expr.list.size() < 2 || !expr.list[1].isList() || expr.list[1].list.size() < 3) {
                throw std::runtime_error("Expected (for (var start end) ...) at " + expr.loc());
            }
            const auto& hdr = expr.list[1].list;
            const std::string& var = hdr[0].atom;
            const auto cStart = tryComptimeInt(hdr[1]);
            const auto cEnd = tryComptimeInt(hdr[2]);
            const FrontendVal startV = compileExpr(hdr[1], blk);
            const FrontendVal endV = compileExpr(hdr[2], blk);
            const bool startFits32 = (startV.type.dt == ValueType::U32) ||
                                     (cStart && *cStart >= 0 && *cStart <= 0xFFFFFFFFLL);
            const bool endFits32 = (endV.type.dt == ValueType::U32) ||
                                   (cEnd && *cEnd >= 0 && *cEnd <= 0xFFFFFFFFLL);
            const bool use32 = startFits32 && endFits32;
            const IRType lt = use32 ? IRType::U32 : IRType::U64;
            const ValueType ldt = use32 ? ValueType::U32 : ValueType::U64;
            const ValueId startVal = emitCast(blk, startV.vals[0], lt);
            const ValueId endVal = emitCast(blk, endV.vals[0], lt);

            // Auto-unroll simple leaf (for ...) loops by 8x for memory-level parallelism.
            constexpr U64 kAutoUnrollFactor = 8;
            constexpr std::size_t kMaxUnrollAstNodes = 48;
            std::size_t astNodes = 0;
            bool allowUnroll = true;
            const auto inspectBody = [&](const auto& self, const SExpr& node) -> void {
                if (!allowUnroll) return;
                if (++astNodes > kMaxUnrollAstNodes) {
                    allowUnroll = false;
                    return;
                }
                if (!node.isList() || node.list.empty()) return;
                if (node.list[0].isAtom()) {
                    const std::string& h = node.list[0].atom;
                    if (h == "barrier" || h == "return" || h == "for" || h == "unroll" ||
                        h == "shared" || h == "local" || h == "atomic-add" ||
                        h == "shfl" || h == "ballot" || h == "/" || h == "%" ||
                        fns.contains(h)) {
                        allowUnroll = false;
                        return;
                    }
                    if ((h == "set!" || h == "+=") && node.list.size() >= 2 &&
                        node.list[1].isAtom() && node.list[1].atom == var) {
                        allowUnroll = false;
                        return;
                    }
                }
                for (const auto& child : node.list) {
                    self(self, child);
                }
            };
            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                inspectBody(inspectBody, expr.list[i]);
            }
            scopes.emplace_back();
            const LocalBinding lb = allocLocalBinding(var, Type::Data(ldt));
            storeToLocal(blk, lb, FrontendVal::Scalar(ldt, startVal));

            if (allowUnroll) {
                const ValueId hasIters = emitBinary(blk, OpCode::Lt, startVal, endVal, IRType::Bool);
                const ValueId rawDiff = emitBinary(blk, OpCode::Sub, endVal, startVal, lt);
                const ValueId zero = emitConstInt(blk, lt, 0);
                const ValueId safeDiff = ir.emit(blk, Inst{kInvalidValue, OpCode::Select, lt, {hasIters, rawDiff, zero}});
                const U64 maskBits = use32 ? 0xFFFFFFF8ULL : ~7ULL;
                const ValueId alignedDiff = emitBinary(blk, OpCode::BitAnd, safeDiff, emitConstInt(blk, lt, maskBits), lt);
                const ValueId unrollEnd = emitBinary(blk, OpCode::Add, startVal, alignedDiff, lt);

                Stmt wsMain;
                wsMain.kind = Stmt::Kind::While;
                const FrontendVal cur = loadFromLocal(wsMain.condBlock, lb);
                wsMain.whileCond = emitBinary(wsMain.condBlock, OpCode::Lt, cur.vals[0], unrollEnd, IRType::Bool);

                const FrontendVal base = loadFromLocal(wsMain.bodyBlock, lb);
                for (U64 u = 0; u < kAutoUnrollFactor; ++u) {
                    const ValueId iterVal = (u == 0)
                        ? base.vals[0]
                        : emitBinary(wsMain.bodyBlock, OpCode::Add, base.vals[0],
                                     emitConstInt(wsMain.bodyBlock, lt, u), lt);
                    LocalBinding ssaVar;
                    ssaVar.type = Type::Data(ldt);
                    ssaVar.isSSA = true;
                    ssaVar.ssaVals = {iterVal};
                    scopes.back()[var] = std::move(ssaVar);
                    for (std::size_t i = 2; i < expr.list.size(); ++i) {
                        compileExpr(expr.list[i], wsMain.bodyBlock);
                    }
                }
                const ValueId nextChunk = emitBinary(wsMain.bodyBlock, OpCode::Add, base.vals[0],
                                                     emitConstInt(wsMain.bodyBlock, lt, kAutoUnrollFactor), lt);
                storeToLocal(wsMain.bodyBlock, lb, FrontendVal::Scalar(ldt, nextChunk));
                blk.push_back(std::move(wsMain));

                scopes.back()[var] = lb;
                Stmt wsTail;
                wsTail.kind = Stmt::Kind::While;
                const FrontendVal tCur = loadFromLocal(wsTail.condBlock, lb);
                wsTail.whileCond = emitBinary(wsTail.condBlock, OpCode::Lt, tCur.vals[0], endVal, IRType::Bool);
                for (std::size_t i = 2; i < expr.list.size(); ++i) {
                    compileExpr(expr.list[i], wsTail.bodyBlock);
                }
                const FrontendVal tCur2 = loadFromLocal(wsTail.bodyBlock, lb);
                const ValueId tNext = emitBinary(wsTail.bodyBlock, OpCode::Add, tCur2.vals[0],
                                                 emitConstInt(wsTail.bodyBlock, lt, 1), lt);
                storeToLocal(wsTail.bodyBlock, lb, FrontendVal::Scalar(ldt, tNext));
                blk.push_back(std::move(wsTail));
            } else {
                scopes.back()[var] = lb;
                Stmt ws;
                ws.kind = Stmt::Kind::While;
                const FrontendVal cur = loadFromLocal(ws.condBlock, lb);
                ws.whileCond = emitBinary(ws.condBlock, OpCode::Lt, cur.vals[0], endVal, IRType::Bool);

                for (std::size_t i = 2; i < expr.list.size(); ++i) {
                    compileExpr(expr.list[i], ws.bodyBlock);
                }
                const FrontendVal cur2 = loadFromLocal(ws.bodyBlock, lb);
                const ValueId next = emitBinary(ws.bodyBlock, OpCode::Add, cur2.vals[0],
                                                emitConstInt(ws.bodyBlock, lt, 1), lt);
                storeToLocal(ws.bodyBlock, lb, FrontendVal::Scalar(ldt, next));

                blk.push_back(std::move(ws));
            }
            scopes.pop_back();
            return {};
        }

        if (head == "barrier") {
            Inst b;
            b.op = OpCode::Barrier;
            b.type = IRType::Void;
            ir.emit(blk, std::move(b));
            return {};
        }

        if (head == "at") {
            const std::string& name = expr.list[1].atom;
            if (const auto sit = spec.find(name); sit != spec.end()) {
                const auto& arr = SpecAsU64Array(sit->second);
                const I64 idx = evalComptimeInt(expr.list[2]);
                return FrontendVal::Scalar(ValueType::U64, emitConstInt(blk, IRType::U64, arr.at(static_cast<std::size_t>(idx))));
            }
            const auto& ab = arrays.at(name);
            const U32 comps = complexComponents(ab.elemDt);
            if (ab.isShared) {
                const ValueId flat = computeFlatIndex(ab.dims, expr, blk);
                if (comps == 1) {
                    Inst ld;
                    ld.op = OpCode::SharedLoad;
                    ld.type = componentIRType(ab.elemDt);
                    ld.paramIndex = ab.sharedVarId;
                    ld.args = {flat};
                    return FrontendVal::Scalar(ab.elemDt, ir.emit(blk, std::move(ld)));
                }
                const ValueId base = emitBinary(blk, OpCode::Mul, flat, emitConstInt(blk, IRType::U32, comps), IRType::U32);
                std::vector<ValueId> vals;
                for (U32 c = 0; c < comps; ++c) {
                    const ValueId off = (c == 0) ? base : emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U32, c), IRType::U32);
                    Inst ld;
                    ld.op = OpCode::SharedLoad;
                    ld.type = componentIRType(ab.elemDt);
                    ld.paramIndex = ab.sharedVarId;
                    ld.args = {off};
                    vals.push_back(ir.emit(blk, std::move(ld)));
                }
                FrontendVal fv;
                fv.type = Type::Data(ab.elemDt);
                fv.vals = std::move(vals);
                return fv;
            }
            const auto cFlat = tryComptimeFlatIndex(ab.dims, expr);
            if (!cFlat) {
                throw std::runtime_error("Local array index must be comptime-known at " + expr.loc());
            }
            std::vector<ValueId> vals;
            for (U32 c = 0; c < comps; ++c) {
                const U32 lvId = ab.localVarIds.at((*cFlat) * comps + c);
                Inst ld;
                ld.op = OpCode::LocalLoad;
                ld.type = ir.localVars[lvId].type;
                ld.paramIndex = lvId;
                vals.push_back(ir.emit(blk, std::move(ld)));
            }
            FrontendVal fv;
            fv.type = Type::Data(ab.elemDt);
            fv.vals = std::move(vals);
            return fv;
        }

        if (head == "load" || head == "load-streaming") {
            if (expr.list.size() < 3) {
                throw std::runtime_error("Expected (load buf idx) at " + expr.loc());
            }
            const bool streaming = (head == "load-streaming");
            const FrontendVal idx = compileExpr(expr.list[2], blk);
            const ValueId idxU64 = emitCast(blk, idx.vals[0], IRType::U64);

            if (expr.list[1].isAtom() && bufs.contains(expr.list[1].atom)) {
                const auto& bb = bufs.at(expr.list[1].atom);
                if (bb.elemType.kind == Type::Kind::Ptr) {
                    Inst ld;
                    ld.op = OpCode::BufLoad;
                    ld.type = IRType::U64;
                    ld.paramIndex = bb.bufParamIdx;
                    ld.args = {idxU64};
                    return FrontendVal::PtrVal(*bb.elemType.elem, bb.elemType.isMut, ir.emit(blk, std::move(ld)));
                }
                const ValueType dt = bb.elemType.dt;
                if (dt == ValueType::CF32) {
                    Inst ld{kInvalidValue, streaming ? OpCode::BufLoadStreaming : OpCode::BufLoad,
                            IRType::F32x2, {idxU64}, 0, 0.0, bb.bufParamIdx};
                    const ValueId v2 = ir.emit(blk, std::move(ld));
                    const ValueId re = ir.emit(blk, Inst{kInvalidValue, OpCode::VecExtract, IRType::F32, {v2}, 0});
                    const ValueId im = ir.emit(blk, Inst{kInvalidValue, OpCode::VecExtract, IRType::F32, {v2}, 1});
                    return FrontendVal::ComplexVal(dt, re, im);
                }
                if (IsComplex(dt)) {
                    const IRType sc = toIRScalar(ComplexScalar(dt));
                    const ValueId base = emitBinary(blk, OpCode::Mul, idxU64, emitConstInt(blk, IRType::U64, 2), IRType::U64);
                    const ValueId off1 = emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U64, 1), IRType::U64);
                    Inst l0{kInvalidValue, OpCode::BufLoad, sc, {base}, 0, 0.0, bb.bufParamIdx};
                    Inst l1{kInvalidValue, OpCode::BufLoad, sc, {off1}, 0, 0.0, bb.bufParamIdx};
                    return FrontendVal::ComplexVal(dt, ir.emit(blk, std::move(l0)), ir.emit(blk, std::move(l1)));
                }
                Inst ld;
                ld.op = streaming ? OpCode::BufLoadStreaming : OpCode::BufLoad;
                ld.type = toIRScalar(dt);
                ld.paramIndex = bb.bufParamIdx;
                ld.args = {idxU64};
                return FrontendVal::Scalar(dt, ir.emit(blk, std::move(ld)));
            }

            const FrontendVal ptr = compileExpr(expr.list[1], blk);
            if (ptr.type.kind != Type::Kind::Ptr) {
                throw std::runtime_error("Expected Buf or Ptr in load at " + expr.loc());
            }
            const ValueType dt = ptr.type.elem->dt;
            if (dt == ValueType::CF32) {
                Inst ld{kInvalidValue, OpCode::PtrLoad, IRType::F32x2, {ptr.vals[0], idxU64}};
                const ValueId v2 = ir.emit(blk, std::move(ld));
                const ValueId re = ir.emit(blk, Inst{kInvalidValue, OpCode::VecExtract, IRType::F32, {v2}, 0});
                const ValueId im = ir.emit(blk, Inst{kInvalidValue, OpCode::VecExtract, IRType::F32, {v2}, 1});
                return FrontendVal::ComplexVal(dt, re, im);
            }
            if (IsComplex(dt)) {
                const IRType sc = toIRScalar(ComplexScalar(dt));
                const ValueId base = emitBinary(blk, OpCode::Mul, idxU64, emitConstInt(blk, IRType::U64, 2), IRType::U64);
                const ValueId off1 = emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U64, 1), IRType::U64);
                Inst l0{kInvalidValue, OpCode::PtrLoad, sc, {ptr.vals[0], base}};
                Inst l1{kInvalidValue, OpCode::PtrLoad, sc, {ptr.vals[0], off1}};
                return FrontendVal::ComplexVal(dt, ir.emit(blk, std::move(l0)), ir.emit(blk, std::move(l1)));
            }
            Inst ld{kInvalidValue, OpCode::PtrLoad, toIRScalar(dt), {ptr.vals[0], idxU64}};
            return FrontendVal::Scalar(dt, ir.emit(blk, std::move(ld)));
        }

        if (head == "store") {
            if (expr.list.size() < 4) {
                throw std::runtime_error("Expected (store buf idx val) at " + expr.loc());
            }
            const FrontendVal idx = compileExpr(expr.list[2], blk);
            const ValueId idxU64 = emitCast(blk, idx.vals[0], IRType::U64);
            const FrontendVal val = compileExpr(expr.list[3], blk);

            if (expr.list[1].isAtom() && bufs.contains(expr.list[1].atom)) {
                const auto& bb = bufs.at(expr.list[1].atom);
                if (!bb.isMut) {
                    throw std::runtime_error("Cannot store to read-only buffer '" + expr.list[1].atom + "' at " + expr.loc());
                }
                const ValueType dt = bb.elemType.dt;
                if (dt == ValueType::CF32x2) {
                    Inst mk{kInvalidValue, OpCode::VecMake, IRType::F32x4,
                            {val.vals[0], val.vals[1], val.vals[2], val.vals[3]}};
                    const ValueId v4 = ir.emit(blk, std::move(mk));
                    Inst st{kInvalidValue, OpCode::BufStore, IRType::Void, {idxU64, v4}, 0, 0.0, bb.bufParamIdx};
                    ir.emit(blk, std::move(st));
                    return {};
                }
                if (dt == ValueType::CF32) {
                    const ValueId v2 = ir.emit(blk, Inst{kInvalidValue, OpCode::VecMake, IRType::F32x2,
                                                          {emitCast(blk, val.vals[0], IRType::F32),
                                                           emitCast(blk, val.vals[1], IRType::F32)}});
                    ir.emit(blk, Inst{kInvalidValue, OpCode::BufStore, IRType::Void, {idxU64, v2}, 0, 0.0, bb.bufParamIdx});
                    return {};
                }
                if (IsComplex(dt)) {
                    const IRType sc = toIRScalar(ComplexScalar(dt));
                    const ValueId base = emitBinary(blk, OpCode::Mul, idxU64, emitConstInt(blk, IRType::U64, 2), IRType::U64);
                    const ValueId off1 = emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U64, 1), IRType::U64);
                    Inst s0{kInvalidValue, OpCode::BufStore, IRType::Void, {base, emitCast(blk, val.vals[0], sc)}, 0, 0.0, bb.bufParamIdx};
                    Inst s1{kInvalidValue, OpCode::BufStore, IRType::Void, {off1, emitCast(blk, val.vals[1], sc)}, 0, 0.0, bb.bufParamIdx};
                    ir.emit(blk, std::move(s0));
                    ir.emit(blk, std::move(s1));
                    return {};
                }
                const IRType dstT = toIRScalar(dt);
                Inst st{kInvalidValue, OpCode::BufStore, IRType::Void, {idxU64, emitCast(blk, val.vals[0], dstT)}, 0, 0.0, bb.bufParamIdx};
                ir.emit(blk, std::move(st));
                return {};
            }

            const FrontendVal ptr = compileExpr(expr.list[1], blk);
            if (ptr.type.kind != Type::Kind::Ptr || !ptr.type.elem) {
                throw std::runtime_error("Expected Buf or Ptr in store at " + expr.loc());
            }
            if (!ptr.type.isMut) {
                throw std::runtime_error("Cannot store through read-only Ptr at " + expr.loc());
            }
            const ValueType dt = ptr.type.elem->dt;
            if (dt == ValueType::CF32) {
                const ValueId v2 = ir.emit(blk, Inst{kInvalidValue, OpCode::VecMake, IRType::F32x2,
                                                      {emitCast(blk, val.vals[0], IRType::F32),
                                                       emitCast(blk, val.vals[1], IRType::F32)}});
                ir.emit(blk, Inst{kInvalidValue, OpCode::PtrStore, IRType::Void, {ptr.vals[0], idxU64, v2}});
                return {};
            }
            if (IsComplex(dt)) {
                const IRType sc = toIRScalar(ComplexScalar(dt));
                const ValueId base = emitBinary(blk, OpCode::Mul, idxU64, emitConstInt(blk, IRType::U64, 2), IRType::U64);
                const ValueId off1 = emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U64, 1), IRType::U64);
                Inst s0{kInvalidValue, OpCode::PtrStore, IRType::Void, {ptr.vals[0], base, emitCast(blk, val.vals[0], sc)}};
                Inst s1{kInvalidValue, OpCode::PtrStore, IRType::Void, {ptr.vals[0], off1, emitCast(blk, val.vals[1], sc)}};
                ir.emit(blk, std::move(s0));
                ir.emit(blk, std::move(s1));
                return {};
            }
            const IRType dstT = toIRScalar(dt);
            Inst st{kInvalidValue, OpCode::PtrStore, IRType::Void, {ptr.vals[0], idxU64, emitCast(blk, val.vals[0], dstT)}};
            ir.emit(blk, std::move(st));
            return {};
        }

        if (head == "atomic-add") {
            if (expr.list.size() < 4 || !expr.list[1].isAtom() || !bufs.contains(expr.list[1].atom)) {
                throw std::runtime_error("Expected (atomic-add mut-buf idx val) at " + expr.loc());
            }
            const auto& bb = bufs.at(expr.list[1].atom);
            if (!bb.isMut) {
                throw std::runtime_error("Cannot atomic-add to read-only buffer '" + expr.list[1].atom + "' at " + expr.loc());
            }
            const FrontendVal idx = compileExpr(expr.list[2], blk);
            const FrontendVal val = compileExpr(expr.list[3], blk);
            const IRType t = toIRScalar(bb.elemType.dt);
            Inst aa{kInvalidValue, OpCode::BufAtomicAdd, t,
                    {emitCast(blk, idx.vals[0], IRType::U64), emitCast(blk, val.vals[0], t)},
                    0, 0.0, bb.bufParamIdx};
            return FrontendVal::Scalar(bb.elemType.dt, ir.emit(blk, std::move(aa)));
        }

        if (head == "cf32") {
            const FrontendVal re = compileExpr(expr.list[1], blk);
            const FrontendVal im = compileExpr(expr.list[2], blk);
            return FrontendVal::ComplexVal(ValueType::CF32,
                                           emitCast(blk, re.vals[0], IRType::F32),
                                           emitCast(blk, im.vals[0], IRType::F32));
        }
        if (head == "cf32x2") {
            const FrontendVal c0 = compileExpr(expr.list[1], blk);
            const FrontendVal c1 = compileExpr(expr.list[2], blk);
            return FrontendVal::Cf32x2Val(c0.vals[0], c0.vals[1], c1.vals[0], c1.vals[1]);
        }
        if (head == "tuple") {
            std::vector<Type> ts;
            std::vector<ValueId> vs;
            for (std::size_t i = 1; i < expr.list.size(); ++i) {
                const FrontendVal v = compileExpr(expr.list[i], blk);
                if (v.vals.size() != 1) {
                    throw std::runtime_error("Tuple elements must be single-value scalars at " + expr.loc());
                }
                ts.push_back(v.type);
                vs.push_back(v.vals[0]);
            }
            return FrontendVal::TupleVal(std::move(ts), std::move(vs));
        }

        if (head == "cast") {
            const Type dst = resolveType(expr.list[1]);
            const FrontendVal v = compileExpr(expr.list[2], blk);
            if (IsComplex(dst.dt)) {
                const IRType sc = toIRScalar(ComplexScalar(dst.dt));
                if (IsComplex(v.type.dt)) {
                    return FrontendVal::ComplexVal(dst.dt,
                                                   emitCast(blk, v.vals[0], sc),
                                                   emitCast(blk, v.vals[1], sc));
                }
                const ValueId z = IsIRFloat(sc) ? emitConstFloat(blk, sc, 0.0) : emitConstInt(blk, sc, 0);
                return FrontendVal::ComplexVal(dst.dt, emitCast(blk, v.vals[0], sc), z);
            }
            return FrontendVal::Scalar(dst.dt, emitCast(blk, v.vals[0], toIRScalar(dst.dt)));
        }

        if (head == "bitcast") {
            const Type dst = resolveType(expr.list[1]);
            const FrontendVal v = compileExpr(expr.list[2], blk);
            Inst bc{kInvalidValue, OpCode::Bitcast, toIRScalar(dst.dt), {v.vals[0]}};
            return FrontendVal::Scalar(dst.dt, ir.emit(blk, std::move(bc)));
        }

        if (head == "select") {
            if (expr.list.size() < 4) {
                throw std::runtime_error("Expected (select cond a b) at " + expr.loc());
            }
            const FrontendVal cond = compileExpr(expr.list[1], blk);
            const FrontendVal a = compileExpr(expr.list[2], blk);
            const FrontendVal b = compileExpr(expr.list[3], blk);
            if (IsComplex(a.type.dt) && a.type.dt == b.type.dt) {
                const IRType sc = toIRScalar(ComplexScalar(a.type.dt));
                const ValueId re = ir.emit(blk, Inst{kInvalidValue, OpCode::Select, sc, {cond.vals[0], a.vals[0], b.vals[0]}});
                const ValueId im = ir.emit(blk, Inst{kInvalidValue, OpCode::Select, sc, {cond.vals[0], a.vals[1], b.vals[1]}});
                return FrontendVal::ComplexVal(a.type.dt, re, im);
            }
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                throw std::runtime_error("Incompatible multi-component operands in select at " + expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            const IRType rt = ir.typeOf(va);
            Inst sel{kInvalidValue, OpCode::Select, rt, {cond.vals[0], va, vb}};
            return FrontendVal::Scalar(irToValueType(rt), ir.emit(blk, std::move(sel)));
        }

        if (head == "ballot") {
            const FrontendVal p = compileExpr(expr.list[1], blk);
            Inst b{kInvalidValue, OpCode::Ballot, IRType::U32, {p.vals[0]}};
            return FrontendVal::Scalar(ValueType::U32, ir.emit(blk, std::move(b)));
        }

        if (head == "shfl") {
            const FrontendVal v = compileExpr(expr.list[1], blk);
            const ValueId lane = emitCast(blk, compileExpr(expr.list[2], blk).vals[0], IRType::U32);
            const IRType vt = ir.typeOf(v.vals[0]);
            Inst sh{kInvalidValue, OpCode::Shfl, vt, {v.vals[0], lane}};
            return FrontendVal::Scalar(v.type.dt, ir.emit(blk, std::move(sh)));
        }

        if (head == "prmt") {
            const ValueId a = emitCast(blk, compileExpr(expr.list[1], blk).vals[0], IRType::U32);
            const ValueId b = emitCast(blk, compileExpr(expr.list[2], blk).vals[0], IRType::U32);
            const ValueId s = emitCast(blk, compileExpr(expr.list[3], blk).vals[0], IRType::U32);
            Inst p{kInvalidValue, OpCode::Prmt, IRType::U32, {a, b, s}};
            return FrontendVal::Scalar(ValueType::U32, ir.emit(blk, std::move(p)));
        }

        if (head == "dp4a") {
            const ValueId a = emitCast(blk, compileExpr(expr.list[1], blk).vals[0], IRType::U32);
            const ValueId b = emitCast(blk, compileExpr(expr.list[2], blk).vals[0], IRType::U32);
            const ValueId acc = emitCast(blk, compileExpr(expr.list[3], blk).vals[0], IRType::I32);
            Inst d{kInvalidValue, OpCode::Dp4a, IRType::I32, {a, b, acc}};
            return FrontendVal::Scalar(ValueType::I32, ir.emit(blk, std::move(d)));
        }

        if (head == "sin" || head == "cos") {
            const ValueId x = emitCast(blk, compileExpr(expr.list[1], blk).vals[0], IRType::F32);
            const OpCode op = (head == "sin") ? OpCode::Sin : OpCode::Cos;
            return FrontendVal::Scalar(ValueType::F32, ir.emit(blk, Inst{kInvalidValue, op, IRType::F32, {x}}));
        }

        if (head == "tanh") {
            const ValueId x = emitCast(blk, compileExpr(expr.list[1], blk).vals[0], IRType::F32);
            return FrontendVal::Scalar(ValueType::F32, ir.emit(blk, Inst{kInvalidValue, OpCode::Tanh, IRType::F32, {x}}));
        }

        if (head == "isfinite") {
            const FrontendVal x = compileExpr(expr.list[1], blk);
            return FrontendVal::Scalar(ValueType::Bool, ir.emit(blk, Inst{kInvalidValue, OpCode::IsFinite, IRType::Bool, {x.vals[0]}}));
        }

        if (head == "not") {
            const FrontendVal x = compileExpr(expr.list[1], blk);
            return FrontendVal::Scalar(ValueType::Bool, ir.emit(blk, Inst{kInvalidValue, OpCode::LogNot, IRType::Bool, {x.vals[0]}}));
        }

        if (head == "and" || head == "or") {
            const FrontendVal a = compileExpr(expr.list[1], blk);
            const FrontendVal b = compileExpr(expr.list[2], blk);
            const OpCode op = (head == "and") ? OpCode::LogAnd : OpCode::LogOr;
            return FrontendVal::Scalar(ValueType::Bool, emitBinary(blk, op, a.vals[0], b.vals[0], IRType::Bool));
        }

        if (head == "sqrt" || head == "rint") {
            if (expr.list.size() != 2) {
                throw std::runtime_error("Expected 1 argument to " + head + " at " + expr.loc());
            }
            const FrontendVal x = compileExpr(expr.list[1], blk);
            const bool isFloatVec = (x.type.dt == ValueType::F32x2 || x.type.dt == ValueType::F32x4);
            const bool validType = (head == "sqrt") ? (IsFloat(x.type.dt) || isFloatVec)
                                                    : IsFloat(x.type.dt);
            if (x.vals.size() != 1 || !validType) {
                throw std::runtime_error(head + " requires a floating-point operand at " + expr.loc());
            }
            const IRType irt = toIRScalar(x.type.dt);
            const OpCode op = (head == "sqrt") ? OpCode::Sqrt : OpCode::Rint;
            return FrontendVal::Scalar(x.type.dt, ir.emit(blk, Inst{kInvalidValue, op, irt, {x.vals[0]}}));
        }

        if (head == "min" || head == "max") {
            const FrontendVal a = compileExpr(expr.list[1], blk);
            const FrontendVal b = compileExpr(expr.list[2], blk);
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                throw std::runtime_error("Incompatible multi-component operands in select at " + expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            const IRType rt = ir.typeOf(va);
            const OpCode op = (head == "min") ? OpCode::Min : OpCode::Max;
            return FrontendVal::Scalar(irToValueType(rt), emitBinary(blk, op, va, vb, rt));
        }

        if (head == "frexp") {
            const ValueId x = emitCast(blk, compileExpr(expr.list[1], blk).vals[0], IRType::F32);
            const ValueId frac = ir.emit(blk, Inst{kInvalidValue, OpCode::FrexpFrac, IRType::F32, {x}});
            const ValueId exp  = ir.emit(blk, Inst{kInvalidValue, OpCode::FrexpExp,  IRType::I32, {x}});
            return FrontendVal::TupleVal({Type::Data(ValueType::F32), Type::Data(ValueType::I32)}, {frac, exp});
        }

        if (head == "abs") {
            const FrontendVal x = compileExpr(expr.list[1], blk);
            if (IsComplex(x.type.dt)) {
                const ValueType sc = ComplexScalar(x.type.dt);
                const ValueType outDt = IsFloat(sc) ? sc : ValueType::F32;
                const IRType irt = toIRScalar(outDt);
                const ValueId re = emitCast(blk, x.vals[0], irt);
                const ValueId im = emitCast(blk, x.vals[1], irt);
                const ValueId h = ir.emit(blk, Inst{kInvalidValue, OpCode::Hypot, irt, {re, im}});
                return FrontendVal::Scalar(outDt, h);
            }
            const IRType irt = toIRScalar(x.type.dt);
            return FrontendVal::Scalar(x.type.dt, ir.emit(blk, Inst{kInvalidValue, OpCode::Abs, irt, {x.vals[0]}}));
        }

        if (head == "norm2") {
            const FrontendVal x = compileExpr(expr.list[1], blk);
            const ValueType sc = ComplexScalar(x.type.dt);
            const IRType irt = toIRScalar(sc);
            const ValueId rr = emitBinary(blk, OpCode::Mul, x.vals[0], x.vals[0], irt);
            const ValueId ii = emitBinary(blk, OpCode::Mul, x.vals[1], x.vals[1], irt);
            return FrontendVal::Scalar(sc, emitBinary(blk, OpCode::Add, rr, ii, irt));
        }

        if (head == "+") {
            FrontendVal acc = compileExpr(expr.list[1], blk);
            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                acc = emitAddVal(acc, compileExpr(expr.list[i], blk), blk);
            }
            return acc;
        }
        if (head == "-") {
            const FrontendVal a = compileExpr(expr.list[1], blk);
            if (expr.list.size() == 2) {
                if (IsComplex(a.type.dt)) {
                    const IRType sc = toIRScalar(ComplexScalar(a.type.dt));
                    return FrontendVal::ComplexVal(
                        a.type.dt,
                        ir.emit(blk, Inst{kInvalidValue, OpCode::Neg, sc, {a.vals[0]}}),
                        ir.emit(blk, Inst{kInvalidValue, OpCode::Neg, sc, {a.vals[1]}}));
                }
                const IRType t = ir.typeOf(a.vals[0]);
                return FrontendVal::Scalar(a.type.dt, ir.emit(blk, Inst{kInvalidValue, OpCode::Neg, t, {a.vals[0]}}));
            }
            const FrontendVal b = compileExpr(expr.list[2], blk);
            if (IsComplex(a.type.dt) && IsComplex(b.type.dt)) {
                const IRType sc = toIRScalar(ComplexScalar(a.type.dt));
                return FrontendVal::ComplexVal(
                    a.type.dt,
                    emitBinary(blk, OpCode::Sub, a.vals[0], b.vals[0], sc),
                    emitBinary(blk, OpCode::Sub, a.vals[1], b.vals[1], sc));
            }
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                throw std::runtime_error("Incompatible multi-component operands in select at " + expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            return FrontendVal::Scalar(irToValueType(ir.typeOf(va)), emitBinary(blk, OpCode::Sub, va, vb, ir.typeOf(va)));
        }
        if (head == "*") {
            FrontendVal acc = compileExpr(expr.list[1], blk);
            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                acc = emitMulVal(acc, compileExpr(expr.list[i], blk), blk);
            }
            return acc;
        }
        if (head == "/" || head == "%") {
            const FrontendVal a = compileExpr(expr.list[1], blk);
            const FrontendVal b = compileExpr(expr.list[2], blk);
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                throw std::runtime_error("Incompatible multi-component operands in select at " + expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            const OpCode op = (head == "/") ? OpCode::Div : OpCode::Mod;
            return FrontendVal::Scalar(irToValueType(ir.typeOf(va)), emitBinary(blk, op, va, vb, ir.typeOf(va)));
        }

        if (head == "popcount") {
            const ValueId x = emitCast(blk, compileExpr(expr.list[1], blk).vals[0], IRType::U32);
            return FrontendVal::Scalar(ValueType::U32, ir.emit(blk, Inst{kInvalidValue, OpCode::Popcount, IRType::U32, {x}}));
        }
        static const std::unordered_map<std::string, OpCode> kBitOps = {
            {"&", OpCode::BitAnd}, {"|", OpCode::BitOr}, {"^", OpCode::BitXor},
            {"<<", OpCode::Shl},   {">>", OpCode::Shr},
        };
        if (const auto it = kBitOps.find(head); it != kBitOps.end()) {
            const FrontendVal a = compileExpr(expr.list[1], blk);
            const FrontendVal b = compileExpr(expr.list[2], blk);
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                throw std::runtime_error("Incompatible multi-component operands in select at " + expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            const IRType rt = ir.typeOf(va);
            return FrontendVal::Scalar(irToValueType(rt), emitBinary(blk, it->second, va, vb, rt));
        }

        static const std::unordered_map<std::string, OpCode> kCmp = {
            {"==", OpCode::Eq}, {"!=", OpCode::Ne},
            {"<",  OpCode::Lt}, {"<=", OpCode::Le},
            {">",  OpCode::Gt}, {">=", OpCode::Ge},
        };
        if (const auto it = kCmp.find(head); it != kCmp.end()) {
            const FrontendVal a = compileExpr(expr.list[1], blk);
            const FrontendVal b = compileExpr(expr.list[2], blk);
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                throw std::runtime_error("Incompatible multi-component operands in select at " + expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            return FrontendVal::Scalar(ValueType::Bool, emitBinary(blk, it->second, va, vb, IRType::Bool));
        }

        if (const auto it = fns.find(head); it != fns.end()) {
            const FnDef& fn = it->second;
            if (expr.list.size() - 1 != fn.params.size()) {
                throw std::runtime_error("Argument count mismatch calling '" + head + "' at " + expr.loc());
            }
            std::vector<FrontendVal> argVals;
            for (std::size_t i = 1; i < expr.list.size(); ++i) {
                argVals.push_back(compileExpr(expr.list[i], blk));
            }
            scopes.emplace_back();
            for (std::size_t i = 0; i < fn.params.size(); ++i) {
                const std::string& pname = fn.params[i].first;
                if (!isVarMutatedInRange(fn.body, 0, pname)) {
                    LocalBinding lb;
                    lb.type = argVals[i].type;
                    lb.isSSA = true;
                    lb.ssaVals = argVals[i].vals;
                    scopes.back()[pname] = std::move(lb);
                } else {
                    LocalBinding lb = allocLocalBinding(pname, argVals[i].type);
                    storeToLocal(blk, lb, argVals[i]);
                    scopes.back()[pname] = std::move(lb);
                }
            }
            FrontendVal ret;
            for (const auto& bodyExpr : fn.body) {
                ret = compileExpr(bodyExpr, blk);
            }
            scopes.pop_back();
            return ret;
        }

        throw std::runtime_error("Unknown form '(" + head + " ...)' at " + expr.loc());
    }

    FrontendVal emitAddVal(const FrontendVal& a, const FrontendVal& b, Block& blk) {
        if (IsComplex(a.type.dt) && IsComplex(b.type.dt)) {
            const IRType sc = toIRScalar(ComplexScalar(a.type.dt));
            return FrontendVal::ComplexVal(
                a.type.dt,
                emitBinary(blk, OpCode::Add, a.vals[0], b.vals[0], sc),
                emitBinary(blk, OpCode::Add, a.vals[1], b.vals[1], sc));
        }
        if (a.vals.size() != 1 || b.vals.size() != 1) {
            throw std::runtime_error("Incompatible operands in addition");
        }
        const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
        return FrontendVal::Scalar(irToValueType(ir.typeOf(va)), emitBinary(blk, OpCode::Add, va, vb, ir.typeOf(va)));
    }

    FrontendVal emitMulVal(const FrontendVal& a, const FrontendVal& b, Block& blk) {
        if (IsComplex(a.type.dt) && IsComplex(b.type.dt)) {
            const IRType sc = toIRScalar(ComplexScalar(a.type.dt));
            const ValueId rr = emitBinary(blk, OpCode::Mul, a.vals[0], b.vals[0], sc);
            const ValueId ii = emitBinary(blk, OpCode::Mul, a.vals[1], b.vals[1], sc);
            const ValueId ri = emitBinary(blk, OpCode::Mul, a.vals[0], b.vals[1], sc);
            const ValueId imRe = emitBinary(blk, OpCode::Mul, a.vals[1], b.vals[0], sc);
            return FrontendVal::ComplexVal(
                a.type.dt,
                emitBinary(blk, OpCode::Sub, rr, ii, sc),
                emitBinary(blk, OpCode::Add, ri, imRe, sc));
        }
        if (IsComplex(a.type.dt) && !IsComplex(b.type.dt)) {
            const IRType sc = toIRScalar(ComplexScalar(a.type.dt));
            const ValueId s = emitCast(blk, b.vals[0], sc);
            return FrontendVal::ComplexVal(
                a.type.dt,
                emitBinary(blk, OpCode::Mul, a.vals[0], s, sc),
                emitBinary(blk, OpCode::Mul, a.vals[1], s, sc));
        }
        if (!IsComplex(a.type.dt) && IsComplex(b.type.dt)) {
            return emitMulVal(b, a, blk);
        }
        const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
        return FrontendVal::Scalar(irToValueType(ir.typeOf(va)), emitBinary(blk, OpCode::Mul, va, vb, ir.typeOf(va)));
    }

    void assignTarget(const SExpr& target, const FrontendVal& val, Block& blk) {
        if (target.isAtom()) {
            auto* lb = findLocal(target.atom);
            if (!lb) {
                throw std::runtime_error("Unknown variable in set!: " + target.atom);
            }
            storeToLocal(blk, *lb, val);
            return;
        }
        if (target.isHead("at")) {
            const std::string& name = target.list[1].atom;
            const auto& ab = arrays.at(name);
            const U32 comps = complexComponents(ab.elemDt);
            const IRType ct = componentIRType(ab.elemDt);
            if (ab.isShared) {
                const ValueId flat = computeFlatIndex(ab.dims, target, blk);
                if (comps == 1) {
                    Inst st{kInvalidValue, OpCode::SharedStore, IRType::Void,
                            {flat, emitCast(blk, val.vals[0], ct)}, 0, 0.0, ab.sharedVarId};
                    ir.emit(blk, std::move(st));
                } else {
                    const ValueId base = emitBinary(blk, OpCode::Mul, flat, emitConstInt(blk, IRType::U32, comps), IRType::U32);
                    for (U32 c = 0; c < comps; ++c) {
                        const ValueId off = (c == 0) ? base : emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U32, c), IRType::U32);
                        Inst st{kInvalidValue, OpCode::SharedStore, IRType::Void,
                                {off, emitCast(blk, val.vals[c], ct)}, 0, 0.0, ab.sharedVarId};
                        ir.emit(blk, std::move(st));
                    }
                }
                return;
            }
            const auto cFlat = tryComptimeFlatIndex(ab.dims, target);
            if (!cFlat) {
                throw std::runtime_error("Local array store index must be comptime-known at " + target.loc());
            }
            for (U32 c = 0; c < comps; ++c) {
                const U32 lvId = ab.localVarIds.at((*cFlat) * comps + c);
                Inst st{kInvalidValue, OpCode::LocalStore, IRType::Void,
                        {emitCast(blk, val.vals[c], ct)}, 0, 0.0, lvId};
                ir.emit(blk, std::move(st));
            }
            return;
        }
        throw std::runtime_error("Invalid assignment target at " + target.loc());
    }
};

}  // namespace

KernelIR CompileToIR(const std::string& source,
                     const Samurai::SpecMap& specs,
                     const bool optimize) {
    FrontendCompiler compiler;
    return compiler.compile(source, specs, optimize);
}

}  // namespace Jetstream::detail::samurai
