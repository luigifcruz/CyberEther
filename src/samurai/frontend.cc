#include "samurai/frontend.hh"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "jetstream/logger.hh"
#include "jetstream/macros.hh"
#include "samurai/optimizer.hh"
#include "samurai/sexpr.hh"
#include "samurai/types.hh"

namespace Jetstream::detail::samurai {

namespace {

// Number parsing with std::strto* semantics (base prefixes, leading sign,
// trailing characters ignored), reporting failure instead of throwing.
bool ParseSignedLiteral(const std::string& text, I64& out) {
    if (text.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long value = std::strtoll(text.c_str(), &end, 0);
    if (end == text.c_str() || errno == ERANGE) {
        return false;
    }
    out = static_cast<I64>(value);
    return true;
}

bool ParseUnsignedLiteral(const std::string& text, U64& out) {
    if (text.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 0);
    if (end == text.c_str() || errno == ERANGE) {
        return false;
    }
    out = static_cast<U64>(value);
    return true;
}

bool ParseFloatLiteral(const std::string& text, F64& out) {
    if (text.empty()) {
        return false;
    }
    std::istringstream stream(text);
    stream.imbue(std::locale::classic());
    double value = 0.0;
    stream >> value;
    if (stream.fail() || stream.peek() != std::char_traits<char>::eof() ||
        !std::isfinite(value)) {
        return false;
    }
    out = static_cast<F64>(value);
    return true;
}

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
    Result compile(const std::string& source,
                   const Samurai::SpecMap& specIn,
                   const bool optimize,
                   KernelIR& out) {
        std::vector<SExpr> forms;
        JST_CHECK(ParseSExprs(source, forms));
        spec = specIn;
        fns.clear();

        const SExpr* kernelForm = nullptr;
        for (const auto& f : forms) {
            if (f.isHead("fn")) {
                JST_CHECK(registerFn(f));
            } else if (f.isHead("kernel")) {
                kernelForm = &f;
            } else {
                return fail("Unknown top-level form at {}.", f.loc());
            }
        }
        if (!kernelForm) {
            return fail("No (kernel ...) form found.");
        }
        JST_CHECK(compileKernel(*kernelForm, optimize, out));

        return Result::SUCCESS;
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

    // Set while probing whether an expression is comptime-known, so the
    // probe does not report errors for expressions that are simply runtime.
    bool quiet = false;

    template<typename... Args>
    Result fail(jst::fmt::format_string<Args...> format, Args&&... args) const {
        if (!quiet) {
            JST_ERROR("[SAMURAI] {}", jst::fmt::format(format, std::forward<Args>(args)...));
        }
        return Result::ERROR;
    }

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

    Result toIRScalar(const ValueType dt, IRType& out) const {
        switch (dt) {
            case ValueType::Void:  out = IRType::Void;  break;
            case ValueType::Bool:  out = IRType::Bool;  break;
            case ValueType::I8:    out = IRType::I8;    break;
            case ValueType::I16:   out = IRType::I16;   break;
            case ValueType::I32:   out = IRType::I32;   break;
            case ValueType::I64:   out = IRType::I64;   break;
            case ValueType::U8:    out = IRType::U8;    break;
            case ValueType::U16:   out = IRType::U16;   break;
            case ValueType::U32:   out = IRType::U32;   break;
            case ValueType::U64:   out = IRType::U64;   break;
            case ValueType::F32:   out = IRType::F32;   break;
            case ValueType::F64:   out = IRType::F64;   break;
            case ValueType::U32x2: out = IRType::U32x2; break;
            case ValueType::U32x4: out = IRType::U32x4; break;
            case ValueType::F32x2: out = IRType::F32x2; break;
            case ValueType::F32x4: out = IRType::F32x4; break;
            default:
                return fail("Cannot lower non-scalar type '{}' directly.", ValueTypeName(dt));
        }

        return Result::SUCCESS;
    }

    Result bufferLoweredElem(const Type& elem, IRType& out) const {
        if (elem.kind == Type::Kind::Ptr) {
            out = IRType::U64;
            return Result::SUCCESS;
        }
        if (elem.kind == Type::Kind::Data) {
            if (elem.dt == ValueType::CF32) {
                out = IRType::F32x2;
                return Result::SUCCESS;
            }
            if (IsComplex(elem.dt)) {
                return toIRScalar(ComplexScalar(elem.dt), out);
            }
            if (elem.dt == ValueType::CF32x2) {
                out = IRType::F32x4;
                return Result::SUCCESS;
            }
            return toIRScalar(elem.dt, out);
        }
        return fail("Unsupported buffer element type.");
    }

    static U32 complexComponents(const ValueType dt) {
        if (IsComplex(dt)) return 2;
        if (dt == ValueType::CF32x2) return 4;
        return 1;
    }

    Result componentIRType(const ValueType dt, IRType& out) const {
        if (IsComplex(dt)) {
            return toIRScalar(ComplexScalar(dt), out);
        }
        if (dt == ValueType::CF32x2) {
            out = IRType::F32;
            return Result::SUCCESS;
        }
        return toIRScalar(dt, out);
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

    Result registerFn(const SExpr& f) {
        if (f.list.size() < 5) {
            return fail("Invalid (fn ...) at {}.", f.loc());
        }
        FnDef def;
        def.name = f.list[1].atom;
        for (const auto& p : f.list[2].list) {
            if (p.list.size() != 2) {
                return fail("Invalid fn param at {}.", p.loc());
            }
            def.params.push_back({p.list[0].atom, p.list[1]});
        }
        def.retType = f.list[3];
        for (std::size_t i = 4; i < f.list.size(); ++i) {
            def.body.push_back(f.list[i]);
        }
        fns[def.name] = std::move(def);

        return Result::SUCCESS;
    }

    Result resolveType(const SExpr& expr, Type& out) {
        if (expr.isAtom()) {
            const auto it = spec.find(expr.atom);
            if (it != spec.end()) {
                ValueType dt;
                if (!SpecAsValueType(it->second, dt)) {
                    return fail("Spec '{}' is not a DataType at {}.", expr.atom, expr.loc());
                }
                out = Type::Data(dt);
                return Result::SUCCESS;
            }
            ValueType dt;
            if (ParseValueType(expr.atom, dt)) {
                out = Type::Data(dt);
                return Result::SUCCESS;
            }
            return fail("Unknown type '{}' at {}.", expr.atom, expr.loc());
        }
        if ((expr.isHead("Buf") || expr.isHead("MutBuf") ||
             expr.isHead("Ptr") || expr.isHead("MutPtr")) && expr.list.size() == 2) {
            Type inner;
            JST_CHECK(resolveType(expr.list[1], inner));
            const bool isMut = expr.isHead("MutBuf") || expr.isHead("MutPtr");
            const bool isBuf = expr.isHead("Buf") || expr.isHead("MutBuf");
            out = isBuf ? Type::Buf(std::move(inner), isMut) : Type::Ptr(std::move(inner), isMut);
            return Result::SUCCESS;
        }
        if (expr.isHead("Complex") && expr.list.size() == 2) {
            Type inner;
            JST_CHECK(resolveType(expr.list[1], inner));
            out = Type::Data(ToComplex(inner.dt));
            return Result::SUCCESS;
        }
        if (expr.isHead("Tuple")) {
            std::vector<Type> ts;
            for (std::size_t i = 1; i < expr.list.size(); ++i) {
                Type element;
                JST_CHECK(resolveType(expr.list[i], element));
                ts.push_back(std::move(element));
            }
            out = Type::Tuple(std::move(ts));
            return Result::SUCCESS;
        }
        return fail("Invalid type expression at {}.", expr.loc());
    }

    Result evalComptimeInt(const SExpr& expr, I64& out) {
        if (expr.isAtom()) {
            const auto cit = comptimeInts.find(expr.atom);
            if (cit != comptimeInts.end()) {
                out = cit->second;
                return Result::SUCCESS;
            }
            if (findLocal(expr.atom) != nullptr || scalarParamMap.contains(expr.atom)) {
                return fail("Runtime variable cannot be evaluated at comptime at {}.", expr.loc());
            }
            const auto sit = spec.find(expr.atom);
            if (sit != spec.end()) {
                if (!SpecAsI64(sit->second, out)) {
                    return fail("Spec '{}' is not an integer at {}.", expr.atom, expr.loc());
                }
                return Result::SUCCESS;
            }
            if (!ParseSignedLiteral(expr.atom, out)) {
                return fail("Cannot evaluate '{}' as a comptime int at {}.", expr.atom, expr.loc());
            }
            return Result::SUCCESS;
        }
        if (expr.isHead("+")) {
            I64 acc = 0;
            for (std::size_t i = 1; i < expr.list.size(); ++i) {
                I64 term = 0;
                JST_CHECK(evalComptimeInt(expr.list[i], term));
                acc += term;
            }
            out = acc;
            return Result::SUCCESS;
        }
        if (expr.isHead("-")) {
            I64 lhs = 0;
            JST_CHECK(evalComptimeInt(expr.list[1], lhs));
            if (expr.list.size() == 2) {
                out = -lhs;
                return Result::SUCCESS;
            }
            I64 rhs = 0;
            JST_CHECK(evalComptimeInt(expr.list[2], rhs));
            out = lhs - rhs;
            return Result::SUCCESS;
        }
        if (expr.isHead("*")) {
            I64 acc = 1;
            for (std::size_t i = 1; i < expr.list.size(); ++i) {
                I64 factor = 0;
                JST_CHECK(evalComptimeInt(expr.list[i], factor));
                acc *= factor;
            }
            out = acc;
            return Result::SUCCESS;
        }
        if (expr.isHead("/") || expr.isHead("%")) {
            const bool isDiv = expr.isHead("/");
            if (expr.list.size() < 3) {
                return fail("Expected 2 arguments to comptime '{}' at {}.", isDiv ? "/" : "%", expr.loc());
            }
            I64 rhs = 0;
            JST_CHECK(evalComptimeInt(expr.list[2], rhs));
            if (rhs == 0) {
                return fail("Comptime {} by zero at {}.", isDiv ? "division" : "modulo", expr.loc());
            }
            I64 lhs = 0;
            JST_CHECK(evalComptimeInt(expr.list[1], lhs));
            out = isDiv ? lhs / rhs : lhs % rhs;
            return Result::SUCCESS;
        }
        if (expr.isHead("at") && expr.list.size() == 3) {
            const auto sit = spec.find(expr.list[1].atom);
            if (sit == spec.end()) {
                return fail("Unknown spec array '{}' at {}.", expr.list[1].atom, expr.loc());
            }
            const auto* arr = SpecAsU64Array(sit->second);
            if (!arr) {
                return fail("Spec '{}' is not a U64 array at {}.", expr.list[1].atom, expr.loc());
            }
            I64 idx = 0;
            JST_CHECK(evalComptimeInt(expr.list[2], idx));
            if (idx < 0 || static_cast<U64>(idx) >= arr->size()) {
                return fail("Index {} is out of bounds for spec array '{}' at {}.", idx, expr.list[1].atom, expr.loc());
            }
            out = static_cast<I64>((*arr)[static_cast<std::size_t>(idx)]);
            return Result::SUCCESS;
        }
        return fail("Cannot evaluate comptime int at {}.", expr.loc());
    }

    Result evalComptimeBool(const SExpr& expr, bool& out) {
        if (expr.isAtom("true")) {
            out = true;
            return Result::SUCCESS;
        }
        if (expr.isAtom("false")) {
            out = false;
            return Result::SUCCESS;
        }
        if (expr.isAtom()) {
            const auto sit = spec.find(expr.atom);
            if (sit != spec.end()) {
                if (!SpecAsBool(sit->second, out)) {
                    return fail("Spec '{}' is not a bool at {}.", expr.atom, expr.loc());
                }
                return Result::SUCCESS;
            }
        }
        if ((expr.isHead("==") || expr.isHead("!=") || expr.isHead("<") || expr.isHead(">")) &&
            expr.list.size() >= 3) {
            I64 lhs = 0;
            I64 rhs = 0;
            JST_CHECK(evalComptimeInt(expr.list[1], lhs));
            JST_CHECK(evalComptimeInt(expr.list[2], rhs));
            if (expr.isHead("=="))      out = lhs == rhs;
            else if (expr.isHead("!=")) out = lhs != rhs;
            else if (expr.isHead("<"))  out = lhs < rhs;
            else                        out = lhs > rhs;
            return Result::SUCCESS;
        }
        return fail("Cannot evaluate comptime bool at {}.", expr.loc());
    }

    std::optional<I64> tryComptimeInt(const SExpr& expr) {
        const bool wasQuiet = quiet;
        quiet = true;
        I64 value = 0;
        const Result result = evalComptimeInt(expr, value);
        quiet = wasQuiet;
        if (result != Result::SUCCESS) {
            return std::nullopt;
        }
        return value;
    }

    Result compileKernel(const SExpr& k, const bool optimize, KernelIR& out) {
        ir = KernelIR{};
        scopes.clear();
        arrays.clear();
        bufs.clear();
        scalarParamMap.clear();
        comptimeInts.clear();

        if (k.list.size() < 2 || !k.list[1].isAtom()) {
            return fail("Invalid (kernel ...) name at {}.", k.loc());
        }

        ir.name = k.list[1].atom;
        for (char& c : ir.name) {
            if (c == '-') c = '_';
        }

        std::size_t idx = 2;
        if (idx < k.list.size() && (k.list[idx].isHead("block") || k.list[idx].isHead("workgroup"))) {
            const auto& b = k.list[idx++];
            if (b.list.size() < 2) {
                return fail("Expected at least 1 dimension in (workgroup ...) at {}.", b.loc());
            }
            U32* dims[] = {&ir.wgX, &ir.wgY, &ir.wgZ};
            for (std::size_t d = 1; d < b.list.size() && d <= 3; ++d) {
                I64 value = 0;
                JST_CHECK(evalComptimeInt(b.list[d], value));
                *dims[d - 1] = static_cast<U32>(value);
            }
        }

        if (idx < k.list.size() && k.list[idx].isHead("spec")) {
            const auto& sp = k.list[idx++];
            for (std::size_t i = 1; i < sp.list.size(); ++i) {
                if (!sp.list[i].isList() || sp.list[i].list.size() < 2 || !sp.list[i].list[0].isAtom()) {
                    return fail("Invalid spec declaration at {}.", sp.list[i].loc());
                }
                const std::string& name = sp.list[i].list[0].atom;
                if (!spec.contains(name)) {
                    return fail("Missing required spec parameter '{}'.", name);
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
                    return fail("Invalid kernel parameter at {}.", a.loc());
                }
                const std::string& name = a.list[0].atom;
                Type t;
                JST_CHECK(resolveType(a.list[1], t));
                if (t.kind == Type::Kind::Buf) {
                    BufferParam bp;
                    bp.name = name;
                    bp.originalDataType = (t.elem->kind == Type::Kind::Data) ? ToDataType(t.elem->dt) : DataType::U64;
                    JST_CHECK(bufferLoweredElem(*t.elem, bp.elemType));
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
                    IRType irt;
                    JST_CHECK(toIRScalar(t.dt, irt));
                    const U32 align = IRTypeAlign(irt);
                    const U32 sz = IRTypeSize(irt);
                    pushOffset = AlignScalarOffset(pushOffset, align);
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
                    return fail("Unsupported kernel arg type for '{}'.", name);
                }
            }
            ir.totalCudaArgs = cudaArg;
            ir.pushConstantBytes = AlignScalarOffset(pushOffset, sizeof(U32));
        }

        scopes.emplace_back();
        for (; idx < k.list.size(); ++idx) {
            JST_CHECK(compileStatement(k.list[idx], ir.body));
        }
        scopes.pop_back();

        if (optimize) {
            JST_CHECK(OptimizeIR(ir));
        }
        out = std::move(ir);

        return Result::SUCCESS;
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

    Result allocLocalBinding(const std::string& name, const Type& t, LocalBinding& lb) {
        lb = LocalBinding{};
        lb.type = t;
        if (t.kind == Type::Kind::Ptr) {
            const U32 id = static_cast<U32>(ir.localVars.size());
            ir.localVars.push_back({name, IRType::U64});
            lb.localVarIds.push_back(id);
        } else if (t.kind == Type::Kind::Data) {
            const U32 n = complexComponents(t.dt);
            IRType ct;
            JST_CHECK(componentIRType(t.dt, ct));
            for (U32 i = 0; i < n; ++i) {
                const U32 id = static_cast<U32>(ir.localVars.size());
                ir.localVars.push_back({name + "_" + std::to_string(i), ct});
                lb.localVarIds.push_back(id);
            }
        } else {
            return fail("Cannot bind local '{}' of this type.", name);
        }

        return Result::SUCCESS;
    }

    Result storeToLocal(Block& blk, const LocalBinding& lb, const FrontendVal& value) {
        if (lb.type.kind == Type::Kind::Ptr && lb.type.isMut && !value.type.isMut) {
            return fail("Cannot assign read-only Ptr to mutable MutPtr local.");
        }
        if (value.vals.size() < lb.localVarIds.size()) {
            return fail("Cannot assign a value with {} component(s) to a local with {}.",
                        value.vals.size(), lb.localVarIds.size());
        }
        for (std::size_t i = 0; i < lb.localVarIds.size(); ++i) {
            const IRType dstT = ir.localVars[lb.localVarIds[i]].type;
            const ValueId v = emitCast(blk, value.vals[i], dstT);
            Inst st;
            st.op = OpCode::LocalStore;
            st.type = IRType::Void;
            st.paramIndex = lb.localVarIds[i];
            st.args = {v};
            ir.emit(blk, std::move(st));
        }

        return Result::SUCCESS;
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

    Result bindLocal(const std::string& name,
                     const FrontendVal& value,
                     const bool ssa,
                     Block& blk) {
        LocalBinding lb;
        if (ssa) {
            lb.type = value.type;
            lb.isSSA = true;
            lb.ssaVals = value.vals;
        } else {
            JST_CHECK(allocLocalBinding(name, value.type, lb));
            JST_CHECK(storeToLocal(blk, lb, value));
        }
        scopes.back()[name] = std::move(lb);

        return Result::SUCCESS;
    }

    Result evalAtom(const SExpr& expr, Block& blk, FrontendVal& out) {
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
            out = FrontendVal::Scalar(ValueType::U64, ir.emit(blk, std::move(inst)));
            return Result::SUCCESS;
        }

        if (s == "true" || s == "false") {
            out = FrontendVal::Scalar(ValueType::Bool, emitConstBool(blk, s == "true"));
            return Result::SUCCESS;
        }

        if (const auto dot = s.find('.');
            dot != std::string::npos && !std::isdigit(static_cast<unsigned char>(s[0])) && s[0] != '-') {
            const std::string base = s.substr(0, dot);
            const std::string field = s.substr(dot + 1);
            if (auto* lb = findLocal(base)) {
                const FrontendVal fv = loadFromLocal(blk, *lb);
                if (fv.type.kind == Type::Kind::Data && IsComplex(fv.type.dt)) {
                    const ValueType sc = ComplexScalar(fv.type.dt);
                    if (field == "re") {
                        out = FrontendVal::Scalar(sc, fv.vals[0]);
                        return Result::SUCCESS;
                    }
                    if (field == "im") {
                        out = FrontendVal::Scalar(sc, fv.vals[1]);
                        return Result::SUCCESS;
                    }
                }
                if (fv.type.kind == Type::Kind::Data &&
                    (fv.type.dt == ValueType::U32x4 || fv.type.dt == ValueType::U32x2 ||
                     fv.type.dt == ValueType::F32x4 || fv.type.dt == ValueType::F32x2)) {
                    U64 lane = 0;
                    if (field == "x") lane = 0;
                    else if (field == "y") lane = 1;
                    else if (field == "z") lane = 2;
                    else if (field == "w") lane = 3;
                    else return fail("Unknown vector field '{}' at {}.", s, expr.loc());

                    const ValueType sc = (fv.type.dt == ValueType::U32x4 || fv.type.dt == ValueType::U32x2)
                                             ? ValueType::U32
                                             : ValueType::F32;
                    Inst ex;
                    ex.op = OpCode::VecExtract;
                    JST_CHECK(toIRScalar(sc, ex.type));
                    ex.args = {fv.vals[0]};
                    ex.immU64 = lane;
                    out = FrontendVal::Scalar(sc, ir.emit(blk, std::move(ex)));
                    return Result::SUCCESS;
                }
            }
        }

        if (const auto it = comptimeInts.find(s); it != comptimeInts.end()) {
            out = FrontendVal::Scalar(ValueType::U64, emitConstInt(blk, IRType::U64, static_cast<U64>(it->second)));
            return Result::SUCCESS;
        }

        if (auto* lb = findLocal(s)) {
            out = loadFromLocal(blk, *lb);
            return Result::SUCCESS;
        }

        if (const auto it = scalarParamMap.find(s); it != scalarParamMap.end()) {
            Inst inst;
            inst.op = OpCode::ScalarParam;
            JST_CHECK(toIRScalar(it->second.first, inst.type));
            inst.paramIndex = it->second.second;
            out = FrontendVal::Scalar(it->second.first, ir.emit(blk, std::move(inst)));
            return Result::SUCCESS;
        }

        if (const auto it = spec.find(s); it != spec.end()) {
            const auto& v = it->second;
            if (const auto* b = std::get_if<bool>(&v)) {
                out = FrontendVal::Scalar(ValueType::Bool, emitConstBool(blk, *b));
                return Result::SUCCESS;
            }
            if (const auto* u = std::get_if<U64>(&v)) {
                out = FrontendVal::Scalar(ValueType::U64, emitConstInt(blk, IRType::U64, *u));
                return Result::SUCCESS;
            }
            if (const auto* i = std::get_if<I64>(&v)) {
                out = FrontendVal::Scalar(ValueType::I64, emitConstInt(blk, IRType::I64, static_cast<U64>(*i)));
                return Result::SUCCESS;
            }
            if (const auto* d = std::get_if<F64>(&v)) {
                out = FrontendVal::Scalar(ValueType::F32, emitConstFloat(blk, IRType::F32, *d));
                return Result::SUCCESS;
            }
        }

        if (std::isdigit(static_cast<unsigned char>(s[0])) ||
            (s[0] == '-' && s.size() > 1 && std::isdigit(static_cast<unsigned char>(s[1])))) {
            return evalNumber(expr, blk, out);
        }

        return fail("Unresolved identifier '{}' at {}.", s, expr.loc());
    }

    Result evalNumber(const SExpr& expr, Block& blk, FrontendVal& out) {
        const std::string& s = expr.atom;

        struct IntSuffix {
            const char* suffix;
            ValueType type;
            IRType irType;
            bool isSigned;
        };
        static constexpr IntSuffix kIntSuffixes[] = {
            {"u8",  ValueType::U8,  IRType::U8,  false},
            {"u64", ValueType::U64, IRType::U64, false},
            {"u32", ValueType::U32, IRType::U32, false},
            {"i32", ValueType::I32, IRType::I32, true},
        };
        for (const auto& entry : kIntSuffixes) {
            if (!s.ends_with(entry.suffix)) {
                continue;
            }
            const std::string digits = s.substr(0, s.size() - std::strlen(entry.suffix));
            U64 bits = 0;
            if (entry.isSigned) {
                I64 value = 0;
                if (!ParseSignedLiteral(digits, value)) {
                    return fail("Invalid integer literal '{}' at {}.", s, expr.loc());
                }
                bits = static_cast<U64>(value);
            } else if (!ParseUnsignedLiteral(digits, bits)) {
                return fail("Invalid integer literal '{}' at {}.", s, expr.loc());
            }
            out = FrontendVal::Scalar(entry.type, emitConstInt(blk, entry.irType, bits));
            return Result::SUCCESS;
        }

        const bool isHex = (s.starts_with("0x") || s.starts_with("0X") ||
                            s.starts_with("-0x") || s.starts_with("-0X"));
        if (!isHex && s.ends_with("f")) {
            F64 value = 0.0;
            if (!ParseFloatLiteral(s.substr(0, s.size() - 1), value)) {
                return fail("Invalid float literal '{}' at {}.", s, expr.loc());
            }
            out = FrontendVal::Scalar(ValueType::F32, emitConstFloat(blk, IRType::F32, value));
            return Result::SUCCESS;
        }
        if (!isHex && (s.find('.') != std::string::npos ||
                       s.find('e') != std::string::npos ||
                       s.find('E') != std::string::npos)) {
            F64 value = 0.0;
            if (!ParseFloatLiteral(s, value)) {
                return fail("Invalid float literal '{}' at {}.", s, expr.loc());
            }
            out = FrontendVal::Scalar(ValueType::F64, emitConstFloat(blk, IRType::F64, value));
            return Result::SUCCESS;
        }
        if (s[0] == '-') {
            I64 value = 0;
            if (!ParseSignedLiteral(s, value)) {
                return fail("Invalid integer literal '{}' at {}.", s, expr.loc());
            }
            out = FrontendVal::Scalar(ValueType::I64, emitConstInt(blk, IRType::I64, static_cast<U64>(value)));
            return Result::SUCCESS;
        }
        U64 value = 0;
        if (!ParseUnsignedLiteral(s, value)) {
            return fail("Invalid integer literal '{}' at {}.", s, expr.loc());
        }
        out = FrontendVal::Scalar(ValueType::U64, emitConstInt(blk, IRType::U64, value));

        return Result::SUCCESS;
    }

    Result computeFlatIndex(const std::vector<U64>& dims,
                            const SExpr& atExpr,
                            Block& blk,
                            ValueId& out) {
        if (atExpr.list.size() < 2 || atExpr.list.size() - 2 != dims.size()) {
            return fail("Array dimension mismatch at {}.", atExpr.loc());
        }
        ValueId flat = kInvalidValue;
        U32 stride = 1;
        for (int d = static_cast<int>(dims.size()) - 1; d >= 0; --d) {
            FrontendVal idx;
            JST_CHECK(compileExpr(atExpr.list[2 + static_cast<std::size_t>(d)], blk, idx));
            ValueId iv = emitCast(blk, idx.vals[0], IRType::U32);
            if (stride != 1) {
                iv = emitBinary(blk, OpCode::Mul, iv, emitConstInt(blk, IRType::U32, stride), IRType::U32);
            }
            flat = (flat == kInvalidValue) ? iv : emitBinary(blk, OpCode::Add, flat, iv, IRType::U32);
            stride *= static_cast<U32>(dims[static_cast<std::size_t>(d)]);
        }
        out = (flat == kInvalidValue) ? emitConstInt(blk, IRType::U32, 0) : flat;

        return Result::SUCCESS;
    }

    Result tryComptimeFlatIndex(const std::vector<U64>& dims,
                                const SExpr& atExpr,
                                std::optional<U64>& out) {
        if (atExpr.list.size() < 2 || atExpr.list.size() - 2 != dims.size()) {
            return fail("Array dimension mismatch at {}.", atExpr.loc());
        }
        out.reset();
        U64 flat = 0;
        U64 stride = 1;
        for (int d = static_cast<int>(dims.size()) - 1; d >= 0; --d) {
            const auto iv = tryComptimeInt(atExpr.list[2 + static_cast<std::size_t>(d)]);
            if (!iv) {
                return Result::SUCCESS;
            }
            flat += static_cast<U64>(*iv) * stride;
            stride *= dims[static_cast<std::size_t>(d)];
        }
        out = flat;

        return Result::SUCCESS;
    }

    Result findArray(const SExpr& expr, const ArrayBinding*& out) {
        const auto it = arrays.find(expr.list[1].atom);
        if (it == arrays.end()) {
            return fail("Unknown array '{}' at {}.", expr.list[1].atom, expr.loc());
        }
        out = &it->second;

        return Result::SUCCESS;
    }

    Result localArraySlot(const ArrayBinding& ab, const U64 flat, const U32 comps, const U32 c,
                          const SExpr& expr, U32& out) {
        const U64 slot = flat * comps + c;
        if (slot >= ab.localVarIds.size()) {
            return fail("Local array index is out of bounds at {}.", expr.loc());
        }
        out = ab.localVarIds[static_cast<std::size_t>(slot)];

        return Result::SUCCESS;
    }

    Result compileStatement(const SExpr& expr, Block& blk) {
        FrontendVal ignored;
        return compileExpr(expr, blk, ignored);
    }

    Result compileOperands(const SExpr& expr, Block& blk, FrontendVal& a, FrontendVal& b) {
        if (expr.list.size() < 3) {
            return fail("Expected 2 arguments to '{}' at {}.", expr.list[0].atom, expr.loc());
        }
        JST_CHECK(compileExpr(expr.list[1], blk, a));
        JST_CHECK(compileExpr(expr.list[2], blk, b));

        return Result::SUCCESS;
    }

    Result compileScalarArg(const SExpr& expr, const std::size_t index, Block& blk,
                            const IRType type, ValueId& out) {
        if (expr.list.size() <= index) {
            return fail("Missing argument {} to '{}' at {}.", index, expr.list[0].atom, expr.loc());
        }
        FrontendVal value;
        JST_CHECK(compileExpr(expr.list[index], blk, value));
        out = emitCast(blk, value.vals[0], type);

        return Result::SUCCESS;
    }

    Result compileExpr(const SExpr& expr, Block& blk, FrontendVal& out) {
        out = FrontendVal{};
        if (expr.isAtom()) {
            return evalAtom(expr, blk, out);
        }
        if (expr.list.empty()) {
            return Result::SUCCESS;
        }

        const std::string& head = expr.list[0].atom;

        if (head == "shared" || head == "local") {
            return compileArrayDecl(expr, blk);
        }

        if (head == "let") {
            scopes.emplace_back();
            for (const auto& binding : expr.list[1].list) {
                FrontendVal value;
                JST_CHECK(compileExpr(binding.list[1], blk, value));
                if (binding.list[0].isAtom()) {
                    const std::string& vname = binding.list[0].atom;
                    JST_CHECK(bindLocal(vname, value, !isVarMutatedInRange(expr.list, 2, vname), blk));
                } else {
                    const auto& names = binding.list[0].list;
                    if (names.size() > value.type.tupleElems.size() || names.size() > value.vals.size()) {
                        return fail("Cannot destructure {} name(s) from this value at {}.", names.size(), binding.loc());
                    }
                    for (std::size_t i = 0; i < names.size(); ++i) {
                        const std::string& vname = names[i].atom;
                        FrontendVal elemVal;
                        elemVal.type = value.type.tupleElems[i];
                        elemVal.vals = {value.vals[i]};
                        JST_CHECK(bindLocal(vname, elemVal, !isVarMutatedInRange(expr.list, 2, vname), blk));
                    }
                }
            }
            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                JST_CHECK(compileExpr(expr.list[i], blk, out));
            }
            scopes.pop_back();
            return Result::SUCCESS;
        }

        if (head == "set!") {
            FrontendVal value;
            JST_CHECK(compileExpr(expr.list[2], blk, value));
            return assignTarget(expr.list[1], value, blk);
        }

        if (head == "+=") {
            FrontendVal cur;
            FrontendVal rhs;
            JST_CHECK(compileOperands(expr, blk, cur, rhs));
            FrontendVal sum;
            JST_CHECK(emitAddVal(cur, rhs, blk, sum));
            return assignTarget(expr.list[1], sum, blk);
        }

        if (head == "when") {
            FrontendVal cond;
            JST_CHECK(compileExpr(expr.list[1], blk, cond));
            Stmt s;
            s.kind = Stmt::Kind::If;
            s.cond = cond.vals[0];
            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                JST_CHECK(compileStatement(expr.list[i], s.thenBlock));
            }
            blk.push_back(std::move(s));
            return Result::SUCCESS;
        }

        if (head == "when-const") {
            bool enabled = false;
            JST_CHECK(evalComptimeBool(expr.list[1], enabled));
            if (enabled) {
                for (std::size_t i = 2; i < expr.list.size(); ++i) {
                    JST_CHECK(compileStatement(expr.list[i], blk));
                }
            }
            return Result::SUCCESS;
        }

        if (head == "if") {
            FrontendVal cond;
            JST_CHECK(compileExpr(expr.list[1], blk, cond));
            Stmt s;
            s.kind = Stmt::Kind::If;
            s.cond = cond.vals[0];
            JST_CHECK(compileStatement(expr.list[2], s.thenBlock));
            if (expr.list.size() > 3) {
                JST_CHECK(compileStatement(expr.list[3], s.elseBlock));
            }
            blk.push_back(std::move(s));
            return Result::SUCCESS;
        }

        if (head == "unroll") {
            return compileUnroll(expr, blk);
        }

        if (head == "for") {
            return compileFor(expr, blk);
        }

        if (head == "barrier") {
            Inst b;
            b.op = OpCode::Barrier;
            b.type = IRType::Void;
            ir.emit(blk, std::move(b));
            return Result::SUCCESS;
        }

        if (head == "at") {
            return compileArrayLoad(expr, blk, out);
        }

        if (head == "load" || head == "load-streaming") {
            return compileLoad(expr, blk, out);
        }

        if (head == "store") {
            return compileStore(expr, blk);
        }

        if (head == "atomic-add") {
            if (expr.list.size() < 4 || !expr.list[1].isAtom() || !bufs.contains(expr.list[1].atom)) {
                return fail("Expected (atomic-add mut-buf idx value) at {}.", expr.loc());
            }
            const auto& bb = bufs.at(expr.list[1].atom);
            if (!bb.isMut) {
                return fail("Cannot atomic-add to read-only buffer '{}' at {}.", expr.list[1].atom, expr.loc());
            }
            FrontendVal idx;
            FrontendVal value;
            JST_CHECK(compileExpr(expr.list[2], blk, idx));
            JST_CHECK(compileExpr(expr.list[3], blk, value));
            IRType t;
            JST_CHECK(toIRScalar(bb.elemType.dt, t));
            Inst aa{kInvalidValue, OpCode::BufAtomicAdd, t,
                    {emitCast(blk, idx.vals[0], IRType::U64), emitCast(blk, value.vals[0], t)},
                    0, 0.0, bb.bufParamIdx};
            out = FrontendVal::Scalar(bb.elemType.dt, ir.emit(blk, std::move(aa)));
            return Result::SUCCESS;
        }

        if (head == "cf32") {
            FrontendVal re;
            FrontendVal im;
            JST_CHECK(compileOperands(expr, blk, re, im));
            out = FrontendVal::ComplexVal(ValueType::CF32,
                                          emitCast(blk, re.vals[0], IRType::F32),
                                          emitCast(blk, im.vals[0], IRType::F32));
            return Result::SUCCESS;
        }
        if (head == "cf32x2") {
            FrontendVal c0;
            FrontendVal c1;
            JST_CHECK(compileOperands(expr, blk, c0, c1));
            out = FrontendVal::Cf32x2Val(c0.vals[0], c0.vals[1], c1.vals[0], c1.vals[1]);
            return Result::SUCCESS;
        }
        if (head == "tuple") {
            std::vector<Type> ts;
            std::vector<ValueId> vs;
            for (std::size_t i = 1; i < expr.list.size(); ++i) {
                FrontendVal v;
                JST_CHECK(compileExpr(expr.list[i], blk, v));
                if (v.vals.size() != 1) {
                    return fail("Tuple elements must be single-value scalars at {}.", expr.loc());
                }
                ts.push_back(v.type);
                vs.push_back(v.vals[0]);
            }
            out = FrontendVal::TupleVal(std::move(ts), std::move(vs));
            return Result::SUCCESS;
        }

        if (head == "cast") {
            Type dst;
            JST_CHECK(resolveType(expr.list[1], dst));
            FrontendVal v;
            JST_CHECK(compileExpr(expr.list[2], blk, v));
            if (IsComplex(dst.dt)) {
                IRType sc;
                JST_CHECK(toIRScalar(ComplexScalar(dst.dt), sc));
                if (IsComplex(v.type.dt)) {
                    out = FrontendVal::ComplexVal(dst.dt,
                                                  emitCast(blk, v.vals[0], sc),
                                                  emitCast(blk, v.vals[1], sc));
                    return Result::SUCCESS;
                }
                const ValueId z = IsIRFloat(sc) ? emitConstFloat(blk, sc, 0.0) : emitConstInt(blk, sc, 0);
                out = FrontendVal::ComplexVal(dst.dt, emitCast(blk, v.vals[0], sc), z);
                return Result::SUCCESS;
            }
            IRType irt;
            JST_CHECK(toIRScalar(dst.dt, irt));
            out = FrontendVal::Scalar(dst.dt, emitCast(blk, v.vals[0], irt));
            return Result::SUCCESS;
        }

        if (head == "bitcast") {
            Type dst;
            JST_CHECK(resolveType(expr.list[1], dst));
            FrontendVal v;
            JST_CHECK(compileExpr(expr.list[2], blk, v));
            IRType irt;
            JST_CHECK(toIRScalar(dst.dt, irt));
            Inst bc{kInvalidValue, OpCode::Bitcast, irt, {v.vals[0]}};
            out = FrontendVal::Scalar(dst.dt, ir.emit(blk, std::move(bc)));
            return Result::SUCCESS;
        }

        if (head == "select") {
            if (expr.list.size() < 4) {
                return fail("Expected (select cond a b) at {}.", expr.loc());
            }
            FrontendVal cond;
            FrontendVal a;
            FrontendVal b;
            JST_CHECK(compileExpr(expr.list[1], blk, cond));
            JST_CHECK(compileExpr(expr.list[2], blk, a));
            JST_CHECK(compileExpr(expr.list[3], blk, b));
            if (IsComplex(a.type.dt) && a.type.dt == b.type.dt) {
                IRType sc;
                JST_CHECK(toIRScalar(ComplexScalar(a.type.dt), sc));
                const ValueId re = ir.emit(blk, Inst{kInvalidValue, OpCode::Select, sc, {cond.vals[0], a.vals[0], b.vals[0]}});
                const ValueId im = ir.emit(blk, Inst{kInvalidValue, OpCode::Select, sc, {cond.vals[0], a.vals[1], b.vals[1]}});
                out = FrontendVal::ComplexVal(a.type.dt, re, im);
                return Result::SUCCESS;
            }
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                return fail("Incompatible multi-component operands in select at {}.", expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            const IRType rt = ir.typeOf(va);
            Inst sel{kInvalidValue, OpCode::Select, rt, {cond.vals[0], va, vb}};
            out = FrontendVal::Scalar(irToValueType(rt), ir.emit(blk, std::move(sel)));
            return Result::SUCCESS;
        }

        if (head == "ballot") {
            FrontendVal p;
            JST_CHECK(compileExpr(expr.list[1], blk, p));
            Inst b{kInvalidValue, OpCode::Ballot, IRType::U32, {p.vals[0]}};
            out = FrontendVal::Scalar(ValueType::U32, ir.emit(blk, std::move(b)));
            return Result::SUCCESS;
        }

        if (head == "shfl") {
            FrontendVal v;
            JST_CHECK(compileExpr(expr.list[1], blk, v));
            ValueId lane;
            JST_CHECK(compileScalarArg(expr, 2, blk, IRType::U32, lane));
            const IRType vt = ir.typeOf(v.vals[0]);
            Inst sh{kInvalidValue, OpCode::Shfl, vt, {v.vals[0], lane}};
            out = FrontendVal::Scalar(v.type.dt, ir.emit(blk, std::move(sh)));
            return Result::SUCCESS;
        }

        if (head == "prmt" || head == "dp4a") {
            const bool isPrmt = (head == "prmt");
            ValueId a;
            ValueId b;
            ValueId c;
            JST_CHECK(compileScalarArg(expr, 1, blk, IRType::U32, a));
            JST_CHECK(compileScalarArg(expr, 2, blk, IRType::U32, b));
            JST_CHECK(compileScalarArg(expr, 3, blk, isPrmt ? IRType::U32 : IRType::I32, c));
            if (isPrmt) {
                Inst p{kInvalidValue, OpCode::Prmt, IRType::U32, {a, b, c}};
                out = FrontendVal::Scalar(ValueType::U32, ir.emit(blk, std::move(p)));
            } else {
                Inst d{kInvalidValue, OpCode::Dp4a, IRType::I32, {a, b, c}};
                out = FrontendVal::Scalar(ValueType::I32, ir.emit(blk, std::move(d)));
            }
            return Result::SUCCESS;
        }

        if (head == "sin" || head == "cos" || head == "tanh" || head == "log2" || head == "exp2") {
            ValueId x;
            JST_CHECK(compileScalarArg(expr, 1, blk, IRType::F32, x));
            const OpCode op = (head == "sin")  ? OpCode::Sin  :
                              (head == "cos")  ? OpCode::Cos  :
                              (head == "tanh") ? OpCode::Tanh :
                              (head == "log2") ? OpCode::Log2 : OpCode::Exp2;
            out = FrontendVal::Scalar(ValueType::F32, ir.emit(blk, Inst{kInvalidValue, op, IRType::F32, {x}}));
            return Result::SUCCESS;
        }

        if (head == "isfinite" || head == "not") {
            FrontendVal x;
            JST_CHECK(compileExpr(expr.list[1], blk, x));
            const OpCode op = (head == "isfinite") ? OpCode::IsFinite : OpCode::LogNot;
            out = FrontendVal::Scalar(ValueType::Bool, ir.emit(blk, Inst{kInvalidValue, op, IRType::Bool, {x.vals[0]}}));
            return Result::SUCCESS;
        }

        if (head == "and" || head == "or") {
            FrontendVal a;
            FrontendVal b;
            JST_CHECK(compileOperands(expr, blk, a, b));
            const OpCode op = (head == "and") ? OpCode::LogAnd : OpCode::LogOr;
            out = FrontendVal::Scalar(ValueType::Bool, emitBinary(blk, op, a.vals[0], b.vals[0], IRType::Bool));
            return Result::SUCCESS;
        }

        if (head == "sqrt" || head == "rint") {
            if (expr.list.size() != 2) {
                return fail("Expected 1 argument to {} at {}.", head, expr.loc());
            }
            FrontendVal x;
            JST_CHECK(compileExpr(expr.list[1], blk, x));
            const bool isFloatVec = (x.type.dt == ValueType::F32x2 || x.type.dt == ValueType::F32x4);
            const bool validType = (head == "sqrt") ? (IsFloat(x.type.dt) || isFloatVec)
                                                    : IsFloat(x.type.dt);
            if (x.vals.size() != 1 || !validType) {
                return fail("{} requires a floating-point operand at {}.", head, expr.loc());
            }
            IRType irt;
            JST_CHECK(toIRScalar(x.type.dt, irt));
            const OpCode op = (head == "sqrt") ? OpCode::Sqrt : OpCode::Rint;
            out = FrontendVal::Scalar(x.type.dt, ir.emit(blk, Inst{kInvalidValue, op, irt, {x.vals[0]}}));
            return Result::SUCCESS;
        }

        if (head == "min" || head == "max") {
            FrontendVal a;
            FrontendVal b;
            JST_CHECK(compileOperands(expr, blk, a, b));
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                return fail("Incompatible multi-component operands in {} at {}.", head, expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            const IRType rt = ir.typeOf(va);
            const OpCode op = (head == "min") ? OpCode::Min : OpCode::Max;
            out = FrontendVal::Scalar(irToValueType(rt), emitBinary(blk, op, va, vb, rt));
            return Result::SUCCESS;
        }

        if (head == "frexp") {
            ValueId x;
            JST_CHECK(compileScalarArg(expr, 1, blk, IRType::F32, x));
            const ValueId frac = ir.emit(blk, Inst{kInvalidValue, OpCode::FrexpFrac, IRType::F32, {x}});
            const ValueId exp  = ir.emit(blk, Inst{kInvalidValue, OpCode::FrexpExp,  IRType::I32, {x}});
            out = FrontendVal::TupleVal({Type::Data(ValueType::F32), Type::Data(ValueType::I32)}, {frac, exp});
            return Result::SUCCESS;
        }

        if (head == "abs") {
            FrontendVal x;
            JST_CHECK(compileExpr(expr.list[1], blk, x));
            if (IsComplex(x.type.dt)) {
                const ValueType sc = ComplexScalar(x.type.dt);
                const ValueType outDt = IsFloat(sc) ? sc : ValueType::F32;
                IRType irt;
                JST_CHECK(toIRScalar(outDt, irt));
                const ValueId re = emitCast(blk, x.vals[0], irt);
                const ValueId im = emitCast(blk, x.vals[1], irt);
                const ValueId h = ir.emit(blk, Inst{kInvalidValue, OpCode::Hypot, irt, {re, im}});
                out = FrontendVal::Scalar(outDt, h);
                return Result::SUCCESS;
            }
            IRType irt;
            JST_CHECK(toIRScalar(x.type.dt, irt));
            out = FrontendVal::Scalar(x.type.dt, ir.emit(blk, Inst{kInvalidValue, OpCode::Abs, irt, {x.vals[0]}}));
            return Result::SUCCESS;
        }

        if (head == "norm2") {
            FrontendVal x;
            JST_CHECK(compileExpr(expr.list[1], blk, x));
            const ValueType sc = ComplexScalar(x.type.dt);
            IRType irt;
            JST_CHECK(toIRScalar(sc, irt));
            const ValueId rr = emitBinary(blk, OpCode::Mul, x.vals[0], x.vals[0], irt);
            const ValueId ii = emitBinary(blk, OpCode::Mul, x.vals[1], x.vals[1], irt);
            out = FrontendVal::Scalar(sc, emitBinary(blk, OpCode::Add, rr, ii, irt));
            return Result::SUCCESS;
        }

        if (head == "+" || head == "*") {
            JST_CHECK(compileExpr(expr.list[1], blk, out));
            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                FrontendVal term;
                JST_CHECK(compileExpr(expr.list[i], blk, term));
                const FrontendVal acc = out;
                if (head == "+") {
                    JST_CHECK(emitAddVal(acc, term, blk, out));
                } else {
                    JST_CHECK(emitMulVal(acc, term, blk, out));
                }
            }
            return Result::SUCCESS;
        }
        if (head == "-") {
            FrontendVal a;
            JST_CHECK(compileExpr(expr.list[1], blk, a));
            if (expr.list.size() == 2) {
                if (IsComplex(a.type.dt)) {
                    IRType sc;
                    JST_CHECK(toIRScalar(ComplexScalar(a.type.dt), sc));
                    out = FrontendVal::ComplexVal(
                        a.type.dt,
                        ir.emit(blk, Inst{kInvalidValue, OpCode::Neg, sc, {a.vals[0]}}),
                        ir.emit(blk, Inst{kInvalidValue, OpCode::Neg, sc, {a.vals[1]}}));
                    return Result::SUCCESS;
                }
                const IRType t = ir.typeOf(a.vals[0]);
                out = FrontendVal::Scalar(a.type.dt, ir.emit(blk, Inst{kInvalidValue, OpCode::Neg, t, {a.vals[0]}}));
                return Result::SUCCESS;
            }
            FrontendVal b;
            JST_CHECK(compileExpr(expr.list[2], blk, b));
            if (IsComplex(a.type.dt) && IsComplex(b.type.dt)) {
                IRType sc;
                JST_CHECK(toIRScalar(ComplexScalar(a.type.dt), sc));
                out = FrontendVal::ComplexVal(
                    a.type.dt,
                    emitBinary(blk, OpCode::Sub, a.vals[0], b.vals[0], sc),
                    emitBinary(blk, OpCode::Sub, a.vals[1], b.vals[1], sc));
                return Result::SUCCESS;
            }
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                return fail("Incompatible multi-component operands in subtraction at {}.", expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            out = FrontendVal::Scalar(irToValueType(ir.typeOf(va)), emitBinary(blk, OpCode::Sub, va, vb, ir.typeOf(va)));
            return Result::SUCCESS;
        }
        if (head == "/" || head == "%") {
            FrontendVal a;
            FrontendVal b;
            JST_CHECK(compileOperands(expr, blk, a, b));
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                return fail("Incompatible multi-component operands in '{}' at {}.", head, expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            const OpCode op = (head == "/") ? OpCode::Div : OpCode::Mod;
            out = FrontendVal::Scalar(irToValueType(ir.typeOf(va)), emitBinary(blk, op, va, vb, ir.typeOf(va)));
            return Result::SUCCESS;
        }

        if (head == "popcount") {
            ValueId x;
            JST_CHECK(compileScalarArg(expr, 1, blk, IRType::U32, x));
            out = FrontendVal::Scalar(ValueType::U32, ir.emit(blk, Inst{kInvalidValue, OpCode::Popcount, IRType::U32, {x}}));
            return Result::SUCCESS;
        }
        static const std::unordered_map<std::string, OpCode> kBitOps = {
            {"&", OpCode::BitAnd}, {"|", OpCode::BitOr}, {"^", OpCode::BitXor},
            {"<<", OpCode::Shl},   {">>", OpCode::Shr},
        };
        if (const auto it = kBitOps.find(head); it != kBitOps.end()) {
            FrontendVal a;
            FrontendVal b;
            JST_CHECK(compileOperands(expr, blk, a, b));
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                return fail("Incompatible multi-component operands in '{}' at {}.", head, expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            const IRType rt = ir.typeOf(va);
            out = FrontendVal::Scalar(irToValueType(rt), emitBinary(blk, it->second, va, vb, rt));
            return Result::SUCCESS;
        }

        static const std::unordered_map<std::string, OpCode> kCmp = {
            {"==", OpCode::Eq}, {"!=", OpCode::Ne},
            {"<",  OpCode::Lt}, {"<=", OpCode::Le},
            {">",  OpCode::Gt}, {">=", OpCode::Ge},
        };
        if (const auto it = kCmp.find(head); it != kCmp.end()) {
            FrontendVal a;
            FrontendVal b;
            JST_CHECK(compileOperands(expr, blk, a, b));
            if (a.vals.size() != 1 || b.vals.size() != 1) {
                return fail("Incompatible multi-component operands in '{}' at {}.", head, expr.loc());
            }
            const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
            out = FrontendVal::Scalar(ValueType::Bool, emitBinary(blk, it->second, va, vb, IRType::Bool));
            return Result::SUCCESS;
        }

        if (const auto it = fns.find(head); it != fns.end()) {
            return compileCall(it->second, expr, blk, out);
        }

        return fail("Unknown form '({} ...)' at {}.", head, expr.loc());
    }

    Result compileArrayDecl(const SExpr& expr, Block& blk) {
        const std::string& head = expr.list[0].atom;
        const bool isShared = (head == "shared");
        if (expr.list.size() < 3 || !expr.list[1].isAtom() ||
            !expr.list[2].isHead("Array") || expr.list[2].list.size() < 3) {
            return fail("Expected ({} name (Array T D0 ...)) at {}.", head, expr.loc());
        }
        const std::string& name = expr.list[1].atom;
        const auto& arrTy = expr.list[2];
        Type elemType;
        JST_CHECK(resolveType(arrTy.list[1], elemType));
        const ValueType elemDt = elemType.dt;
        std::vector<U64> dims;
        U64 total = 1;
        for (std::size_t i = 2; i < arrTy.list.size(); ++i) {
            I64 dSigned = 0;
            JST_CHECK(evalComptimeInt(arrTy.list[i], dSigned));
            if (dSigned <= 0) {
                return fail("{} array dimension must be positive at {}.", isShared ? "Shared" : "Local", arrTy.list[i].loc());
            }
            const U64 d = static_cast<U64>(dSigned);
            if (isShared && total > 0x7FFFFFFFULL / d) {
                return fail("Shared array size exceeds 32-bit bound at {}.", expr.loc());
            }
            if (!isShared && total > 4096ULL / d) {
                return fail("Local array exceeds maximum scalarized size (4096) at {}.", expr.loc());
            }
            dims.push_back(d);
            total *= d;
        }
        const U32 comps = complexComponents(elemDt);
        IRType ct;
        JST_CHECK(componentIRType(elemDt, ct));

        if (isShared) {
            SharedVar sv;
            sv.name = name;
            sv.elemType = ct;
            sv.count = total * comps;
            if (sv.elemType == IRType::I16 || sv.elemType == IRType::U16) ir.usesInt16 = true;
            if (sv.elemType == IRType::I8  || sv.elemType == IRType::U8)  ir.usesInt8  = true;
            const U32 svId = static_cast<U32>(ir.sharedVars.size());
            ir.sharedVars.push_back(sv);
            arrays[name] = ArrayBinding{elemDt, std::move(dims), true, svId, {}};
            return Result::SUCCESS;
        }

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

        return Result::SUCCESS;
    }

    Result compileUnroll(const SExpr& expr, Block& blk) {
        if (expr.list.size() < 2 || !expr.list[1].isList() || expr.list[1].list.size() < 3) {
            return fail("Invalid (unroll (var start end [step]) ...) at {}.", expr.loc());
        }
        const auto& hdr = expr.list[1].list;
        const std::string& var = hdr[0].atom;
        I64 start = 0;
        I64 end = 0;
        I64 step = 1;
        JST_CHECK(evalComptimeInt(hdr[1], start));
        JST_CHECK(evalComptimeInt(hdr[2], end));
        if (hdr.size() > 3) {
            JST_CHECK(evalComptimeInt(hdr[3], step));
        }
        if (step == 0) {
            return fail("Unroll step cannot be zero at {}.", expr.loc());
        }
        const auto prev = comptimeInts.find(var);
        std::optional<I64> saved;
        if (prev != comptimeInts.end()) saved = prev->second;

        Result result = Result::SUCCESS;
        for (I64 v = start; result == Result::SUCCESS && (step > 0 ? (v < end) : (v > end)); v += step) {
            comptimeInts[var] = v;
            for (std::size_t i = 2; i < expr.list.size() && result == Result::SUCCESS; ++i) {
                result = compileStatement(expr.list[i], blk);
            }
        }
        if (saved) comptimeInts[var] = *saved;
        else comptimeInts.erase(var);

        return result;
    }

    Result compileFor(const SExpr& expr, Block& blk) {
        if (expr.list.size() < 2 || !expr.list[1].isList() || expr.list[1].list.size() < 3) {
            return fail("Expected (for (var start end) ...) at {}.", expr.loc());
        }
        const auto& hdr = expr.list[1].list;
        const std::string& var = hdr[0].atom;
        const auto cStart = tryComptimeInt(hdr[1]);
        const auto cEnd = tryComptimeInt(hdr[2]);
        FrontendVal startV;
        FrontendVal endV;
        JST_CHECK(compileExpr(hdr[1], blk, startV));
        JST_CHECK(compileExpr(hdr[2], blk, endV));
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
        LocalBinding lb;
        JST_CHECK(allocLocalBinding(var, Type::Data(ldt), lb));
        JST_CHECK(storeToLocal(blk, lb, FrontendVal::Scalar(ldt, startVal)));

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
                    JST_CHECK(compileStatement(expr.list[i], wsMain.bodyBlock));
                }
            }
            const ValueId nextChunk = emitBinary(wsMain.bodyBlock, OpCode::Add, base.vals[0],
                                                 emitConstInt(wsMain.bodyBlock, lt, kAutoUnrollFactor), lt);
            JST_CHECK(storeToLocal(wsMain.bodyBlock, lb, FrontendVal::Scalar(ldt, nextChunk)));
            blk.push_back(std::move(wsMain));

            scopes.back()[var] = lb;
            Stmt wsTail;
            wsTail.kind = Stmt::Kind::While;
            const FrontendVal tCur = loadFromLocal(wsTail.condBlock, lb);
            wsTail.whileCond = emitBinary(wsTail.condBlock, OpCode::Lt, tCur.vals[0], endVal, IRType::Bool);
            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                JST_CHECK(compileStatement(expr.list[i], wsTail.bodyBlock));
            }
            const FrontendVal tCur2 = loadFromLocal(wsTail.bodyBlock, lb);
            const ValueId tNext = emitBinary(wsTail.bodyBlock, OpCode::Add, tCur2.vals[0],
                                             emitConstInt(wsTail.bodyBlock, lt, 1), lt);
            JST_CHECK(storeToLocal(wsTail.bodyBlock, lb, FrontendVal::Scalar(ldt, tNext)));
            blk.push_back(std::move(wsTail));
        } else {
            scopes.back()[var] = lb;
            Stmt ws;
            ws.kind = Stmt::Kind::While;
            const FrontendVal cur = loadFromLocal(ws.condBlock, lb);
            ws.whileCond = emitBinary(ws.condBlock, OpCode::Lt, cur.vals[0], endVal, IRType::Bool);

            for (std::size_t i = 2; i < expr.list.size(); ++i) {
                JST_CHECK(compileStatement(expr.list[i], ws.bodyBlock));
            }
            const FrontendVal cur2 = loadFromLocal(ws.bodyBlock, lb);
            const ValueId next = emitBinary(ws.bodyBlock, OpCode::Add, cur2.vals[0],
                                            emitConstInt(ws.bodyBlock, lt, 1), lt);
            JST_CHECK(storeToLocal(ws.bodyBlock, lb, FrontendVal::Scalar(ldt, next)));

            blk.push_back(std::move(ws));
        }
        scopes.pop_back();

        return Result::SUCCESS;
    }

    Result compileArrayLoad(const SExpr& expr, Block& blk, FrontendVal& out) {
        if (expr.list.size() < 3) {
            return fail("Expected (at array idx ...) at {}.", expr.loc());
        }
        const std::string& name = expr.list[1].atom;
        if (const auto sit = spec.find(name); sit != spec.end()) {
            const auto* arr = SpecAsU64Array(sit->second);
            if (!arr) {
                return fail("Spec '{}' is not a U64 array at {}.", name, expr.loc());
            }
            I64 idx = 0;
            JST_CHECK(evalComptimeInt(expr.list[2], idx));
            if (idx < 0 || static_cast<U64>(idx) >= arr->size()) {
                return fail("Index {} is out of bounds for spec array '{}' at {}.", idx, name, expr.loc());
            }
            out = FrontendVal::Scalar(ValueType::U64, emitConstInt(blk, IRType::U64, (*arr)[static_cast<std::size_t>(idx)]));
            return Result::SUCCESS;
        }
        const ArrayBinding* abPtr = nullptr;
        JST_CHECK(findArray(expr, abPtr));
        const auto& ab = *abPtr;
        const U32 comps = complexComponents(ab.elemDt);
        IRType ct;
        JST_CHECK(componentIRType(ab.elemDt, ct));
        if (ab.isShared) {
            ValueId flat;
            JST_CHECK(computeFlatIndex(ab.dims, expr, blk, flat));
            if (comps == 1) {
                Inst ld;
                ld.op = OpCode::SharedLoad;
                ld.type = ct;
                ld.paramIndex = ab.sharedVarId;
                ld.args = {flat};
                out = FrontendVal::Scalar(ab.elemDt, ir.emit(blk, std::move(ld)));
                return Result::SUCCESS;
            }
            const ValueId base = emitBinary(blk, OpCode::Mul, flat, emitConstInt(blk, IRType::U32, comps), IRType::U32);
            std::vector<ValueId> vals;
            for (U32 c = 0; c < comps; ++c) {
                const ValueId off = (c == 0) ? base : emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U32, c), IRType::U32);
                Inst ld;
                ld.op = OpCode::SharedLoad;
                ld.type = ct;
                ld.paramIndex = ab.sharedVarId;
                ld.args = {off};
                vals.push_back(ir.emit(blk, std::move(ld)));
            }
            out.type = Type::Data(ab.elemDt);
            out.vals = std::move(vals);
            return Result::SUCCESS;
        }
        std::optional<U64> cFlat;
        JST_CHECK(tryComptimeFlatIndex(ab.dims, expr, cFlat));
        if (!cFlat) {
            return fail("Local array index must be comptime-known at {}.", expr.loc());
        }
        std::vector<ValueId> vals;
        for (U32 c = 0; c < comps; ++c) {
            U32 lvId = 0;
            JST_CHECK(localArraySlot(ab, *cFlat, comps, c, expr, lvId));
            Inst ld;
            ld.op = OpCode::LocalLoad;
            ld.type = ir.localVars[lvId].type;
            ld.paramIndex = lvId;
            vals.push_back(ir.emit(blk, std::move(ld)));
        }
        out.type = Type::Data(ab.elemDt);
        out.vals = std::move(vals);

        return Result::SUCCESS;
    }

    Result compileLoad(const SExpr& expr, Block& blk, FrontendVal& out) {
        if (expr.list.size() < 3) {
            return fail("Expected (load buf idx) at {}.", expr.loc());
        }
        const bool streaming = (expr.list[0].atom == "load-streaming");
        FrontendVal idx;
        JST_CHECK(compileExpr(expr.list[2], blk, idx));
        const ValueId idxU64 = emitCast(blk, idx.vals[0], IRType::U64);

        if (expr.list[1].isAtom() && bufs.contains(expr.list[1].atom)) {
            const auto& bb = bufs.at(expr.list[1].atom);
            if (bb.elemType.kind == Type::Kind::Ptr) {
                Inst ld;
                ld.op = OpCode::BufLoad;
                ld.type = IRType::U64;
                ld.paramIndex = bb.bufParamIdx;
                ld.args = {idxU64};
                out = FrontendVal::PtrVal(*bb.elemType.elem, bb.elemType.isMut, ir.emit(blk, std::move(ld)));
                return Result::SUCCESS;
            }
            const ValueType dt = bb.elemType.dt;
            if (dt == ValueType::CF32) {
                Inst ld{kInvalidValue, streaming ? OpCode::BufLoadStreaming : OpCode::BufLoad,
                        IRType::F32x2, {idxU64}, 0, 0.0, bb.bufParamIdx};
                const ValueId v2 = ir.emit(blk, std::move(ld));
                const ValueId re = ir.emit(blk, Inst{kInvalidValue, OpCode::VecExtract, IRType::F32, {v2}, 0});
                const ValueId im = ir.emit(blk, Inst{kInvalidValue, OpCode::VecExtract, IRType::F32, {v2}, 1});
                out = FrontendVal::ComplexVal(dt, re, im);
                return Result::SUCCESS;
            }
            if (IsComplex(dt)) {
                IRType sc;
                JST_CHECK(toIRScalar(ComplexScalar(dt), sc));
                const ValueId base = emitBinary(blk, OpCode::Mul, idxU64, emitConstInt(blk, IRType::U64, 2), IRType::U64);
                const ValueId off1 = emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U64, 1), IRType::U64);
                Inst l0{kInvalidValue, OpCode::BufLoad, sc, {base}, 0, 0.0, bb.bufParamIdx};
                Inst l1{kInvalidValue, OpCode::BufLoad, sc, {off1}, 0, 0.0, bb.bufParamIdx};
                out = FrontendVal::ComplexVal(dt, ir.emit(blk, std::move(l0)), ir.emit(blk, std::move(l1)));
                return Result::SUCCESS;
            }
            Inst ld;
            ld.op = streaming ? OpCode::BufLoadStreaming : OpCode::BufLoad;
            JST_CHECK(toIRScalar(dt, ld.type));
            ld.paramIndex = bb.bufParamIdx;
            ld.args = {idxU64};
            out = FrontendVal::Scalar(dt, ir.emit(blk, std::move(ld)));
            return Result::SUCCESS;
        }

        FrontendVal ptr;
        JST_CHECK(compileExpr(expr.list[1], blk, ptr));
        if (ptr.type.kind != Type::Kind::Ptr || !ptr.type.elem) {
            return fail("Expected Buf or Ptr in load at {}.", expr.loc());
        }
        const ValueType dt = ptr.type.elem->dt;
        if (dt == ValueType::CF32) {
            Inst ld{kInvalidValue, OpCode::PtrLoad, IRType::F32x2, {ptr.vals[0], idxU64}};
            const ValueId v2 = ir.emit(blk, std::move(ld));
            const ValueId re = ir.emit(blk, Inst{kInvalidValue, OpCode::VecExtract, IRType::F32, {v2}, 0});
            const ValueId im = ir.emit(blk, Inst{kInvalidValue, OpCode::VecExtract, IRType::F32, {v2}, 1});
            out = FrontendVal::ComplexVal(dt, re, im);
            return Result::SUCCESS;
        }
        if (IsComplex(dt)) {
            IRType sc;
            JST_CHECK(toIRScalar(ComplexScalar(dt), sc));
            const ValueId base = emitBinary(blk, OpCode::Mul, idxU64, emitConstInt(blk, IRType::U64, 2), IRType::U64);
            const ValueId off1 = emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U64, 1), IRType::U64);
            Inst l0{kInvalidValue, OpCode::PtrLoad, sc, {ptr.vals[0], base}};
            Inst l1{kInvalidValue, OpCode::PtrLoad, sc, {ptr.vals[0], off1}};
            out = FrontendVal::ComplexVal(dt, ir.emit(blk, std::move(l0)), ir.emit(blk, std::move(l1)));
            return Result::SUCCESS;
        }
        IRType irt;
        JST_CHECK(toIRScalar(dt, irt));
        Inst ld{kInvalidValue, OpCode::PtrLoad, irt, {ptr.vals[0], idxU64}};
        out = FrontendVal::Scalar(dt, ir.emit(blk, std::move(ld)));

        return Result::SUCCESS;
    }

    Result compileStore(const SExpr& expr, Block& blk) {
        if (expr.list.size() < 4) {
            return fail("Expected (store buf idx value) at {}.", expr.loc());
        }
        FrontendVal idx;
        JST_CHECK(compileExpr(expr.list[2], blk, idx));
        const ValueId idxU64 = emitCast(blk, idx.vals[0], IRType::U64);
        FrontendVal value;
        JST_CHECK(compileExpr(expr.list[3], blk, value));

        if (expr.list[1].isAtom() && bufs.contains(expr.list[1].atom)) {
            const auto& bb = bufs.at(expr.list[1].atom);
            if (!bb.isMut) {
                return fail("Cannot store to read-only buffer '{}' at {}.", expr.list[1].atom, expr.loc());
            }
            const ValueType dt = bb.elemType.dt;
            if (dt == ValueType::CF32x2) {
                Inst mk{kInvalidValue, OpCode::VecMake, IRType::F32x4,
                        {value.vals[0], value.vals[1], value.vals[2], value.vals[3]}};
                const ValueId v4 = ir.emit(blk, std::move(mk));
                Inst st{kInvalidValue, OpCode::BufStore, IRType::Void, {idxU64, v4}, 0, 0.0, bb.bufParamIdx};
                ir.emit(blk, std::move(st));
                return Result::SUCCESS;
            }
            if (dt == ValueType::CF32) {
                const ValueId v2 = ir.emit(blk, Inst{kInvalidValue, OpCode::VecMake, IRType::F32x2,
                                                      {emitCast(blk, value.vals[0], IRType::F32),
                                                       emitCast(blk, value.vals[1], IRType::F32)}});
                ir.emit(blk, Inst{kInvalidValue, OpCode::BufStore, IRType::Void, {idxU64, v2}, 0, 0.0, bb.bufParamIdx});
                return Result::SUCCESS;
            }
            if (IsComplex(dt)) {
                IRType sc;
                JST_CHECK(toIRScalar(ComplexScalar(dt), sc));
                const ValueId base = emitBinary(blk, OpCode::Mul, idxU64, emitConstInt(blk, IRType::U64, 2), IRType::U64);
                const ValueId off1 = emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U64, 1), IRType::U64);
                Inst s0{kInvalidValue, OpCode::BufStore, IRType::Void, {base, emitCast(blk, value.vals[0], sc)}, 0, 0.0, bb.bufParamIdx};
                Inst s1{kInvalidValue, OpCode::BufStore, IRType::Void, {off1, emitCast(blk, value.vals[1], sc)}, 0, 0.0, bb.bufParamIdx};
                ir.emit(blk, std::move(s0));
                ir.emit(blk, std::move(s1));
                return Result::SUCCESS;
            }
            IRType dstT;
            JST_CHECK(toIRScalar(dt, dstT));
            Inst st{kInvalidValue, OpCode::BufStore, IRType::Void, {idxU64, emitCast(blk, value.vals[0], dstT)}, 0, 0.0, bb.bufParamIdx};
            ir.emit(blk, std::move(st));
            return Result::SUCCESS;
        }

        FrontendVal ptr;
        JST_CHECK(compileExpr(expr.list[1], blk, ptr));
        if (ptr.type.kind != Type::Kind::Ptr || !ptr.type.elem) {
            return fail("Expected Buf or Ptr in store at {}.", expr.loc());
        }
        if (!ptr.type.isMut) {
            return fail("Cannot store through read-only Ptr at {}.", expr.loc());
        }
        const ValueType dt = ptr.type.elem->dt;
        if (dt == ValueType::CF32) {
            const ValueId v2 = ir.emit(blk, Inst{kInvalidValue, OpCode::VecMake, IRType::F32x2,
                                                  {emitCast(blk, value.vals[0], IRType::F32),
                                                   emitCast(blk, value.vals[1], IRType::F32)}});
            ir.emit(blk, Inst{kInvalidValue, OpCode::PtrStore, IRType::Void, {ptr.vals[0], idxU64, v2}});
            return Result::SUCCESS;
        }
        if (IsComplex(dt)) {
            IRType sc;
            JST_CHECK(toIRScalar(ComplexScalar(dt), sc));
            const ValueId base = emitBinary(blk, OpCode::Mul, idxU64, emitConstInt(blk, IRType::U64, 2), IRType::U64);
            const ValueId off1 = emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U64, 1), IRType::U64);
            Inst s0{kInvalidValue, OpCode::PtrStore, IRType::Void, {ptr.vals[0], base, emitCast(blk, value.vals[0], sc)}};
            Inst s1{kInvalidValue, OpCode::PtrStore, IRType::Void, {ptr.vals[0], off1, emitCast(blk, value.vals[1], sc)}};
            ir.emit(blk, std::move(s0));
            ir.emit(blk, std::move(s1));
            return Result::SUCCESS;
        }
        IRType dstT;
        JST_CHECK(toIRScalar(dt, dstT));
        Inst st{kInvalidValue, OpCode::PtrStore, IRType::Void, {ptr.vals[0], idxU64, emitCast(blk, value.vals[0], dstT)}};
        ir.emit(blk, std::move(st));

        return Result::SUCCESS;
    }

    Result compileCall(const FnDef& fn, const SExpr& expr, Block& blk, FrontendVal& out) {
        if (expr.list.size() - 1 != fn.params.size()) {
            return fail("Argument count mismatch calling '{}' at {}.", fn.name, expr.loc());
        }
        std::vector<FrontendVal> argVals;
        for (std::size_t i = 1; i < expr.list.size(); ++i) {
            FrontendVal arg;
            JST_CHECK(compileExpr(expr.list[i], blk, arg));
            argVals.push_back(std::move(arg));
        }
        scopes.emplace_back();
        for (std::size_t i = 0; i < fn.params.size(); ++i) {
            const std::string& pname = fn.params[i].first;
            JST_CHECK(bindLocal(pname, argVals[i], !isVarMutatedInRange(fn.body, 0, pname), blk));
        }
        for (const auto& bodyExpr : fn.body) {
            JST_CHECK(compileExpr(bodyExpr, blk, out));
        }
        scopes.pop_back();

        return Result::SUCCESS;
    }

    Result emitAddVal(const FrontendVal& a, const FrontendVal& b, Block& blk, FrontendVal& out) {
        if (IsComplex(a.type.dt) && IsComplex(b.type.dt)) {
            IRType sc;
            JST_CHECK(toIRScalar(ComplexScalar(a.type.dt), sc));
            out = FrontendVal::ComplexVal(
                a.type.dt,
                emitBinary(blk, OpCode::Add, a.vals[0], b.vals[0], sc),
                emitBinary(blk, OpCode::Add, a.vals[1], b.vals[1], sc));
            return Result::SUCCESS;
        }
        if (a.vals.size() != 1 || b.vals.size() != 1) {
            return fail("Incompatible operands in addition.");
        }
        const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
        out = FrontendVal::Scalar(irToValueType(ir.typeOf(va)), emitBinary(blk, OpCode::Add, va, vb, ir.typeOf(va)));

        return Result::SUCCESS;
    }

    Result emitMulVal(const FrontendVal& a, const FrontendVal& b, Block& blk, FrontendVal& out) {
        if (IsComplex(a.type.dt) && IsComplex(b.type.dt)) {
            IRType sc;
            JST_CHECK(toIRScalar(ComplexScalar(a.type.dt), sc));
            const ValueId rr = emitBinary(blk, OpCode::Mul, a.vals[0], b.vals[0], sc);
            const ValueId ii = emitBinary(blk, OpCode::Mul, a.vals[1], b.vals[1], sc);
            const ValueId ri = emitBinary(blk, OpCode::Mul, a.vals[0], b.vals[1], sc);
            const ValueId imRe = emitBinary(blk, OpCode::Mul, a.vals[1], b.vals[0], sc);
            out = FrontendVal::ComplexVal(
                a.type.dt,
                emitBinary(blk, OpCode::Sub, rr, ii, sc),
                emitBinary(blk, OpCode::Add, ri, imRe, sc));
            return Result::SUCCESS;
        }
        if (IsComplex(a.type.dt) && !IsComplex(b.type.dt)) {
            IRType sc;
            JST_CHECK(toIRScalar(ComplexScalar(a.type.dt), sc));
            const ValueId s = emitCast(blk, b.vals[0], sc);
            out = FrontendVal::ComplexVal(
                a.type.dt,
                emitBinary(blk, OpCode::Mul, a.vals[0], s, sc),
                emitBinary(blk, OpCode::Mul, a.vals[1], s, sc));
            return Result::SUCCESS;
        }
        if (!IsComplex(a.type.dt) && IsComplex(b.type.dt)) {
            return emitMulVal(b, a, blk, out);
        }
        const auto [va, vb] = coercePair(blk, a.vals[0], b.vals[0]);
        out = FrontendVal::Scalar(irToValueType(ir.typeOf(va)), emitBinary(blk, OpCode::Mul, va, vb, ir.typeOf(va)));

        return Result::SUCCESS;
    }

    Result assignTarget(const SExpr& target, const FrontendVal& value, Block& blk) {
        if (target.isAtom()) {
            auto* lb = findLocal(target.atom);
            if (!lb) {
                return fail("Unknown variable in set!: '{}' at {}.", target.atom, target.loc());
            }
            return storeToLocal(blk, *lb, value);
        }
        if (target.isHead("at") && target.list.size() >= 3) {
            const ArrayBinding* abPtr = nullptr;
            JST_CHECK(findArray(target, abPtr));
            const auto& ab = *abPtr;
            const U32 comps = complexComponents(ab.elemDt);
            IRType ct;
            JST_CHECK(componentIRType(ab.elemDt, ct));
            if (value.vals.size() < comps) {
                return fail("Cannot store a value with {} component(s) into an element with {} at {}.",
                            value.vals.size(), comps, target.loc());
            }
            if (ab.isShared) {
                ValueId flat;
                JST_CHECK(computeFlatIndex(ab.dims, target, blk, flat));
                if (comps == 1) {
                    Inst st{kInvalidValue, OpCode::SharedStore, IRType::Void,
                            {flat, emitCast(blk, value.vals[0], ct)}, 0, 0.0, ab.sharedVarId};
                    ir.emit(blk, std::move(st));
                } else {
                    const ValueId base = emitBinary(blk, OpCode::Mul, flat, emitConstInt(blk, IRType::U32, comps), IRType::U32);
                    for (U32 c = 0; c < comps; ++c) {
                        const ValueId off = (c == 0) ? base : emitBinary(blk, OpCode::Add, base, emitConstInt(blk, IRType::U32, c), IRType::U32);
                        Inst st{kInvalidValue, OpCode::SharedStore, IRType::Void,
                                {off, emitCast(blk, value.vals[c], ct)}, 0, 0.0, ab.sharedVarId};
                        ir.emit(blk, std::move(st));
                    }
                }
                return Result::SUCCESS;
            }
            std::optional<U64> cFlat;
            JST_CHECK(tryComptimeFlatIndex(ab.dims, target, cFlat));
            if (!cFlat) {
                return fail("Local array store index must be comptime-known at {}.", target.loc());
            }
            for (U32 c = 0; c < comps; ++c) {
                U32 lvId = 0;
                JST_CHECK(localArraySlot(ab, *cFlat, comps, c, target, lvId));
                Inst st{kInvalidValue, OpCode::LocalStore, IRType::Void,
                        {emitCast(blk, value.vals[c], ct)}, 0, 0.0, lvId};
                ir.emit(blk, std::move(st));
            }
            return Result::SUCCESS;
        }
        return fail("Invalid assignment target at {}.", target.loc());
    }
};

}  // namespace

Result CompileToIR(const std::string& source,
                   const Samurai::SpecMap& specs,
                   const bool optimize,
                   KernelIR& ir) {
    FrontendCompiler compiler;
    return compiler.compile(source, specs, optimize, ir);
}

}  // namespace Jetstream::detail::samurai
