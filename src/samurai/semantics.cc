#include "samurai/semantics.hh"

#include <cctype>
#include <limits>
#include <string_view>
#include <unordered_set>

#include "jetstream/macros.hh"

namespace Jetstream::detail::samurai {

namespace {

struct Signature {
    U64 minimum;
    U64 maximum = minimum;
    Operand first = Operand::Value;
    Operand second = first;
    Operand rest = second;
};

constexpr U64 kVariadic = std::numeric_limits<U64>::max();
constexpr U64 kDimensions = 3;
constexpr U64 kFunctionBody = 4;

// The last operand constraint repeats for the rest of a variadic form.
const std::unordered_map<std::string_view, Signature> kOperators = {
    {"let", {2, kVariadic}}, {"set!", {2}}, {"+=", {2, 2, Operand::Arithmetic}},
    {"when", {2, kVariadic, Operand::Bool, Operand::Value}}, {"when-const", {2, kVariadic}},
    {"if", {2, 3, Operand::Bool, Operand::Value}},
    {"for", {2, kVariadic}}, {"unroll", {2, kVariadic}},
    {"shared", {2}}, {"local", {2}}, {"at", {2, kVariadic, Operand::Value, Operand::Integer}},
    {"load", {2, 2, Operand::Value, Operand::Integer}},
    {"load-streaming", {2, 2, Operand::Value, Operand::Integer}},
    {"store", {3, 3, Operand::Value, Operand::Integer, Operand::Value}},
    {"atomic-add", {3, 3, Operand::Value, Operand::Integer, Operand::Number}},
    {"barrier", {0}}, {"ballot", {1, 1, Operand::Bool}},
    {"shfl", {2, 2, Operand::Scalar, Operand::Integer}},
    {"shfl-xor", {2, 2, Operand::Scalar, Operand::Integer}},
    {"subgroup-add", {1, 1, Operand::Number}},
    {"subgroup-min", {1, 1, Operand::Number}},
    {"subgroup-max", {1, 1, Operand::Number}},
    {"subgroup-inclusive-add", {1, 1, Operand::Number}},
    {"subgroup-exclusive-add", {1, 1, Operand::Number}},
    {"prmt", {3, 3, Operand::Integer}}, {"dp4a", {3, 3, Operand::Integer}},
    {"cf32", {2, 2, Operand::Number}}, {"cf64", {2, 2, Operand::Number}},
    {"cf32x2", {2, 2, Operand::CF32}}, {"tuple", {1, kVariadic}},
    {"cast", {2, 2, Operand::Arithmetic}}, {"bitcast", {2, 2, Operand::Number}},
    {"select", {3, 3, Operand::Bool, Operand::Value}},
    {"sin", {1, 1, Operand::Number}}, {"cos", {1, 1, Operand::Number}}, {"tanh", {1, 1, Operand::Number}},
    {"log2", {1, 1, Operand::Number}}, {"exp2", {1, 1, Operand::Number}},
    {"sqrt", {1, 1, Operand::FloatOrVector}}, {"rint", {1, 1, Operand::Float}},
    {"abs", {1, 1, Operand::Arithmetic}}, {"norm2", {1, 1, Operand::Complex}}, {"isfinite", {1, 1, Operand::Float}},
    {"min", {2, 2, Operand::NumberOrVector}}, {"max", {2, 2, Operand::NumberOrVector}},
    {"frexp", {1, 1, Operand::Number}}, {"popcount", {1, 1, Operand::Integer}},
    {"and", {2, kVariadic, Operand::Bool}}, {"or", {2, kVariadic, Operand::Bool}}, {"not", {1, 1, Operand::Bool}},
    {"+", {1, kVariadic, Operand::Arithmetic}}, {"*", {1, kVariadic, Operand::Arithmetic}},
    {"-", {1, 2, Operand::Arithmetic}}, {"/", {2, 2, Operand::Number}}, {"%", {2, 2, Operand::Integer}},
    {"&", {2, 2, Operand::Integer}}, {"|", {2, 2, Operand::Integer}}, {"^", {2, 2, Operand::Integer}},
    {"<<", {2, 2, Operand::Integer}}, {">>", {2, 2, Operand::Integer}},
    {"==", {2, 2, Operand::Number}}, {"!=", {2, 2, Operand::Number}}, {"<", {2, 2, Operand::Number}},
    {"<=", {2, 2, Operand::Number}}, {">", {2, 2, Operand::Number}}, {">=", {2, 2, Operand::Number}},
};

bool ContainsHalfPrecision(const Type& type, ValueType& halfType) {
    if (type.kind == Type::Kind::Data &&
        (type.dt == ValueType::F16 || type.dt == ValueType::CF16)) {
        halfType = type.dt;
        return true;
    }
    if (type.kind == Type::Kind::Tuple) {
        for (const auto& element : type.tupleElems) {
            if (ContainsHalfPrecision(element, halfType)) {
                return true;
            }
        }
    }
    return false;
}

bool IsName(const SExpr& expr) {
    if (!expr.isAtom() || expr.atom.empty() || expr.isAtom("true") || expr.isAtom("false")) {
        return false;
    }
    const auto first = static_cast<unsigned char>(expr.atom.front());
    if (!std::isalpha(first) && first != '_') {
        return false;
    }
    for (const unsigned char c : expr.atom) {
        if (!std::isalnum(c) && c != '_' && c != '-') {
            return false;
        }
    }
    return true;
}

bool MatchesSpec(const SExpr& type, const Samurai::SpecValue& value) {
    if (type.isAtom("Type")) {
        ValueType dataType;
        return SpecAsValueType(value, dataType) && dataType != ValueType::Void;
    }
    if (type.isHead("Array") && type.list.size() == 2 && type.list[1].isAtom("U64")) {
        return SpecAsU64Array(value) != nullptr;
    }
    return (type.isAtom("Bool") && std::holds_alternative<bool>(value)) ||
           (type.isAtom("U64") && std::holds_alternative<U64>(value)) ||
           (type.isAtom("I64") && std::holds_alternative<I64>(value)) ||
           (type.isAtom("F64") && std::holds_alternative<F64>(value));
}

class Validator {
 public:
    Validator(const Samurai::SpecMap& specs, Program& program, Samurai::Diagnostic& diagnostic) :
        specs(specs), program(program), diagnostic(diagnostic) {}

    Result validate(const std::vector<SExpr>& forms) {
        for (const auto& form : forms) {
            if (form.isHead("kernel")) {
                if (program.kernel) {
                    return fail(form, "Expected only one kernel.");
                }
                JST_CHECK(kernel(form));
            } else if (form.isHead("fn")) {
                JST_CHECK(function(form));
            } else {
                return fail(form, "Expected a kernel or function declaration.");
            }
        }
        if (!program.kernel) {
            return fail(SExpr{}, "No (kernel ...) form found.");
        }

        // Resolve calls after collecting signatures so forward references work.
        for (const auto& form : forms) {
            if (form.isHead("fn")) {
                JST_CHECK(body(program.functions.at(form.list[1].atom), form));
            }
        }
        if (program.workgroup) {
            JST_CHECK(expressions(*program.workgroup, 1));
        }
        JST_CHECK(expressions(*program.kernel, program.bodyStart));

        return Result::SUCCESS;
    }

 private:
    const Samurai::SpecMap& specs;
    Program& program;
    Samurai::Diagnostic& diagnostic;
    std::unordered_set<std::string> active;
    std::unordered_set<std::string> checked;

    template<typename... Args>
    Result fail(const SExpr& expr, jst::fmt::format_string<Args...> format, Args&&... args) const {
        return SourceError(diagnostic, expr, jst::fmt::format(format, std::forward<Args>(args)...));
    }

    Result declare(const SExpr& name, std::unordered_set<std::string>& names) const {
        if (!IsName(name)) {
            return fail(name, "Expected an identifier.");
        }
        if (!names.insert(name.atom).second) {
            return fail(name, "Duplicate declaration of '{}'.", name.atom);
        }

        return Result::SUCCESS;
    }

    Result parameters(const SExpr& list,
                      bool kernelParams,
                      std::unordered_set<std::string>& names,
                      std::vector<Parameter>& params) {
        for (U64 i = kernelParams ? 1 : 0; i < list.list.size(); ++i) {
            const auto& entry = list.list[i];
            if (entry.list.size() != 2) {
                return fail(entry, "Expected a parameter declaration '(name type)'.");
            }
            JST_CHECK(declare(entry.list[0], names));
            const auto& name = entry.list[0].atom;
            Type type;
            JST_CHECK(ResolveType(entry.list[1], specs, type, diagnostic));
            if (type == Type::Data(ValueType::Void)) {
                return fail(entry, "Parameter '{}' cannot have type Void.", name);
            }
            if (kernelParams && type.kind != Type::Kind::Buf &&
                (type.kind != Type::Kind::Data || type.dt == ValueType::F16 ||
                 IsComplex(type.dt) || type.dt == ValueType::CF32x2)) {
                return fail(entry.list[1], "Unsupported kernel parameter type '{}' for '{}'.", TypeName(type), name);
            }
            ValueType halfType = ValueType::Void;
            if (!kernelParams && ContainsHalfPrecision(type, halfType)) {
                return fail(entry.list[1],
                            "Half-precision type '{}' is storage-only. Use '{}' for function parameter '{}'.",
                            TypeName(Type::Data(halfType)),
                            halfType == ValueType::F16 ? "F32" : "CF32",
                            name);
            }
            params.push_back({name, std::move(type)});
        }

        return Result::SUCCESS;
    }

    Result kernel(const SExpr& form) {
        const auto& items = form.list;
        if (items.size() < 2 || !IsName(items[1])) {
            return fail(form, "Expected a kernel name.");
        }
        program.kernel = &form;
        U64 index = 2;
        if (index < items.size() && (items[index].isHead("workgroup") || items[index].isHead("block"))) {
            program.workgroup = &items[index++];
            const auto count = program.workgroup->list.size() - 1;
            if (count == 0 || count > kDimensions) {
                return fail(*program.workgroup, "Expected one to three workgroup dimensions.");
            }
        }
        std::unordered_set<std::string> names;
        if (index < items.size() && items[index].isHead("spec")) {
            const auto& declarations = items[index++].list;
            for (U64 i = 1; i < declarations.size(); ++i) {
                const auto& entry = declarations[i];
                if (entry.list.size() != 2) {
                    return fail(entry, "Expected a spec declaration '(name type)'.");
                }
                JST_CHECK(declare(entry.list[0], names));
                const auto& name = entry.list[0].atom;
                const auto value = specs.find(name);
                if (value == specs.end()) {
                    return fail(entry, "Missing required spec parameter '{}'.", name);
                }
                if (!MatchesSpec(entry.list[1], value->second)) {
                    return fail(entry.list[1], "Invalid type for spec '{}'.", name);
                }
            }
        }
        if (index < items.size() && (items[index].isHead("params") || items[index].isHead("args"))) {
            JST_CHECK(parameters(items[index++], true, names, program.params));
        }
        program.bodyStart = index;

        return Result::SUCCESS;
    }

    Result function(const SExpr& form) {
        const auto& items = form.list;
        if (items.size() <= kFunctionBody || !IsName(items[1]) || !items[2].isList()) {
            return fail(form, "Expected '(fn name ((arg type) ...) returnType body ...)'.");
        }
        const auto& name = items[1].atom;
        if (kOperators.contains(name) || program.functions.contains(name) || name == "params" ||
            name == "args" || name == "spec" || name == "workgroup" || name == "block" ||
            name == "kernel" || name == "fn") {
            return fail(items[1], "Function '{}' is already defined.", name);
        }
        auto& fn = program.functions[name];
        fn.name = name;
        std::unordered_set<std::string> names;
        JST_CHECK(parameters(items[2], false, names, fn.params));
        JST_CHECK(ResolveType(items[3], specs, fn.returnType, diagnostic));
        ValueType halfType = ValueType::Void;
        if (ContainsHalfPrecision(fn.returnType, halfType)) {
            return fail(items[3],
                        "Half-precision type '{}' is storage-only. Use '{}' as the return type of '{}'.",
                        TypeName(Type::Data(halfType)),
                        halfType == ValueType::F16 ? "F32" : "CF32",
                        name);
        }
        fn.body = std::span(items).subspan(kFunctionBody);

        return Result::SUCCESS;
    }

    Result body(const Function& fn, const SExpr& caller) {
        if (checked.contains(fn.name)) {
            return Result::SUCCESS;
        }
        if (!active.insert(fn.name).second) {
            return fail(caller, "Recursive call to '{}' is not supported.", fn.name);
        }
        for (const auto& expr : fn.body) {
            JST_CHECK(expression(expr));
        }
        active.erase(fn.name);
        checked.insert(fn.name);

        return Result::SUCCESS;
    }

    Result expressions(const SExpr& form, U64 start) {
        for (U64 i = start; i < form.list.size(); ++i) {
            JST_CHECK(expression(form.list[i]));
        }

        return Result::SUCCESS;
    }

    Result bindings(const SExpr& list) {
        if (!list.isList()) {
            return fail(list, "Expected a list of let bindings.");
        }
        std::unordered_set<std::string> names;
        for (const auto& binding : list.list) {
            if (binding.list.size() != 2) {
                return fail(binding, "Expected a binding '(name value)'.");
            }
            const auto& target = binding.list[0];
            if (target.isList()) {
                if (target.list.empty()) {
                    return fail(target, "Expected at least one name for tuple destructuring.");
                }
                for (const auto& name : target.list) {
                    JST_CHECK(declare(name, names));
                }
            } else {
                JST_CHECK(declare(target, names));
            }
            JST_CHECK(expression(binding.list[1]));
        }

        return Result::SUCCESS;
    }

    Result expression(const SExpr& expr) {
        if (expr.isAtom()) {
            return Result::SUCCESS;
        }
        const auto& items = expr.list;
        if (items.empty() || !items[0].isAtom()) {
            return fail(expr, "Expected an operator or function name.");
        }
        const auto& name = items[0].atom;
        const U64 count = items.size() - 1;
        const auto op = kOperators.find(name);
        if (op == kOperators.end()) {
            const auto fn = program.functions.find(name);
            if (fn == program.functions.end()) {
                return fail(expr, "Unknown form '({} ...)'.", name);
            }
            if (count != fn->second.params.size()) {
                return fail(expr, "'{}' expects {} arguments, got {}.", name, fn->second.params.size(), count);
            }
            JST_CHECK(body(fn->second, expr));
            return expressions(expr, 1);
        }
        const auto minimum = op->second.minimum;
        const auto maximum = op->second.maximum;
        if (count < minimum || count > maximum) {
            if (minimum == maximum) {
                return fail(expr,
                            "'{}' expects {} {}, got {}.",
                            name,
                            minimum,
                            minimum == 1 ? "argument" : "arguments",
                            count);
            }
            if (maximum == kVariadic) {
                return fail(expr, "'{}' expects at least {} arguments, got {}.", name, minimum, count);
            }
            return fail(expr, "'{}' expects {} or {} arguments, got {}.", name, minimum, maximum, count);
        }
        if (name == "let") {
            JST_CHECK(bindings(items[1]));
            return expressions(expr, 2);
        }
        if (name == "for" || name == "unroll") {
            const auto& header = items[1].list;
            constexpr U64 kLoopFields = 3;
            if ((header.size() != kLoopFields && !(name == "unroll" && header.size() == kLoopFields + 1)) ||
                !IsName(header[0])) {
                return fail(items[1], "Invalid '{}' loop header.", name);
            }
            JST_CHECK(expressions(items[1], 1));
            return expressions(expr, 2);
        }
        if (name == "shared" || name == "local") {
            if (!IsName(items[1]) || !items[2].isHead("Array") || items[2].list.size() < 3) {
                return fail(expr, "Expected '({} name (Array T D0 ...))'.", name);
            }
            return expressions(items[2], 2);
        }
        if (name == "cast" || name == "bitcast") {
            return expression(items[2]);
        }
        if ((name == "set!" || name == "+=") && !IsName(items[1]) && !items[1].isHead("at")) {
            return fail(items[1], "Expected a variable or array element as the assignment target.");
        }
        if (name == "at" && !IsName(items[1])) {
            return fail(items[1], "Expected an array name.");
        }
        return expressions(expr, 1);
    }
};

}  // namespace

Result CheckArgument(const SExpr& form, U64 index, const Type& type, Samurai::Diagnostic& diagnostic) {
    const auto& signature = kOperators.at(form.list[0].atom);
    const auto expected = index == 1 ? signature.first : index == 2 ? signature.second : signature.rest;
    return CheckOperand(form.list[index], type, expected, diagnostic);
}

Result CheckOperand(const SExpr& expr, const Type& type, Operand expected, Samurai::Diagnostic& diagnostic) {
    const auto data = type.dt;
    const bool number = IsInt(data) || IsFloat(data);
    const char* requirement = nullptr;
    switch (expected) {
        case Operand::Value:
            if (type.kind == Type::Kind::Data && data == ValueType::Void) {
                requirement = "a value";
            }
            break;
        case Operand::Bool:
            if (data != ValueType::Bool) {
                requirement = "Bool";
            }
            break;
        case Operand::Integer:
            if (!IsInt(data)) {
                requirement = "an integer";
            }
            break;
        case Operand::Number:
            if (!number) {
                requirement = "a numeric scalar";
            }
            break;
        case Operand::NumberOrVector:
            if (!number && !IsVector(data)) {
                requirement = "a numeric scalar or vector";
            }
            break;
        case Operand::Arithmetic:
            if (!number && !IsComplex(data)) {
                requirement = "a numeric or complex value";
            }
            break;
        case Operand::Complex:
            if (!IsComplex(data)) {
                requirement = "a complex value";
            }
            break;
        case Operand::CF32:
            if (data != ValueType::CF32) {
                requirement = "CF32";
            }
            break;
        case Operand::Scalar:
            if (!number && data != ValueType::Bool) {
                requirement = "a scalar";
            }
            break;
        case Operand::Float:
            if (!IsFloat(data)) {
                requirement = "a floating-point scalar";
            }
            break;
        case Operand::FloatOrVector:
            if (!IsFloat(data) && data != ValueType::F32x2 && data != ValueType::F32x4) {
                requirement = "a floating-point scalar or vector";
            }
            break;
    }
    if (requirement) {
        return SourceError(diagnostic, expr, jst::fmt::format("Expected {}, got {}.", requirement, TypeName(type)));
    }

    return Result::SUCCESS;
}

Result CheckAssignment(const SExpr& expr, const Type& target, const Type& value, Samurai::Diagnostic& diagnostic) {
    if (target == value ||
        ((IsInt(target.dt) || IsFloat(target.dt)) && (IsInt(value.dt) || IsFloat(value.dt))) ||
        (IsComplex(target.dt) && IsComplex(value.dt))) {
        return Result::SUCCESS;
    }
    return SourceError(diagnostic, expr, jst::fmt::format("Cannot assign {} to {}.", TypeName(value), TypeName(target)));
}

Result ValidateProgram(const std::vector<SExpr>& forms,
                       const Samurai::SpecMap& specs,
                       Program& program,
                       Samurai::Diagnostic& diagnostic) {
    return Validator(specs, program, diagnostic).validate(forms);
}

Result ResolveType(const SExpr& expr, const Samurai::SpecMap& specs, Type& type, Samurai::Diagnostic& diagnostic) {
    if (expr.isAtom()) {
        ValueType dataType;
        if (const auto it = specs.find(expr.atom); it != specs.end()) {
            if (!SpecAsValueType(it->second, dataType) || dataType == ValueType::Void) {
                return SourceError(diagnostic, expr, jst::fmt::format("Spec '{}' is not a data type.", expr.atom));
            }
        } else if (!ParseValueType(expr.atom, dataType)) {
            return SourceError(diagnostic, expr, jst::fmt::format("Unknown type '{}'.", expr.atom));
        }
        type = Type::Data(dataType);
    } else if (expr.isHead("Tuple") && expr.list.size() > 1) {
        std::vector<Type> elements;
        for (U64 i = 1; i < expr.list.size(); ++i) {
            Type element;
            JST_CHECK(ResolveType(expr.list[i], specs, element, diagnostic));
            elements.push_back(std::move(element));
        }
        type = Type::Tuple(std::move(elements));
    } else if (expr.list.size() == 2) {
        Type inner;
        JST_CHECK(ResolveType(expr.list[1], specs, inner, diagnostic));
        const bool data = inner.kind == Type::Kind::Data && inner.dt != ValueType::Void;
        if ((expr.isHead("Buf") || expr.isHead("MutBuf")) && (data || inner.kind == Type::Kind::Ptr)) {
            type = Type::Buf(std::move(inner), expr.isHead("MutBuf"));
        } else if ((expr.isHead("Ptr") || expr.isHead("MutPtr")) && data) {
            type = Type::Ptr(std::move(inner), expr.isHead("MutPtr"));
        } else if (expr.isHead("Complex") && (IsInt(inner.dt) || IsFloat(inner.dt))) {
            type = Type::Data(ToComplex(inner.dt));
        } else {
            return SourceError(diagnostic, expr, "Invalid type expression.");
        }
    } else {
        return SourceError(diagnostic, expr, "Invalid type expression.");
    }

    return Result::SUCCESS;
}

std::string TypeName(const Type& type) {
    if (type.kind == Type::Kind::Data) {
        return ValueTypeName(type.dt);
    }
    if (type.kind == Type::Kind::Tuple) {
        std::string name = "(Tuple";
        for (const auto& element : type.tupleElems) {
            name += " " + TypeName(element);
        }
        return name + ")";
    }
    const auto kind = type.kind == Type::Kind::Buf ? "Buf" : "Ptr";
    return jst::fmt::format("({}{} {})", type.isMut ? "Mut" : "", kind, TypeName(*type.elem));
}

}  // namespace Jetstream::detail::samurai
