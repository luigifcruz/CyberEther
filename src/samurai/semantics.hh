#ifndef JETSTREAM_SAMURAI_SEMANTICS_HH
#define JETSTREAM_SAMURAI_SEMANTICS_HH

#include <span>

#include "samurai/sexpr.hh"
#include "samurai/types.hh"

namespace Jetstream::detail::samurai {

struct Parameter {
    std::string name;
    Type type;
};

struct Function {
    std::string name;
    std::vector<Parameter> params;
    Type returnType;
    std::span<const SExpr> body;
};

struct Program {
    const SExpr* kernel = nullptr;
    const SExpr* workgroup = nullptr;
    std::vector<Parameter> params;
    U64 bodyStart = 0;
    std::unordered_map<std::string, Function> functions;
};

// Operand types are known after specialization, e.g. inside a when-const branch.
enum class Operand : U8 {
    Value,
    Bool,
    Integer,
    U32,
    Number,
    NumberOrVector,
    Arithmetic,
    Complex,
    CF32,
    Scalar,
    Float,
    FloatOrVector,
};

Result CheckArgument(const SExpr& form, U64 index, const Type& type, Samurai::Diagnostic& diagnostic);
Result CheckOperand(const SExpr& expr, const Type& type, Operand expected, Samurai::Diagnostic& diagnostic);
Result CheckAssignment(const SExpr& expr, const Type& target, const Type& value, Samurai::Diagnostic& diagnostic);
Result ValidateProgram(const std::vector<SExpr>& forms,
                       const Samurai::SpecMap& specs,
                       Program& program,
                       Samurai::Diagnostic& diagnostic);
Result ResolveType(const SExpr& expr, const Samurai::SpecMap& specs, Type& type, Samurai::Diagnostic& diagnostic);
std::string TypeName(const Type& type);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_SEMANTICS_HH
