#ifndef JETSTREAM_SAMURAI_SEXPR_HH
#define JETSTREAM_SAMURAI_SEXPR_HH

#include <string>
#include <vector>

#include "jetstream/samurai.hh"

namespace Jetstream::detail::samurai {

struct SExpr {
    enum class Kind {
        List,
        Atom,
    };

    Kind kind = Kind::Atom;
    std::string atom;
    std::vector<SExpr> list;
    U64 line = 1;
    U64 col = 1;

    bool isAtom() const { return kind == Kind::Atom; }
    bool isList() const { return kind == Kind::List; }
    bool isAtom(const char* s) const { return kind == Kind::Atom && atom == s; }
    bool isHead(const char* s) const {
        return kind == Kind::List && !list.empty() && list[0].isAtom(s);
    }
};

Result SourceError(Samurai::Diagnostic& diagnostic, const SExpr& expr, std::string message);
Result ParseSExprs(const std::string& source, std::vector<SExpr>& forms, Samurai::Diagnostic& diagnostic);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_SEXPR_HH
