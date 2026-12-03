#ifndef JETSTREAM_SRC_SAMURAI_SEXPR_HH
#define JETSTREAM_SRC_SAMURAI_SEXPR_HH

#include <string>
#include <vector>

#include "jetstream/types.hh"

namespace Jetstream::detail::samurai {

struct SExpr {
    enum class Kind {
        List,
        Atom,
    };

    Kind kind = Kind::Atom;
    std::string atom;
    std::vector<SExpr> list;
    int line = 1;
    int col = 1;

    bool isAtom() const { return kind == Kind::Atom; }
    bool isList() const { return kind == Kind::List; }
    bool isAtom(const char* s) const { return kind == Kind::Atom && atom == s; }
    bool isHead(const char* s) const {
        return kind == Kind::List && !list.empty() && list[0].isAtom(s);
    }

    std::string loc() const {
        return "line " + std::to_string(line) + ":" + std::to_string(col);
    }
};

Result ParseSExprs(const std::string& source, std::vector<SExpr>& forms);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SRC_SAMURAI_SEXPR_HH
