#include "samurai/sexpr.hh"

#include <cctype>
#include <stdexcept>

namespace Jetstream::detail::samurai {

std::vector<SExpr> ParseSExprs(const std::string& source) {
    struct Token {
        std::string text;
        int line;
        int col;
    };

    std::vector<Token> tokens;
    int line = 1;
    int col = 1;
    std::size_t i = 0;
    const std::size_t n = source.size();

    while (i < n) {
        const char c = source[i];
        if (c == '\n') {
            ++line;
            col = 1;
            ++i;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            ++col;
            ++i;
            continue;
        }
        if (c == ';') {
            while (i < n && source[i] != '\n') {
                ++i;
            }
            continue;
        }
        if (c == '(' || c == ')') {
            tokens.push_back({std::string(1, c), line, col});
            ++col;
            ++i;
            continue;
        }
        const int startCol = col;
        const std::size_t start = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(source[i])) &&
               source[i] != '(' && source[i] != ')' && source[i] != ';') {
            ++i;
            ++col;
        }
        tokens.push_back({source.substr(start, i - start), line, startCol});
    }

    std::size_t pos = 0;
    auto parseOne = [&](auto& self) -> SExpr {
        if (pos >= tokens.size()) {
            throw std::runtime_error("Unexpected EOF while parsing S-expression");
        }
        const Token& tok = tokens[pos++];
        if (tok.text == "(") {
            SExpr node;
            node.kind = SExpr::Kind::List;
            node.line = tok.line;
            node.col = tok.col;
            while (pos < tokens.size() && tokens[pos].text != ")") {
                node.list.push_back(self(self));
            }
            if (pos >= tokens.size()) {
                throw std::runtime_error("Unclosed '(' at " + node.loc());
            }
            ++pos;  // consume ')'
            return node;
        }
        if (tok.text == ")") {
            throw std::runtime_error("Unexpected ')' at line " +
                                     std::to_string(tok.line) + ":" + std::to_string(tok.col));
        }
        SExpr node;
        node.kind = SExpr::Kind::Atom;
        node.atom = tok.text;
        node.line = tok.line;
        node.col = tok.col;
        return node;
    };

    std::vector<SExpr> forms;
    while (pos < tokens.size()) {
        forms.push_back(parseOne(parseOne));
    }
    return forms;
}

}  // namespace Jetstream::detail::samurai
