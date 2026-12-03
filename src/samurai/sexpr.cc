#include "samurai/sexpr.hh"

#include <cctype>

#include "jetstream/logger.hh"
#include "jetstream/macros.hh"

namespace Jetstream::detail::samurai {

Result ParseSExprs(const std::string& source, std::vector<SExpr>& forms) {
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
    auto parseOne = [&](auto& self, SExpr& node) -> Result {
        if (pos >= tokens.size()) {
            JST_ERROR("[SAMURAI] Unexpected EOF while parsing S-expression.");
            return Result::ERROR;
        }
        const Token& tok = tokens[pos++];
        if (tok.text == "(") {
            node.kind = SExpr::Kind::List;
            node.line = tok.line;
            node.col = tok.col;
            while (pos < tokens.size() && tokens[pos].text != ")") {
                SExpr child;
                JST_CHECK(self(self, child));
                node.list.push_back(std::move(child));
            }
            if (pos >= tokens.size()) {
                JST_ERROR("[SAMURAI] Unclosed '(' at {}.", node.loc());
                return Result::ERROR;
            }
            ++pos;  // consume ')'

            return Result::SUCCESS;
        }
        if (tok.text == ")") {
            JST_ERROR("[SAMURAI] Unexpected ')' at line {}:{}.", tok.line, tok.col);
            return Result::ERROR;
        }
        node.kind = SExpr::Kind::Atom;
        node.atom = tok.text;
        node.line = tok.line;
        node.col = tok.col;

        return Result::SUCCESS;
    };

    forms.clear();
    while (pos < tokens.size()) {
        SExpr form;
        JST_CHECK(parseOne(parseOne, form));
        forms.push_back(std::move(form));
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream::detail::samurai
