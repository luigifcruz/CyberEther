#include "samurai/sexpr.hh"

#include <cctype>

#include "jetstream/logger.hh"
#include "jetstream/macros.hh"

namespace Jetstream::detail::samurai {

Result SourceError(Samurai::Diagnostic& diagnostic, const SExpr& expr, std::string message) {
    diagnostic = {expr.line, expr.col, std::move(message)};
    JST_ERROR("[SAMURAI] Line {}:{}: {}", expr.line, expr.col, diagnostic.message);

    return Result::ERROR;
}

Result ParseSExprs(const std::string& source, std::vector<SExpr>& forms, Samurai::Diagnostic& diagnostic) {
    struct Token {
        std::string text;
        U64 line;
        U64 col;
    };

    std::vector<Token> tokens;
    U64 line = 1;
    U64 col = 1;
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
        const U64 startCol = col;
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
        const Token& tok = tokens[pos++];
        node.line = tok.line;
        node.col = tok.col;
        if (tok.text == "(") {
            node.kind = SExpr::Kind::List;
            while (pos < tokens.size() && tokens[pos].text != ")") {
                SExpr child;
                JST_CHECK(self(self, child));
                node.list.push_back(std::move(child));
            }
            if (pos >= tokens.size()) {
                return SourceError(diagnostic, node, "Unclosed '('.");
            }
            ++pos;  // consume ')'

            return Result::SUCCESS;
        }
        if (tok.text == ")") {
            return SourceError(diagnostic, node, "Unexpected ')'.");
        }
        node.kind = SExpr::Kind::Atom;
        node.atom = tok.text;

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
