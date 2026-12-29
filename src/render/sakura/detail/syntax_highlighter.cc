#include "syntax_highlighter.hh"
#include "tools/text.hh"

#include <jetstream/logger.hh>

#include <algorithm>
#include <cctype>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_set>
#include <utility>

extern "C" const TSLanguage* tree_sitter_python(void);
extern "C" const TSLanguage* tree_sitter_markdown(void);
extern "C" const TSLanguage* tree_sitter_yaml(void);
extern "C" const TSLanguage* tree_sitter_bash(void);
extern "C" const TSLanguage* tree_sitter_cpp(void);
extern "C" const TSLanguage* tree_sitter_json(void);

namespace Jetstream::Sakura {

namespace {

using StyleId = SyntaxHighlighter::StyleId;
using Style = SyntaxHighlighter::Style;
using Language = SyntaxHighlighter::Language;

constexpr std::string_view kPythonHighlightQuery = R"(
  (comment) @comment
  (string) @string
  (escape_sequence) @escape
  [ (integer) (float) ] @number
  [ (none) (true) (false) ] @constant.builtin
  (function_definition name: (identifier) @function)
  (class_definition name: (identifier) @type)
  (call function: (identifier) @function)
  (attribute attribute: (identifier) @property)
  (call function: (attribute attribute: (identifier) @function.method))
  (type (identifier) @type)
  [
    "as" "assert" "async" "await" "break" "class" "continue" "def" "del"
    "elif" "else" "except" "finally" "for" "from" "global" "if" "import"
    "lambda" "nonlocal" "pass" "raise" "return" "try" "while" "with" "yield"
    "match" "case"
  ] @keyword
  [
    "and" "in" "is" "not" "or" "is not" "not in" "=" ":=" "==" "!=" "<" "<=" ">" ">="
    "+" "-" "*" "**" "/" "//" "%" "&" "|" "^" "~" "<<" ">>" "+=" "-=" "*="
    "**=" "/=" "//=" "%=" "&=" "|=" "^=" "<<=" ">>=" "->"
  ] @operator
)";

constexpr std::string_view kMarkdownHighlightQuery = R"(
  (atx_heading (inline) @text.title)
  (setext_heading (paragraph) @text.title)
  [
    (atx_h1_marker) (atx_h2_marker) (atx_h3_marker) (atx_h4_marker)
    (atx_h5_marker) (atx_h6_marker) (setext_h1_underline) (setext_h2_underline)
  ] @punctuation.special
  [ (link_title) (indented_code_block) (fenced_code_block) ] @text.literal
  (fenced_code_block_delimiter) @punctuation.delimiter
  (code_fence_content) @none
  (link_destination) @text.uri
  (link_label) @text.reference
  [
    (list_marker_plus) (list_marker_minus) (list_marker_star) (list_marker_dot)
    (list_marker_parenthesis) (thematic_break)
  ] @punctuation.special
  [ (block_continuation) (block_quote_marker) ] @punctuation.special
  (backslash_escape) @string.escape
)";

constexpr std::string_view kYamlHighlightQuery = R"(
  [
    (double_quote_scalar) (single_quote_scalar) (block_scalar) (string_scalar)
  ] @string
  [ (integer_scalar) (float_scalar) ] @number
  (boolean_scalar) @boolean
  (null_scalar) @constant.builtin
  [ (anchor_name) (alias_name) ] @label
  (tag) @type
  [ (yaml_directive) (tag_directive) (reserved_directive) ] @attribute
  (block_mapping_pair
    key: (flow_node [ (double_quote_scalar) (single_quote_scalar) ] @property))
  (block_mapping_pair
    key: (flow_node (plain_scalar (string_scalar) @property)))
  (flow_mapping
    (_ key: (flow_node [ (double_quote_scalar) (single_quote_scalar) ] @property)))
  (flow_mapping
    (_ key: (flow_node (plain_scalar (string_scalar) @property))))
  [ "," "-" ":" ">" "?" "|" ] @punctuation.delimiter
  [ "[" "]" "{" "}" ] @punctuation.bracket
  [ "*" "&" "---" "..." ] @punctuation.special
  (comment) @comment
)";

constexpr std::string_view kBashHighlightQuery = R"(
  [ (string) (raw_string) (heredoc_body) (heredoc_start) ] @string
  (variable_name) @property
  [ (simple_expansion) (expansion) ] @property
  (command_name) @function
  (function_definition name: (word) @function)
  [ (number) (file_descriptor) ] @number
  [
    "case" "do" "done" "elif" "else" "esac" "export" "fi" "for" "function" "if" "in"
    "select" "then" "unset" "until" "while" "declare" "local" "readonly" "typeset"
  ] @keyword
  [ "$" "&&" "||" ">" ">>" "<" "|" ] @operator
  (comment) @comment
)";

constexpr std::string_view kCppHighlightQuery = R"(
  [ (type_identifier) (primitive_type) (sized_type_specifier) (auto) ] @type
  (field_identifier) @property
  (number_literal) @number
  [ (string_literal) (raw_string_literal) (char_literal) (system_lib_string) ] @string
  [ (true) (false) (null) (this) ] @constant.builtin
  [
    "break" "case" "catch" "class" "co_await" "co_return" "co_yield" "concept" "const"
    "consteval" "constexpr" "constinit" "continue" "default" "delete" "do" "else" "enum"
    "explicit" "extern" "final" "for" "friend" "if" "inline" "mutable" "namespace" "new"
    "noexcept" "override" "private" "protected" "public" "requires" "return" "sizeof"
    "static" "struct" "switch" "template" "throw" "try" "typedef" "typename" "union"
    "using" "virtual" "volatile" "while"
    "#define" "#elif" "#else" "#endif" "#if" "#ifdef" "#ifndef" "#include"
  ] @keyword
  (preproc_directive) @keyword
  [
    "--" "-" "-=" "->" "=" "!=" "*" "&" "&&" "+" "++" "+=" "<" "==" ">" "||" "!" "/" "%"
    "<=" ">=" "<<" ">>" "::"
  ] @operator
  (call_expression function: (identifier) @function)
  (call_expression function: (field_expression field: (field_identifier) @function))
  (call_expression function: (qualified_identifier name: (identifier) @function))
  (function_declarator declarator: (identifier) @function)
  (function_declarator declarator: (field_identifier) @function)
  (function_declarator declarator: (qualified_identifier name: (identifier) @function))
  (template_function name: (identifier) @function)
  (template_method name: (field_identifier) @function)
  (preproc_function_def name: (identifier) @function)
  (comment) @comment
)";

constexpr std::string_view kJsonHighlightQuery = R"(
  (string) @string
  (number) @number
  [ (null) (true) (false) ] @constant.builtin
  (pair key: (string) @property)
  (comment) @comment
)";

struct LanguageTag {
    std::string_view tag;
    Language language;
};

constexpr LanguageTag kLanguageTags[] = {
    {"python", Language::Python}, {"py", Language::Python}, {"python3", Language::Python},
    {"markdown", Language::Markdown}, {"md", Language::Markdown},
    {"yaml", Language::Yaml}, {"yml", Language::Yaml},
    {"bash", Language::Bash}, {"sh", Language::Bash}, {"shell", Language::Bash}, {"zsh", Language::Bash},
    {"cpp", Language::Cpp}, {"c++", Language::Cpp}, {"cc", Language::Cpp}, {"cxx", Language::Cpp},
    {"hpp", Language::Cpp}, {"hh", Language::Cpp}, {"hxx", Language::Cpp}, {"c", Language::Cpp},
    {"h", Language::Cpp},
    {"json", Language::Json}, {"jsonc", Language::Json},
    {"samurai", Language::Samurai},
};

constexpr std::string_view kSamuraiKeywords[] = {
    "let", "set!", "when", "when-const", "if", "for", "unroll",
    "shared", "local", "barrier",
};

constexpr std::string_view kSamuraiOperators[] = {
    "+", "-", "*", "/", "%", "+=",
    "==", "!=", "<", "<=", ">", ">=",
    "&", "|", "^", "<<", ">>",
    "and", "or", "not",
};

constexpr std::string_view kSamuraiTypes[] = {
    "Void", "Bool",
    "I8", "I16", "I32", "I64",
    "U8", "U16", "U32", "U64",
    "F16", "F32", "F64",
    "CI8", "CI16", "CI32", "CI64",
    "CU8", "CU16", "CU32", "CU64",
    "CF16", "CF32", "CF64",
    "U32x2", "U32x4", "F32x2", "F32x4", "CF32x2",
    "Buf", "MutBuf", "Ptr", "MutPtr", "Array", "Complex", "Type", "Tuple",
};

constexpr std::string_view kSamuraiConstants[] = {
    "true", "false",
    "gid.x", "gid.y", "gid.z",
    "lid.x", "lid.y", "lid.z",
    "wid.x", "wid.y", "wid.z",
    "wdim.x", "wdim.y", "wdim.z",
};

constexpr std::string_view kSamuraiIntrinsics[] = {
    "load", "load-streaming", "store", "at", "atomic-add",
    "cast", "bitcast", "select", "tuple", "cf32", "cf32x2",
    "sin", "cos", "tanh", "sqrt", "floor", "rint", "abs", "norm2",
    "frexp", "min", "max", "isfinite", "popcount",
    "ballot", "shfl", "shfl-xor", "prmt", "dp4a",
    "pack-f16x2", "unpack-f16x2", "f16x2-add", "f16x2-sub", "f16x2-mul", "f16x2-mul-add",
    "subgroup-add", "subgroup-min", "subgroup-max", "subgroup-inclusive-add", "subgroup-exclusive-add",
};

constexpr std::string_view kSamuraiFields[] = {
    "re", "im", "x", "y", "z", "w",
};

constexpr std::string_view kSamuraiIntSuffixes[] = {
    "u8", "u32", "u64", "i32",
};

bool ContainsWord(std::span<const std::string_view> words, std::string_view word) {
    for (const auto candidate : words) {
        if (candidate == word) {
            return true;
        }
    }
    return false;
}

bool IsSamuraiNumber(std::string_view text) {
    if (text.empty()) {
        return false;
    }
    U64 index = 0;
    if (text[0] == '-' || text[0] == '+') {
        if (text.size() == 1) {
            return false;
        }
        index = 1;
    }
    if (!std::isdigit(static_cast<unsigned char>(text[index]))) {
        return false;
    }
    std::string_view body = text.substr(index);
    const bool isHex = body.starts_with("0x") || body.starts_with("0X");
    bool hasIntSuffix = false;
    for (const auto suffix : kSamuraiIntSuffixes) {
        if (body.size() > suffix.size() && body.ends_with(suffix)) {
            body.remove_suffix(suffix.size());
            hasIntSuffix = true;
            break;
        }
    }
    if (isHex) {
        body.remove_prefix(2);
        if (body.empty()) {
            return false;
        }
        for (const char character : body) {
            if (!std::isxdigit(static_cast<unsigned char>(character))) {
                return false;
            }
        }
        return true;
    }
    if (!hasIntSuffix && body.size() > 1 && body.ends_with('f')) {
        body.remove_suffix(1);
    }
    bool sawDot = false;
    bool sawExponent = false;
    bool sawDigit = false;
    for (U64 offset = 0; offset < body.size(); ++offset) {
        const char character = body[offset];
        if (std::isdigit(static_cast<unsigned char>(character))) {
            sawDigit = true;
            continue;
        }
        if (character == '.' && !sawDot && !sawExponent && !hasIntSuffix) {
            sawDot = true;
            continue;
        }
        if ((character == 'e' || character == 'E') && !sawExponent && sawDigit && !hasIntSuffix) {
            sawExponent = true;
            sawDigit = false;
            if (offset + 1 < body.size() && (body[offset + 1] == '+' || body[offset + 1] == '-')) {
                ++offset;
            }
            continue;
        }
        return false;
    }
    return sawDigit;
}

struct SamuraiToken {
    U64 row = 0;
    U64 start = 0;
    U64 end = 0;
    std::string_view text;
    bool afterOpenParen = false;
    bool isDeclarationName = false;
    bool isHeaderKeyword = false;
    bool inExpression = false;
    bool allowIntrinsics = false;
    bool inType = false;
    bool inValue = false;
};

void FillStyleRange(std::vector<StyleId>& lineStyles, U64 start, U64 end, StyleId style) {
    const U64 clampedEnd = std::min<U64>(end, lineStyles.size());
    for (U64 column = start; column < clampedEnd; ++column) {
        lineStyles[column] = style;
    }
}

void HighlightSamurai(const std::vector<std::string>& lines, std::vector<std::vector<StyleId>>& styles) {
    enum class ListContext : U8 {
        Expression,
        ComptimeExpr,
        TopUnknown,
        TopFn,
        TopKernel,
        KernelClausePending,
        SpecList,
        SpecPair,
        BindingList,
        BindingPair,
        BindingName,
        TypeExpr,
        ArrayType,
        LetForm,
        LetBindings,
        LetBindingPair,
        TypedForm,
        ArrayDecl,
        TargetForm,
        ComptimeTargetForm,
        LoopForm,
        LoopHeader,
    };

    struct ListFrame {
        ListContext context = ListContext::Expression;
        U64 elementIndex = 0;
        U8 kernelHeaderStage = 0;
        std::string_view specName;
    };

    std::vector<SamuraiToken> tokens;
    std::unordered_set<std::string_view> declaredFunctions;
    std::unordered_set<std::string_view> declaredTypeSpecs;
    std::vector<ListFrame> stack;
    bool afterOpenParen = false;

    for (U64 row = 0; row < lines.size(); ++row) {
        const std::string& line = lines[row];
        U64 column = 0;
        while (column < line.size()) {
            const char character = line[column];
            if (std::isspace(static_cast<unsigned char>(character))) {
                ++column;
                continue;
            }
            if (character == ';') {
                FillStyleRange(styles[row], column, line.size(), Style::Comment);
                break;
            }
            if (character == '(') {
                ListContext childContext = ListContext::Expression;
                if (stack.empty()) {
                    childContext = ListContext::TopUnknown;
                } else {
                    ListFrame& parent = stack.back();
                    const U64 childIndex = parent.elementIndex++;
                    switch (parent.context) {
                        case ListContext::TopFn:
                            if (childIndex == 2) {
                                childContext = ListContext::BindingList;
                            } else if (childIndex == 3) {
                                childContext = ListContext::TypeExpr;
                            } else {
                                childContext = ListContext::Expression;
                            }
                            break;
                        case ListContext::TopKernel:
                            childContext = (childIndex >= 2 && parent.kernelHeaderStage < 3)
                                               ? ListContext::KernelClausePending
                                               : ListContext::Expression;
                            break;
                        case ListContext::KernelClausePending:
                            parent.context = ListContext::Expression;
                            if (stack.size() >= 2 && stack[stack.size() - 2].context == ListContext::TopKernel) {
                                stack[stack.size() - 2].kernelHeaderStage = 3;
                            }
                            childContext = ListContext::Expression;
                            break;
                        case ListContext::SpecList:
                            childContext = ListContext::SpecPair;
                            break;
                        case ListContext::SpecPair:
                            childContext = childIndex == 0 ? ListContext::BindingName : ListContext::TypeExpr;
                            break;
                        case ListContext::BindingList:
                            childContext = ListContext::BindingPair;
                            break;
                        case ListContext::BindingPair:
                            childContext = childIndex == 0 ? ListContext::BindingName : ListContext::TypeExpr;
                            break;
                        case ListContext::BindingName:
                            childContext = ListContext::BindingName;
                            break;
                        case ListContext::TypeExpr:
                            childContext = ListContext::TypeExpr;
                            break;
                        case ListContext::ArrayType:
                            childContext = childIndex == 1 ? ListContext::TypeExpr : ListContext::ComptimeExpr;
                            break;
                        case ListContext::ComptimeExpr:
                        case ListContext::ComptimeTargetForm:
                            childContext = ListContext::ComptimeExpr;
                            break;
                        case ListContext::LetForm:
                            childContext = childIndex == 1 ? ListContext::LetBindings : ListContext::Expression;
                            break;
                        case ListContext::LetBindings:
                            childContext = ListContext::LetBindingPair;
                            break;
                        case ListContext::LetBindingPair:
                            childContext = childIndex == 0 ? ListContext::BindingName : ListContext::Expression;
                            break;
                        case ListContext::TypedForm:
                            childContext = childIndex == 1 ? ListContext::TypeExpr : ListContext::Expression;
                            break;
                        case ListContext::ArrayDecl:
                            childContext = childIndex == 2 ? ListContext::ArrayType : ListContext::Expression;
                            break;
                        case ListContext::LoopForm:
                            childContext = childIndex == 1 ? ListContext::LoopHeader : ListContext::Expression;
                            break;
                        case ListContext::LoopHeader:
                            childContext = childIndex == 0 ? ListContext::BindingName : ListContext::Expression;
                            break;
                        default:
                            childContext = ListContext::Expression;
                            break;
                    }
                }
                stack.push_back({childContext, 0, 0, {}});
                afterOpenParen = true;
                ++column;
                continue;
            }
            if (character == ')') {
                if (!stack.empty()) {
                    const ListFrame closing = stack.back();
                    stack.pop_back();
                    if (closing.context == ListContext::KernelClausePending &&
                        !stack.empty() && stack.back().context == ListContext::TopKernel) {
                        stack.back().kernelHeaderStage = 3;
                    }
                }
                afterOpenParen = false;
                ++column;
                continue;
            }
            const U64 start = column;
            while (column < line.size() &&
                   !std::isspace(static_cast<unsigned char>(line[column])) &&
                   line[column] != '(' && line[column] != ')' && line[column] != ';') {
                ++column;
            }
            const std::string_view text(line.data() + start, column - start);
            bool isDeclarationName = false;
            bool isHeaderKeyword = false;
            bool inExpression = false;
            bool allowIntrinsics = false;
            bool inType = false;
            bool inValue = false;

            if (!stack.empty()) {
                ListFrame& frame = stack.back();
                const U64 elementIndex = frame.elementIndex++;

                if (frame.context == ListContext::TopUnknown && elementIndex == 0 && afterOpenParen) {
                    if (text == "fn") {
                        frame.context = ListContext::TopFn;
                        isHeaderKeyword = true;
                    } else if (text == "kernel") {
                        frame.context = ListContext::TopKernel;
                        isHeaderKeyword = true;
                    } else {
                        frame.context = ListContext::Expression;
                    }
                } else if (frame.context == ListContext::TopFn && elementIndex == 1) {
                    isDeclarationName = true;
                    declaredFunctions.insert(text);
                } else if (frame.context == ListContext::TopKernel) {
                    if (elementIndex == 1) {
                        isDeclarationName = true;
                    } else if (elementIndex >= 2) {
                        frame.kernelHeaderStage = 3;
                    }
                } else if (frame.context == ListContext::SpecPair) {
                    if (elementIndex == 0) {
                        frame.specName = text;
                    } else if (elementIndex == 1 && text == "Type" && !frame.specName.empty()) {
                        declaredTypeSpecs.insert(frame.specName);
                    }
                } else if (frame.context == ListContext::KernelClausePending && elementIndex == 0 && afterOpenParen) {
                    ListFrame& kernelFrame = stack[stack.size() - 2];
                    if (kernelFrame.kernelHeaderStage == 0 && (text == "workgroup" || text == "block")) {
                        kernelFrame.kernelHeaderStage = 1;
                        frame.context = ListContext::ComptimeExpr;
                        isHeaderKeyword = true;
                    } else if (kernelFrame.kernelHeaderStage <= 1 && text == "spec") {
                        kernelFrame.kernelHeaderStage = 2;
                        frame.context = ListContext::SpecList;
                        isHeaderKeyword = true;
                    } else if (kernelFrame.kernelHeaderStage <= 2 && (text == "params" || text == "args")) {
                        kernelFrame.kernelHeaderStage = 3;
                        frame.context = ListContext::BindingList;
                        isHeaderKeyword = true;
                    } else {
                        kernelFrame.kernelHeaderStage = 3;
                        frame.context = ListContext::Expression;
                    }
                }

                if (frame.context == ListContext::Expression && elementIndex == 0 && afterOpenParen) {
                    if (text == "let") {
                        frame.context = ListContext::LetForm;
                    } else if (text == "cast" || text == "bitcast") {
                        frame.context = ListContext::TypedForm;
                    } else if (text == "shared" || text == "local") {
                        frame.context = ListContext::ArrayDecl;
                    } else if (text == "for" || text == "unroll") {
                        frame.context = ListContext::LoopForm;
                    } else if (text == "at" || text == "load" || text == "load-streaming" ||
                               text == "store" || text == "atomic-add" ||
                               text == "set!" || text == "+=") {
                        frame.context = ListContext::TargetForm;
                    }
                } else if (frame.context == ListContext::ComptimeExpr && elementIndex == 0 && afterOpenParen &&
                           text == "at") {
                    frame.context = ListContext::ComptimeTargetForm;
                }

                const bool isExpressionContext =
                    frame.context == ListContext::Expression ||
                    frame.context == ListContext::LetForm ||
                    frame.context == ListContext::TypedForm ||
                    (frame.context == ListContext::ArrayDecl && elementIndex != 1) ||
                    (frame.context == ListContext::TargetForm && elementIndex != 1) ||
                    frame.context == ListContext::LoopForm;
                inExpression = isExpressionContext ||
                               (frame.context == ListContext::TopFn && elementIndex >= 4) ||
                               (frame.context == ListContext::LoopHeader && elementIndex > 0) ||
                               (frame.context == ListContext::LetBindingPair && elementIndex > 0);
                allowIntrinsics = inExpression ||
                                  frame.context == ListContext::ComptimeExpr ||
                                  (frame.context == ListContext::ComptimeTargetForm && elementIndex != 1) ||
                                  (frame.context == ListContext::ArrayType && elementIndex >= 2);
                inType = frame.context == ListContext::TypeExpr ||
                         (frame.context == ListContext::SpecPair && elementIndex >= 1) ||
                         (frame.context == ListContext::BindingPair && elementIndex >= 1) ||
                         (frame.context == ListContext::TopFn && elementIndex == 3) ||
                         (frame.context == ListContext::TypedForm && elementIndex == 1) ||
                         (frame.context == ListContext::ArrayType && elementIndex <= 1);
                inValue = allowIntrinsics ||
                          (frame.context == ListContext::TopFn && elementIndex >= 4) ||
                          (frame.context == ListContext::TopKernel && elementIndex >= 2);
            } else {
                inValue = true;
            }

            tokens.push_back({row, start, column, text, afterOpenParen,
                              isDeclarationName, isHeaderKeyword, inExpression,
                              allowIntrinsics, inType, inValue});
            afterOpenParen = false;
        }
    }

    for (const auto& token : tokens) {
        StyleId style = Style::Default;
        if (token.isDeclarationName) {
            style = Style::Function;
        } else if (token.isHeaderKeyword) {
            style = Style::Keyword;
        } else if (token.inExpression && token.afterOpenParen && ContainsWord(kSamuraiKeywords, token.text)) {
            style = Style::Keyword;
        } else if (token.allowIntrinsics && token.afterOpenParen && ContainsWord(kSamuraiOperators, token.text)) {
            style = Style::Operator;
        } else if (token.inExpression && token.afterOpenParen && declaredFunctions.contains(token.text)) {
            style = Style::Function;
        } else if (token.inType &&
                   (ContainsWord(kSamuraiTypes, token.text) || declaredTypeSpecs.contains(token.text))) {
            style = Style::Type;
        } else if (token.inValue && ContainsWord(kSamuraiConstants, token.text)) {
            style = Style::Constant;
        } else if (token.allowIntrinsics && token.afterOpenParen && ContainsWord(kSamuraiIntrinsics, token.text)) {
            style = Style::Function;
        } else if (token.inValue && IsSamuraiNumber(token.text)) {
            style = Style::Number;
        }

        if (style != Style::Default) {
            FillStyleRange(styles[token.row], token.start, token.end, style);
            continue;
        }

        if (token.inExpression) {
            const auto dot = token.text.find('.');
            if (dot != std::string_view::npos && dot > 0 && dot + 1 < token.text.size() &&
                !std::isdigit(static_cast<unsigned char>(token.text[0])) && token.text[0] != '-') {
                const std::string_view field = token.text.substr(dot + 1);
                if (ContainsWord(kSamuraiFields, field)) {
                    FillStyleRange(styles[token.row], token.start + dot + 1, token.end, Style::Property);
                }
            }
        }
    }
}

struct SyntaxGrammar {
    std::string_view name;
    const TSLanguage* (*grammar)();
    std::string_view highlightQuery;
};

const SyntaxGrammar& GrammarFor(Language language) {
    static const SyntaxGrammar grammars[SyntaxHighlighter::LanguageCount] = {
        {"python", tree_sitter_python, kPythonHighlightQuery},
        {"markdown", tree_sitter_markdown, kMarkdownHighlightQuery},
        {"yaml", tree_sitter_yaml, kYamlHighlightQuery},
        {"bash", tree_sitter_bash, kBashHighlightQuery},
        {"cpp", tree_sitter_cpp, kCppHighlightQuery},
        {"json", tree_sitter_json, kJsonHighlightQuery},
        {"samurai", nullptr, {}},
    };
    return grammars[static_cast<U64>(language)];
}

const TSQuery* SharedQuery(Language language) {
    struct DeleteQuery {
        void operator()(TSQuery* query) const {
            ts_query_delete(query);
        }
    };
    struct Entry {
        std::once_flag once;
        std::unique_ptr<TSQuery, DeleteQuery> query;
    };
    static std::array<Entry, SyntaxHighlighter::LanguageCount> entries;
    auto& entry = entries[static_cast<U64>(language)];
    std::call_once(entry.once, [&entry, language] {
        const auto& grammar = GrammarFor(language);
        U32 errorOffset = 0;
        TSQueryError errorType = TSQueryErrorNone;
        entry.query.reset(ts_query_new(grammar.grammar(), grammar.highlightQuery.data(),
                                       static_cast<U32>(grammar.highlightQuery.size()), &errorOffset, &errorType));
        if (!entry.query) {
            JST_ERROR("[SAKURA] Failed to compile {} highlight query at byte {} (error {}).",
                      grammar.name, errorOffset, static_cast<U32>(errorType));
        }
    });
    return entry.query.get();
}

StyleId StyleForCapture(std::string_view capture) {
    if (capture == "comment") {
        return Style::Comment;
    }
    if (capture == "string" || capture == "escape" ||
        capture == "text.literal" || capture == "string.escape") {
        return Style::String;
    }
    if (capture == "number") {
        return Style::Number;
    }
    if (capture.starts_with("constant") || capture == "boolean" || capture == "text.uri") {
        return Style::Constant;
    }
    if (capture == "keyword" || capture == "attribute") {
        return Style::Keyword;
    }
    if (capture == "operator" || capture.starts_with("punctuation")) {
        return Style::Operator;
    }
    if (capture.starts_with("function") || capture == "text.title") {
        return Style::Function;
    }
    if (capture == "type" || capture == "label" || capture == "text.reference") {
        return Style::Type;
    }
    if (capture == "property") {
        return Style::Property;
    }
    return Style::Default;
}

struct PatternCapture {
    U32 pattern = 0;
    TSNode node;
    StyleId style = Style::Default;
};

std::vector<std::vector<StyleId>> BlankStyles(const std::vector<std::string>& lines) {
    std::vector<std::vector<StyleId>> styles;
    styles.reserve(lines.size());
    for (const auto& line : lines) {
        styles.emplace_back(line.size(), Style::Default);
    }
    return styles;
}

void ApplyRange(std::vector<std::vector<StyleId>>& styles, const std::vector<std::string>& lines,
                TSNode node, StyleId style) {
    const TSPoint start = ts_node_start_point(node);
    const TSPoint end = ts_node_end_point(node);
    for (U64 row = start.row; row <= end.row && row < styles.size(); ++row) {
        const U64 lineSize = std::min<U64>(styles[row].size(), lines[row].size());
        const U64 startColumn = row == start.row ? std::min<U64>(start.column, lineSize) : 0;
        const U64 endColumn = row == end.row ? std::min<U64>(end.column, lineSize) : lineSize;
        for (U64 column = startColumn; column < endColumn; ++column) {
            styles[row][column] = style;
        }
    }
}

}  // namespace

std::optional<Language> SyntaxHighlighter::LanguageForTag(std::string_view tag) {
    std::string lower(tag);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const auto& entry : kLanguageTags) {
        if (entry.tag == lower) {
            return entry.language;
        }
    }
    return std::nullopt;
}

bool SyntaxHighlighter::IsCommentOrString(StyleId id) {
    return id == Style::Comment || id == Style::String;
}

SyntaxHighlighter::SyntaxHighlighter() = default;

SyntaxHighlighter::~SyntaxHighlighter() {
    if (tree) {
        ts_tree_delete(tree);
    }
    if (parser) {
        ts_parser_delete(parser);
    }
}

const std::vector<std::vector<StyleId>>& SyntaxHighlighter::styles(const std::vector<std::string>& lines,
                                                                   U64 revision, Language language) {
    if (cacheValid && revision == cachedRevision && language == cachedLanguage) {
        return cachedStyles;
    }
    cachedStyles = highlight(lines, language);
    cachedRevision = revision;
    cachedLanguage = language;
    cacheValid = true;
    return cachedStyles;
}

std::vector<std::vector<StyleId>> SyntaxHighlighter::highlight(const std::vector<std::string>& lines,
                                                               Language language) {
    cacheValid = false;
    auto styles = BlankStyles(lines);
    if (language == Language::Samurai) {
        if (tree) {
            ts_tree_delete(tree);
            tree = nullptr;
        }
        HighlightSamurai(lines, styles);
        return styles;
    }
    if (!ensureTreeSitter(language)) {
        return styles;
    }
    const std::string source = Jetstream::Text::JoinLines(lines);
    TSTree* nextTree = ts_parser_parse_string(parser, nullptr, source.c_str(), static_cast<U32>(source.size()));
    if (!nextTree) {
        return styles;
    }
    if (tree) {
        ts_tree_delete(tree);
    }
    tree = nextTree;
    applyQuery(queries[static_cast<U64>(language)], styles, lines, ts_tree_root_node(tree));
    return styles;
}

bool SyntaxHighlighter::rootNode(const std::vector<std::string>& lines, U64 revision, Language language,
                                 TSNode& root) {
    (void)styles(lines, revision, language);
    if (!tree) {
        return false;
    }
    root = ts_tree_root_node(tree);
    return !ts_node_is_null(root);
}

bool SyntaxHighlighter::ensureTreeSitter(Language language) {
    const auto& grammar = GrammarFor(language);
    if (!grammar.grammar) {
        return false;
    }
    if (!parser) {
        parser = ts_parser_new();
    }
    if (!parser) {
        return false;
    }
    if (!activeLanguageValid || activeLanguage != language) {
        if (!ts_parser_set_language(parser, grammar.grammar())) {
            return false;
        }
        if (tree) {
            ts_tree_delete(tree);
            tree = nullptr;
        }
        activeLanguage = language;
        activeLanguageValid = true;
    }
    const U64 index = static_cast<U64>(language);
    if (queries[index]) {
        return true;
    }
    queries[index] = SharedQuery(language);
    return queries[index] != nullptr;
}

void SyntaxHighlighter::applyQuery(const TSQuery* query, std::vector<std::vector<StyleId>>& styles,
                                   const std::vector<std::string>& lines, TSNode root) const {
    TSQueryCursor* cursor = ts_query_cursor_new();
    if (!cursor) {
        return;
    }
    ts_query_cursor_exec(cursor, query, root);
    std::vector<PatternCapture> captures;
    TSQueryMatch match;
    while (ts_query_cursor_next_match(cursor, &match)) {
        for (U16 i = 0; i < match.capture_count; ++i) {
            const TSQueryCapture& capture = match.captures[i];
            U32 nameLength = 0;
            const char* name = ts_query_capture_name_for_id(query, capture.index, &nameLength);
            if (name) {
                captures.push_back({match.pattern_index, capture.node, StyleForCapture({name, nameLength})});
            }
        }
    }
    ts_query_cursor_delete(cursor);
    std::stable_sort(captures.begin(), captures.end(), [](const PatternCapture& a, const PatternCapture& b) {
        return a.pattern < b.pattern;
    });
    for (const auto& capture : captures) {
        ApplyRange(styles, lines, capture.node, capture.style);
    }
}

}  // namespace Jetstream::Sakura
