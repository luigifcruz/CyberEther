#include <catch2/catch_test_macros.hpp>

#include <future>
#include <string>
#include <vector>

#include <jetstream/render/sakura/components/code_editor.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/text_grid.hh>
#include <jetstream/render/sakura/components/text_markdown.hh>

#include "component_harness.hh"
#include "fonts.hh"
#include "harness.hh"
#include "render/sakura/context.hh"
#include "render/sakura/detail/syntax_highlighter.hh"

using namespace Jetstream;
using Highlighter = Sakura::SyntaxHighlighter;

TEST_CASE("Independent highlighters share rules without sharing parse state", "[core][sakura][syntax][shared-query]") {
    std::vector<std::future<bool>> workers;
    for (int worker = 0; worker < 2; ++worker) {
        workers.push_back(std::async(std::launch::async, [worker] {
            const std::vector<std::string> cpp = {"int value = " + std::to_string(worker) + "; // note"};
            const std::vector<std::string> python = {"def f():", "    return 1"};
            const std::vector<std::string> json = {"{\"a\": 1}"};
            for (int iteration = 0; iteration < 3; ++iteration) {
                Highlighter highlighter;
                if (highlighter.styles(cpp, 1, Highlighter::Language::Cpp)[0][0] != Highlighter::Type ||
                    highlighter.styles(python, 1, Highlighter::Language::Python)[0][0] != Highlighter::Keyword ||
                    highlighter.styles(json, 1, Highlighter::Language::Json)[0][6] != Highlighter::Number ||
                    highlighter.styles(cpp, 1, Highlighter::Language::Cpp)[0][0] != Highlighter::Type) {
                    return false;
                }
            }
            return true;
        }));
    }
    for (auto& worker : workers) {
        CHECK(worker.get());
    }
}

TEST_CASE("Fence tags resolve to highlighter languages", "[core][sakura][syntax]") {
    CHECK(Highlighter::LanguageForTag("python") == Highlighter::Language::Python);
    CHECK(Highlighter::LanguageForTag("Py") == Highlighter::Language::Python);
    CHECK(Highlighter::LanguageForTag("md") == Highlighter::Language::Markdown);
    CHECK_FALSE(Highlighter::LanguageForTag("rust").has_value());
    CHECK_FALSE(Highlighter::LanguageForTag("").has_value());
}

TEST_CASE("Python sources receive keyword, function, and number styles", "[core][sakura][syntax]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {"def f():", "    return 1  # done"};
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Python);

    REQUIRE(styles.size() == 2);
    REQUIRE(styles[0].size() == lines[0].size());
    CHECK(styles[0][0] == Highlighter::Keyword);
    CHECK(styles[0][4] == Highlighter::Function);
    CHECK(styles[1][4] == Highlighter::Keyword);
    CHECK(styles[1][11] == Highlighter::Number);
    CHECK(styles[1][14] == Highlighter::Comment);
}

TEST_CASE("Fence tags cover yaml, shell, c family, json, and samurai aliases", "[core][sakura][syntax]") {
    CHECK(Highlighter::LanguageForTag("yml") == Highlighter::Language::Yaml);
    CHECK(Highlighter::LanguageForTag("sh") == Highlighter::Language::Bash);
    CHECK(Highlighter::LanguageForTag("zsh") == Highlighter::Language::Bash);
    CHECK(Highlighter::LanguageForTag("c") == Highlighter::Language::Cpp);
    CHECK(Highlighter::LanguageForTag("C++") == Highlighter::Language::Cpp);
    CHECK(Highlighter::LanguageForTag("jsonc") == Highlighter::Language::Json);
    CHECK(Highlighter::LanguageForTag("samurai") == Highlighter::Language::Samurai);
    CHECK(Highlighter::LanguageForTag("Samurai") == Highlighter::Language::Samurai);
}

TEST_CASE("YAML sources style keys, scalars, punctuation, and comments", "[core][sakura][syntax]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {"graph:", "  - name: qpsk  # x", "    rate: 2.5"};
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Yaml);

    REQUIRE(styles.size() == 3);
    CHECK(styles[0][0] == Highlighter::Property);
    CHECK(styles[0][5] == Highlighter::Operator);
    CHECK(styles[1][2] == Highlighter::Operator);
    CHECK(styles[1][4] == Highlighter::Property);
    CHECK(styles[1][10] == Highlighter::String);
    CHECK(styles[1][16] == Highlighter::Comment);
    CHECK(styles[2][10] == Highlighter::Number);
}

TEST_CASE("Bash sources style keywords, variables, commands, and comments", "[core][sakura][syntax]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {"export PATH=\"$HOME/bin\"  # add", "ls -la | grep x"};
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Bash);

    REQUIRE(styles.size() == 2);
    CHECK(styles[0][0] == Highlighter::Keyword);
    CHECK(styles[0][7] == Highlighter::Property);
    CHECK(styles[0][12] == Highlighter::String);
    CHECK(styles[0][14] == Highlighter::Property);
    CHECK(styles[0][25] == Highlighter::Comment);
    CHECK(styles[1][0] == Highlighter::Function);
    CHECK(styles[1][7] == Highlighter::Operator);
}

TEST_CASE("C++ sources style directives, types, functions, and literals", "[core][sakura][syntax]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {"#include <vector>", "int main() { return 42; }  // c"};
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Cpp);

    REQUIRE(styles.size() == 2);
    CHECK(styles[0][0] == Highlighter::Keyword);
    CHECK(styles[0][9] == Highlighter::String);
    CHECK(styles[1][0] == Highlighter::Type);
    CHECK(styles[1][4] == Highlighter::Function);
    CHECK(styles[1][13] == Highlighter::Keyword);
    CHECK(styles[1][20] == Highlighter::Number);
    CHECK(styles[1][27] == Highlighter::Comment);
}

TEST_CASE("JSON sources style keys apart from string values", "[core][sakura][syntax]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {"{\"rate\": 2.5, \"on\": true, \"name\": \"x\"}"};
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Json);

    REQUIRE(styles.size() == 1);
    CHECK(styles[0][2] == Highlighter::Property);
    CHECK(styles[0][9] == Highlighter::Number);
    CHECK(styles[0][15] == Highlighter::Property);
    CHECK(styles[0][20] == Highlighter::Constant);
    CHECK(styles[0][35] == Highlighter::String);
}

TEST_CASE("Samurai sources style keywords, types, intrinsics, constants, numbers, fields, and comments",
          "[core][sakura][syntax][samurai]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {
        "(fn helper ((x F32)) F32 (* x 2.0f)) ; scale",
        "(kernel scale_kernel",
        "  (workgroup 256 1 1)",
        "  (params (input (Buf CF32)) (output (MutBuf F32)))",
        "  (let ((idx gid.x)",
        "        (raw (load input idx))",
        "        (mask 0x7FFFFFFFu32)",
        "        (flag true))",
        "    (when (and flag (< idx 10u64))",
        "      (store output idx (helper raw.re)))))",
    };
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Samurai);

    REQUIRE(styles.size() == lines.size());
    CHECK(styles[0][0] == Highlighter::Default);
    CHECK(styles[0][1] == Highlighter::Keyword);
    CHECK(styles[0][4] == Highlighter::Function);
    CHECK(styles[0][13] == Highlighter::Default);
    CHECK(styles[0][15] == Highlighter::Type);
    CHECK(styles[0][21] == Highlighter::Type);
    CHECK(styles[0][26] == Highlighter::Operator);
    CHECK(styles[0][30] == Highlighter::Number);
    CHECK(styles[0][37] == Highlighter::Comment);

    CHECK(styles[1][1] == Highlighter::Keyword);
    CHECK(styles[1][8] == Highlighter::Function);

    CHECK(styles[2][3] == Highlighter::Keyword);
    CHECK(styles[2][13] == Highlighter::Number);

    CHECK(styles[3][3] == Highlighter::Keyword);
    CHECK(styles[3][11] == Highlighter::Default);
    CHECK(styles[3][18] == Highlighter::Type);
    CHECK(styles[3][22] == Highlighter::Type);
    CHECK(styles[3][38] == Highlighter::Type);

    CHECK(styles[4][3] == Highlighter::Keyword);
    CHECK(styles[4][9] == Highlighter::Default);
    CHECK(styles[4][13] == Highlighter::Constant);

    CHECK(styles[5][14] == Highlighter::Function);
    CHECK(styles[6][14] == Highlighter::Number);
    CHECK(styles[7][14] == Highlighter::Constant);

    CHECK(styles[8][5] == Highlighter::Keyword);
    CHECK(styles[8][11] == Highlighter::Operator);
    CHECK(styles[8][21] == Highlighter::Operator);
    CHECK(styles[8][27] == Highlighter::Number);

    CHECK(styles[9][7] == Highlighter::Function);
    CHECK(styles[9][25] == Highlighter::Function);
    CHECK(styles[9][32] == Highlighter::Default);
    CHECK(styles[9][36] == Highlighter::Property);
}

TEST_CASE("Samurai highlighter handles Complex, signed numbers, nested bindings, shadowed fn names, and digit-prefixed atoms",
          "[core][sakura][syntax][samurai]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {
        "(fn F32 ((x F32)) F32 x)",
        "(fn Buf () U64 1)",
        "(fn workgroup () U64 2)",
        "(kernel k",
        "  (workgroup +64 1 1)",
        "  (params (input (Buf (Complex F32))))",
        "  (let ((fn 1) (1.x 2) (return 3))",
        "    (F32 1.x))",
        "  (workgroup))",
    };
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Samurai);

    REQUIRE(styles.size() == lines.size());
    CHECK(styles[0][4] == Highlighter::Function);
    CHECK(styles[0][12] == Highlighter::Type);
    CHECK(styles[0][18] == Highlighter::Type);

    CHECK(styles[1][4] == Highlighter::Function);
    CHECK(styles[2][4] == Highlighter::Function);

    CHECK(styles[4][3] == Highlighter::Keyword);
    CHECK(styles[4][13] == Highlighter::Number);
    CHECK(styles[4][14] == Highlighter::Number);

    CHECK(styles[5][18] == Highlighter::Type);
    CHECK(styles[5][23] == Highlighter::Type);
    CHECK(styles[5][31] == Highlighter::Type);

    CHECK(styles[6][12] == Highlighter::Number);
    CHECK(styles[6][18] == Highlighter::Default);
    CHECK(styles[6][24] == Highlighter::Default);

    CHECK(styles[7][5] == Highlighter::Function);
    CHECK(styles[7][11] == Highlighter::Default);

    CHECK(styles[8][3] == Highlighter::Function);
}

TEST_CASE("Samurai highlighter recognizes packed half operations",
          "[core][sakura][syntax][samurai]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {
        "(kernel packed",
        "  (pack-f16x2 1.0f 2.0f)",
        "  (unpack-f16x2 a)",
        "  (f16x2-add a b)",
        "  (f16x2-sub a b)",
        "  (f16x2-mul a b)",
        "  (f16x2-mul-add a b c))",
    };
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Samurai);

    REQUIRE(styles.size() == lines.size());
    for (U64 i = 1; i < lines.size(); ++i) {
        CHECK(styles[i][3] == Highlighter::Function);
    }
}

TEST_CASE("Samurai highlighter recognizes subgroup reductions and scans",
          "[core][sakura][syntax][samurai]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {
        "(kernel prefixes",
        "  (subgroup-add lid.x)",
        "  (subgroup-min lid.x)",
        "  (subgroup-max lid.x)",
        "  (subgroup-inclusive-add lid.x)",
        "  (subgroup-exclusive-add lid.x))",
    };
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Samurai);

    REQUIRE(styles.size() == lines.size());
    for (U64 i = 1; i < lines.size(); ++i) {
        CHECK(styles[i][3] == Highlighter::Function);
    }
}

TEST_CASE("Samurai highlighter recognizes floor as an intrinsic without styling bindings",
          "[core][sakura][syntax][samurai]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {
        "(kernel rounding",
        "  (let ((floor 1.5f))",
        "    (floor floor)))",
    };
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Samurai);

    REQUIRE(styles.size() == lines.size());
    CHECK(styles[1][9] == Highlighter::Default);
    CHECK(styles[2][5] == Highlighter::Function);
    CHECK(styles[2][11] == Highlighter::Default);
}

TEST_CASE("Samurai highlighter distinguishes body-start atoms, let bindings, cast types, and workgroup intrinsics",
          "[core][sakura][syntax][samurai]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {
        "(fn workgroup () U64 1)",
        "(fn helper () U64 2)",
        "(fn Complex () U64 3)",
        "(kernel k 0 (workgroup))",
        "(kernel m",
        "  (workgroup (at widths 0))",
        "  (let ((helper (helper)))",
        "    (cast (Complex F32) helper)))",
    };
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Samurai);

    REQUIRE(styles.size() == lines.size());
    CHECK(styles[3][13] == Highlighter::Function);

    CHECK(styles[5][3] == Highlighter::Keyword);
    CHECK(styles[5][14] == Highlighter::Function);

    CHECK(styles[6][9] == Highlighter::Default);
    CHECK(styles[6][17] == Highlighter::Function);

    CHECK(styles[7][5] == Highlighter::Function);
    CHECK(styles[7][11] == Highlighter::Type);
    CHECK(styles[7][19] == Highlighter::Type);
}

TEST_CASE("Samurai highlighter styles array dimension intrinsics and keeps operator/type-named locals default",
          "[core][sakura][syntax][samurai]") {
    Highlighter highlighter;
    const std::vector<std::string> lines = {
        "(kernel k",
        "  (local scratch (Array U64 (at widths 0)))",
        "  (let ((and true) (F32 2))",
        "    (when and F32)))",
    };
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Samurai);

    REQUIRE(styles.size() == lines.size());
    CHECK(styles[1][3] == Highlighter::Keyword);
    CHECK(styles[1][18] == Highlighter::Type);
    CHECK(styles[1][24] == Highlighter::Type);
    CHECK(styles[1][29] == Highlighter::Function);
    CHECK(styles[1][39] == Highlighter::Number);

    CHECK(styles[2][9] == Highlighter::Default);
    CHECK(styles[2][13] == Highlighter::Constant);
    CHECK(styles[2][20] == Highlighter::Default);
    CHECK(styles[2][24] == Highlighter::Number);

    CHECK(styles[3][5] == Highlighter::Keyword);
    CHECK(styles[3][10] == Highlighter::Default);
    CHECK(styles[3][14] == Highlighter::Default);
}

TEST_CASE("Samurai highlighter handles standalone snippets, dotted array names, and spec type parameters",
          "[core][sakura][syntax][samurai]") {
    Highlighter highlighter;
    const auto snippet = highlighter.highlight({"(load input 0)", "42 true gid.x"}, Highlighter::Language::Samurai);
    REQUIRE(snippet.size() == 2);
    CHECK(snippet[0][1] == Highlighter::Function);
    CHECK(snippet[0][12] == Highlighter::Number);
    CHECK(snippet[1][0] == Highlighter::Number);
    CHECK(snippet[1][3] == Highlighter::Constant);
    CHECK(snippet[1][8] == Highlighter::Constant);

    const std::vector<std::string> lines = {
        "(fn real ((raw CF32)) F32 raw.re)",
        "(kernel add",
        "  (workgroup tile.x)",
        "  (spec (T Type))",
        "  (params (input (Buf T)) (output (MutBuf T)))",
        "  (local scratch.x (Array U64 1))",
        "  (set! count.x 1)",
        "  (+= count.x 1)",
        "  (at scratch.x 0))",
    };
    const auto styles = highlighter.highlight(lines, Highlighter::Language::Samurai);
    REQUIRE(styles.size() == lines.size());
    CHECK(styles[0][30] == Highlighter::Property);
    CHECK(styles[2][18] == Highlighter::Default);
    CHECK(styles[3][9] == Highlighter::Default);
    CHECK(styles[3][11] == Highlighter::Type);
    CHECK(styles[4][22] == Highlighter::Type);
    CHECK(styles[4][42] == Highlighter::Type);
    CHECK(styles[5][17] == Highlighter::Default);
    CHECK(styles[6][3] == Highlighter::Keyword);
    CHECK(styles[6][14] == Highlighter::Default);
    CHECK(styles[6][16] == Highlighter::Number);
    CHECK(styles[7][3] == Highlighter::Operator);
    CHECK(styles[7][12] == Highlighter::Default);
    CHECK(styles[7][14] == Highlighter::Number);
    CHECK(styles[8][14] == Highlighter::Default);
    CHECK(styles[8][16] == Highlighter::Number);
}

TEST_CASE("CodeEditor switches to Samurai highlighting without changing text",
          "[core][sakura][syntax][samurai]") {
    SakuraTest::MonoFontWindow window;
    auto ctx = SakuraTest::MakeContext();
    ctx.render = &window;
    ctx.palette = SakuraTest::DistinctPalette();

    Sakura::CodeEditor editor;
    SakuraTest::Host host(editor);
    Sakura::CodeEditor::Config config{
        .id = "samurai-editor",
        .value = "(kernel scale (workgroup 64 1 1))",
        .language = Sakura::CodeEditor::Language::Plain,
    };
    editor.update(config);
    host.place(ctx, {0.0f, 0.0f, 400.0f, 120.0f});

    bool foundPlainKernel = false;
    for (const auto* label : SakuraTest::Find<Sakura::Label>(editor)) {
        for (const auto& instance : label->config().instances) {
            if (instance.visible && instance.str.find("kernel") != std::string::npos) {
                foundPlainKernel = true;
                CHECK(instance.color == ctx.color("editor_text"));
            }
        }
    }
    CHECK(foundPlainKernel);

    config.language = Sakura::CodeEditor::Language::Samurai;
    editor.update(config);
    host.place(ctx, {0.0f, 0.0f, 400.0f, 120.0f});

    bool foundKeyword = false;
    bool foundKernelName = false;
    bool foundNumber = false;
    for (const auto* label : SakuraTest::Find<Sakura::Label>(editor)) {
        for (const auto& instance : label->config().instances) {
            if (!instance.visible) {
                continue;
            }
            if (instance.str == "kernel") {
                foundKeyword = true;
                CHECK(instance.color == ctx.color("editor_keyword"));
            }
            if (instance.str == "scale") {
                foundKernelName = true;
                CHECK(instance.color == ctx.color("editor_function"));
            }
            if (instance.str == "64") {
                foundNumber = true;
                CHECK(instance.color == ctx.color("editor_constant"));
            }
        }
    }
    CHECK(foundKeyword);
    CHECK(foundKernelName);
    CHECK(foundNumber);
}

TEST_CASE("Markdown renders Samurai fenced code blocks with syntax colors",
          "[core][sakura][syntax][samurai]") {
    SakuraTest::MonoFontWindow window;
    auto ctx = SakuraTest::MakeContext();
    ctx.render = &window;
    ctx.palette = SakuraTest::DistinctPalette();

    Sakura::TextMarkdown markdown;
    SakuraTest::Host host(markdown);
    markdown.update({
        .id = "samurai-markdown",
        .value = "```samurai\n(kernel k (workgroup 64 1 1))\n```",
        .fontSize = 15.0f,
    });
    host.place(ctx, {0.0f, 0.0f, 400.0f, 160.0f});

    bool foundKeyword = false;
    bool foundNumber = false;
    for (const auto* label : SakuraTest::Find<Sakura::Label>(markdown)) {
        for (const auto& instance : label->config().instances) {
            if (!instance.visible) {
                continue;
            }
            if (instance.str == "kernel") {
                foundKeyword = true;
                CHECK(instance.color == ctx.color("editor_keyword"));
            }
            if (instance.str == "64") {
                foundNumber = true;
                CHECK(instance.color == ctx.color("editor_constant"));
            }
        }
    }
    CHECK(foundKeyword);
    CHECK(foundNumber);
}

TEST_CASE("CodeEditor in Samurai mode preserves indentation on Enter and leaves brackets and quotes unpaired",
          "[core][sakura][syntax][samurai]") {
    SakuraTest::MonoFontWindow window;
    auto ctx = SakuraTest::MakeContext();
    ctx.render = &window;
    ctx.palette = SakuraTest::DistinctPalette();

    Sakura::CodeEditor editor;
    SakuraTest::Host host(editor);
    std::string value = "(kernel k\n  (barrier))";
    const auto sync = [&] {
        editor.update({
            .id = "samurai-editing",
            .value = value,
            .language = Sakura::CodeEditor::Language::Samurai,
            .onChange = [&](std::string next) { value = std::move(next); },
        });
        host.place(ctx, {0.0f, 0.0f, 400.0f, 160.0f});
    };
    sync();

    const auto grids = SakuraTest::Find<Sakura::TextGrid>(editor);
    REQUIRE(grids.size() == 1);
    grids[0]->focus();
    grids[0]->setCursor({1, 11});
    CHECK(SakuraTest::Tap(host, KeyCode::Enter));
    CHECK(value == "(kernel k\n  (barrier)\n  )");

    sync();
    grids[0]->setCursor({2, 2});
    SakuraTest::Type(host, "[{\"'");
    CHECK(value == "(kernel k\n  (barrier)\n  [{\"')");
}

TEST_CASE("Switching languages keeps each compiled query usable", "[core][sakura][syntax]") {
    Highlighter highlighter;
    const std::vector<std::string> python = {"def f():"};
    const std::vector<std::string> json = {"{\"a\": 1}"};
    const std::vector<std::string> samurai = {"(kernel k (workgroup 64 1 1))"};
    for (int i = 0; i < 2; ++i) {
        CHECK(highlighter.highlight(python, Highlighter::Language::Python)[0][0] == Highlighter::Keyword);
        CHECK(highlighter.highlight(json, Highlighter::Language::Json)[0][6] == Highlighter::Number);
        CHECK(highlighter.highlight(samurai, Highlighter::Language::Samurai)[0][1] == Highlighter::Keyword);
        TSNode root;
        CHECK_FALSE(highlighter.rootNode(samurai, 1, Highlighter::Language::Samurai, root));
    }
}
