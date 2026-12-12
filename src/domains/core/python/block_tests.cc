#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <any>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

#include "jetstream/block_interface.hh"
#include "jetstream/detail/block_impl.hh"
#include "jetstream/domains/core/python/block.hh"
#include "jetstream/domains/dsp/fft/block.hh"
#include "jetstream/flowgraph_environment.hh"
#include "jetstream/logger.hh"
#include "jetstream/platform.hh"
#include "jetstream/runtime_context.hh"
#include "flowgraph_fixture.hh"

using namespace Jetstream;

namespace {

std::vector<Parser::Map> Templates(const Flowgraph::View::BlockData& block) {
    const auto field = std::ranges::find(block.interfaceConfigs, "code", &Flowgraph::View::InterfaceEntry::name);
    REQUIRE(field != block.interfaceConfigs.end());
    return Parser::Get<std::vector<Parser::Map>>(field->format, "templates");
}

bool OptionalPythonRuntimeUnavailableForBlock() {
    const auto& error = JST_LOG_LAST_ERROR();
    return error.find("Can't load Python library") != std::string::npos ||
           error.find("Can't initialize Python runtime helpers") != std::string::npos ||
           error.find("Can't load Python symbol") != std::string::npos ||
           error.find("Auto could not find a valid Python runtime") != std::string::npos ||
           error.find("No libpython was found") != std::string::npos ||
           error.find("No loadable libpython was found") != std::string::npos;
}

class PythonSourceFiles {
 public:
    PythonSourceFiles() {
        static std::atomic<U64> sequence{0};
        const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
        root = std::filesystem::temp_directory_path() /
               ("jetstream-python-source-" + std::to_string(timestamp) + "-" +
                std::to_string(sequence.fetch_add(1)));
        if (!std::filesystem::create_directory(root)) {
            throw std::runtime_error("Can't create Python source test directory");
        }
    }

    ~PythonSourceFiles() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }

    void write(const std::string& name, const std::string& contents) const {
        std::ofstream stream(root / Platform::PathFromUtf8(name), std::ios::binary);
        stream << contents;
        REQUIRE(stream.good());
    }

    std::string path(const std::string& name) const {
        return Platform::PathToUtf8(root / Platform::PathFromUtf8(name));
    }

    std::string events() const {
        std::ifstream stream(root / "events.txt");
        return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    }

    std::string script(const std::string& label, const U64 value) const {
        std::ostringstream literal;
        literal << std::quoted(path("events.txt"));
        return "def record(event):\n"
               "    with open(" + literal.str() + ", 'a') as log:\n"
               "        log.write('" + label + "-' + event + '\\n')\n"
               "record('load')\n"
               "def compute(ctx):\n"
               "    record('compute')\n"
               "    ctx.outputs[0][...] = " + std::to_string(value) + "\n"
               "    print('" + label + " output')\n"
               "def cleanup():\n"
               "    record('cleanup')\n";
    }

 private:
    std::filesystem::path root;
};

struct PythonMetricsSourceTestConfig : Block::Config {
    JST_BLOCK_TYPE(python_metrics_source_test)
    JST_BLOCK_DOMAIN("test")
    JST_BLOCK_DESCRIPTION("Python Metrics Source Test",
                          "Exposes metrics for Python block tests.",
                          "A test-only block used by Python block metric coverage.")

    Result serialize(Parser::Map&) const override {
        return Result::SUCCESS;
    }

    Result deserialize(const Parser::Map&) override {
        return Result::SUCCESS;
    }

    std::size_t hash() const override {
        return 0;
    }
};

struct PythonMetricsSourceTestBlock : Block::Impl,
                                      DynamicConfig<PythonMetricsSourceTestConfig> {
    Result define() override {
        JST_CHECK(defineInterfaceMetric("answer",
                                        "Answer",
                                        "Public test metric.",
                                        {{"type", "label"}},
            []() -> std::any {
                return I64{42};
            }));
        JST_CHECK(defineInterfaceMetric("secret",
                                        "Secret",
                                        "Private test metric.",
                                        {{"type", "label"}, {"visibility", "internal"}},
            []() -> std::any {
                return std::string("hidden");
            }));
        JST_CHECK(defineInterfaceMetric("empty",
                                        "Empty",
                                        "Null test metric.",
                                        {{"type", "null"}, {"visibility", "internal"}},
            []() -> std::any {
                return {};
            }));
        JST_CHECK(defineInterfaceMetric("unsupported",
                                        "Unsupported",
                                        "Unsupported test metric.",
                                        {{"type", "diagnostic"}, {"visibility", "internal"}},
            []() -> std::any {
                return Runtime::Context::Diagnostic{};
            }));
        return Result::SUCCESS;
    }
};

JST_REGISTER_BLOCK_NO_MODULES(PythonMetricsSourceTestBlock);

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block exposes dynamic ports from counts",
                 "[modules][python][block]") {
    Blocks::Python config;
    config.inputCount = 2;
    config.outputCount = 3;

    REQUIRE(flowgraph->blockCreate("python_ports", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    const auto block = viewBlock("python_ports");
    REQUIRE(block.state == Block::State::Incomplete);
    REQUIRE(block.interfaceInputs.size() == 2);
    REQUIRE(block.interfaceOutputs.size() == 3);
    REQUIRE(block.interfaceConfigs.size() == 8);
    REQUIRE(block.interfaceInputs.at(0).name == "input0");
    REQUIRE(block.interfaceInputs.at(1).name == "input1");
    REQUIRE(block.interfaceOutputs.at(0).name == "output0");
    REQUIRE(block.interfaceOutputs.at(2).name == "output2");
    CHECK(Templates(block).empty());
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python templates run with the configured ports and sample axis",
                 "[modules][python][block][templates]") {
    Blocks::Python source;
    source.inputCount = 0;
    source.outputTensorSpecs = {{.shape = "[8, 2]", .axes = "[S, C]"}};
    source.code = R"PY(def compute(ctx):
    ctx.outputs[0][::2] = -2.0
    ctx.outputs[0][1::2] = 4.0
    ctx.output_attrs[0]["station"] = "demo")PY";
    REQUIRE(flowgraph->blockCreate("source", source, {}, DeviceType::CPU, RuntimeType::PYTHON) == Result::SUCCESS);
    if (viewBlock("source").state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SKIP("Optional Python runtime is unavailable.");
    }
    const auto generators = Templates(viewBlock("source"));
    REQUIRE(generators.size() == 1);
    REQUIRE(Parser::Get<std::string>(generators.front(), "label") == "Tone Generator");

    Blocks::Python config;
    config.outputTensorSpecs = source.outputTensorSpecs;
    TensorMap inputs;
    inputs["input0"].requested("source", "output0");
    REQUIRE(flowgraph->blockCreate("script", config, inputs, DeviceType::CPU, RuntimeType::PYTHON) == Result::SUCCESS);
    const auto templates = Templates(viewBlock("script"));
    REQUIRE(templates.size() == 6);
    const auto run = [&]<typename T>(const std::string& label, T first, T second) {
        CAPTURE(label);
        const auto entry = std::ranges::find_if(templates, [&](const auto& item) {
            return Parser::Get<std::string>(item, "label") == label;
        });
        REQUIRE(entry != templates.end());
        const auto code = Parser::Get<std::string>(*entry, "code");
        bool recreated = false;
        REQUIRE(flowgraph->blockReconfigure("script", {{"code", code}}, recreated) == Result::SUCCESS);
        CHECK_FALSE(recreated);
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
        const auto block = viewBlock("script");
        REQUIRE(block.state == Block::State::Created);
        REQUIRE(std::any_cast<Runtime::Context::Diagnostic>(block.metrics.front().value).healthy);
        const auto& output = block.outputs.at("output0").tensor;
        REQUIRE(output.dtype() == TypeToDataType<T>());
        CHECK(output.at<T>(0, 0) == first);
        CHECK(output.at<T>(1, 0) == second);
    };
    run("Gain", -4.0f, 8.0f);
    run("Magnitude", 2.0f, 4.0f);
    run("Moving Average", -2.0f, 1.0f);
    run("Tone Generator", 1.0f, -1.0f);
    run("Pass Attributes", -2.0f, 4.0f);
    const auto output = viewBlock("script").outputs.at("output0").tensor;
    CHECK(std::any_cast<std::string>(output.attribute("station")) == "demo");
    REQUIRE(flowgraph->environment().set("station", {{"gain", 3.0}}) == Result::SUCCESS);
    run("Environment", -6.0f, 12.0f);
    Parser::Map status;
    REQUIRE(flowgraph->environment().get("status", status) == Result::SUCCESS);
    CHECK(Parser::Get<F64>(status, "peak") == 12.0);

    const auto tone = Parser::Get<std::string>(generators.front(), "code");
    REQUIRE(flowgraph->blockReconfigure("source", {{"code", tone}}) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    const auto generated = viewBlock("source").outputs.at("output0").tensor;
    CHECK(generated.at<F32>(0, 0) == 1.0f);
    CHECK(generated.at<F32>(1, 0) == -1.0f);

    source.outputTensorSpecs.front().dtype = "I16";
    source.code = R"PY(def compute(ctx):
    ctx.outputs[0][::2] = -32768
    ctx.outputs[0][1::2] = -1)PY";
    Parser::Map integerSource;
    REQUIRE(source.serialize(integerSource) == Result::SUCCESS);
    REQUIRE(flowgraph->blockReconfigure("source", integerSource) == Result::SUCCESS);
    run("Magnitude", 32768.0f, 1.0f);

    Parser::Map integerOutput;
    REQUIRE(Parser::Serialize(integerOutput, "outputTensorSpecs", source.outputTensorSpecs) == Result::SUCCESS);
    REQUIRE(flowgraph->blockReconfigure("script", integerOutput) == Result::SUCCESS);
    REQUIRE(flowgraph->environment().set("station", {{"gain", 1.0}}) == Result::SUCCESS);
    run("Environment", I16{-32768}, I16{-1});
    REQUIRE(flowgraph->environment().get("status", status) == Result::SUCCESS);
    CHECK(Parser::Get<F64>(status, "peak") == 32768.0);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block swaps the code editor for a file picker by source",
                 "[modules][python][block][source]") {
    Blocks::Python config;
    std::string name;
    std::vector<std::string> expectedFields;

    SECTION("editor") {
        config.source = "editor";
        name = "python_source_editor";
        expectedFields = {"source", "code", "inputCount"};
    }
    SECTION("file without a path") {
        config.source = "file";
        name = "python_source_file_empty";
        expectedFields = {"source", "file", "console", "inputCount"};
    }
    SECTION("file") {
        config.source = "file";
        config.file = "compute.py";
        name = "python_source_file";
        expectedFields = {"source", "file", "console", "inputCount"};
    }

    REQUIRE(flowgraph->blockCreate(name, config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    const auto block = viewBlock(name);
    REQUIRE(block.interfaceConfigs.size() == expectedFields.size() + 3);
    for (U64 i = 0; i < expectedFields.size(); ++i) {
        CAPTURE(i);
        REQUIRE(block.interfaceConfigs.at(i).name == expectedFields[i]);
    }
    REQUIRE(std::any_cast<std::string>(block.config.at("source")) == config.source);
    REQUIRE(std::any_cast<std::string>(block.config.at("file")) == config.file);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block switches sources and cleans up the previous script",
                 "[modules][python][block][source]") {
    PythonSourceFiles files;
    const auto fileSource =
        "from pathlib import Path\n"
        "assert Path(__file__).name == 'compute script.py'\n" + files.script("file", 10);
    files.write("compute script.py", "\xEF\xBB\xBF" + fileSource);
    files.write("other.py", files.script("other", 20));

    Blocks::Python config;
    config.code = "assert '__file__' not in globals()\n" + files.script("editor", 1);
    config.inputCount = 0;
    config.outputCount = 1;
    REQUIRE(flowgraph->blockCreate("python_switch", config, {}, DeviceType::CPU,
                                   RuntimeType::PYTHON) == Result::SUCCESS);
    if (viewBlock("python_switch").state == Block::State::Errored &&
        OptionalPythonRuntimeUnavailableForBlock()) {
        SKIP("Optional Python runtime is unavailable.");
    }
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(viewBlock("python_switch").outputs.at("output0").tensor.at<F32>(0) == 1.0f);
    files.write("events.txt", "");

    // Editing the inactive source must not restart the current script.
    REQUIRE(flowgraph->blockReconfigure("python_switch", {{"file", files.path("compute script.py")}}) ==
            Result::SUCCESS);
    REQUIRE(files.events().empty());
    REQUIRE(flowgraph->blockReconfigure("python_switch", {{"source", "file"}}) == Result::SUCCESS);
    REQUIRE(files.events() == "editor-cleanup\nfile-load\n");
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(viewBlock("python_switch").outputs.at("output0").tensor.at<F32>(0) == 10.0f);
    REQUIRE(files.events() == "editor-cleanup\nfile-load\nfile-compute\n");

    const auto nextCode = "assert '__file__' not in globals()\n" + files.script("edited", 2);
    files.write("events.txt", "");
    REQUIRE(flowgraph->blockReconfigure("python_switch", {{"code", nextCode}}) == Result::SUCCESS);
    REQUIRE(files.events().empty());
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(files.events() == "file-compute\n");

    files.write("events.txt", "");
    REQUIRE(flowgraph->blockReconfigure("python_switch", {{"file", files.path("other.py")}}) ==
            Result::SUCCESS);
    REQUIRE(files.events() == "file-cleanup\nother-load\n");
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(viewBlock("python_switch").outputs.at("output0").tensor.at<F32>(0) == 20.0f);

    files.write("events.txt", "");
    REQUIRE(flowgraph->blockReconfigure("python_switch", {{"source", "editor"}}) == Result::SUCCESS);
    REQUIRE(files.events() == "other-cleanup\nedited-load\n");
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(viewBlock("python_switch").outputs.at("output0").tensor.at<F32>(0) == 2.0f);
    REQUIRE(files.events() == "other-cleanup\nedited-load\nedited-compute\n");
    REQUIRE(std::any_cast<std::string>(viewBlock("python_switch").config.at("file")) ==
            files.path("other.py"));

    // File contents are snapshotted until the block is explicitly reloaded.
    REQUIRE(flowgraph->blockReconfigure("python_switch", {{"source", "file"}}) == Result::SUCCESS);
    files.write("other.py", files.script("reloaded", 30));
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(viewBlock("python_switch").outputs.at("output0").tensor.at<F32>(0) == 20.0f);
    REQUIRE(flowgraph->blockRecreate("python_switch", viewBlock("python_switch").config) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    const auto block = viewBlock("python_switch");
    REQUIRE(block.outputs.at("output0").tensor.at<F32>(0) == 30.0f);
    const auto diagnostic = std::any_cast<Runtime::Context::Diagnostic>(block.metrics.front().value);
    REQUIRE(diagnostic.healthy);
    REQUIRE(std::any_of(diagnostic.console.begin(), diagnostic.console.end(), [](const auto& line) {
        return line.find("reloaded output") != std::string::npos;
    }));
    REQUIRE(flowgraph->blockDestroy("python_switch", false) == Result::SUCCESS);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python F64 plot metadata errors only the consuming plot block",
                 "[modules][python][block][visualization][metadata][regression]") {
    const std::string attribute = GENERATE("frequency", "sampleRate");
    const std::string plotType = GENERATE("lineplot", "waterfall", "waterfall_3d");
    CAPTURE(attribute, plotType);

    Blocks::Python config;
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{.shape = "[32]"}};
    config.code = "cycle = 0\n"
                  "def compute(ctx):\n"
                  "    global cycle\n"
                  "    cycle += 1\n"
                  "    ctx.outputs[0][...] = cycle\n"
                  "    ctx.output_attrs[0][\"" + attribute + "\"] = 2.0e6\n";
    REQUIRE(flowgraph->blockCreate("python_axis", config, {}, DeviceType::CPU,
                                   RuntimeType::PYTHON) == Result::SUCCESS);
    if (viewBlock("python_axis").state == Block::State::Errored &&
        OptionalPythonRuntimeUnavailableForBlock()) {
        SKIP("Optional Python runtime is unavailable.");
    }
    REQUIRE(viewBlock("python_axis").state == Block::State::Created);

    // The plot starts before Python publishes its first attributes, as in a
    // running observation. A sibling consumer must survive the plot's failure.
    TensorMap plotInputs;
    plotInputs["signal"].requested("python_axis", "output0");
    REQUIRE(flowgraph->blockCreate("plot", plotType, {}, plotInputs) == Result::SUCCESS);
    REQUIRE(viewBlock("plot").state == Block::State::Created);
    TensorMap sinkInputs;
    sinkInputs["buffer"].requested("python_axis", "output0");
    REQUIRE(flowgraph->blockCreate("sink", TestFlowgraph::kSyntheticPassType, {},
                                   sinkInputs) == Result::SUCCESS);

    for (U64 cycle = 1; cycle <= 3; ++cycle) {
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
        REQUIRE(flowgraph->present() == Result::SUCCESS);
        const auto plot = viewBlock("plot");
        REQUIRE(plot.state == Block::State::Errored);
        CHECK(plot.diagnostic.find(attribute) != std::string::npos);
        CHECK(plot.diagnostic.find("F32") != std::string::npos);
        CHECK(plot.diagnostic.find("F64") != std::string::npos);
        CHECK(plot.diagnostic.find("np.float32") != std::string::npos);
        REQUIRE(viewBlock("python_axis").state == Block::State::Created);
        const auto sink = viewBlock("sink");
        REQUIRE(sink.state == Block::State::Created);
        CHECK(sink.outputs.at("buffer").tensor.at<F32>(0) == static_cast<F32>(cycle));
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python sources normalize file encodings before metadata and execution",
                 "[modules][python][block][source][encoding]") {
    PythonSourceFiles files;
    std::string header;
    std::string encodedLabel;
    std::string expectedLabel = "caf\xC3\xA9";
    F32 expectedCodePoint = 233.0f;
    bool inlineSource = false;

    SECTION("Latin-1 cookie on the first line") {
        header = "# coding: latin-1\n";
        encodedLabel = "caf\xE9";
    }
    SECTION("Latin-1 cookie after a shebang") {
        header = "#!/usr/bin/env python\n# -*- coding: latin-1 -*-\n";
        encodedLabel = "caf\xE9";
    }
    SECTION("Windows-1252") {
        header = "# coding: cp1252\n";
        encodedLabel = "\x80";
        expectedLabel = "\xE2\x82\xAC";
        expectedCodePoint = 8364.0f;
    }
    SECTION("default UTF-8") {
        encodedLabel = expectedLabel;
    }
    SECTION("UTF-8 BOM and matching cookie") {
        header = "\xEF\xBB\xBF# coding: utf-8\n";
        encodedLabel = expectedLabel;
    }
    SECTION("inline Unicode ignores encoding cookies") {
        header = "# coding: latin-1\n";
        encodedLabel = expectedLabel;
        inlineSource = true;
    }

    const auto source = header +
        "# /// script\n# dependencies = []\n# description = '" + encodedLabel + "'\n# ///\n"
        "label = '" + encodedLabel + "'\n"
        "def compute(ctx):\n"
        "    ctx.outputs[0][...] = ord(label[-1])\n"
        "    print(label)\n";
    files.write("encoded.py", source);
    Blocks::Python config;
    config.source = inlineSource ? "editor" : "file";
    if (inlineSource) {
        config.code = source;
    }
    config.file = files.path("encoded.py");
    config.inputCount = 0;
    config.outputCount = 1;
    REQUIRE(flowgraph->blockCreate("python_encoding", config, {}, DeviceType::CPU,
                                   RuntimeType::PYTHON) == Result::SUCCESS);
    if (viewBlock("python_encoding").state == Block::State::Errored &&
        OptionalPythonRuntimeUnavailableForBlock()) {
        SKIP("Optional Python runtime is unavailable.");
    }
    REQUIRE(viewBlock("python_encoding").state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    const auto block = viewBlock("python_encoding");
    const auto diagnostic = std::any_cast<Runtime::Context::Diagnostic>(block.metrics.front().value);
    INFO(diagnostic.status);
    REQUIRE(diagnostic.healthy);
    REQUIRE(block.outputs.at("output0").tensor.at<F32>(0) == expectedCodePoint);
    REQUIRE(std::any_of(diagnostic.console.begin(), diagnostic.console.end(), [&](const auto& line) {
        return line.find(expectedLabel) != std::string::npos;
    }));
    REQUIRE(flowgraph->blockDestroy("python_encoding", false) == Result::SUCCESS);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python source switches stop the old script when the replacement is unavailable",
                 "[modules][python][block][source]") {
    PythonSourceFiles files;
    Blocks::Python config;
    config.code = files.script("old", 1);
    config.inputCount = 0;
    config.outputCount = 1;
    Parser::Map replacement{{"source", "file"}};
    Block::State expectedState = Block::State::Incomplete;
    bool sourceError = false;
    bool fileSyntaxError = false;
    bool nullSourceError = false;

    SECTION("no file selected") {}
    SECTION("missing file") {
        replacement["file"] = files.path("missing.py");
    }
    SECTION("directory instead of a file") {
        replacement["file"] = files.path("");
    }
    SECTION("file syntax error") {
        files.write("bad.py", "def compute(:\n");
        replacement["file"] = files.path("bad.py");
        expectedState = Block::State::Created;
        sourceError = true;
        fileSyntaxError = true;
    }
    SECTION("empty file") {
        files.write("bad.py", "");
        replacement["file"] = files.path("bad.py");
        expectedState = Block::State::Created;
        sourceError = true;
    }
    SECTION("unknown source encoding") {
        files.write("bad.py", "# coding: nonexistent-encoding\ndef compute(ctx):\n    pass\n");
        replacement["file"] = files.path("bad.py");
        expectedState = Block::State::Created;
        sourceError = true;
    }
    SECTION("UTF-8 BOM conflicts with the encoding cookie") {
        files.write("bad.py", "\xEF\xBB\xBF# coding: latin-1\ndef compute(ctx):\n    pass\n");
        replacement["file"] = files.path("bad.py");
        expectedState = Block::State::Created;
        sourceError = true;
    }
    SECTION("invalid default UTF-8") {
        files.write("bad.py", "def compute(ctx):\n    print('caf\xE9')\n");
        replacement["file"] = files.path("bad.py");
        expectedState = Block::State::Created;
        sourceError = true;
    }
    SECTION("embedded NUL in a Python file") {
        files.write("bad.py", files.script("prefix", 42) + '\0' +
                              "\nraise RuntimeError('must not be ignored')\n");
        replacement["file"] = files.path("bad.py");
        expectedState = Block::State::Created;
        sourceError = true;
        nullSourceError = true;
    }
    SECTION("invalid file dependency metadata") {
        files.write("bad.py", "# /// script\n# dependencies = 1\n# ///\n");
        replacement["file"] = files.path("bad.py");
        expectedState = Block::State::Errored;
    }
    SECTION("file to invalid inline source") {
        files.write("old.py", config.code);
        config.source = "file";
        config.file = files.path("old.py");
        config.code = "def compute(:\n";
        replacement = {{"source", "editor"}};
        expectedState = Block::State::Created;
        sourceError = true;
    }
    SECTION("file to empty inline source") {
        files.write("old.py", config.code);
        config.source = "file";
        config.file = files.path("old.py");
        config.code.clear();
        replacement = {{"source", "editor"}};
        expectedState = Block::State::Errored;
    }
    SECTION("file to inline source containing an embedded NUL") {
        files.write("old.py", config.code);
        config.source = "file";
        config.file = files.path("old.py");
        config.code = files.script("prefix", 42) + '\0' +
                      "\nraise RuntimeError('must not be ignored')\n";
        replacement = {{"source", "editor"}};
        expectedState = Block::State::Created;
        sourceError = true;
        nullSourceError = true;
    }

    REQUIRE(flowgraph->blockCreate("python_unavailable", config, {}, DeviceType::CPU,
                                   RuntimeType::PYTHON) == Result::SUCCESS);
    if (viewBlock("python_unavailable").state == Block::State::Errored &&
        OptionalPythonRuntimeUnavailableForBlock()) {
        SKIP("Optional Python runtime is unavailable.");
    }
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    files.write("events.txt", "");
    REQUIRE(flowgraph->blockReconfigure("python_unavailable", replacement) == Result::SUCCESS);
    REQUIRE(files.events() == "old-cleanup\n");
    auto block = viewBlock("python_unavailable");
    REQUIRE(block.state == expectedState);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(files.events() == "old-cleanup\n");
    if (sourceError) {
        block = viewBlock("python_unavailable");
        const auto diagnostic = std::any_cast<Runtime::Context::Diagnostic>(block.metrics.front().value);
        REQUIRE_FALSE(diagnostic.healthy);
        REQUIRE(diagnostic.status == "Source error.");
        REQUIRE_FALSE(diagnostic.console.empty());
        if (fileSyntaxError) {
            CHECK(diagnostic.line == 1);
            CHECK(diagnostic.column == 13);
            REQUIRE(std::any_of(diagnostic.console.begin(), diagnostic.console.end(), [](const auto& line) {
                return line.find("bad.py") != std::string::npos;
            }));
        }
        if (nullSourceError) {
            REQUIRE(std::any_of(diagnostic.console.begin(), diagnostic.console.end(), [](const auto& line) {
                return line.find("null bytes") != std::string::npos;
            }));
        }
    }

    REQUIRE(flowgraph->blockReconfigure("python_unavailable", {
        {"source", "editor"}, {"code", files.script("recovered", 7)},
    }) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(viewBlock("python_unavailable").outputs.at("output0").tensor.at<F32>(0) == 7.0f);
    const auto recovered = std::any_cast<Runtime::Context::Diagnostic>(viewBlock("python_unavailable").metrics.front().value);
    CHECK(recovered.healthy);
    CHECK_FALSE(recovered.line);
    CHECK_FALSE(recovered.column);
    REQUIRE(flowgraph->blockDestroy("python_unavailable", false) == Result::SUCCESS);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block rejects unsupported runtime and excessive port counts",
                 "[modules][python][block][validation]") {
    Blocks::Python config;
    RuntimeType runtime = RuntimeType::PYTHON;
    U64 expectedInputs = 1;
    U64 expectedOutputs = 1;
    std::string name;

    SECTION("native runtime") {
        runtime = RuntimeType::NATIVE;
        name = "python_native";
    }
    SECTION("too many inputs") {
        config.inputCount = 65;
        expectedInputs = 64;
        name = "python_inputs_limit";
    }
    SECTION("too many outputs") {
        config.outputCount = 65;
        expectedOutputs = 64;
        name = "python_outputs_limit";
    }

    REQUIRE(flowgraph->blockCreate(name, config, {}, DeviceType::CPU, runtime) ==
            Result::SUCCESS);

    const auto block = viewBlock(name);
    REQUIRE(block.state == Block::State::Errored);
    REQUIRE(block.interfaceInputs.size() == expectedInputs);
    REQUIRE(block.interfaceInputs.front().name == "input0");
    REQUIRE(block.interfaceInputs.back().name ==
            "input" + std::to_string(expectedInputs - 1));
    REQUIRE(block.interfaceOutputs.size() == expectedOutputs);
    REQUIRE(block.interfaceOutputs.front().name == "output0");
    REQUIRE(block.interfaceOutputs.back().name ==
            "output" + std::to_string(expectedOutputs - 1));
    REQUIRE(block.interfaceConfigs.size() == 5 + expectedOutputs);
    REQUIRE(block.interfaceConfigs.at(0).name == "source");
    REQUIRE(block.interfaceConfigs.at(1).name == "code");
    REQUIRE(block.interfaceConfigs.at(2).name == "inputCount");
    REQUIRE(block.interfaceConfigs.at(3).name == "outputCount");
    REQUIRE(block.interfaceConfigs.at(4).name == "throttled");
    REQUIRE(block.interfaceConfigs.back().name ==
            "outputTensor" + std::to_string(expectedOutputs - 1));
    REQUIRE(block.metrics.size() == 1);
    const auto diagnostic =
        std::any_cast<Runtime::Context::Diagnostic>(block.metrics.front().value);
    REQUIRE(diagnostic.console.empty());
    REQUIRE(block.outputs.empty());
    REQUIRE(JST_LOG_LAST_ERROR().find("[PYTHON]") != std::string::npos);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block can create and reconfigure a zero-port compute module",
                 "[modules][python][block]") {
    Blocks::Python config;
    config.code = "def compute(ctx):\n    pass\n";
    config.inputCount = 0;
    config.outputCount = 0;

    REQUIRE(flowgraph->blockCreate("python_zero", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_zero");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block create test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    REQUIRE(block.inputs.empty());
    REQUIRE(block.outputs.empty());

    Parser::Map nextConfig;
    nextConfig["code"] = std::string("def compute(ctx):\n    pass\n");
    nextConfig["inputCount"] = U64{0};
    nextConfig["outputCount"] = U64{0};

    REQUIRE(flowgraph->blockReconfigure("python_zero", nextConfig) == Result::SUCCESS);
    block = viewBlock("python_zero");
    REQUIRE(block.state == Block::State::Created);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block recreates the module when throttled changes",
                 "[modules][python][block]") {
    Blocks::Python config;
    config.code = "def compute(ctx):\n    ctx.outputs[0][...] = 1.0\n";
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{.shape = "[4]"}};

    REQUIRE(flowgraph->blockCreate("python_throttle", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_throttle");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block throttle test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    const auto previousTensorId = block.outputs.at("output0").tensor.id();

    Parser::Map nextConfig = block.config;
    nextConfig["throttled"] = true;

    REQUIRE(flowgraph->blockReconfigure("python_throttle", nextConfig) == Result::SUCCESS);

    block = viewBlock("python_throttle");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(std::any_cast<bool>(block.config.at("throttled")) == true);
    REQUIRE(block.outputs.at("output0").tensor.id() != previousTensorId);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block creates a configured output without inputs",
                 "[modules][python][block]") {
    Blocks::Python config;
    config.code = "def compute(ctx):\n    ctx.outputs[0][...] = 3.0\n";
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{.shape = "[4]"}};

    REQUIRE(flowgraph->blockCreate("python_source", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_source");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block source test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    REQUIRE(block.inputs.empty());
    REQUIRE(block.outputs.size() == 1);

    const Tensor& output = block.outputs.at("output0").tensor;
    REQUIRE(output.dtype() == DataType::F32);
    REQUIRE(output.shape() == Shape{4});

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    block = viewBlock("python_source");
    const Tensor& computed = block.outputs.at("output0").tensor;
    for (Index i = 0; i < computed.size(); ++i) {
        REQUIRE(std::abs(computed.at<F32>(i) - 3.0f) < 1e-5f);
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block publishes declared signal axes before downstream validation",
                 "[modules][python][block][attributes]") {
    Blocks::Python config;
    config.code = "def compute(ctx):\n    ctx.outputs[0][...] = 1.0\n";
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{
        .shape = "[2, 64]",
        .axes = "[C, S]",
    }};

    REQUIRE(flowgraph->blockCreate("python_axes", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_axes");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block signal axes test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);

    const Tensor& output = block.outputs.at("output0").tensor;
    REQUIRE(output.rank() == 2);
    REQUIRE(std::any_cast<Index>(output.attribute("sampleAxis")) == Index{1});
    REQUIRE(std::any_cast<Index>(output.attribute("channelAxis")) == Index{0});

    TensorMap inputs;
    inputs["signal"].requested("python_axes", "output0");
    REQUIRE(flowgraph->blockCreate("python_axes_fft", Blocks::Fft{}, inputs) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("python_axes_fft").state == Block::State::Created);
    REQUIRE(viewBlock("python_axes_fft").outputs.at("signal").tensor.shape() == Shape{2, 64});
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block reads and writes flowgraph environment",
                 "[modules][python][block]") {
    Parser::Map station;
    station["frequency"] = static_cast<F64>(100.5);
    REQUIRE(flowgraph->environment().set("station", station) == Result::SUCCESS);

    Blocks::Python config;
    config.code =
        "_n = 0\n"
        "\n"
        "def compute(ctx):\n"
        "    global _n\n"
        "    _n += 1\n"
        "    station = ctx.env.get(\"station\", {})\n"
        "    ctx.outputs[0][...] = station.get(\"frequency\", -1.0)\n"
        "    if _n == 1:\n"
        "        ctx.env[\"telemetry\"] = {\"count\": 9007199254740993, \"label\": \"ok\"}\n"
        "    else:\n"
        "        ctx.env[\"telemetry\"][\"count\"] = _n\n";
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{.shape = "[1]"}};

    REQUIRE(flowgraph->blockCreate("python_env", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_env");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block environment test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    block = viewBlock("python_env");
    const Tensor& output = block.outputs.at("output0").tensor;
    REQUIRE(std::abs(output.at<F32>(0) - 100.5f) < 1e-3f);

    Parser::Map telemetry;
    REQUIRE(flowgraph->environment().get("telemetry", telemetry) == Result::SUCCESS);
    REQUIRE(telemetry.contains("count"));
    REQUIRE(std::any_cast<I64>(telemetry.at("count")) == 9007199254740993LL);
    REQUIRE(telemetry.contains("label"));
    REQUIRE(std::any_cast<std::string>(telemetry.at("label")) == "ok");

    station["frequency"] = static_cast<F64>(200.25);
    REQUIRE(flowgraph->environment().set("station", station) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    block = viewBlock("python_env");
    const Tensor& updated = block.outputs.at("output0").tensor;
    REQUIRE(std::abs(updated.at<F32>(0) - 200.25f) < 1e-3f);

    REQUIRE(flowgraph->environment().get("telemetry", telemetry) == Result::SUCCESS);
    REQUIRE(std::any_cast<I64>(telemetry.at("count")) == 2);
    REQUIRE(std::any_cast<std::string>(telemetry.at("label")) == "ok");

    REQUIRE(flowgraph->environment().clear("station") == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    block = viewBlock("python_env");
    const Tensor& cleared = block.outputs.at("output0").tensor;
    REQUIRE(std::abs(cleared.at<F32>(0) - (-1.0f)) < 1e-3f);

    REQUIRE(flowgraph->environment().get("telemetry", telemetry) == Result::SUCCESS);
    REQUIRE(std::any_cast<I64>(telemetry.at("count")) == 3);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block round-trips complex environment values",
                 "[modules][python][block]") {
    Parser::Map carrier;
    carrier["iq"] = CF32{1.5f, -2.5f};
    carrier["reference"] = CF64{3.25, 4.75};
    carrier["taps"] = std::vector<CF32>{{1.0f, 1.0f}, {2.0f, -2.0f}};
    REQUIRE(flowgraph->environment().set("carrier", carrier) == Result::SUCCESS);

    Blocks::Python config;
    config.code =
        "def compute(ctx):\n"
        "    carrier = ctx.env.get(\"carrier\", {})\n"
        "    iq = carrier.get(\"iq\", 0j)\n"
        "    reference = carrier.get(\"reference\", 0j)\n"
        "    taps = carrier.get(\"taps\", ())\n"
        "    ctx.outputs[0][...] = abs(iq)\n"
        "    carrier[\"iq\"] = iq * 2\n"
        "    carrier[\"taps\"] = [tap * 2 for tap in taps]\n"
        "    ctx.env[\"mirror\"] = {\n"
        "        \"value\": complex(iq.real, -iq.imag),\n"
        "        \"reference_magnitude\": abs(reference),\n"
        "        \"spectrum\": [complex(0.0, 1.0), complex(2.0, 3.0)],\n"
        "    }\n";
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{.shape = "[1]"}};

    REQUIRE(flowgraph->blockCreate("python_complex", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_complex");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block complex environment test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    block = viewBlock("python_complex");
    const Tensor& output = block.outputs.at("output0").tensor;
    REQUIRE(std::abs(output.at<F32>(0) - std::abs(CF32{1.5f, -2.5f})) < 1e-4f);

    Parser::Map updated;
    REQUIRE(flowgraph->environment().get("carrier", updated) == Result::SUCCESS);
    const auto iq = std::any_cast<CF32>(updated.at("iq"));
    REQUIRE(std::abs(iq.real() - 3.0f) < 1e-5f);
    REQUIRE(std::abs(iq.imag() + 5.0f) < 1e-5f);
    const auto reference = std::any_cast<CF64>(updated.at("reference"));
    REQUIRE(std::abs(reference.real() - 3.25) < 1e-9);
    REQUIRE(std::abs(reference.imag() - 4.75) < 1e-9);
    const auto taps = std::any_cast<std::vector<CF32>>(updated.at("taps"));
    REQUIRE(taps.size() == 2);
    REQUIRE(std::abs(taps[0].real() - 2.0f) < 1e-5f);
    REQUIRE(std::abs(taps[0].imag() - 2.0f) < 1e-5f);
    REQUIRE(std::abs(taps[1].real() - 4.0f) < 1e-5f);
    REQUIRE(std::abs(taps[1].imag() + 4.0f) < 1e-5f);

    Parser::Map mirror;
    REQUIRE(flowgraph->environment().get("mirror", mirror) == Result::SUCCESS);
    const auto value = std::any_cast<CF64>(mirror.at("value"));
    REQUIRE(std::abs(value.real() - 1.5) < 1e-5);
    REQUIRE(std::abs(value.imag() - 2.5) < 1e-5);
    const auto magnitude = std::any_cast<F64>(mirror.at("reference_magnitude"));
    REQUIRE(std::abs(magnitude - std::abs(CF64{3.25, 4.75})) < 1e-9);
    const auto spectrum = std::any_cast<std::vector<CF64>>(mirror.at("spectrum"));
    REQUIRE(spectrum.size() == 2);
    REQUIRE(std::abs(spectrum[0].real()) < 1e-9);
    REQUIRE(std::abs(spectrum[0].imag() - 1.0) < 1e-9);
    REQUIRE(std::abs(spectrum[1].real() - 2.0) < 1e-9);
    REQUIRE(std::abs(spectrum[1].imag() - 3.0) < 1e-9);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block round-trips null environment values",
                 "[modules][python][block]") {
    Parser::Map station;
    station["label"] = std::string("otl");
    station["offset"] = std::any();
    REQUIRE(flowgraph->environment().set("station", station) == Result::SUCCESS);

    Blocks::Python config;
    config.code =
        "def compute(ctx):\n"
        "    station = ctx.env.get(\"station\", {})\n"
        "    ctx.outputs[0][...] = 1.0 if station.get(\"offset\") is None else 0.0\n"
        "    ctx.env[\"status\"] = {\n"
        "        \"value\": None,\n"
        "        \"items\": [None, 1.0],\n"
        "        \"nested\": {\"missing\": None},\n"
        "    }\n";
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{.shape = "[1]"}};

    REQUIRE(flowgraph->blockCreate("python_null", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_null");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block null environment test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    block = viewBlock("python_null");
    const Tensor& output = block.outputs.at("output0").tensor;
    REQUIRE(output.at<F32>(0) == 1.0f);

    Parser::Map status;
    REQUIRE(flowgraph->environment().get("status", status) == Result::SUCCESS);
    REQUIRE(!status.at("value").has_value());
    const auto& items = std::any_cast<const Parser::Sequence&>(status.at("items"));
    REQUIRE(items.size() == 2);
    REQUIRE(!items[0].has_value());
    REQUIRE(std::abs(std::any_cast<F64>(items[1]) - 1.0) < 1e-9);
    const auto& nested = std::any_cast<const Parser::Map&>(status.at("nested"));
    REQUIRE(!nested.at("missing").has_value());
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block stores numpy values with matching widths",
                 "[modules][python][block]") {
    Parser::Map seeded;
    seeded["level"] = F64{0.0};
    REQUIRE(flowgraph->environment().set("seeded", seeded) == Result::SUCCESS);

    Blocks::Python config;
    config.code =
        "_cycle = [0]\n"
        "\n"
        "def compute(ctx):\n"
        "    try:\n"
        "        import numpy as np\n"
        "    except Exception:\n"
        "        ctx.env[\"numpy_status\"] = {\"available\": False}\n"
        "        return\n"
        "    _cycle[0] += 1\n"
        "    if _cycle[0] == 1:\n"
        "        ctx.env[\"numpy_status\"] = {\"available\": True}\n"
        "        ctx.env[\"sensor\"] = {\n"
        "            \"gain\": np.float32(1.5),\n"
        "            \"count\": np.int16(-7),\n"
        "            \"index\": np.uint32(9),\n"
        "            \"big\": np.uint64(2**63 + 1),\n"
        "            \"flag\": np.bool_(True),\n"
        "            \"off\": np.array(False),\n"
        "            \"iq\": np.complex64(1 + 2j),\n"
        "            \"wide\": np.complex128(3 - 4j),\n"
        "            \"taps\": np.array([1 + 1j, 2 - 2j], dtype=np.complex64),\n"
        "            \"window\": np.array([0.25, 0.75], dtype=np.float32),\n"
        "        }\n"
        "        ctx.env[\"seeded\"][\"level\"] = np.float32(2.5)\n"
        "        return\n"
        "    if _cycle[0] == 2:\n"
        "        sensor = ctx.env.get(\"sensor\", {})\n"
        "        taps = sensor.get(\"taps\")\n"
        "        ctx.env[\"report\"] = {\n"
        "            \"gain_type\": type(sensor.get(\"gain\")).__name__,\n"
        "            \"count_type\": type(sensor.get(\"count\")).__name__,\n"
        "            \"iq_type\": type(sensor.get(\"iq\")).__name__,\n"
        "            \"taps_type\": type(taps).__name__,\n"
        "            \"taps_dtype\": str(getattr(taps, \"dtype\", \"\")),\n"
        "            \"taps_writable\": bool(getattr(taps, \"flags\", None) and taps.flags.writeable),\n"
        "            \"level_type\": type(ctx.env.get(\"seeded\", {}).get(\"level\")).__name__,\n"
        "        }\n"
        "        ctx.env[\"burst\"] = {\n"
        "            \"window\": np.arange(4, dtype=np.float32) * 0.5,\n"
        "            \"taps\": taps * 2,\n"
        "        }\n";
    config.inputCount = 0;
    config.outputCount = 0;

    REQUIRE(flowgraph->blockCreate("python_numpy", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_numpy");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block numpy test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    Parser::Map status;
    REQUIRE(flowgraph->environment().get("numpy_status", status) == Result::SUCCESS);
    if (!std::any_cast<bool>(status.at("available"))) {
        SUCCEED("Skipping Python block numpy test because NumPy is unavailable.");
        return;
    }

    Parser::Map sensor;
    REQUIRE(flowgraph->environment().get("sensor", sensor) == Result::SUCCESS);
    REQUIRE(std::abs(std::any_cast<F32>(sensor.at("gain")) - 1.5f) < 1e-6f);
    REQUIRE(std::any_cast<I16>(sensor.at("count")) == -7);
    REQUIRE(std::any_cast<U32>(sensor.at("index")) == 9);
    REQUIRE(std::any_cast<U64>(sensor.at("big")) == 9223372036854775809ULL);
    REQUIRE(std::any_cast<bool>(sensor.at("flag")) == true);
    REQUIRE(std::any_cast<bool>(sensor.at("off")) == false);

    const auto iq = std::any_cast<CF32>(sensor.at("iq"));
    REQUIRE(std::abs(iq.real() - 1.0f) < 1e-6f);
    REQUIRE(std::abs(iq.imag() - 2.0f) < 1e-6f);
    const auto wide = std::any_cast<CF64>(sensor.at("wide"));
    REQUIRE(std::abs(wide.real() - 3.0) < 1e-9);
    REQUIRE(std::abs(wide.imag() + 4.0) < 1e-9);

    const auto taps = std::any_cast<std::vector<CF32>>(sensor.at("taps"));
    REQUIRE(taps.size() == 2);
    REQUIRE(std::abs(taps[0].real() - 1.0f) < 1e-6f);
    REQUIRE(std::abs(taps[1].imag() + 2.0f) < 1e-6f);
    const auto window = std::any_cast<std::vector<F32>>(sensor.at("window"));
    REQUIRE(window.size() == 2);
    REQUIRE(std::abs(window[0] - 0.25f) < 1e-6f);
    REQUIRE(std::abs(window[1] - 0.75f) < 1e-6f);

    Parser::Map seededOut;
    REQUIRE(flowgraph->environment().get("seeded", seededOut) == Result::SUCCESS);
    REQUIRE(std::abs(std::any_cast<F64>(seededOut.at("level")) - 2.5) < 1e-9);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    Parser::Map report;
    REQUIRE(flowgraph->environment().get("report", report) == Result::SUCCESS);
    REQUIRE(std::any_cast<std::string>(report.at("gain_type")) == "float32");
    REQUIRE(std::any_cast<std::string>(report.at("count_type")) == "int16");
    REQUIRE(std::any_cast<std::string>(report.at("iq_type")) == "complex64");
    REQUIRE(std::any_cast<std::string>(report.at("taps_type")) == "ndarray");
    REQUIRE(std::any_cast<std::string>(report.at("taps_dtype")) == "complex64");
    REQUIRE_FALSE(std::any_cast<bool>(report.at("taps_writable")));
    REQUIRE(std::any_cast<std::string>(report.at("level_type")) == "float64");

    Parser::Map burst;
    REQUIRE(flowgraph->environment().get("burst", burst) == Result::SUCCESS);
    const auto burstWindow = std::any_cast<std::vector<F32>>(burst.at("window"));
    REQUIRE(burstWindow.size() == 4);
    REQUIRE(std::abs(burstWindow[3] - 1.5f) < 1e-6f);
    const auto burstTaps = std::any_cast<std::vector<CF32>>(burst.at("taps"));
    REQUIRE(burstTaps.size() == 2);
    REQUIRE(std::abs(burstTaps[0].real() - 2.0f) < 1e-6f);
    REQUIRE(std::abs(burstTaps[0].imag() - 2.0f) < 1e-6f);
    REQUIRE(std::abs(burstTaps[1].real() - 4.0f) < 1e-6f);
    REQUIRE(std::abs(burstTaps[1].imag() + 4.0f) < 1e-6f);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block subscribes to block metrics",
                 "[modules][python][block]") {
    PythonMetricsSourceTestConfig sourceConfig;
    REQUIRE(flowgraph->blockCreate("peer", sourceConfig, {}, DeviceType::CPU, RuntimeType::NATIVE) ==
            Result::SUCCESS);
    REQUIRE(flowgraph->blockCreate("discovered", sourceConfig, {}, DeviceType::CPU, RuntimeType::NATIVE) ==
            Result::SUCCESS);

    Blocks::Python config;
    config.code =
        "_n = 0\n"
        "\n"
        "def _assert_peer(ctx):\n"
        "    assert ctx.metrics[\"peer\"].get(\"answer\") == {\n"
        "        \"value\": 42,\n"
        "        \"format\": {\"type\": \"label\"},\n"
        "        \"label\": \"Answer\",\n"
        "        \"help\": \"Public test metric.\",\n"
        "    }\n"
        "    assert ctx.metrics[\"peer\"].get(\"secret\") == {\n"
        "        \"value\": \"hidden\",\n"
        "        \"format\": {\"type\": \"label\", \"visibility\": \"internal\"},\n"
        "        \"label\": \"Secret\",\n"
        "        \"help\": \"Private test metric.\",\n"
        "    }\n"
        "    assert ctx.metrics[\"peer\"].get(\"empty\") == {\n"
        "        \"value\": None,\n"
        "        \"format\": {\"type\": \"null\", \"visibility\": \"internal\"},\n"
        "        \"label\": \"Empty\",\n"
        "        \"help\": \"Null test metric.\",\n"
        "    }\n"
        "    assert \"unsupported\" not in ctx.metrics[\"peer\"]\n"
        "    assert ctx.metrics.get_value(\"peer\", \"answer\") == 42\n"
        "    assert ctx.metrics.get_value(\"peer\", \"empty\", \"fallback\") is None\n"
        "    assert ctx.metrics.get_value(\"peer\", \"missing\", \"fallback\") == \"fallback\"\n"
        "\n"
        "def compute(ctx):\n"
        "    global _n\n"
        "    if _n == 0:\n"
        "        assert ctx.metrics.get_value(\"peer\", \"answer\", -1) == -1\n"
        "        assert \"peer\" not in ctx.metrics\n"
        "        assert \"discovered\" not in ctx.metrics\n"
        "        assert ctx.metrics.get_value(\"ghost\", \"answer\", \"missing\") == \"missing\"\n"
        "    else:\n"
        "        _assert_peer(ctx)\n"
        "        assert \"peer\" in ctx.metrics\n"
        "        assert \"ghost\" in ctx.metrics\n"
        "        assert ctx.metrics[\"ghost\"] == {}\n"
        "        if _n == 1:\n"
        "            assert \"discovered\" not in ctx.metrics\n"
        "            ctx.metrics.subscribe_all()\n"
        "        else:\n"
        "            assert ctx.metrics.get_value(\"discovered\", \"answer\") == 42\n"
        "    _n += 1\n"
        "    ctx.outputs[0][...] = float(_n)\n";
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{.shape = "[1]"}};

    REQUIRE(flowgraph->blockCreate("python_metrics", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_metrics");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block metrics test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    block = viewBlock("python_metrics");
    const Tensor& output = block.outputs.at("output0").tensor;
    REQUIRE(std::abs(output.at<F32>(0) - 3.0f) < 1e-5f);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block exposes console output through module context metric",
                 "[modules][python][block]") {
    Blocks::Python config;
    config.code = "def compute(ctx):\n    print(\"hello from metric\")\n";
    config.inputCount = 0;
    config.outputCount = 0;

    REQUIRE(flowgraph->blockCreate("python_console", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    auto block = viewBlock("python_console");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block console test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(flowgraph->view().metrics("python_console", block.metrics) == Result::SUCCESS);

    bool sawMetric = false;
    bool sawPrint = false;
    for (const auto& metric : block.metrics) {
        if (Parser::Get<std::string>(metric.format, "type") != "python-diagnostic" || !metric.value.has_value()) {
            continue;
        }

        sawMetric = true;
        const auto diagnostic = std::any_cast<Runtime::Context::Diagnostic>(metric.value);
        for (const auto& line : diagnostic.console) {
            sawPrint = sawPrint || line.find("hello from metric") != std::string::npos;
        }
    }

    REQUIRE(sawMetric);
    REQUIRE(sawPrint);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Python block delegates malformed output tensor specs to its module",
                 "[modules][python][block][validation]") {
    Blocks::Python config;
    config.code = "def compute(ctx):\n    pass\n";
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{.shape = "[1x]"}};

    REQUIRE(flowgraph->blockCreate("python_bad_tensor_spec", config, {}, DeviceType::CPU, RuntimeType::PYTHON) ==
            Result::SUCCESS);

    const auto block = viewBlock("python_bad_tensor_spec");
    REQUIRE(block.state == Block::State::Errored);
    REQUIRE(block.outputs.empty());
    REQUIRE(block.diagnostic.find("[PYTHON]") != std::string::npos);
}

TEST_CASE_METHOD(FlowgraphFixture,
                  "Python block preserves provider validation errors for recovery",
                 "[modules][python][block][validation][reconfigure]") {
    Blocks::Python config;
    config.code = "def compute(ctx):\n    ctx.outputs[0][...] = 9.0\n";
    config.inputCount = 0;
    config.outputCount = 1;
    config.outputTensorSpecs = {{.shape = "[2]"}};

    REQUIRE(flowgraph->blockCreate("python_rollback", config, {},
                                   DeviceType::CPU, RuntimeType::PYTHON) == Result::SUCCESS);

    auto block = viewBlock("python_rollback");
    if (block.state == Block::State::Errored && OptionalPythonRuntimeUnavailableForBlock()) {
        SUCCEED("Skipping Python block rollback test because the local Python runtime is unavailable.");
        return;
    }

    REQUIRE(block.state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(block.outputs.contains("output0"));

    Blocks::Python rejected = config;
    rejected.outputTensorSpecs = {{.shape = "[2]", .device = "metal"}};
    Parser::Map rejectedConfig;
    REQUIRE(rejected.serialize(rejectedConfig) == Result::SUCCESS);
    REQUIRE(flowgraph->blockReconfigure("python_rollback", rejectedConfig) == Result::SUCCESS);

    block = viewBlock("python_rollback");
    REQUIRE(block.state == Block::State::Errored);
    REQUIRE(block.outputs.empty());
    REQUIRE(block.interfaceOutputs.size() == 1);

    Parser::Map saved;
    REQUIRE(flowgraph->blockConfig("python_rollback", saved) == Result::SUCCESS);
    Blocks::Python applied;
    REQUIRE(applied.deserialize(saved) == Result::SUCCESS);
    REQUIRE(applied.outputTensorSpecs == rejected.outputTensorSpecs);

    Parser::Map recovery;
    REQUIRE(config.serialize(recovery) == Result::SUCCESS);
    REQUIRE(flowgraph->blockReconfigure("python_rollback", recovery) == Result::SUCCESS);
    block = viewBlock("python_rollback");
    REQUIRE(block.state == Block::State::Created);

    Tensor output = block.outputs.at("output0").tensor;
    for (Index i = 0; i < output.size(); ++i) {
        output.at<F32>(i) = -1.0f;
    }
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    for (Index i = 0; i < output.size(); ++i) {
        REQUIRE(std::abs(output.at<F32>(i) - 9.0f) < 1e-5f);
    }
}
