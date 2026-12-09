#include <catch2/catch_test_macros.hpp>

#include <any>
#include <chrono>
#include <filesystem>
#include <limits>

#include "jetstream/platform.hh"
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "jetstream/block_interface.hh"
#include "jetstream/domains/io/file_reader/block.hh"

#include "flowgraph_fixture.hh"

using namespace Jetstream;

namespace {

std::filesystem::path TestFilePath(const std::string& suffix) {
    auto path = std::filesystem::temp_directory_path() /
                Platform::PathFromUtf8("jst_test_file_reader_block_" + suffix + ".raw");
    return path;
}

void Cleanup(const std::filesystem::path& path) {
    if (std::filesystem::exists(path)) {
        std::filesystem::remove(path);
    }
}

std::string MetricString(const Flowgraph& flowgraph,
                         const std::string& block,
                         const std::string& key) {
    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph.view().metrics(block, metrics) == Result::SUCCESS);

    for (const auto& metric : metrics) {
        if (metric.name == key) {
            return std::any_cast<std::string>(metric.value);
        }
    }

    FAIL("Missing metric: " << key);
    return {};
}

template<typename T>
void WriteRawFile(const std::filesystem::path& path, const std::vector<T>& data) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()),
               static_cast<std::streamsize>(data.size() * sizeof(T)));
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "FileReader block creates and exposes output contract",
                 "[modules][io][file_reader][block]") {
    const auto path = TestFilePath("create");
    Cleanup(path);

    {
        std::ofstream file(path, std::ios::binary);
        const std::vector<F32> data = {0.0f, 1.0f, 2.0f, 3.0f};
        file.write(reinterpret_cast<const char*>(data.data()),
                   static_cast<std::streamsize>(data.size() * sizeof(F32)));
    }

    Parser::Map config;
    config["filepath"] = Platform::PathToUtf8(path);
    config["dataType"] = std::string("F32");
    config["batchSize"] = std::string("4");

    REQUIRE(flowgraph->blockCreate("reader", "file_reader", config, {}) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("reader").state == Block::State::Created);

    const Tensor out = viewBlock("reader").outputs.at("signal").tensor;
    REQUIRE(out.dtype() == DataType::F32);
    REQUIRE(out.rank() == 1);
    REQUIRE(out.shape(0) == 4);

    REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);

    Cleanup(path);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "FileReader block auto format reads a file without an extension as raw",
                 "[modules][io][file_reader][block]") {
    const auto path = std::filesystem::temp_directory_path() /
                      Platform::PathFromUtf8("jst_test_file_reader_block_no_extension");
    Cleanup(path);
    WriteRawFile(path, std::vector<F32>{0.0f, 1.0f, 2.0f, 3.0f});

    Parser::Map config;
    config["filepath"] = Platform::PathToUtf8(path);
    config["dataType"] = std::string("F32");
    config["batchSize"] = std::string("4");

    REQUIRE(flowgraph->blockCreate("reader", "file_reader", config, {}) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("reader").state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    Tensor out = viewBlock("reader").outputs.at("signal").tensor;
    REQUIRE(out.dtype() == DataType::F32);
    REQUIRE(out.shape(0) == 4);
    for (U64 i = 0; i < 4; ++i) {
        REQUIRE(out.at<F32>(i) == static_cast<F32>(i));
    }

    REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);
    Cleanup(path);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "FileReader block throughput metric updates after a read",
                 "[modules][io][file_reader][block][metrics]") {
    const auto path = TestFilePath("throughput");
    Cleanup(path);

    std::vector<U8> data(8 * 1024 * 1024);
    for (U64 i = 0; i < data.size(); ++i) {
        data[i] = static_cast<U8>(i & 0xFF);
    }
    WriteRawFile(path, data);

    Parser::Map config;
    config["filepath"] = Platform::PathToUtf8(path);
    config["dataType"] = std::string("U8");
    config["batchSize"] = std::to_string(data.size());
    config["loop"] = std::string("false");

    REQUIRE(flowgraph->blockCreate("reader", "file_reader", config, {}) ==
            Result::SUCCESS);

    REQUIRE(MetricString(*flowgraph, "reader", "throughput") == "0.0 MB/s");

    std::this_thread::sleep_for(std::chrono::milliseconds(120));

    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    const auto metric = MetricString(*flowgraph, "reader", "throughput");
    INFO("throughput=" << metric);
    REQUIRE(metric != "N/A");
    REQUIRE(metric != "0.0 MB/s");

    REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);

    Cleanup(path);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "FileReader block recovers after selecting a path",
                 "[modules][io][file_reader][block][reconfigure]") {
    const auto path = TestFilePath("select");
    Cleanup(path);
    WriteRawFile(path, std::vector<F32>{0.0f, 1.0f, 2.0f, 3.0f});

    REQUIRE(flowgraph->blockCreate("reader", "file_reader", {}, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("reader").state == Block::State::Incomplete);
    REQUIRE(viewBlock("reader").diagnostic.find("[MODULE_FILE_READER]") != std::string::npos);

    TensorMap consumerInputs;
    consumerInputs["buffer"].requested("reader", "signal");
    REQUIRE(flowgraph->blockCreate("consumer", TestFlowgraph::kSyntheticPassType,
                                   {}, consumerInputs) == Result::SUCCESS);
    REQUIRE(viewBlock("consumer").state == Block::State::Incomplete);

    Parser::Map selection;
    selection["filepath"] = Platform::PathToUtf8(path);
    selection["dataType"] = std::string("F32");
    selection["batchSize"] = std::string("4");

    REQUIRE(flowgraph->blockReconfigure("reader", selection) == Result::SUCCESS);
    REQUIRE(viewBlock("reader").state == Block::State::Created);
    REQUIRE(viewBlock("reader").outputs.at("signal").tensor.shape(0) == 4);
    const auto consumer = viewBlock("consumer");
    REQUIRE(consumer.state == Block::State::Created);
    REQUIRE(consumer.inputs.at("buffer").resolved());
    REQUIRE(consumer.inputs.at("buffer").external.has_value());
    REQUIRE(consumer.inputs.at("buffer").external->block == "reader");
    REQUIRE(consumer.inputs.at("buffer").external->port == "signal");

    REQUIRE(flowgraph->blockDestroy("consumer", false) == Result::SUCCESS);
    REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);
    Cleanup(path);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "FileReader block reconfigure updates without recreate for loop",
                 "[modules][io][file_reader][block][reconfigure]") {
    const auto path = TestFilePath("reconfigure");
    Cleanup(path);

    {
        std::ofstream file(path, std::ios::binary);
        const std::vector<F32> data = {0.0f, 1.0f, 2.0f, 3.0f};
        file.write(reinterpret_cast<const char*>(data.data()),
                   static_cast<std::streamsize>(data.size() * sizeof(F32)));
    }

    Parser::Map config;
    config["filepath"] = Platform::PathToUtf8(path);
    config["dataType"] = std::string("F32");
    config["batchSize"] = std::string("4");
    config["loop"] = std::string("true");
    REQUIRE(flowgraph->blockCreate("reader", "file_reader", config, {}) ==
            Result::SUCCESS);

    Parser::Map loopOnly;
    loopOnly["loop"] = std::string("false");
    REQUIRE(flowgraph->blockReconfigure("reader", loopOnly) == Result::SUCCESS);
    REQUIRE(viewBlock("reader").state == Block::State::Created);

    Parser::Map resize;
    resize["filepath"] = Platform::PathToUtf8(path);
    resize["dataType"] = std::string("F32");
    resize["batchSize"] = std::string("2");
    resize["loop"] = std::string("false");
    REQUIRE(flowgraph->blockReconfigure("reader", resize) == Result::SUCCESS);
    REQUIRE(viewBlock("reader").state == Block::State::Created);

    const Tensor out = viewBlock("reader").outputs.at("signal").tensor;
    REQUIRE(out.shape(0) == 2);

    Parser::Map invalidResize;
    invalidResize["batchSize"] =
        std::to_string(std::numeric_limits<U64>::max());
    REQUIRE(flowgraph->blockReconfigure("reader", invalidResize) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("reader").state == Block::State::Errored);
    REQUIRE(viewBlock("reader").outputs.empty());

    Parser::Map saved;
    REQUIRE(flowgraph->blockConfig("reader", saved) == Result::SUCCESS);
    Blocks::FileReader savedConfig;
    REQUIRE(savedConfig.deserialize(saved) == Result::SUCCESS);
    REQUIRE(savedConfig.batchSize == std::numeric_limits<U64>::max());

    Parser::Map recovery;
    recovery["batchSize"] = U64{2};
    REQUIRE(flowgraph->blockReconfigure("reader", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("reader").state == Block::State::Created);
    REQUIRE(viewBlock("reader").outputs.at("signal").tensor.shape(0) == 2);

    REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);

    Cleanup(path);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "FileReader block invalid batch size enters error state",
                 "[modules][io][file_reader][block][validation]") {
    Parser::Map config;
    config["batchSize"] = std::string("0");

    REQUIRE(flowgraph->blockCreate("reader_invalid", "file_reader", config,
                                   {}) == Result::SUCCESS);
    REQUIRE(viewBlock("reader_invalid").state ==
            Block::State::Errored);
    REQUIRE(viewBlock("reader_invalid").outputs.empty());
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "FileReader block exposes playback config and seeks with bounds in place",
                 "[modules][io][file_reader][block][playback]") {
    const auto path = TestFilePath("playback");
    Cleanup(path);
    WriteRawFile(path, std::vector<F32>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});

    Parser::Map config;
    config["filepath"] = Platform::PathToUtf8(path);
    config["dataType"] = std::string("F32");
    config["batchSize"] = std::string("2");
    config["playing"] = false;
    config["loop"] = true;

    REQUIRE(flowgraph->blockCreate("reader", "file_reader", config, {}) == Result::SUCCESS);
    const auto data = viewBlock("reader");
    REQUIRE(data.state == Block::State::Created);

    bool hasPlaybackConfig = false;
    for (const auto& entry : data.interfaceConfigs) {
        if (entry.name == "playback") {
            REQUIRE(entry.format == Parser::Map{{"type", std::string("playback")}});
            hasPlaybackConfig = true;
        }
    }
    REQUIRE(hasPlaybackConfig);

    bool hasPlaybackStateMetric = false;
    for (const auto& metric : data.metrics) {
        if (metric.name == "playbackState") {
            REQUIRE(metric.format == Parser::Map{
                {"type", std::string("playback-state")},
                {"visibility", std::string("internal")},
            });
            hasPlaybackStateMetric = true;
            const auto& state = std::any_cast<const Parser::Map&>(metric.value);
            REQUIRE(Parser::Get<bool>(state, "loaded", false));
            REQUIRE_FALSE(Parser::Get<bool>(state, "streaming", true));
            REQUIRE(Parser::Get<U64>(state, "fileSize", 0) == 8 * sizeof(F32));
        }
    }
    REQUIRE(hasPlaybackStateMetric);

    REQUIRE(flowgraph->blockInvoke("reader", "seek", {{"position", 0.5f}}) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    Tensor out = viewBlock("reader").outputs.at("signal").tensor;
    REQUIRE(out.at<F32>(0) == 4.0f);
    REQUIRE(out.at<F32>(1) == 5.0f);

    REQUIRE(flowgraph->blockInvoke("reader", "seek", {{"position", 1.5f}}) == Result::ERROR);
    REQUIRE(flowgraph->blockInvoke("reader", "seek", {}) == Result::ERROR);

    Parser::Map boundsPatch;
    boundsPatch["startPosition"] = 0.25f;
    boundsPatch["endPosition"] = 0.5f;
    boundsPatch["playing"] = true;
    REQUIRE(flowgraph->blockReconfigure("reader", boundsPatch) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    out = viewBlock("reader").outputs.at("signal").tensor;
    REQUIRE(out.at<F32>(0) == 2.0f);
    REQUIRE(out.at<F32>(1) == 3.0f);

    REQUIRE(flowgraph->blockInvoke("reader", "seek", {{"position", 0.25f}}) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    out = viewBlock("reader").outputs.at("signal").tensor;
    REQUIRE(out.at<F32>(0) == 2.0f);
    REQUIRE(out.at<F32>(1) == 3.0f);

    REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);
    Cleanup(path);
}
