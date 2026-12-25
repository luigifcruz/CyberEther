#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/core/signal_attributes/block.hh"
#include "jetstream/domains/dsp/dvbs2_receiver/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"

using namespace Jetstream;

namespace {

TensorMap Input(const std::string& block, const std::string& port) {
    TensorMap connection;
    connection["signal"].requested(block, port);
    return connection;
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture, "DVB-S2 receiver rejects invalid input configuration", "[modules][dvbs2_receiver][block]") {
    Blocks::OnesTensor source;
    source.dataType = "CF32";
    source.shape = {8, 1024};
    REQUIRE(flowgraph->blockCreate("src", source, {}) == Result::SUCCESS);
    Blocks::SignalAttributes metadata;
    metadata.sampleRate = 1.0e6f;
    TensorMap input;
    input["buffer"].requested("src", "buffer");
    REQUIRE(flowgraph->blockCreate("tag", metadata, input) == Result::SUCCESS);
    Blocks::Dvbs2Receiver config;
    config.sampleRate = 0; // Fallback must not override valid input metadata.
    REQUIRE(flowgraph->blockCreate("receiver", config, Input("tag", "buffer")) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Created);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(std::any_cast<U64>(viewBlock("receiver").outputs.at("stream").tensor.attribute("byteCount")) == 0);

    SECTION("a low sample rate rejects and a valid edit recreates the receiver") {
        REQUIRE(flowgraph->blockReconfigure("tag", {{"sampleRate", std::string("999999")}}) == Result::SUCCESS);
        REQUIRE(viewBlock("receiver").state == Block::State::Errored);
        REQUIRE(flowgraph->blockReconfigure("tag", {{"sampleRate", std::string("2000000")}}) == Result::SUCCESS);
        REQUIRE(viewBlock("receiver").state == Block::State::Created);
    }
    SECTION("9/10 is not a valid short frame") {
        const Parser::Map change{{"modcod", std::string("QPSK 9/10")}, {"frameSize", std::string("Short")}};
        REQUIRE(flowgraph->blockReconfigure("receiver", change) == Result::ERROR);
        REQUIRE(viewBlock("receiver").state == Block::State::Created);
    }
    SECTION("a three-dimensional IQ tensor is not accepted") {
        Blocks::OnesTensor rankThree;
        rankThree.dataType = "CF32";
        rankThree.shape = {2, 2, 32};
        REQUIRE(flowgraph->blockCreate("badSource", rankThree, {}) == Result::SUCCESS);
        config.sampleRate = 1e6f;
        flowgraph->blockCreate("badReceiver", config, Input("badSource", "buffer"));
        REQUIRE(viewBlock("badReceiver").state == Block::State::Errored);
    }
}

TEST_CASE_METHOD(FlowgraphFixture, "DVB-S2 receiver replays finite IQ through independent instances and YAML", "[modules][dvbs2_receiver][block]") {
    const auto* root = std::getenv("JETSTREAM_TEST_DVBS2_CARRIER");
    if (!root) {
        SKIP("Set JETSTREAM_TEST_DVBS2_CARRIER to a four-frame QPSK 1/2 short pilot-on capture.");
    }
    const auto directory = std::filesystem::path(root);
    std::ifstream ledger(directory / "transmitted.ts", std::ios::binary);
    REQUIRE(ledger.good());
    const std::vector<U8> expected{std::istreambuf_iterator<char>(ledger), std::istreambuf_iterator<char>()};
    REQUIRE_FALSE(expected.empty());

    Blocks::FileReader reader;
    reader.filepath = (directory / "tx.cf32").string();
    reader.fileFormat = "raw";
    reader.batchSize = 4093;
    reader.loop = false;
    Blocks::Dvbs2Receiver config;
    config.frameSize = "Short";
    const auto connect = [&](const std::string& name, U64 batch) {
        reader.batchSize = batch;
        REQUIRE(flowgraph->blockCreate(name + "Input", reader, {}) == Result::SUCCESS);
        REQUIRE(flowgraph->blockCreate(name, config, Input(name + "Input", "signal")) == Result::SUCCESS);
        REQUIRE(viewBlock(name).state == Block::State::Created);
    };
    connect("receiver", 4093);
    connect("secondReceiver", 24001);
    std::vector<char> yaml;
    REQUIRE(flowgraph->exportToBlob(yaml) == Result::SUCCESS);
    for (const char* name : {"receiver", "secondReceiver", "receiverInput", "secondReceiverInput"}) {
        REQUIRE(flowgraph->blockDestroy(name, false) == Result::SUCCESS);
    }
    REQUIRE(flowgraph->importFromBlob(yaml) == Result::SUCCESS);
    const auto replay = [&](const char* name, U64 steps) {
        std::vector<U8> actual;
        const auto block = viewBlock(name);
        REQUIRE(block.state == Block::State::Created);
        const auto& stream = block.outputs.at("stream").tensor;
        const auto& cells = block.outputs.at("constellation").tensor;
        for (U64 i = 0; i < steps; ++i) {
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            if (std::any_cast<U64>(cells.attribute("packetCount")) != 0) {
                const auto count = std::any_cast<U64>(stream.attribute("byteCount"));
                REQUIRE(count <= stream.size());
                actual.insert(actual.end(), stream.data<U8>(), stream.data<U8>() + count);
            }
        }
        REQUIRE(actual == expected);
    };
    const auto samples = std::filesystem::file_size(directory / "tx.cf32") / sizeof(CF32);
    replay("receiver", (samples + 4092) / 4093);
    Parser::Map sourceConfig;
    REQUIRE(flowgraph->blockConfig("secondReceiverInput", sourceConfig) == Result::SUCCESS);
    REQUIRE(flowgraph->blockRecreate("secondReceiverInput", sourceConfig) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    const auto byteCount = [&] {
        return std::any_cast<U64>(viewBlock("secondReceiver").outputs.at("stream").tensor.attribute("byteCount"));
    };
    REQUIRE(byteCount() > 0);
    REQUIRE(flowgraph->blockRecreate("secondReceiverInput", sourceConfig) == Result::SUCCESS);
    REQUIRE(byteCount() == 0);
    replay("secondReceiver", (samples + 24000) / 24001);
}

TEST_CASE_METHOD(FlowgraphFixture, "DVB-S2 native replay matches the clean IQ grid", "[modules][dvbs2_receiver][grid]") {
    const auto* root = std::getenv("JETSTREAM_TEST_DVBS2_GRID");
    if (!root) {
        SKIP("Set JETSTREAM_TEST_DVBS2_GRID to a shaped clean IQ grid.");
    }
    constexpr std::array<const char*, 28> kModes{
        "QPSK 1/4", "QPSK 1/3", "QPSK 2/5", "QPSK 1/2", "QPSK 3/5", "QPSK 2/3",
        "QPSK 3/4", "QPSK 4/5", "QPSK 5/6", "QPSK 8/9", "QPSK 9/10",
        "8PSK 3/5", "8PSK 2/3", "8PSK 3/4", "8PSK 5/6", "8PSK 8/9", "8PSK 9/10",
        "16APSK 2/3", "16APSK 3/4", "16APSK 4/5", "16APSK 5/6", "16APSK 8/9", "16APSK 9/10",
        "32APSK 3/4", "32APSK 4/5", "32APSK 5/6", "32APSK 8/9", "32APSK 9/10",
    };
    const auto* filter = std::getenv("JETSTREAM_TEST_DVBS2_ROLLOFF");
    const auto* only = std::getenv("JETSTREAM_TEST_DVBS2_ONLY");
    const auto* measurement = std::getenv("JETSTREAM_TEST_DVBS2_MEASURE");
    const auto* symbolRate = std::getenv("JETSTREAM_TEST_DVBS2_SYMBOL_RATE");
    const auto* ldpcLimit = std::getenv("JETSTREAM_TEST_DVBS2_LDPC_LIMIT");
    const auto directory = std::filesystem::path(root);
    std::ifstream manifest(directory / "cases.csv");
    REQUIRE(manifest.good());
    U64 cases = 0;
    constexpr U64 kChunk = 8192;
    for (std::string row; std::getline(manifest, row);) {
        std::istringstream record(row);
        std::array<std::string, 7> column;
        for (auto& field : column) {
            REQUIRE(std::getline(record, field, ','));
        }
        const auto& [name, mode, size, pilots, rolloff, sampleRate, ledger] = column;
        if ((filter && rolloff != filter) || (only && name != only)) {
            continue;
        }
        ++cases;
        CAPTURE(name);
        Blocks::FileReader reader;
        reader.filepath = (directory / (name + ".cf32")).string();
        reader.fileFormat = "raw";
        reader.batchSize = kChunk;
        reader.loop = false;
        REQUIRE(flowgraph->blockCreate("input", reader, {}) == Result::SUCCESS);
        Blocks::Dvbs2Receiver receiver;
        receiver.sampleRate = std::stof(sampleRate);
        if (symbolRate) {
            receiver.symbolRate = std::stof(symbolRate);
        }
        receiver.modcod = kModes.at(std::stoul(mode) - 1);
        receiver.frameSize = size == "short" ? "Short" : "Normal";
        receiver.pilots = pilots == "on";
        receiver.goldCode = receiver.pilots ? 0 : 17;
        receiver.rolloff = rolloff;
        if (ldpcLimit) {
            receiver.maxIterations = std::stoul(ldpcLimit);
        }
        REQUIRE(flowgraph->blockCreate("receiver", receiver, Input("input", "signal")) == Result::SUCCESS);
        const auto block = viewBlock("receiver");
        REQUIRE(block.state == Block::State::Created);
        const auto& stream = block.outputs.at("stream").tensor;
        const auto& cells = block.outputs.at("constellation").tensor;
        const U64 samples = std::filesystem::file_size(reader.filepath) / sizeof(CF32);
        std::vector<U8> actual;
        U64 frames = 0;
        for (U64 remaining = samples; remaining != 0; remaining -= std::min(kChunk, remaining)) {
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            const auto count = std::any_cast<U64>(cells.attribute("packetCount"));
            if (count != 0) {
                frames += count;
                const auto bytes = std::any_cast<U64>(stream.attribute("byteCount"));
                REQUIRE(bytes <= stream.size());
                actual.insert(actual.end(), stream.data<U8>(), stream.data<U8>() + bytes);
            }
        }
        std::ifstream truth(ledger, std::ios::binary);
        REQUIRE(truth.good());
        const std::vector<U8> expected{std::istreambuf_iterator<char>(truth), std::istreambuf_iterator<char>()};
        if (measurement) {
            const auto output = std::filesystem::path(measurement) / (name + ".native.ts");
            std::ofstream streamFile(output, std::ios::binary);
            REQUIRE(streamFile.write(reinterpret_cast<const char*>(actual.data()), actual.size()));
        } else {
            CHECK(frames == 4);
            CHECK(actual.size() == expected.size());
            CHECK(std::ranges::equal(actual, expected));
        }
        REQUIRE(flowgraph->blockDestroy("receiver", false) == Result::SUCCESS);
        REQUIRE(flowgraph->blockDestroy("input", false) == Result::SUCCESS);
    }
    if (only || !measurement) {
        REQUIRE(cases == (only ? 1 : filter ? 208 : 624));
    } else {
        REQUIRE(cases != 0);
    }
}
