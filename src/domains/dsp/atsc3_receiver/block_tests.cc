#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "atsc3_broadcast.hh"
#include "flowgraph_fixture.hh"
#include "iq_balance.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"
#include "jetstream/domains/core/signal_attributes/block.hh"
#include "jetstream/domains/core/signal_axes/block.hh"
#include "jetstream/domains/dsp/atsc3_receiver/block.hh"
#include "jetstream/domains/io/file_reader/block.hh"
#include "jetstream/platform.hh"
#include "jetstream/registry.hh"

using namespace Jetstream;

namespace {

constexpr U64 kBatch = 131072;
constexpr U64 kRecordingBuffers = 300;
constexpr U64 kTimingBuffers = 32;
constexpr U64 kReconfiguredBuffers = 80;
constexpr U64 kLayoutBuffers = 600;
constexpr U64 kConstellationCells = 4096;
constexpr U64 kKronServices = 7;
constexpr F32 kSampleRate = 6.912e6f;

std::vector<Registry::BlockTarget> ListUsableReceiverTargets() {
    auto targets = Registry::ListAvailableBlockTargets("atsc3_receiver");
    std::erase_if(targets, [](const auto& target) { return !TestSupport::SupportsIqBalance(target); });
    return targets;
}

bool HasConfig(const Flowgraph::View::BlockData& block, const std::string& name) {
    return std::any_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                       [&name](const auto& entry) { return entry.name == name; });
}

std::any MetricValue(const std::vector<Flowgraph::View::MetricEntry>& metrics, const std::string& name) {
    const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                     [&name](const auto& entry) { return entry.name == name; });
    REQUIRE(metric != metrics.end());
    return metric->value;
}

void AppendFrames(std::vector<CF32>& signal,
                  const std::array<U64, 3>& signaling,
                  const U64 guardInterval,
                  const U64 symbolCount,
                  const U64 frameCount) {
    constexpr U64 kFftSize = 8192;
    std::mt19937 generator(5);
    std::normal_distribution<F32> gaussian(0.0f, 0.5f);
    const auto bootstrap = Atsc3Broadcast::MakeBootstrap(signaling);
    for (U64 frame = 0; frame < frameCount; ++frame) {
        for (const auto& value : bootstrap) {
            signal.emplace_back(static_cast<F32>(value.real()), static_cast<F32>(value.imag()));
        }
        for (U64 symbol = 0; symbol < symbolCount; ++symbol) {
            std::vector<CF32> body(kFftSize);
            for (CF32& value : body) {
                value = {gaussian(generator), gaussian(generator)};
            }
            signal.insert(signal.end(), body.end() - static_cast<std::ptrdiff_t>(guardInterval), body.end());
            signal.insert(signal.end(), body.begin(), body.end());
        }
    }
}

void WriteSignal(const std::filesystem::path& path, const std::vector<CF32>& signal) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(signal.data()),
               static_cast<std::streamsize>(signal.size() * sizeof(CF32)));
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block searches without a signal on every target",
                 "[modules][dsp][atsc3_receiver][block]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {kBatch};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap tagInputs;
    tagInputs["buffer"].requested("src", "buffer");

    Blocks::SignalAttributes tagConfig;
    tagConfig.sampleRate = kSampleRate;
    REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

    const auto targets = Registry::ListAvailableBlockTargets("atsc3_receiver");
    REQUIRE(!targets.empty());
    for (const auto& target : targets) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            TensorMap inputs;
            inputs["signal"].requested("tag", "buffer");

            Blocks::Atsc3Receiver atsc3ReceiverConfig;
            REQUIRE(flowgraph->blockCreate("receiver", atsc3ReceiverConfig, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            if (!TestSupport::SupportsIqBalance(target)) {
                REQUIRE(viewBlock("receiver").state == Block::State::Errored);
                continue;
            }
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            const auto request = flowgraph->requestTiming();
            REQUIRE(flowgraph->compute() == Result::SUCCESS);

            const auto timing = flowgraph->view().timing();
            const auto hasLink = [&](const std::string& from, const std::string& to) {
                return std::ranges::any_of(timing.links, [&](const auto& link) {
                    const auto& producer = timing.nodes.at(link.from);
                    const auto& consumer = timing.nodes.at(link.to);
                    return producer.block == "receiver" && producer.module == from &&
                           consumer.block == "receiver" && consumer.module == to;
                });
            };
            REQUIRE(hasLink("atsc3_frame_sync", "duplicate_frame"));
            REQUIRE(hasLink("duplicate_frame", "iq_balance"));
            REQUIRE(hasLink("iq_balance", "ofdm_sync"));
            const auto isBalance = [](const auto& node) {
                return node.block == "receiver" && node.module == "iq_balance";
            };
            REQUIRE(std::ranges::count_if(timing.nodes, isBalance) == 1);
            REQUIRE(std::ranges::find_if(timing.nodes, isBalance)->device == GetDevicePrettyName(target.device));

            REQUIRE(viewBlock("receiver").outputs.at("constellation").tensor.shape() == Shape{kConstellationCells});

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            const std::vector<std::pair<std::string, Parser::Map>> formats{
                {"locked", {{"type", "label"}}},
                {"plpTable", {{"type", "table"}}},
                {"services", {{"type", "table"}}},
            };
            for (const auto& [name, format] : formats) {
                INFO(name);
                const auto metric = std::find_if(metrics.begin(), metrics.end(),
                                                 [name = name](const auto& entry) { return entry.name == name; });
                REQUIRE(metric != metrics.end());
                REQUIRE(metric->format == format);
            }
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Searching");
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block accepts batched SDR shapes and hardware-rounded sample rates on every target",
                 "[modules][dsp][atsc3_receiver][block]") {
    constexpr U64 kBatches = 8;
    constexpr U64 kSamplesPerBatch = 2048;
    constexpr F32 kHardwareSampleRate = 6911999.0f;

    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {kBatches, kSamplesPerBatch};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap axesInputs;
    axesInputs["buffer"].requested("src", "buffer");

    Blocks::SignalAxes axesConfig;
    axesConfig.axes = "[B, S]";
    REQUIRE(flowgraph->blockCreate("axes", axesConfig, axesInputs) == Result::SUCCESS);

    TensorMap tagInputs;
    tagInputs["buffer"].requested("axes", "buffer");

    Blocks::SignalAttributes tagConfig;
    tagConfig.sampleRate = kHardwareSampleRate;
    REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

    for (const auto& target : ListUsableReceiverTargets()) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            TensorMap inputs;
            inputs["signal"].requested("tag", "buffer");

            Blocks::Atsc3Receiver atsc3ReceiverConfig;
            REQUIRE(flowgraph->blockCreate("receiver", atsc3ReceiverConfig, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);
            REQUIRE(flowgraph->compute() == Result::SUCCESS);

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Searching");
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block follows the bootstrap when the frame length is unexpected",
                 "[modules][dsp][atsc3_receiver][block][layout]") {
    constexpr U64 kGuardInterval = 1536;
    constexpr U64 kSymbols = 51;
    constexpr U64 kFirstMode = 25;
    constexpr U64 kUnsupportedMode = 28;

    std::vector<CF32> signal(50000);
    AppendFrames(signal, {0, 2, kFirstMode}, kGuardInterval, kSymbols, 8);
    AppendFrames(signal, {0, 2, kUnsupportedMode}, kGuardInterval, kSymbols, 9);
    const auto path = std::filesystem::temp_directory_path() / "jst_test_atsc3_receiver_bootstrap.raw";
    WriteSignal(path, signal);

    for (const auto& target : ListUsableReceiverTargets()) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = Platform::PathToUtf8(path);
            readerConfig.fileFormat = "raw";
            readerConfig.dataType = "CF32";
            readerConfig.batchSize = kBatch;
            readerConfig.loop = false;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            TensorMap tagInputs;
            tagInputs["buffer"].requested("reader", "signal");

            Blocks::SignalAttributes tagConfig;
            tagConfig.sampleRate = kSampleRate;
            REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

            TensorMap inputs;
            inputs["signal"].requested("tag", "buffer");
            REQUIRE(flowgraph->blockCreate("receiver", Blocks::Atsc3Receiver{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);

            bool reportsMode = false;
            for (U64 buffer = 0; buffer < signal.size() / kBatch + 8; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
                REQUIRE(viewBlock("receiver").state == Block::State::Created);
                std::vector<Flowgraph::View::MetricEntry> metrics;
                REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
                reportsMode = reportsMode || std::any_cast<std::string>(MetricValue(metrics, "locked")) ==
                                                 "Unsupported: L1-Basic mode 4";
            }
            REQUIRE(flowgraph->notifyRecreates() == 2);
            REQUIRE(reportsMode);

            REQUIRE(flowgraph->blockDestroy("receiver", false) == Result::SUCCESS);
            REQUIRE(flowgraph->blockDestroy("tag", false) == Result::SUCCESS);
            REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);
        }
    }

    std::filesystem::remove(path);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block reports reserved bootstraps without payload lock",
                 "[modules][dsp][atsc3_receiver][block][layout]") {
    constexpr U64 kGuardInterval = 1024;
    constexpr U64 kSymbols = 51;
    constexpr U64 kReservedStructure = 160;

    std::vector<CF32> signal(50000);
    AppendFrames(signal, {0, 2, kReservedStructure}, kGuardInterval, kSymbols, 6);
    const auto path = std::filesystem::temp_directory_path() / "jst_test_atsc3_receiver_reserved.raw";
    WriteSignal(path, signal);

    for (const auto& target : ListUsableReceiverTargets()) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = Platform::PathToUtf8(path);
            readerConfig.fileFormat = "raw";
            readerConfig.dataType = "CF32";
            readerConfig.batchSize = kBatch;
            readerConfig.loop = false;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            TensorMap tagInputs;
            tagInputs["buffer"].requested("reader", "signal");

            Blocks::SignalAttributes tagConfig;
            tagConfig.sampleRate = kSampleRate;
            REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

            TensorMap inputs;
            inputs["signal"].requested("tag", "buffer");
            REQUIRE(flowgraph->blockCreate("receiver", Blocks::Atsc3Receiver{}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);

            for (U64 buffer = 0; buffer < signal.size() / kBatch + 8; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) ==
                    "Unsupported: reserved bootstrap structure");

            REQUIRE(flowgraph->blockDestroy("receiver", false) == Result::SUCCESS);
            REQUIRE(flowgraph->blockDestroy("tag", false) == Result::SUCCESS);
            REQUIRE(flowgraph->blockDestroy("reader", false) == Result::SUCCESS);
        }
    }

    std::filesystem::remove(path);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block recovers after an invalid pipe",
                 "[modules][dsp][atsc3_receiver][block][reconfigure]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {kBatch};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap tagInputs;
    tagInputs["buffer"].requested("src", "buffer");

    Blocks::SignalAttributes tagConfig;
    tagConfig.sampleRate = kSampleRate;
    REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("tag", "buffer");

    Blocks::Atsc3Receiver atsc3ReceiverConfig;
    REQUIRE(flowgraph->blockCreate("receiver", atsc3ReceiverConfig, inputs) == Result::SUCCESS);

    Parser::Map invalid;
    invalid["plp"] = std::string("64");
    REQUIRE(flowgraph->blockReconfigure("receiver", invalid) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Errored);

    Parser::Map recovery;
    recovery["plp"] = std::string("1");
    REQUIRE(flowgraph->blockReconfigure("receiver", recovery) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Created);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block takes its sample rate from the input",
                 "[modules][dsp][atsc3_receiver][block][reconfigure]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {kBatch};
    sourceConfig.dataType = "CF32";
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    TensorMap tagInputs;
    tagInputs["buffer"].requested("src", "buffer");

    Blocks::SignalAttributes tagConfig;
    REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("tag", "buffer");

    Blocks::Atsc3Receiver atsc3ReceiverConfig;
    REQUIRE(flowgraph->blockCreate("receiver", atsc3ReceiverConfig, inputs) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Created);
    REQUIRE(HasConfig(viewBlock("receiver"), "sampleRate"));

    Parser::Map tagged;
    tagged["sampleRate"] = std::string("6912000");
    REQUIRE(flowgraph->blockReconfigure("tag", tagged) == Result::SUCCESS);
    REQUIRE(viewBlock("receiver").state == Block::State::Created);
    REQUIRE_FALSE(HasConfig(viewBlock("receiver"), "sampleRate"));
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block detects the layout of a recording",
                 "[modules][dsp][atsc3_receiver][block][layout][recording]") {
    const char* recording = std::getenv("JETSTREAM_TEST_ATSC3_RECORDING");
    if (recording == nullptr) {
        SKIP("Set JETSTREAM_TEST_ATSC3_RECORDING to a 6.912 MS/s CF32 capture of KRON-TV.");
    }

    Blocks::FileReader readerConfig;
    readerConfig.filepath = recording;
    readerConfig.fileFormat = "raw";
    readerConfig.dataType = "CF32";
    readerConfig.batchSize = kBatch;
    readerConfig.loop = true;
    REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

    TensorMap tagInputs;
    tagInputs["buffer"].requested("reader", "signal");

    Blocks::SignalAttributes tagConfig;
    tagConfig.sampleRate = kSampleRate;
    REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

    TensorMap inputs;
    inputs["signal"].requested("tag", "buffer");
    REQUIRE(flowgraph->blockCreate("receiver", Blocks::Atsc3Receiver{}, inputs) == Result::SUCCESS);

    for (U64 buffer = 0; buffer < kLayoutBuffers; ++buffer) {
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
    }

    const auto receiver = viewBlock("receiver");
    REQUIRE(receiver.state == Block::State::Created);
    REQUIRE(flowgraph->notifyRecreates() == 1);
    const auto& notices = receiver.notices;
    REQUIRE(std::any_cast<U64>(notices.at("preambleFftSize")) == 32768);
    REQUIRE(std::any_cast<U64>(notices.at("preambleGuardInterval")) == 1024);
    REQUIRE(std::any_cast<U64>(notices.at("preamblePilotSpacing")) == 12);
    REQUIRE(std::any_cast<U64>(notices.at("l1BasicMode")) == 1);
    REQUIRE(std::any_cast<U64>(notices.at("subframeFftSize")) == 32768);
    REQUIRE(std::any_cast<U64>(notices.at("subframeGuardInterval")) == 1024);
    REQUIRE(std::any_cast<std::string>(notices.at("pilotPattern")) == "SP12_2");
    REQUIRE(std::any_cast<U64>(notices.at("preambleSymbols")) == 1);
    REQUIRE(std::any_cast<U64>(notices.at("payloadSymbols")) == 49);
    REQUIRE(std::any_cast<std::string>(notices.at("plpModulation")) == "256-QAM");
    REQUIRE(std::any_cast<std::string>(notices.at("plpCodeRate")) == "10/15");
    REQUIRE(std::any_cast<std::string>(notices.at("plpFecType")) == "BCH 64K");
    REQUIRE(std::any_cast<std::string>(notices.at("plpInterleaving")) == "CTI");
    for (const auto& [key, value] : notices) {
        INFO(key);
        REQUIRE_FALSE(receiver.config.contains(key));
    }

    for (U64 buffer = 0; buffer < kReconfiguredBuffers; ++buffer) {
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
    }
    REQUIRE(flowgraph->notifyRecreates() == 1);

    std::vector<Flowgraph::View::MetricEntry> metrics;
    REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
    REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
    const auto services = std::any_cast<Parser::Map>(MetricValue(metrics, "services"));
    REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(services, "rows").size() == kKronServices);
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "ATSC 3.0 receiver block decodes the pipe of a recording on every target",
                 "[modules][dsp][atsc3_receiver][block][recording]") {
    const char* recording = std::getenv("JETSTREAM_TEST_ATSC3_RECORDING");
    if (recording == nullptr) {
        SKIP("Set JETSTREAM_TEST_ATSC3_RECORDING to a 6.912 MS/s CF32 ATSC 3.0 capture.");
    }

    for (const auto& target : ListUsableReceiverTargets()) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::FileReader readerConfig;
            readerConfig.filepath = recording;
            readerConfig.fileFormat = "raw";
            readerConfig.dataType = "CF32";
            readerConfig.batchSize = kBatch;
            readerConfig.loop = true;
            REQUIRE(flowgraph->blockCreate("reader", readerConfig, {}) == Result::SUCCESS);

            TensorMap tagInputs;
            tagInputs["buffer"].requested("reader", "signal");

            Blocks::SignalAttributes tagConfig;
            tagConfig.sampleRate = kSampleRate;
            REQUIRE(flowgraph->blockCreate("tag", tagConfig, tagInputs) == Result::SUCCESS);

            TensorMap inputs;
            inputs["signal"].requested("tag", "buffer");

            Blocks::Atsc3Receiver atsc3ReceiverConfig;
            REQUIRE(flowgraph->blockCreate("receiver", atsc3ReceiverConfig, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            for (U64 buffer = 0; buffer < kRecordingBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }

            std::vector<Flowgraph::View::MetricEntry> metrics;
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
            const auto table = std::any_cast<Parser::Map>(MetricValue(metrics, "plpTable"));
            REQUIRE(!Parser::Get<std::vector<std::vector<std::string>>>(table, "rows").empty());
            const auto services = std::any_cast<Parser::Map>(MetricValue(metrics, "services"));
            REQUIRE(Parser::Get<std::vector<std::vector<std::string>>>(services, "rows").size() == kKronServices);

            const auto configs = viewBlock("receiver").interfaceConfigs;
            const auto plpConfig = std::find_if(configs.begin(), configs.end(),
                                                [](const auto& entry) { return entry.name == "plp"; });
            REQUIRE(plpConfig != configs.end());
            const auto options = Parser::Get<Parser::Sequence>(plpConfig->format, "options");
            REQUIRE(options.size() >= 2);
            const auto& first = std::any_cast<const Parser::Map&>(options[0]);
            REQUIRE(Parser::Get<std::string>(first, "value") == "auto");
            const auto& second = std::any_cast<const Parser::Map&>(options[1]);
            REQUIRE(Parser::Get<std::string>(second, "value") == "0");
            REQUIRE(Parser::Get<std::string>(second, "label") == "PLP 0 (256-QAM 10/15, service list)");

            const auto recreates = flowgraph->notifyRecreates();
            auto request = flowgraph->requestTiming();
            for (U64 buffer = 0; buffer < kTimingBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
            const auto timing = flowgraph->view().timing("receiver");
            U64 calls = 0;
            U64 skipped = 0;
            for (const auto& entry : timing.entries) {
                if (entry.stages.front().module == "atsc3_frame_sync") {
                    calls += entry.calls;
                    skipped += entry.skipped;
                }
            }
            CHECK(calls > skipped);
            CHECK(skipped > 0);
            CHECK(calls == kTimingBuffers);
            request.reset();
            CHECK(flowgraph->view().timing().session == 0);
            for (U64 buffer = 0; buffer < kTimingBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }
            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            CHECK(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Locked");
            CHECK(std::none_of(metrics.begin(), metrics.end(), [](const auto& metric) {
                return metric.name.starts_with("runtime:");
            }));
            CHECK(flowgraph->notifyRecreates() == recreates);

            Parser::Map missing;
            missing["plp"] = std::string("1");
            REQUIRE(flowgraph->blockReconfigure("receiver", missing) == Result::SUCCESS);
            REQUIRE(viewBlock("receiver").state == Block::State::Created);

            for (U64 buffer = 0; buffer < kReconfiguredBuffers; ++buffer) {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
            }

            REQUIRE(flowgraph->view().metrics("receiver", metrics) == Result::SUCCESS);
            REQUIRE(std::any_cast<std::string>(MetricValue(metrics, "locked")) == "Unsupported: no PLP 1");
        }
    }
}
