#include <catch2/catch_test_macros.hpp>

#include <any>
#include <array>
#include <limits>
#include <optional>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/memory/attributes.hh"
#include "jetstream/domains/dsp/atsc3_deframer/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kPreambleCells = 100;
constexpr U64 kPayloadCells = 1000;
constexpr U64 kSignalingCells = 40;
constexpr U64 kPlpStart = 10;
constexpr U64 kPlpSize = 200;
constexpr U64 kDetailBytes = 21;
constexpr F32 kPayloadOffset = 1000.0f;

struct DeframerInputs {
    Tensor preambleCells;
    Tensor payloadCells;
    Tensor preambleReliability;
    Tensor payloadReliability;
    Tensor detail;
};

DeframerInputs MakeInputs(const U64 signalingCells, const U64 plpStart, const U64 plpSize) {
    DeframerInputs inputs;
    REQUIRE(inputs.preambleCells.create(DeviceType::CPU, DataType::CF32, {kPreambleCells}) == Result::SUCCESS);
    REQUIRE(inputs.payloadCells.create(DeviceType::CPU, DataType::CF32, {kPayloadCells}) == Result::SUCCESS);
    REQUIRE(inputs.preambleReliability.create(DeviceType::CPU, DataType::F32, {kPreambleCells}) == Result::SUCCESS);
    REQUIRE(inputs.payloadReliability.create(DeviceType::CPU, DataType::F32, {kPayloadCells}) == Result::SUCCESS);
    for (U64 index = 0; index < kPreambleCells; ++index) {
        inputs.preambleCells.at<CF32>(index) = {static_cast<F32>(index), 1.0f};
        inputs.preambleReliability.at<F32>(index) = static_cast<F32>(index);
    }
    for (U64 index = 0; index < kPayloadCells; ++index) {
        inputs.payloadCells.at<CF32>(index) = {kPayloadOffset + static_cast<F32>(index), 2.0f};
        inputs.payloadReliability.at<F32>(index) = kPayloadOffset + static_cast<F32>(index);
    }

    REQUIRE(inputs.detail.create(DeviceType::CPU, DataType::U8, {kDetailBytes}) == Result::SUCCESS);
    REQUIRE(inputs.detail.setAttribute("signalingCells", signalingCells) == Result::SUCCESS);
    REQUIRE(inputs.detail.setAttribute("plpStart", plpStart) == Result::SUCCESS);
    REQUIRE(inputs.detail.setAttribute("plpSize", plpSize) == Result::SUCCESS);
    REQUIRE(inputs.detail.setAttribute("plpModulation", U64{3}) == Result::SUCCESS);
    REQUIRE(inputs.detail.setAttribute("signalingBits", U64{248}) == Result::SUCCESS);

    return inputs;
}

TensorMap MakeTensorMap(DeframerInputs& inputs, const bool reliability) {
    TensorMap map;
    const auto add = [&map](const std::string& name, Tensor& tensor) {
        map[name].requested("test", name);
        map[name].tensor = tensor;
    };
    add("preambleCells", inputs.preambleCells);
    add("payloadCells", inputs.payloadCells);
    add("detail", inputs.detail);
    if (reliability) {
        add("preambleReliability", inputs.preambleReliability);
        add("payloadReliability", inputs.payloadReliability);
    }

    return map;
}

struct DeframerRun {
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;
};

DeframerRun RunDeframer(const DeviceType device,
                        const RuntimeType runtime,
                        const ProviderType& provider,
                        TensorMap inputs) {
    DeframerRun run;
    REQUIRE(Registry::BuildModule("atsc3_deframer", device, runtime, provider, run.module) == Result::SUCCESS);
    REQUIRE(run.module->create("test", Modules::Atsc3Deframer{}, inputs) == Result::SUCCESS);

    run.runtime = std::make_unique<Runtime>("test", device, runtime);
    REQUIRE(run.runtime->create({{"test", run.module}}) == Result::SUCCESS);
    std::unordered_set<std::string> skippedModules;
    std::unordered_set<std::string> stalledModules;
    std::unordered_set<std::string> failedModules;
    REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
    REQUIRE(failedModules.empty());

    return run;
}

U64 AttributeU64(const Tensor& tensor, const std::string& key) {
    std::optional<U64> value;
    REQUIRE(ReadAttribute(tensor, key, value) == Result::SUCCESS);
    REQUIRE(value.has_value());

    return *value;
}

void RequireDeframerValidationError(TensorMap inputs) {
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("atsc3_deframer", DeviceType::CPU, RuntimeType::NATIVE, "generic", module) ==
            Result::SUCCESS);
    REQUIRE(module->create("test", Modules::Atsc3Deframer{}, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

void SetDeframerInputs(TestContext& context, DeframerInputs& inputs, const bool reliability) {
    context.setConfig(Modules::Atsc3Deframer{});
    context.setInput("preambleCells", inputs.preambleCells);
    context.setInput("payloadCells", inputs.payloadCells);
    context.setInput("detail", inputs.detail);
    if (reliability) {
        context.setInput("preambleReliability", inputs.preambleReliability);
        context.setInput("payloadReliability", inputs.payloadReliability);
    }
}

TEST_CASE("Atsc3Deframer - The PLP spans the preamble remainder and the payload",
          "[modules][atsc3_deframer][cells]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_deframer")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            DeframerInputs inputs = MakeInputs(kSignalingCells, kPlpStart, kPlpSize);
            TestContext context("atsc3_deframer", impl.device, impl.runtime, impl.provider);
            SetDeframerInputs(context, inputs, true);
            REQUIRE(context.start() == Result::SUCCESS);
            REQUIRE(context.compute() == Result::SUCCESS);

            const Tensor& cells = context.output("cells");
            const Tensor& reliability = context.output("reliability");
            REQUIRE(cells.shape() == Shape{kPreambleCells + kPayloadCells});
            REQUIRE(AttributeU64(cells, "cellCount") == kPlpSize);
            REQUIRE(AttributeU64(cells, "plpModulation") == 3);
            std::optional<U64> signalingBits;
            REQUIRE(ReadAttribute(cells, "signalingBits", signalingBits) == Result::SUCCESS);
            REQUIRE_FALSE(signalingBits.has_value());
            REQUIRE(AttributeU64(reliability, "cellCount") == kPlpSize);

            const U64 preambleRemainder = kPreambleCells - kSignalingCells;
            for (U64 index = 0; index < cells.size(); ++index) {
                const U64 address = kPlpStart + index;
                CF32 expected = {0.0f, 0.0f};
                F32 weight = 0.0f;
                if (index < kPlpSize && address < preambleRemainder) {
                    expected = inputs.preambleCells.at<CF32>(kSignalingCells + address);
                    weight = inputs.preambleReliability.at<F32>(kSignalingCells + address);
                } else if (index < kPlpSize) {
                    expected = inputs.payloadCells.at<CF32>(address - preambleRemainder);
                    weight = inputs.payloadReliability.at<F32>(address - preambleRemainder);
                }
                REQUIRE(cells.at<CF32>(index) == expected);
                REQUIRE(reliability.at<F32>(index) == weight);
            }
        }
    }

    DeframerInputs inputs = MakeInputs(kSignalingCells, kPlpStart, kPlpSize);
    const DeframerRun run = RunDeframer(DeviceType::CPU, RuntimeType::NATIVE, "generic", MakeTensorMap(inputs, true));
    U64 cellCount = 0;
    REQUIRE(run.module->readout("cellCount", cellCount) == Result::SUCCESS);
    REQUIRE(cellCount == kPlpSize);
}

TEST_CASE("Atsc3Deframer - Frames without a fitting PLP give no cells", "[modules][atsc3_deframer][cells]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_deframer")) {
        for (const auto& [signalingCells, plpStart, plpSize] :
             std::vector<std::tuple<U64, U64, U64>>{{0, kPlpStart, kPlpSize}, {kSignalingCells, 1000, 100},
                                                    {kPreambleCells + 1, kPlpStart, kPlpSize}}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Signaling cells " << signalingCells
                            << " Start " << plpStart
                            << " Size " << plpSize) {
                DeframerInputs inputs = MakeInputs(signalingCells, plpStart, plpSize);
                TestContext context("atsc3_deframer", impl.device, impl.runtime, impl.provider);
                SetDeframerInputs(context, inputs, false);
                REQUIRE(context.start() == Result::SUCCESS);
                REQUIRE(context.compute() == Result::SUCCESS);

                const Tensor& cells = context.output("cells");
                REQUIRE(AttributeU64(cells, "cellCount") == 0);
                for (U64 index = 0; index < cells.size(); ++index) {
                    REQUIRE(cells.at<CF32>(index) == CF32{0.0f, 0.0f});
                }
            }
        }
    }

    DeframerInputs inputs = MakeInputs(kSignalingCells, kPlpStart, kPlpSize);
    const DeframerRun run = RunDeframer(DeviceType::CPU, RuntimeType::NATIVE, "generic", MakeTensorMap(inputs, false));
    REQUIRE_FALSE(run.module->outputs().contains("reliability"));
}

TEST_CASE("Atsc3Deframer - Validation rejects invalid shapes", "[modules][atsc3_deframer][validation]") {
    DeframerInputs inputs = MakeInputs(kSignalingCells, kPlpStart, kPlpSize);

    TensorMap oneReliability = MakeTensorMap(inputs, false);
    oneReliability["preambleReliability"].requested("test", "preambleReliability");
    oneReliability["preambleReliability"].tensor = inputs.preambleReliability;
    RequireDeframerValidationError(oneReliability);

    DeframerInputs shortReliability = MakeInputs(kSignalingCells, kPlpStart, kPlpSize);
    REQUIRE(shortReliability.payloadReliability.create(DeviceType::CPU, DataType::F32, {kPayloadCells - 1}) ==
            Result::SUCCESS);
    RequireDeframerValidationError(MakeTensorMap(shortReliability, true));

    DeframerInputs batched = MakeInputs(kSignalingCells, kPlpStart, kPlpSize);
    REQUIRE(batched.payloadCells.create(DeviceType::CPU, DataType::CF32, {2, kPayloadCells}) == Result::SUCCESS);
    RequireDeframerValidationError(MakeTensorMap(batched, false));

    DeframerInputs realCells = MakeInputs(kSignalingCells, kPlpStart, kPlpSize);
    REQUIRE(realCells.preambleCells.create(DeviceType::CPU, DataType::F32, {kPreambleCells}) == Result::SUCCESS);
    RequireDeframerValidationError(MakeTensorMap(realCells, false));
}

TEST_CASE("Atsc3Deframer - LDM enhancement layer reads core PLP bounds",
          "[modules][atsc3_deframer][cells][ldm]") {
    for (const auto& impl : Registry::ListAvailableModules("atsc3_deframer")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            DeframerInputs inputs = MakeInputs(kSignalingCells, 0, 0);
            REQUIRE(inputs.detail.setAttribute("plpLayer", U64{1}) == Result::SUCCESS);
            REQUIRE(inputs.detail.setAttribute("plpStart", kPlpStart) == Result::SUCCESS);
            REQUIRE(inputs.detail.setAttribute("plpSize", kPlpSize) == Result::SUCCESS);
            REQUIRE(inputs.detail.setAttribute("corePlpStart", kPlpStart) == Result::SUCCESS);
            REQUIRE(inputs.detail.setAttribute("corePlpSize", kPlpSize) == Result::SUCCESS);

            TestContext context("atsc3_deframer", impl.device, impl.runtime, impl.provider);
            SetDeframerInputs(context, inputs, true);
            Modules::Atsc3Deframer config;
            config.layered = true;
            context.setConfig(config);
            REQUIRE(context.start() == Result::SUCCESS);
            REQUIRE(context.compute() == Result::SUCCESS);

            const Tensor& cells = context.output("cells");
            const Tensor& reliability = context.output("reliability");
            REQUIRE(AttributeU64(cells, "cellCount") == kPlpSize);
            REQUIRE(AttributeU64(reliability, "cellCount") == kPlpSize);
            REQUIRE(cells.at<CF32>(0) == inputs.preambleCells.at<CF32>(kSignalingCells + kPlpStart));
            REQUIRE(reliability.at<F32>(0) == inputs.preambleReliability.at<F32>(kSignalingCells + kPlpStart));
        }
    }
}

TEST_CASE("Atsc3Deframer - Pipes the chain cannot decode emit no cells",
          "[modules][atsc3_deframer][ldm]") {
    struct UnusableCase {
        const char* label;
        bool layered;
        U64 layer;
        U64 start;
        U64 size;
        U64 coreStart;
        U64 coreSize;
    };
    constexpr U64 kLargest = std::numeric_limits<U64>::max();
    constexpr std::array<UnusableCase, 5> kCases = {{
        {"enhanced pipe without a layered chain", false, 1, kPlpStart, kPlpSize, kPlpStart, kPlpSize},
        {"core pipe in a layered chain", true, 0, kPlpStart, kPlpSize, kPlpStart, kPlpSize},
        {"enhanced pipe over part of its core", true, 1, kPlpStart, kPlpSize / 2, kPlpStart, kPlpSize},
        {"wrapping layered range", true, 1, kLargest, 2, kLargest, 2},
        {"wrapping range", false, 0, kLargest, 2, 0, 0},
    }};

    for (const auto& impl : Registry::ListAvailableModules("atsc3_deframer")) {
        for (const auto& entry : kCases) {
            DYNAMIC_SECTION(entry.label << " Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider) {
                DeframerInputs inputs = MakeInputs(kSignalingCells, entry.start, entry.size);
                REQUIRE(inputs.detail.setAttribute("plpStart", entry.start) == Result::SUCCESS);
                REQUIRE(inputs.detail.setAttribute("plpSize", entry.size) == Result::SUCCESS);
                REQUIRE(inputs.detail.setAttribute("plpLayer", entry.layer) == Result::SUCCESS);
                REQUIRE(inputs.detail.setAttribute("corePlpStart", entry.coreStart) == Result::SUCCESS);
                REQUIRE(inputs.detail.setAttribute("corePlpSize", entry.coreSize) == Result::SUCCESS);

                TestContext context("atsc3_deframer", impl.device, impl.runtime, impl.provider);
                SetDeframerInputs(context, inputs, true);
                Modules::Atsc3Deframer config;
                config.layered = entry.layered;
                context.setConfig(config);
                REQUIRE(context.run() == Result::SUCCESS);

                const Tensor& cells = context.output("cells");
                REQUIRE(AttributeU64(cells, "cellCount") == 0);
                REQUIRE(cells.at<CF32>(0) == CF32{0.0f, 0.0f});
            }
        }
    }
}
