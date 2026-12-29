#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <limits>

#include "flowgraph_fixture.hh"
#include "jetstream/backend/base.hh"
#include "jetstream/domains/core/samurai/block.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime_context.hh"
#include "jetstream/testing.hh"

using namespace Jetstream;

namespace {

Runtime::Context::Diagnostic CompilerDiagnostic(const Flowgraph::View::BlockData& block) {
    const auto metric = std::ranges::find(block.metrics, "samuraiDiagnostic", &Flowgraph::View::MetricEntry::name);
    REQUIRE(metric != block.metrics.end());
    REQUIRE(Parser::Get<std::string>(metric->format, "visibility") == "internal");
    REQUIRE(Parser::Get<std::string>(metric->format, "type") == "samurai-diagnostic");
    return std::any_cast<Runtime::Context::Diagnostic>(metric->value);
}

std::vector<Parser::Map> Templates(const Flowgraph::View::BlockData& block) {
    const auto field = std::ranges::find(block.interfaceConfigs, "code", &Flowgraph::View::InterfaceEntry::name);
    REQUIRE(field != block.interfaceConfigs.end());
    return Parser::Get<std::vector<Parser::Map>>(field->format, "templates");
}

bool IsDeviceAvailable(const DeviceType device) {
    try {
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
        if (device == DeviceType::CUDA) {
            return Backend::State<DeviceType::CUDA>()->isAvailable();
        }
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        if (device == DeviceType::Vulkan) {
            return Backend::State<DeviceType::Vulkan>()->isAvailable();
        }
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
        if (device == DeviceType::Metal) {
            return Backend::State<DeviceType::Metal>()->isAvailable();
        }
#endif
    } catch (...) {
        return false;
    }

    return false;
}

bool SupportsWideIndexing(const DeviceType device) {
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    if (device == DeviceType::Vulkan) {
        return Backend::State<DeviceType::Vulkan>()->supportsShaderInt64();
    }
#endif
    return true;
}

std::vector<Registry::BlockTarget> ListUsableSamuraiBlockTargets() {
    const auto available = Registry::ListAvailableBlockTargets("samurai");
    const auto hasRegistration = [&](const DeviceType device) {
        for (const auto& target : available) {
            if (target.device == device && target.runtime == RuntimeType::NATIVE && target.provider == "samurai") {
                return true;
            }
        }
        return false;
    };
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
    REQUIRE(hasRegistration(DeviceType::CUDA));
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    REQUIRE(hasRegistration(DeviceType::Vulkan));
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
    REQUIRE(hasRegistration(DeviceType::Metal));
#endif
    std::vector<Registry::BlockTarget> usable;
    for (const auto& target : available) {
        if (IsDeviceAvailable(target.device)) {
            usable.push_back(target);
        }
    }
    return usable;
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture,
                 "Samurai block creates and reconfigures code and port counts",
                 "[modules][core][samurai][block]") {
    const auto targets = ListUsableSamuraiBlockTargets();
    if (targets.empty()) {
        SKIP("No Samurai block targets are available on this host.");
    }

    for (const auto& target : targets) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Parser::Map samuraiConfig;
            samuraiConfig["inputCount"] = U64(0);
            samuraiConfig["outputCount"] = U64(1);
            samuraiConfig["code"] = std::string(R"samurai(
(kernel fill_one
  (workgroup 64 1 1)
  (spec (N U64))
  (params (output (MutBuf F32)))
  (when (< gid.x N)
    (store output gid.x 1.0f)))
)samurai");
            REQUIRE(Parser::Serialize(samuraiConfig,
                                      "outputTensorSpecs",
                                      std::vector<Modules::Samurai::TensorSpec>{{.shape = "[32]", .dtype = "F32"}}) ==
                    Result::SUCCESS);
            REQUIRE(flowgraph->blockCreate("samurai_gen", "samurai", samuraiConfig, {},
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);

            TensorMap downstreamInputs;
            downstreamInputs["input0"].requested("samurai_gen", "output0");

            Parser::Map scaleConfig;
            scaleConfig["code"] = std::string(R"samurai(
(kernel scale
  (workgroup 64 1 1)
  (spec (N U64) (T Type))
  (params
    (input  (Buf T))
    (output (MutBuf T)))
  (when (< gid.x N)
    (store output gid.x (* (load input gid.x) 3.0f))))
)samurai");
            REQUIRE(Parser::Serialize(scaleConfig,
                                      "outputTensorSpecs",
                                      std::vector<Modules::Samurai::TensorSpec>{{.shape = "[32]", .dtype = "F32"}}) ==
                    Result::SUCCESS);
            REQUIRE(flowgraph->blockCreate("samurai_scale", "samurai", scaleConfig, downstreamInputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);

            TensorMap readbackInputs;
            readbackInputs["buffer"].requested("samurai_scale", "output0");
            Parser::Map readbackConfig;
            readbackConfig["outputDevice"] = std::string("cpu");
            REQUIRE(flowgraph->blockCreate("readback", "duplicate", readbackConfig, readbackInputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);

            CHECK(CompilerDiagnostic(viewBlock("samurai_scale")).status == "Ready.");
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            CHECK(CompilerDiagnostic(viewBlock("samurai_scale")).status == "Running.");
            REQUIRE(viewBlock("samurai_gen").state == Block::State::Created);
            REQUIRE(viewBlock("samurai_scale").state == Block::State::Created);
            REQUIRE(viewBlock("readback").state == Block::State::Created);
            {
                const auto readbackView = viewBlock("readback");
                const Tensor& hostOut = readbackView.outputs.at("buffer").tensor;
                CHECK(hostOut.at<F32>(0) == Catch::Approx(3.0f));
                CHECK(hostOut.at<F32>(31) == Catch::Approx(3.0f));
            }

            bool recreated = false;
            const auto original = viewBlock("samurai_scale").outputs.at("output0").tensor.id();
            const std::string broken = "(kernel scale\n  (unknown))";
            REQUIRE(flowgraph->blockReconfigure("samurai_scale", {{"code", broken}}, recreated) == Result::SUCCESS);
            CHECK_FALSE(recreated);
            const auto rejected = viewBlock("samurai_scale");
            CHECK(rejected.state == Block::State::Created);
            CHECK(rejected.outputs.at("output0").tensor.id() == original);
            const auto error = CompilerDiagnostic(rejected);
            CHECK_FALSE(error.healthy);
            CHECK(error.line == 2);
            CHECK(error.column == 3);
            CHECK(error.status.find("unknown") != std::string::npos);
            REQUIRE_FALSE(error.console.empty());
            CHECK(error.console.front() == "Running the previous kernel.");

            REQUIRE(flowgraph->blockCreate("other", "samurai", samuraiConfig, {},
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            const auto retained = CompilerDiagnostic(viewBlock("samurai_scale"));
            CHECK_FALSE(retained.healthy);
            CHECK(retained.status == error.status);
            CHECK(retained.line == error.line);
            CHECK(retained.column == error.column);
            CHECK(retained.console == error.console);
            REQUIRE(flowgraph->blockDestroy("other", false) == Result::SUCCESS);

            const std::string fillTwo = R"samurai((kernel two
  (workgroup 32) (params (output (MutBuf F32)))
  (store output gid.x 2.0f)))samurai";
            REQUIRE(flowgraph->blockReconfigure("samurai_gen", {{"code", fillTwo}}, recreated) == Result::SUCCESS);
            CHECK_FALSE(recreated);
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            CHECK(CompilerDiagnostic(viewBlock("samurai_scale")).status == error.status);
            CHECK(viewBlock("readback").outputs.at("buffer").tensor.at<F32>(31) == Catch::Approx(6.0f));

            const std::string mismatch = "(kernel wrong (workgroup 1) (params (out (MutBuf F32))))";
            for (const auto& source : {mismatch, std::string(" "), mismatch}) {
                REQUIRE(flowgraph->blockReconfigure("samurai_scale", {{"code", source}}, recreated) == Result::SUCCESS);
                CHECK_FALSE(recreated);
                const auto diagnostic = CompilerDiagnostic(viewBlock("samurai_scale"));
                CHECK_FALSE(diagnostic.healthy);
                CHECK_FALSE(diagnostic.status.empty());
                if (source == mismatch) {
                    CHECK_FALSE(diagnostic.line);
                    CHECK_FALSE(diagnostic.column);
                }
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
                CHECK(viewBlock("readback").outputs.at("buffer").tensor.at<F32>(31) == Catch::Approx(6.0f));
            }
            REQUIRE(flowgraph->blockReconfigure("samurai_gen", samuraiConfig, recreated) == Result::SUCCESS);
            CHECK_FALSE(recreated);

            Parser::Map reconfig;
            reconfig["code"] = std::string(R"samurai(
(kernel scale_updated
  (workgroup 64 1 1)
  (spec (N U64) (T Type))
  (params
    (input  (Buf T))
    (output (MutBuf T)))
  (when (< gid.x N)
    (store output gid.x (* (load input gid.x) 5.0f))))
)samurai");
            REQUIRE(flowgraph->blockReconfigure("samurai_scale", reconfig, recreated) == Result::SUCCESS);
            CHECK_FALSE(recreated);
            const auto recovered = CompilerDiagnostic(viewBlock("samurai_scale"));
            CHECK(recovered.healthy);
            CHECK_FALSE(recovered.line);
            CHECK_FALSE(recovered.column);
            CHECK(recovered.console.empty());
            CHECK(recovered.status == "Ready.");
            CHECK(viewBlock("samurai_scale").outputs.at("output0").tensor.id() == original);
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            CHECK(CompilerDiagnostic(viewBlock("samurai_scale")).status == "Running.");
            REQUIRE(viewBlock("samurai_scale").state == Block::State::Created);
            {
                const auto readbackView = viewBlock("readback");
                const Tensor& hostOut = readbackView.outputs.at("buffer").tensor;
                CHECK(hostOut.at<F32>(0) == Catch::Approx(5.0f));
                CHECK(hostOut.at<F32>(31) == Catch::Approx(5.0f));
            }

            Parser::Map portReconfig;
            portReconfig["inputCount"] = U64(0);
            portReconfig["outputCount"] = U64(2);
            portReconfig["code"] = std::string(R"samurai(
(kernel fill_two
  (workgroup 64 1 1)
  (spec (OUT0_N U64) (OUT1_N U64))
  (params
    (out0 (MutBuf F32))
    (out1 (MutBuf F32)))
  (let ((idx gid.x))
    (when (< idx OUT0_N)
      (store out0 idx 2.0f))
    (when (< idx OUT1_N)
      (store out1 idx 4.0f))))
)samurai");
            REQUIRE(Parser::Serialize(portReconfig,
                                      "outputTensorSpecs",
                                      std::vector<Modules::Samurai::TensorSpec>{
                                          {.shape = "[32]", .dtype = "F32"},
                                          {.shape = "[32]", .dtype = "F32"},
                                      }) == Result::SUCCESS);
            REQUIRE(flowgraph->blockReconfigure("samurai_gen", portReconfig, recreated) == Result::SUCCESS);
            CHECK(recreated);
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            const auto genView = viewBlock("samurai_gen");
            REQUIRE(genView.state == Block::State::Created);
            CHECK(genView.interfaceInputs.empty());
            CHECK(genView.interfaceOutputs.size() == 2);
            CHECK(genView.outputs.contains("output0"));
            CHECK(genView.outputs.contains("output1"));

            TensorMap genOut0Inputs;
            genOut0Inputs["buffer"].requested("samurai_gen", "output0");
            REQUIRE(flowgraph->blockCreate("readback_gen0", "duplicate", readbackConfig, genOut0Inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            TensorMap genOut1Inputs;
            genOut1Inputs["buffer"].requested("samurai_gen", "output1");
            REQUIRE(flowgraph->blockCreate("readback_gen1", "duplicate", readbackConfig, genOut1Inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            {
                const auto out0View = viewBlock("readback_gen0");
                const auto out1View = viewBlock("readback_gen1");
                CHECK(out0View.outputs.at("buffer").tensor.at<F32>(0) == Catch::Approx(2.0f));
                CHECK(out1View.outputs.at("buffer").tensor.at<F32>(0) == Catch::Approx(4.0f));
            }
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Samurai templates respect the configured port counts and output size",
                 "[modules][core][samurai][block][templates]") {
    const auto targets = ListUsableSamuraiBlockTargets();
    if (targets.empty()) {
        SKIP("No Samurai block targets are available on this host.");
    }
    for (const auto& target : targets) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Parser::Map inputConfig;
            REQUIRE(Parser::Serialize(inputConfig, "shape", Shape{32}) == Result::SUCCESS);
            REQUIRE(flowgraph->blockCreate("input", "ones_tensor", inputConfig, {},
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            TensorMap inputs;
            inputs["input0"].requested("input", "buffer");
            REQUIRE(flowgraph->blockCreate("kernel", "samurai", {}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            const auto block = viewBlock("kernel");
            REQUIRE(block.state == Block::State::Created);
            CHECK(block.outputs.at("output0").tensor.shape() == Shape{1});
            CHECK(block.outputs.at("output0").tensor.dtype() == DataType::F32);
            const auto templates = Templates(block);
            REQUIRE(templates.size() == 4);

            Parser::Map layout;
            REQUIRE(Parser::Serialize(layout, "outputTensorSpecs",
                                      std::vector<Modules::Samurai::TensorSpec>{{.shape = "[16]", .dtype = "F32"}}) ==
                    Result::SUCCESS);
            REQUIRE(flowgraph->blockReconfigure("kernel", layout) == Result::SUCCESS);
            for (const auto& entry : templates) {
                CAPTURE(Parser::Get<std::string>(entry, "label"));
                const auto code = Parser::Get<std::string>(entry, "code");
                bool recreated = false;
                REQUIRE(flowgraph->blockReconfigure("kernel", {{"code", code}}, recreated) == Result::SUCCESS);
                CHECK_FALSE(recreated);
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
                const auto updated = viewBlock("kernel");
                CHECK(CompilerDiagnostic(updated).healthy);
                CHECK(updated.outputs.at("output0").tensor.shape() == Shape{16});
                CHECK(updated.interfaceInputs.size() == 1);
            }

            TestContext ctx("samurai", target.device, target.runtime, target.provider);
            const auto run = [&](const std::string& label, Tensor& input, const std::string& dtype) {
                CAPTURE(label);
                const auto entry = std::ranges::find_if(templates, [&](const auto& item) {
                    return Parser::Get<std::string>(item, "label") == label;
                });
                REQUIRE(entry != templates.end());
                Modules::Samurai config;
                config.code = Parser::Get<std::string>(*entry, "code");
                config.outputTensorSpecs = {{.shape = "[2]", .dtype = dtype}};
                ctx.setConfig(config);
                ctx.setInput("input0", input);
                REQUIRE(ctx.run() == Result::SUCCESS);
                return ctx.output("output0");
            };
            auto complexInput = ctx.createTensor<CI16>({2});
            complexInput.at(0) = {20000, -20000};
            complexInput.at(1) = {30001, -30001};
            const auto average = run("Moving Average", complexInput, "CF32");
            CHECK(average.at<CF32>(0) == CF32(20000.0f, -20000.0f));
            CHECK(average.at<CF32>(1) == CF32(25000.5f, -25000.5f));
            const auto gain = run("Gain", complexInput, "CF32");
            CHECK(gain.at<CF32>(0) == CF32(40000.0f, -40000.0f));
            complexInput.at(0) = {3, -4};
            const auto complexMagnitude = run("Magnitude", complexInput, "F32");
            CHECK(complexMagnitude.at<F32>(0) == Catch::Approx(5.0f));

            auto realInput = ctx.createTensor<I16>({2});
            realInput.at(0) = std::numeric_limits<I16>::min();
            realInput.at(1) = -1;
            const auto magnitude = run("Magnitude", realInput, "F32");
            CHECK(magnitude.at<F32>(0) == 32768.0f);
            CHECK(magnitude.at<F32>(1) == 1.0f);

            REQUIRE(flowgraph->blockCreate("source", "samurai", {{"inputCount", U64{0}}}, {},
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            const auto generators = Templates(viewBlock("source"));
            REQUIRE(generators.size() == 1);
            layout["code"] = Parser::Get<std::string>(generators.front(), "code");
            REQUIRE(flowgraph->blockReconfigure("source", layout) == Result::SUCCESS);
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            const auto generated = viewBlock("source");
            REQUIRE(generated.state == Block::State::Created);
            CHECK(generated.interfaceInputs.empty());
            CHECK(generated.outputs.at("output0").tensor.shape() == Shape{16});
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Samurai keeps the first compiler diagnostic after module cleanup and clears it on recovery",
                 "[modules][core][samurai][block][diagnostic]") {
    const auto targets = ListUsableSamuraiBlockTargets();
    if (targets.empty()) {
        SKIP("No Samurai block targets are available on this host.");
    }
    for (const auto& target : targets) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            const Parser::Map config = {{"inputCount", U64{0}}, {"code", "; comment\n  (kernel broken"}};
            REQUIRE(flowgraph->blockCreate("source", "samurai", config, {},
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            const auto block = viewBlock("source");
            REQUIRE(block.state == Block::State::Errored);
            const auto failed = CompilerDiagnostic(block);
            CHECK_FALSE(failed.healthy);
            CHECK(failed.line == 2);
            CHECK(failed.column == 3);
            CHECK(failed.status.find("Unclosed") != std::string::npos);
            CHECK(failed.console == std::vector<std::string>{failed.status});

            const auto templates = Templates(block);
            REQUIRE(templates.size() == 1);
            const auto code = Parser::Get<std::string>(templates.front(), "code");
            REQUIRE(flowgraph->blockReconfigure("source", {{"code", code}}) == Result::SUCCESS);
            const auto repaired = viewBlock("source");
            REQUIRE(repaired.state == Block::State::Created);
            const auto ready = CompilerDiagnostic(repaired);
            CHECK(ready.healthy);
            CHECK(ready.status == "Ready.");
            CHECK_FALSE(ready.line);
            CHECK_FALSE(ready.column);
            CHECK(ready.console.empty());

            REQUIRE(flowgraph->blockReconfigure("source", config) == Result::SUCCESS);
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            const auto rejected = CompilerDiagnostic(viewBlock("source"));
            CHECK_FALSE(rejected.healthy);
            CHECK(rejected.status == failed.status);
            REQUIRE(flowgraph->blockReconfigure("source", {{"code", code}}) == Result::SUCCESS);
            const auto restored = CompilerDiagnostic(viewBlock("source"));
            CHECK(restored.healthy);
            CHECK(restored.status == "Running.");
            CHECK(restored.console.empty());
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Samurai block launches the configured work items and recovers from an excessive count",
                 "[modules][core][samurai][block][work-items]") {
    const auto targets = ListUsableSamuraiBlockTargets();
    if (targets.empty()) {
        SKIP("No Samurai block targets are available on this host.");
    }

    for (const auto& target : targets) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            if (!SupportsWideIndexing(target.device)) {
                SKIP("The kernel uses 64-bit indexing, which the device lacks.");
            }

            Parser::Map samuraiConfig;
            samuraiConfig["inputCount"] = U64(0);
            samuraiConfig["code"] = std::string(R"samurai(
(kernel count_threads
  (workgroup 16 1 1)
  (params (threads (MutBuf U32)))
  (atomic-add threads 0u64 1u32))
)samurai");
            REQUIRE(Parser::Serialize(samuraiConfig,
                                      "outputTensorSpecs",
                                      std::vector<Modules::Samurai::TensorSpec>{{.shape = "[64]", .dtype = "U32"}}) ==
                    Result::SUCCESS);
            REQUIRE(flowgraph->blockCreate("kernel", "samurai", samuraiConfig, {},
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            const auto created = viewBlock("kernel");
            const auto field = std::ranges::find(created.interfaceConfigs,
                                                 "workItemCount",
                                                 &Flowgraph::View::InterfaceEntry::name);
            REQUIRE(field != created.interfaceConfigs.end());
            CHECK(field->format == Parser::Map{{"type", "uint"}, {"advanced", true}});

            TensorMap readbackInputs;
            readbackInputs["buffer"].requested("kernel", "output0");
            REQUIRE(flowgraph->blockCreate("readback", "duplicate", {{"outputDevice", "cpu"}}, readbackInputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            const auto threadCount = [&]() {
                REQUIRE(flowgraph->compute() == Result::SUCCESS);
                const auto readback = viewBlock("readback");
                REQUIRE(readback.state == Block::State::Created);
                return readback.outputs.at("buffer").tensor.at<U32>(0);
            };
            CHECK(threadCount() == 64);

            for (const U64 workItemCount : {U64{16}, U64{1024}, U64{0}}) {
                CAPTURE(workItemCount);
                bool recreated = false;
                REQUIRE(flowgraph->blockReconfigure("kernel", {{"workItemCount", workItemCount}}, recreated) ==
                        Result::SUCCESS);
                CHECK(recreated);
                CHECK(threadCount() == (workItemCount == 0 ? 64 : workItemCount));
            }

            bool recreated = false;
            REQUIRE(flowgraph->blockReconfigure("kernel", {{"workItemCount", U64{16}}}) == Result::SUCCESS);
            const std::string plane = "(kernel plane (workgroup 16 2 1) (params (threads (MutBuf U32))))";
            REQUIRE(flowgraph->blockReconfigure("kernel", {{"code", plane}}, recreated) == Result::SUCCESS);
            CHECK_FALSE(recreated);
            const auto retained = CompilerDiagnostic(viewBlock("kernel"));
            CHECK_FALSE(retained.healthy);
            CHECK(retained.status.find("one-dimensional workgroup") != std::string::npos);
            CHECK(threadCount() == 16);
            REQUIRE(flowgraph->blockReconfigure("kernel", {{"code", samuraiConfig["code"]}}) == Result::SUCCESS);

            REQUIRE(flowgraph->blockReconfigure("kernel", {{"workItemCount", std::numeric_limits<U64>::max()}}) ==
                    Result::SUCCESS);
            const auto rejected = viewBlock("kernel");
            CHECK(rejected.state == Block::State::Errored);
            CHECK(CompilerDiagnostic(rejected).status.find("exceeds device limit") != std::string::npos);

            REQUIRE(flowgraph->blockReconfigure("kernel", {{"workItemCount", U64{32}}}) == Result::SUCCESS);
            REQUIRE(viewBlock("kernel").state == Block::State::Created);
            CHECK(threadCount() == 32);

            std::vector<char> blob;
            REQUIRE(flowgraph->exportToBlob(blob) == Result::SUCCESS);
            Flowgraph restored;
            REQUIRE(restored.create({}, nullptr, nullptr, nullptr) == Result::SUCCESS);
            REQUIRE(restored.importFromBlob(blob) == Result::SUCCESS);
            CHECK(std::any_cast<U64>(ViewBlock(restored, "kernel").config.at("workItemCount")) == 32);
            REQUIRE(restored.compute() == Result::SUCCESS);
            CHECK(ViewBlock(restored, "readback").outputs.at("buffer").tensor.at<U32>(0) == 32);
            REQUIRE(restored.destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Samurai block rejects invalid source and excessive port counts",
                 "[modules][core][samurai][block][validation]") {
    const auto targets = ListUsableSamuraiBlockTargets();
    if (targets.empty()) {
        SKIP("No Samurai block targets are available on this host.");
    }

    for (const auto& target : targets) {
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Parser::Map badSource;
            badSource["inputCount"] = U64(0);
            badSource["source"] = std::string("invalid");
            REQUIRE(flowgraph->blockCreate("bad_source", "samurai", badSource, {},
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            CHECK(viewBlock("bad_source").state == Block::State::Errored);

            Parser::Map badPorts;
            badPorts["inputCount"] = U64(0);
            badPorts["outputCount"] = U64(65);
            REQUIRE(flowgraph->blockCreate("bad_ports", "samurai", badPorts, {},
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            CHECK(viewBlock("bad_ports").state == Block::State::Errored);
        }
    }
}
