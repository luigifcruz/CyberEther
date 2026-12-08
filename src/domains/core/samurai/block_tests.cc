#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "flowgraph_fixture.hh"
#include "jetstream/backend/base.hh"
#include "jetstream/domains/core/samurai/block.hh"
#include "jetstream/registry.hh"

using namespace Jetstream;

namespace {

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

            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            REQUIRE(viewBlock("samurai_gen").state == Block::State::Created);
            REQUIRE(viewBlock("samurai_scale").state == Block::State::Created);
            REQUIRE(viewBlock("readback").state == Block::State::Created);
            {
                const auto readbackView = viewBlock("readback");
                const Tensor& hostOut = readbackView.outputs.at("buffer").tensor;
                CHECK(hostOut.at<F32>(0) == Catch::Approx(3.0f));
                CHECK(hostOut.at<F32>(31) == Catch::Approx(3.0f));
            }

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
            REQUIRE(flowgraph->blockReconfigure("samurai_scale", reconfig) == Result::SUCCESS);
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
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
            REQUIRE(flowgraph->blockReconfigure("samurai_gen", portReconfig) == Result::SUCCESS);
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
