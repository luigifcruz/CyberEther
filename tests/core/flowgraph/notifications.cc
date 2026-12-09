#include <catch2/catch_test_macros.hpp>

#include <string>
#include <unordered_map>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"

namespace {

using namespace Jetstream;

struct NotifyModuleConfig : Module::Config {
    U64 size = 1;

    JST_MODULE_TYPE(notify_test_module);
    JST_MODULE_PARAMS(size);
};

struct NotifyModule : Module::Impl,
                      DynamicConfig<NotifyModuleConfig>,
                      NativeCpuRuntimeContext,
                      Scheduler::Context {
    using Module::Impl::notifyBlock;

    Tensor output;

    Result define() override {
        return defineInterfaceOutput("out");
    }
    Result create() override {
        JST_CHECK(output.create(DeviceType::CPU, DataType::F32, {size}));
        outputs()["out"].produced(name(), "out", output);
        return Result::SUCCESS;
    }
    Result computeSubmit() override {
        return Result::SUCCESS;
    }
};

struct NotifyBlockConfig : Block::Config {
    U64 size = 1;
    bool input = false;

    JST_BLOCK_TYPE(notify_test_block);
    JST_BLOCK_DOMAIN("Test");
    JST_BLOCK_PARAMS(size, input);
    JST_BLOCK_DESCRIPTION("Notify Test", "Tests module notifications.", "Tests module notifications.");
};

std::unordered_map<std::string, std::shared_ptr<Module>> notifyModules;
std::unordered_map<std::string, Parser::Map> createdStates;
std::unordered_map<std::string, std::string> configuredBootstraps;
std::unordered_map<std::string, U64> creations;

struct NotifyBlock : Block::Impl, DynamicConfig<NotifyBlockConfig> {
    std::shared_ptr<NotifyModuleConfig> config = std::make_shared<NotifyModuleConfig>();

    Result define() override {
        return candidate()->input ? defineInterfaceInput("in", "Input", "Signal the block follows.") : Result::SUCCESS;
    }
    Result configure() override {
        config->size = size;
        configuredBootstraps[name()] = notice<std::string>("bootstrap", "");
        return Result::SUCCESS;
    }
    Result create() override {
        if (notice<std::string>("bootstrap", "") == "fail") {
            JST_ERROR("[NOTIFY_TEST] Forced creation failure.");
            return Result::ERROR;
        }
        JST_CHECK(moduleCreate("first", config, {}));
        JST_CHECK(moduleCreate("second", config, {}));
        notifyModules[name() + ".first"] = moduleHandle("first");
        notifyModules[name() + ".second"] = moduleHandle("second");
        createdStates[name()] = notices();
        ++creations[name()];
        return Result::SUCCESS;
    }
};

JST_REGISTER_MODULE(NotifyModule, DeviceType::CPU, RuntimeType::NATIVE, "generic");
JST_REGISTER_BLOCK(NotifyBlock, {"notify_test_module"});

NotifyModule* Source(const std::string& name) {
    return notifyModules.at(name)->getImpl<NotifyModule>();
}

std::string State(const std::string& block, const std::string& key) {
    const auto& state = createdStates.at(block);
    return state.contains(key) ? std::any_cast<std::string>(state.at(key)) : std::string();
}

}  // namespace

TEST_CASE_METHOD(FlowgraphFixture, "Module notifications recreate the block once and keep its notices",
                 "[core][flowgraph][notifications]") {
    creations.clear();
    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    REQUIRE(creations.at("notify") == 1);

    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", std::string("110")) == Result::SUCCESS);
    REQUIRE(Source("notify.second")->notifyBlock("basic", std::string("32768")) == Result::SUCCESS);
    REQUIRE(creations.at("notify") == 1);

    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(flowgraph->notifyRecreates() == 1);
    REQUIRE(creations.at("notify") == 2);
    REQUIRE(State("notify", "bootstrap") == "110");
    REQUIRE(State("notify", "basic") == "32768");
    REQUIRE(configuredBootstraps.at("notify") == "110");
    REQUIRE(viewBlock("notify").state == Block::State::Created);
    REQUIRE(std::any_cast<std::string>(viewBlock("notify").notices.at("bootstrap")) == "110");
    REQUIRE(std::any_cast<std::string>(viewBlock("notify").notices.at("basic")) == "32768");

    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", std::string("110")) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(flowgraph->notifyRecreates() == 1);
    REQUIRE(creations.at("notify") == 2);

    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", "110") == Result::ERROR);
}

TEST_CASE_METHOD(FlowgraphFixture, "A notification rebuild that fails is not counted",
                 "[core][flowgraph][notifications]") {
    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", std::string("fail")) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(viewBlock("notify").state == Block::State::Errored);
    REQUIRE(flowgraph->notifyRecreates() == 0);
}

TEST_CASE_METHOD(FlowgraphFixture, "Notices are never saved with the flowgraph",
                 "[core][flowgraph][notifications]") {
    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", std::string("runtime-marker")) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(State("notify", "bootstrap") == "runtime-marker");

    std::vector<char> blob;
    REQUIRE(flowgraph->exportToBlob(blob) == Result::SUCCESS);
    const std::string yaml(blob.begin(), blob.end());
    REQUIRE(yaml.find("notify_test_block") != std::string::npos);
    REQUIRE(yaml.find("runtime-marker") == std::string::npos);
    REQUIRE(yaml.find("bootstrap") == std::string::npos);
}

TEST_CASE_METHOD(FlowgraphFixture, "Notices survive config edits and clear on new inputs or a recreate",
                 "[core][flowgraph][notifications]") {
    Blocks::OnesTensor sourceConfig;
    sourceConfig.shape = {4};
    REQUIRE(flowgraph->blockCreate("src", sourceConfig, {}) == Result::SUCCESS);

    NotifyBlockConfig notifyConfig;
    notifyConfig.input = true;
    TensorMap inputs;
    inputs["in"].requested("src", "buffer");
    REQUIRE(flowgraph->blockCreate("notify", notifyConfig, inputs) == Result::SUCCESS);
    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", std::string("110")) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(State("notify", "bootstrap") == "110");

    Parser::Map patch;
    patch["size"] = U64{2};
    REQUIRE(flowgraph->blockReconfigure("notify", patch) == Result::SUCCESS);
    REQUIRE(viewBlock("notify").state == Block::State::Created);
    REQUIRE(State("notify", "bootstrap") == "110");
    REQUIRE(configuredBootstraps.at("notify") == "110");

    REQUIRE(flowgraph->blockDisconnect("notify", "in") == Result::SUCCESS);
    REQUIRE(viewBlock("notify").notices.empty());
    REQUIRE(flowgraph->blockConnect("notify", "in", "src", "buffer") == Result::SUCCESS);
    REQUIRE(viewBlock("notify").state == Block::State::Created);
    REQUIRE(State("notify", "bootstrap").empty());

    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", std::string("27")) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(State("notify", "bootstrap") == "27");
    REQUIRE(flowgraph->blockConnect("notify", "in", "src", "buffer") == Result::SUCCESS);
    REQUIRE(State("notify", "bootstrap").empty());

    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", std::string("25")) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(State("notify", "bootstrap") == "25");

    Parser::Map recreate;
    recreate["input"] = true;
    REQUIRE(flowgraph->blockRecreate("notify", recreate) == Result::SUCCESS);
    REQUIRE(viewBlock("notify").state == Block::State::Created);
    REQUIRE(State("notify", "bootstrap").empty());

    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", std::string("30")) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(State("notify", "bootstrap") == "30");
    REQUIRE(flowgraph->blockDestroy("src", true) == Result::SUCCESS);
    REQUIRE(viewBlock("notify").notices.empty());
}
