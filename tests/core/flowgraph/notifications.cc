#include <catch2/catch_test_macros.hpp>

#include <any>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/ones_tensor/block.hh"

namespace {

using namespace Jetstream;

struct NotifyModuleConfig : Module::Config {
    U64 size = 1;
    bool restore = true;

    JST_MODULE_TYPE(notify_test_module);
    JST_MODULE_PARAMS(size, restore);
};

struct NotifyModule : Module::Impl,
                      DynamicConfig<NotifyModuleConfig>,
                      NativeCpuRuntimeContext,
                      Scheduler::Context {
    using Module::Impl::notifyBlock;
    using Module::Impl::takeNotificationState;

    Tensor output;
    std::any restored;
    bool soleOwnerAtCreation = false;
    bool restoredTwice = false;

    Result define() override {
        return defineInterfaceOutput("out");
    }
    Result create() override {
        if (restore) {
            restored = takeNotificationState();
            if (const auto* resource = std::any_cast<std::shared_ptr<U64>>(&restored)) {
                soleOwnerAtCreation = resource->use_count() == 1;
            }
            restoredTwice = takeNotificationState().has_value();
        }
        JST_CHECK(output.create(DeviceType::CPU, DataType::F32, {size}));
        outputs()["out"].produced(name(), "out", output);

        return Result::SUCCESS;
    }
    Result destroy() override {
        if (TestFlowgraph::syntheticFaultState().consume(TestFlowgraph::SyntheticFaultPoint::ModuleDestroy)) {
            JST_ERROR("[NOTIFY_TEST] Forced destruction failure.");
            return Result::ERROR;
        }
        restored.reset();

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
        JST_CHECK(defineInterfaceOutput("out", "Output", "Signal for downstream blocks."));
        return candidate()->input ? defineInterfaceInput("in", "Input", "Signal the block follows.") : Result::SUCCESS;
    }
    Result configure() override {
        config->size = size;
        config->restore = notice<bool>("restore", true);
        configuredBootstraps[name()] = notice<std::string>("bootstrap", "");

        return Result::SUCCESS;
    }
    Result create() override {
        if (notice<std::string>("bootstrap", "") == "fail") {
            JST_ERROR("[NOTIFY_TEST] Forced creation failure.");
            return Result::ERROR;
        }
        JST_CHECK(moduleCreate("first", config, {}));
        if (const auto& onBlockCreate = TestFlowgraph::syntheticFaultState().onBlockCreate) {
            onBlockCreate();
        }
        JST_CHECK(moduleCreate("second", config, {}));
        JST_CHECK(moduleExposeOutput("out", {"first", "out"}));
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

TEST_CASE("A standalone module skips notifications carrying live state",
          "[core][flowgraph][notifications]") {
    NotifyModuleConfig config;
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule(config.type(),
                                  DeviceType::CPU,
                                  RuntimeType::NATIVE,
                                  "generic",
                                  module) == Result::SUCCESS);
    REQUIRE(module->create("standalone", config, {}) == Result::SUCCESS);
    auto* source = module->getImpl<NotifyModule>();

    REQUIRE(source->notifyBlock("revision", U64{1}) == Result::SUCCESS);
    REQUIRE(source->notifyBlock("revision", U64{1}, std::make_shared<U64>()) == Result::SKIP);
    REQUIRE_FALSE(source->takeNotificationState().has_value());
    REQUIRE(module->destroy() == Result::SUCCESS);
}

TEST_CASE_METHOD(FlowgraphFixture, "A failed notification rebuild releases live state and is not counted",
                 "[core][flowgraph][notifications]") {
    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    auto resource = std::make_shared<U64>();
    std::weak_ptr<U64> retained = resource;

    REQUIRE(Source("notify.first")->notifyBlock("bootstrap", std::string("fail"), resource) == Result::SUCCESS);
    resource.reset();
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(viewBlock("notify").state == Block::State::Errored);
    REQUIRE(flowgraph->notifyRecreates() == 0);
    REQUIRE(retained.expired());
}

TEST_CASE_METHOD(FlowgraphFixture, "Rollback releases notification state before restoring the original block",
                 "[core][flowgraph][notifications]") {
    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    auto resource = std::make_shared<U64>();
    std::weak_ptr<U64> retained = resource;
    bool released = false;
    auto& faults = TestFlowgraph::syntheticFaultState();
    faults.failNext(TestFlowgraph::SyntheticFaultPoint::ModuleDestroy);
    faults.onBlockCreate = [&] { released = retained.expired(); };

    REQUIRE(Source("notify.first")->notifyBlock("revision", U64{1}, resource) == Result::SUCCESS);
    resource.reset();
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(released);
    REQUIRE(viewBlock("notify").state == Block::State::Created);
    REQUIRE(viewBlock("notify").notices.empty());
    REQUIRE_FALSE(Source("notify.first")->restored.has_value());
    REQUIRE(flowgraph->notifyRecreates() == 0);
}

TEST_CASE_METHOD(FlowgraphFixture, "A module hands its last supplied state to its replacement once",
                 "[core][flowgraph][notifications]") {
    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    auto resource = std::make_shared<U64>();
    std::weak_ptr<U64> retained = resource;

    REQUIRE(Source("notify.first")->notifyBlock("revision", U64{0}, std::make_shared<U64>()) == Result::SUCCESS);
    REQUIRE(Source("notify.first")->notifyBlock("revision", U64{1}, resource) == Result::SUCCESS);
    REQUIRE_FALSE(Source("notify.first")->takeNotificationState().has_value());
    resource.reset();

    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(Source("notify.first")->soleOwnerAtCreation);
    REQUIRE_FALSE(retained.expired());
    REQUIRE(retained.use_count() == 1);
    REQUIRE(std::any_cast<std::shared_ptr<U64>>(Source("notify.first")->restored) == retained.lock());
    REQUIRE_FALSE(Source("notify.first")->restoredTwice);
    REQUIRE_FALSE(Source("notify.first")->takeNotificationState().has_value());
    REQUIRE_FALSE(Source("notify.second")->restored.has_value());
    REQUIRE(viewBlock("notify").notices == Parser::Map{{"revision", U64{1}}});

    const auto previous = notifyModules.at("notify.first");
    REQUIRE(Source("notify.second")->notifyBlock("revision", U64{2}) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(previous->state() == Module::State::DESTROYED);
    REQUIRE(retained.expired());
    REQUIRE_FALSE(Source("notify.first")->restored.has_value());
}

TEST_CASE_METHOD(FlowgraphFixture, "Unclaimed notification state expires when the replacement finishes creation",
                 "[core][flowgraph][notifications]") {
    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    auto resource = std::make_shared<U64>();
    std::weak_ptr<U64> retained = resource;
    bool released = false;
    TestFlowgraph::syntheticFaultState().onBlockCreate = [&] { released = retained.expired(); };

    REQUIRE(Source("notify.first")->notifyBlock("restore", false, resource) == Result::SUCCESS);
    resource.reset();

    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(flowgraph->notifyRecreates() == 1);
    REQUIRE(released);
    REQUIRE(retained.expired());
    REQUIRE_FALSE(Source("notify.first")->takeNotificationState().has_value());
}

TEST_CASE_METHOD(FlowgraphFixture, "An unchanged notice drops live state without rebuilding",
                 "[core][flowgraph][notifications]") {
    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    REQUIRE(Source("notify.first")->notifyBlock("revision", U64{1}) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);

    auto resource = std::make_shared<U64>();
    std::weak_ptr<U64> retained = resource;
    REQUIRE(Source("notify.first")->notifyBlock("revision", U64{1}, resource) == Result::SUCCESS);
    resource.reset();
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(flowgraph->notifyRecreates() == 1);
    REQUIRE(retained.expired());

    REQUIRE(Source("notify.first")->notifyBlock("revision", U64{2}) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(flowgraph->notifyRecreates() == 2);
    REQUIRE_FALSE(Source("notify.first")->restored.has_value());
}

TEST_CASE_METHOD(FlowgraphFixture, "Releasing pending state allows the resource to notify its module",
                 "[core][flowgraph][notifications]") {
    struct Session {
        std::function<void()> onRelease;
        ~Session() { onRelease(); }
    };

    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    auto* source = Source("notify.first");
    auto result = std::make_shared<Result>(Result::ERROR);
    auto session = std::make_shared<Session>();
    session->onRelease = [source, result] {
        *result = source->notifyBlock("released", true, U64{1});
    };
    REQUIRE(source->notifyBlock("revision", U64{1}, session) == Result::SUCCESS);
    session.reset();

    SECTION("A later notification replaces the pending state") {
        REQUIRE(source->notifyBlock("revision", U64{2}, U64{2}) == Result::SUCCESS);
        REQUIRE(*result == Result::SUCCESS);
        REQUIRE(flowgraph->compute() == Result::SUCCESS);
        REQUIRE(std::any_cast<bool>(viewBlock("notify").notices.at("released")));
    }

    SECTION("Destroying the block closes the notification queue") {
        REQUIRE(flowgraph->blockDestroy("notify", false) == Result::SUCCESS);
        REQUIRE(*result == Result::SKIP);
    }
}

TEST_CASE_METHOD(FlowgraphFixture, "An upstream rebuild releases stale downstream state before replacement",
                 "[core][flowgraph][notifications]") {
    REQUIRE(flowgraph->blockCreate("upstream", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    NotifyBlockConfig downstream;
    downstream.input = true;
    TensorMap inputs;
    inputs["in"].requested("upstream", "out");
    REQUIRE(flowgraph->blockCreate("downstream", downstream, inputs) == Result::SUCCESS);
    const auto previous = notifyModules.at("downstream.first");

    auto resource = std::make_shared<U64>();
    std::weak_ptr<U64> retained = resource;
    bool released = false;
    TestFlowgraph::syntheticFaultState().onBlockCreate = [&] { released = retained.expired(); };
    REQUIRE(Source("upstream.first")->notifyBlock("revision", U64{1}, U64{7}) == Result::SUCCESS);
    REQUIRE(Source("downstream.first")->notifyBlock("revision", U64{2}, resource) == Result::SUCCESS);
    resource.reset();

    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(flowgraph->notifyRecreates() == 1);
    REQUIRE(previous->state() == Module::State::DESTROYED);
    REQUIRE(released);
    REQUIRE(std::any_cast<U64>(Source("upstream.first")->restored) == 7);
    REQUIRE(viewBlock("downstream").notices.empty());
    REQUIRE_FALSE(Source("downstream.first")->restored.has_value());
}

TEST_CASE_METHOD(FlowgraphFixture, "Notices and live state are never saved with the flowgraph",
                 "[core][flowgraph][notifications]") {
    REQUIRE(flowgraph->blockCreate("notify", NotifyBlockConfig{}, {}) == Result::SUCCESS);
    REQUIRE(Source("notify.first")->notifyBlock("bootstrap",
                                                std::string("runtime-marker"),
                                                std::string("session-marker")) == Result::SUCCESS);
    REQUIRE(flowgraph->compute() == Result::SUCCESS);
    REQUIRE(State("notify", "bootstrap") == "runtime-marker");
    REQUIRE(std::any_cast<std::string>(Source("notify.first")->restored) == "session-marker");

    std::vector<char> blob;
    REQUIRE(flowgraph->exportToBlob(blob) == Result::SUCCESS);
    const std::string yaml(blob.begin(), blob.end());
    REQUIRE(yaml.find("notify_test_block") != std::string::npos);
    REQUIRE(yaml.find("runtime-marker") == std::string::npos);
    REQUIRE(yaml.find("session-marker") == std::string::npos);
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
