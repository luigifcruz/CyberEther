#include <catch2/catch_test_macros.hpp>

#include "compositor/default/presenters/flowgraph/editor/picker.hh"

#include "jetstream/registry.hh"

#include <algorithm>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace Jetstream;

namespace {

struct ScopedTestRegistration {
    std::string blockType;
    std::vector<Registry::BlockTarget> modules;

    ScopedTestRegistration(std::string type, std::vector<Registry::BlockTarget> targets)
        : blockType(std::move(type)), modules(std::move(targets)) {
        REQUIRE(Registry::RegisterBlock(
                    blockType,
                    "test",
                    "Picker Test Block",
                    "Summary",
                    "Description",
                    []() -> std::shared_ptr<Block> { return nullptr; },
                    {{.type = blockType, .conditional = false}}) == Result::SUCCESS);
        for (const auto& target : modules) {
            REQUIRE(Registry::RegisterModule(
                        blockType,
                        target.device,
                        target.runtime,
                        target.provider,
                        [](const std::shared_ptr<Flowgraph::Environment>&,
                           const std::shared_ptr<Flowgraph::View>&) -> std::shared_ptr<Module> {
                            return nullptr;
                        }) == Result::SUCCESS);
        }
    }

    ~ScopedTestRegistration() {
        for (const auto& target : modules) {
            Registry::UnregisterModule(blockType, target.device, target.runtime, target.provider);
        }
        Registry::UnregisterBlock(blockType);
    }
};

}  // namespace

TEST_CASE("Picker labels every provider and runtime and prefers native generic targets",
          "[core][compositor][picker]") {
    const std::string kProviderBlock = "__picker_provider_test_block__";
    // Intentionally register non-generic provider before generic to verify deterministic ordering.
    ScopedTestRegistration reg(kProviderBlock, {
        {DeviceType::CUDA, RuntimeType::NATIVE, "samurai"},
        {DeviceType::CUDA, RuntimeType::NATIVE, "generic"},
        {DeviceType::CPU, RuntimeType::PYTHON, "generic"},
        {DeviceType::CPU, RuntimeType::NATIVE, "generic"},
    });

    FlowgraphCatalogPresenter presenter;

    SECTION("Device options have distinct labels and select only the current target") {
        const auto options = presenter.buildDeviceOptions(kProviderBlock,
                                                          DeviceType::CUDA,
                                                          RuntimeType::NATIVE,
                                                          "samurai");
        REQUIRE(options.size() == 4);

        // Generic is ordered ahead of non-generic within CUDA; Native ahead of Python within CPU.
        REQUIRE(options[0].label == "CUDA (Generic)");
        REQUIRE_FALSE(options[0].selected);

        REQUIRE(options[1].label == "CUDA (Samurai)");
        REQUIRE(options[1].selected);
        REQUIRE(options[1].provider == "samurai");

        REQUIRE(options[2].label == "CPU / Native (Generic)");
        REQUIRE_FALSE(options[2].selected);

        REQUIRE(options[3].label == "CPU / Python (Generic)");
        REQUIRE_FALSE(options[3].selected);

        std::set<std::string> labels;
        int selectedCount = 0;
        for (const auto& opt : options) {
            labels.insert(opt.label);
            if (opt.selected) {
                ++selectedCount;
            }
        }
        REQUIRE(labels.size() == options.size());
        REQUIRE(selectedCount == 1);
    }

    SECTION("The catalog defaults each device to its native generic target") {
        const auto catalog = presenter.buildBlockCatalog();
        const auto it = std::find_if(catalog.begin(), catalog.end(), [&](const auto& opt) {
            return opt.type == kProviderBlock;
        });
        REQUIRE(it != catalog.end());
        REQUIRE(it->devices.size() == 2);
        REQUIRE(it->devices[0].device == DeviceType::CUDA);
        REQUIRE(it->devices[0].runtime == RuntimeType::NATIVE);
        REQUIRE(it->devices[0].provider == "generic");
        REQUIRE(it->devices[1].device == DeviceType::CPU);
        REQUIRE(it->devices[1].runtime == RuntimeType::NATIVE);
        REQUIRE(it->devices[1].provider == "generic");
    }
}

TEST_CASE("Picker labels runtime and provider when both vary on one device",
          "[core][compositor][picker]") {
    const std::string kMixedBlock = "__picker_mixed_runtime_provider_test_block__";
    ScopedTestRegistration reg(kMixedBlock, {
        {DeviceType::CPU, RuntimeType::NATIVE, "generic"},
        {DeviceType::CPU, RuntimeType::PYTHON, "generic"},
        {DeviceType::CPU, RuntimeType::NATIVE, "samurai"},
    });

    FlowgraphCatalogPresenter presenter;
    const auto options = presenter.buildDeviceOptions(kMixedBlock,
                                                      DeviceType::CPU,
                                                      RuntimeType::PYTHON,
                                                      "generic");
    REQUIRE(options.size() == 3);
    REQUIRE(options[0].label == "CPU / Native (Generic)");
    REQUIRE_FALSE(options[0].selected);
    REQUIRE(options[1].label == "CPU / Native (Samurai)");
    REQUIRE_FALSE(options[1].selected);
    REQUIRE(options[2].label == "CPU / Python (Generic)");
    REQUIRE(options[2].selected);
}

TEST_CASE("Picker always labels provider even when a device has only one provider",
          "[core][compositor][picker]") {
    const std::string kSingleProviderBlock = "__picker_single_provider_test_block__";
    ScopedTestRegistration reg(kSingleProviderBlock, {
        {DeviceType::Metal, RuntimeType::NATIVE, "samurai"},
        {DeviceType::CPU, RuntimeType::NATIVE, "generic"},
    });

    FlowgraphCatalogPresenter presenter;
    const auto options = presenter.buildDeviceOptions(kSingleProviderBlock,
                                                      DeviceType::Metal,
                                                      RuntimeType::NATIVE,
                                                      "samurai");
    REQUIRE(options.size() == 2);
    REQUIRE(options[0].label == "Metal (Samurai)");
    REQUIRE(options[0].selected);
    REQUIRE(options[1].label == "CPU (Generic)");
    REQUIRE_FALSE(options[1].selected);
}
