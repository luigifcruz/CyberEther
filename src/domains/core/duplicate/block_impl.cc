#include <jetstream/domains/core/duplicate/block.hh>
#include "jetstream/detail/block_impl.hh"

#include <jetstream/domains/core/duplicate/module.hh>

namespace Jetstream::Blocks {

struct DuplicateImpl : public Block::Impl, public DynamicConfig<Blocks::Duplicate> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Duplicate> moduleConfig = std::make_shared<Modules::Duplicate>();
};

Result DuplicateImpl::configure() {
    moduleConfig->residency = residency;
    moduleConfig->outputDevice = outputDevice;

    return Result::SUCCESS;
}

Result DuplicateImpl::define() {
    const auto& config = *candidate();

    JST_CHECK(defineInterfaceInput("buffer", "Input", "Signal to be duplicated."));
    JST_CHECK(defineInterfaceOutput("buffer", "Output", "Duplicated signal."));

    JST_CHECK(defineInterfaceConfig("outputDevice",
                                    "Output Device",
                                    "Selects the output device for the duplicated buffer.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "None"}, {"value", "none"}},
                                        Parser::Map{{"label", "CPU"}, {"value", "cpu"}},
                                        Parser::Map{{"label", "CUDA"}, {"value", "cuda"}},
                                        Parser::Map{{"label", "Metal"}, {"value", "metal"}},
                                        Parser::Map{{"label", "Vulkan"}, {"value", "vulkan"}},
                                    }}}));

    if (StringToDevice(config.outputDevice) != DeviceType::CPU) {
        JST_CHECK(defineInterfaceConfig("residency",
                                        "Memory",
                                        "Where the output buffer lives and whether the CPU can read it.",
                                        {{"type", "dropdown"}, {"options", Parser::Sequence{
                                            Parser::Map{{"label", "Device"}, {"value", "device"}},
                                            Parser::Map{{"label", "Shared"}, {"value", "shared"}},
                                            Parser::Map{{"label", "Host"}, {"value", "host"}},
                                        }}}));
    }

    return Result::SUCCESS;
}

Result DuplicateImpl::create() {
    JST_CHECK(moduleCreate("duplicate", moduleConfig, {
        {"buffer", inputs().at("buffer")}
    }));
    JST_CHECK(moduleExposeOutput("buffer", {"duplicate", "buffer"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(DuplicateImpl, {"duplicate"});

}  // namespace Jetstream::Blocks
