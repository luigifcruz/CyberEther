#include <jetstream/domains/dsp/ais/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/ais/module.hh>
#include <jetstream/domains/dsp/fm/module.hh>

namespace Jetstream::Blocks {

namespace {

constexpr const char* kFmMode = "narrow";
constexpr const char* kFmDeemphasis = "none";
constexpr F32 kFmSampleRate = 48e3f;

}  // namespace

struct AisImpl : public Block::Impl, public DynamicConfig<Blocks::Ais> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::FM> fmConfig = std::make_shared<Modules::FM>();
    std::shared_ptr<Modules::Ais> aisConfig = std::make_shared<Modules::Ais>();
};

Result AisImpl::configure() {
    fmConfig->mode = kFmMode;
    fmConfig->deemphasis = kFmDeemphasis;
    fmConfig->sampleRate = kFmSampleRate;

    aisConfig->slot = slot;

    return Result::SUCCESS;
}

Result AisImpl::define() {
    JST_CHECK(defineInterfaceInput("signal",
                                   "Input",
                                   "One or more AIS channels mixed to baseband."));

    JST_CHECK(defineInterfaceMetric("shipTable",
                                    "Ships",
                                    "Tracked ships from decoded AIS messages.",
                                    {{"type", "table"}},
        [this]() -> std::any {
            return moduleReadout<Parser::Map>("ais", "shipTable").value_or(Parser::Map{});
        }));

    JST_CHECK(defineInterfaceConfig("slot",
                                    "Map Slot",
                                    "Map that shows the ships. Set a Map block to the same slot.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Slot A"}, {"value", "A"}},
                                        Parser::Map{{"label", "Slot B"}, {"value", "B"}},
                                        Parser::Map{{"label", "Slot C"}, {"value", "C"}},
                                        Parser::Map{{"label", "Slot D"}, {"value", "D"}},
                                    }}}));

    return Result::SUCCESS;
}

Result AisImpl::create() {
    JST_CHECK(moduleCreate("fm", fmConfig, {
        {"signal", inputs().at("signal")}
    }));

    JST_CHECK(moduleCreate("ais", aisConfig, {
        {"signal", moduleGetOutput({"fm", "signal"})}
    }));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(AisImpl, {"fm"}, {"ais"});

}  // namespace Jetstream::Blocks
