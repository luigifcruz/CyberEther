#include <jetstream/domains/dsp/squelch/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/squelch/module.hh>
#include "module_impl.hh"

namespace Jetstream::Blocks {

struct SquelchImpl : public Block::Impl, public DynamicConfig<Blocks::Squelch> {
    Result configure() override;
    Result define() override;
    Result create() override;

  protected:
    std::shared_ptr<Modules::Squelch> moduleConfig = std::make_shared<Modules::Squelch>();
};

Result SquelchImpl::configure() {
    moduleConfig->threshold = threshold;

    return Result::SUCCESS;
}

Result SquelchImpl::define() {
    JST_CHECK(defineInterfaceInput("signal", "Input", "Signal to be gated by squelch."));
    JST_CHECK(defineInterfaceOutput("signal", "Output", "Input signal passed through while squelch is open."));

    JST_CHECK(defineInterfaceConfig("threshold",
                                    "Squelch",
                                    "Minimum signal level needed to open the squelch.",
                                    {{"type", "squelch"}}));

    JST_CHECK(defineInterfaceMetric("squelchState",
                                    "Squelch State",
                                    "Whether the squelch is open and how strong the incoming signal is.",
                                    {{"type", "squelch-state"}, {"visibility", "internal"}},
        [this]() -> std::any {
            Parser::Map state;
            const auto module = moduleHandle("squelch");
            const auto* impl = module ? module->getImpl<Modules::SquelchImpl>() : nullptr;
            if (!impl) {
                return state;
            }
            state["open"] = impl->getPassing();
            state["level"] = impl->getAmplitude();
            return state;
        }));

    return Result::SUCCESS;
}

Result SquelchImpl::create() {
    JST_CHECK(moduleCreate("squelch", moduleConfig, {
        {"signal", inputs().at("signal")}
    }));
    JST_CHECK(moduleExposeOutput("signal", {"squelch", "signal"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(SquelchImpl, {"squelch"});

}  // namespace Jetstream::Blocks
