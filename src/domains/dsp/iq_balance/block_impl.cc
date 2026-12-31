#include <jetstream/domains/dsp/iq_balance/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/iq_balance/module.hh>

namespace Jetstream::Blocks {

struct IqBalanceImpl : public Block::Impl, public DynamicConfig<Blocks::IqBalance> {
 public:
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::IqBalance> moduleConfig = std::make_shared<Modules::IqBalance>();
};

Result IqBalanceImpl::define() {
    JST_CHECK(defineInterfaceInput("signal", "Input", "Complex baseband samples before carrier correction."));
    JST_CHECK(defineInterfaceOutput("signal", "Output", "Samples with detected I/Q imbalance corrected."));

    return Result::SUCCESS;
}

Result IqBalanceImpl::create() {
    JST_CHECK(moduleCreate("iq_balance", moduleConfig, {
        {"signal", inputs().at("signal")},
    }));
    JST_CHECK(moduleExposeOutput("signal", {"iq_balance", "signal"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(IqBalanceImpl, {"iq_balance"});

}  // namespace Jetstream::Blocks
