#include <jetstream/domains/dsp/adsb/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/adsb/module.hh>
#include "module_impl.hh"

namespace Jetstream::Blocks {

struct AdsbImpl : public Block::Impl, public DynamicConfig<Blocks::Adsb> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Adsb> adsbConfig = std::make_shared<Modules::Adsb>();
    Modules::AdsbImpl* moduleImpl = nullptr;
};

Result AdsbImpl::configure() {
    adsbConfig->slot = slot;

    return Result::SUCCESS;
}

Result AdsbImpl::define() {
    JST_CHECK(defineInterfaceInput("signal",
                                   "Input",
                                   "Raw CF32 IQ samples (1090 MHz, "
                                   "2 MHz sample rate)."));

    JST_CHECK(defineInterfaceMetric("aircraftTable",
                                    "Aircraft",
                                    "Tracked aircraft from decoded "
                                    "ADS-B frames.",
                                    {{"type", "table"}},
        [this]() -> std::any {
            if (!moduleImpl) {
                return Parser::Map{};
            }
            return moduleImpl->getAircraftTable();
        }));

    JST_CHECK(defineInterfaceConfig("slot",
                                    "Map Slot",
                                    "Map that shows the aircraft. Set a Map block to the same slot.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Slot A"}, {"value", "A"}},
                                        Parser::Map{{"label", "Slot B"}, {"value", "B"}},
                                        Parser::Map{{"label", "Slot C"}, {"value", "C"}},
                                        Parser::Map{{"label", "Slot D"}, {"value", "D"}},
                                    }}}));

    return Result::SUCCESS;
}

Result AdsbImpl::create() {
    JST_CHECK(moduleCreate("adsb", adsbConfig, {
        {"signal", inputs().at("signal")}
    }));

    moduleImpl = moduleHandle("adsb")->getImpl<Modules::AdsbImpl>();

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(AdsbImpl, {"adsb"});

}  // namespace Jetstream::Blocks
