#include <jetstream/domains/visualization/map/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/visualization/map/module.hh>

namespace Jetstream::Blocks {

struct MapImpl : public Block::Impl, public DynamicConfig<Blocks::Map> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Map> mapConfig = std::make_shared<Modules::Map>();
};

Result MapImpl::configure() {
    mapConfig->slot = slot;

    return Result::SUCCESS;
}

Result MapImpl::define() {
    JST_CHECK(defineInterfaceConfig("slot",
                                    "Slot",
                                    "Which sources this map shows. Set each source to the same slot.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Slot A"}, {"value", "A"}},
                                        Parser::Map{{"label", "Slot B"}, {"value", "B"}},
                                        Parser::Map{{"label", "Slot C"}, {"value", "C"}},
                                        Parser::Map{{"label", "Slot D"}, {"value", "D"}},
                                    }}}));

    return Result::SUCCESS;
}

Result MapImpl::create() {
    JST_CHECK(moduleCreate("map", mapConfig, {}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(MapImpl, {"map"});

}  // namespace Jetstream::Blocks
