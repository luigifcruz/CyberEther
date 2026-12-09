#ifndef JETSTREAM_DETAIL_BLOCK_INTERFACE_IMPL_HH
#define JETSTREAM_DETAIL_BLOCK_INTERFACE_IMPL_HH

#include "../block_interface.hh"

#include <functional>
#include <string>
#include <unordered_map>

namespace Jetstream {

struct Block::Interface::Impl {
    Block::Interface::EntryList configs;
    Block::Interface::EntryList inputs;
    Block::Interface::EntryList outputs;
    Block::Interface::EntryList metrics;
    Block::Interface::ActionList actions;
    std::unordered_map<std::string, std::function<Result(const Parser::Map&)>> handlers;
};

}  // namespace Jetstream

#endif  // JETSTREAM_DETAIL_BLOCK_INTERFACE_IMPL_HH
