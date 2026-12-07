#ifndef JETSTREAM_DETAIL_BLOCK_INTERFACE_IMPL_HH
#define JETSTREAM_DETAIL_BLOCK_INTERFACE_IMPL_HH

#include "../block_interface.hh"

namespace Jetstream {

Result ValidateInterfaceFormat(const Parser::Map& format, bool metric, bool liveOptions);

struct Block::Interface::Impl {
    Block::Interface::EntryList configs;
    Block::Interface::EntryList inputs;
    Block::Interface::EntryList outputs;
    Block::Interface::EntryList metrics;
    Block::Interface::OptionList options;
};

}  // namespace Jetstream

#endif  // JETSTREAM_DETAIL_BLOCK_INTERFACE_IMPL_HH
