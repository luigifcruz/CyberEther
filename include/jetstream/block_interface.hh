#ifndef JETSTREAM_BLOCK_INTERFACE_HH
#define JETSTREAM_BLOCK_INTERFACE_HH

#include <any>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "jetstream/block.hh"
#include "jetstream/parser.hh"

namespace Jetstream {

struct JETSTREAM_API Block::Interface {
 public:
    struct Entry {
        std::string label;
        Parser::Map format;
        std::string help;
        std::function<std::any()> metric;
    };

    struct Action {
        std::string label;
        Parser::Map format;
        std::string help;
    };

    typedef std::vector<std::pair<std::string, Entry>> EntryList;
    typedef std::vector<std::pair<std::string, std::function<Parser::Sequence()>>> OptionList;
    typedef std::vector<std::pair<std::string, Action>> ActionList;

    static Result ValidateFormat(const Parser::Map& format, bool metric = false);
    static Result ValidateActionFormat(const Parser::Map& format);

    Interface();
    ~Interface();

    const EntryList& configs() const;
    const EntryList& inputs() const;
    const EntryList& outputs() const;
    const EntryList& metrics() const;
    const OptionList& options() const;
    const ActionList& actions() const;

 private:
    struct Impl;
    std::shared_ptr<Impl> impl;

    friend struct Block::Impl;
    friend class Flowgraph;
};

}  // namespace Jetstream

#endif  // JETSTREAM_BLOCK_INTERFACE_HH
