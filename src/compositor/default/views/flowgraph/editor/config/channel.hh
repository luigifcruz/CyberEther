#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_CHANNEL_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_CHANNEL_HH

#include "types.hh"

#include "../field_tooltip.hh"

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace Jetstream {

struct FlowgraphConfigChannelField {
    using Config = FlowgraphConfigFieldConfig;

    Result update(Config config);
    Sakura::Component& component();

 private:
    struct PendingIndex {
        explicit PendingIndex(U64 value) : value(value) {}
        U64 value = 0;
        std::atomic<bool> complete{false};
    };

    void parseFormat();

    Config config;
    Parser::Map parsedFormat;
    std::vector<std::string> values;
    std::vector<std::string> labels;
    std::shared_ptr<PendingIndex> pendingIndex;
    FlowgraphFieldTooltip help;
    Sakura::NodeField frame;
    Sakura::NodeChannelPicker picker;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_CHANNEL_HH
