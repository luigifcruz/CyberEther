#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_DEVICE_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_DEVICE_HH

#include "types.hh"

#include "../field_tooltip.hh"

namespace Jetstream {

struct FlowgraphConfigDeviceField {
    using Config = FlowgraphConfigFieldConfig;

    Result update(Config config);
    Sakura::Component& component();

 private:
    void parseFormat();
    static Sakura::NodeDevicePicker::Option Placeholder();

    Config config;
    Parser::Map parsedFormat;
    std::vector<std::string> values;
    std::vector<Sakura::NodeDevicePicker::Option> options;
    FlowgraphFieldTooltip help;
    Sakura::NodeField frame;
    Sakura::NodeDevicePicker picker;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_DEVICE_HH
