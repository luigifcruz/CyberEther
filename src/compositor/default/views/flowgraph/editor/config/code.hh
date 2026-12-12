#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_CODE_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_CODE_HH

#include "types.hh"

namespace Jetstream {

struct FlowgraphConfigCodeField {
    using Config = FlowgraphConfigFieldConfig;

    FlowgraphNodeHeightSpec heightSpec() const;
    Result update(Config config);
    Sakura::Component& component();

 private:
    Result parseFormat();

    Config config;
    std::string parsedEncoded;
    Parser::Map parsedFormat;
    std::string starter;
    std::vector<std::string> templateLabels;
    std::vector<std::string> templateSources;
    Sakura::NodeField frame;
    Sakura::CodeEditor editor;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_CODE_HH
