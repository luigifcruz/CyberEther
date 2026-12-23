#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_METRICS_TYPES_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_METRICS_TYPES_HH

#include "jetstream/render/sakura/base.hh"
#include "jetstream/parser.hh"

#include <any>
#include <chrono>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream {

struct FlowgraphMetricConfig {
    std::string id;
    std::string name;
    std::string label;
    std::string help;
    Parser::Map format;
    std::any value;
    std::vector<FlowgraphMetricConfig> members;
    std::optional<std::chrono::steady_clock::time_point> now;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_METRICS_TYPES_HH
