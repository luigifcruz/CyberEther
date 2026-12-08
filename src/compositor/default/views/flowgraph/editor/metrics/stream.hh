#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_METRICS_STREAM_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_METRICS_STREAM_HH

#include "types.hh"

#include "../field_tooltip.hh"

#include <chrono>
#include <deque>
#include <optional>

namespace Jetstream {

struct FlowgraphMetricStream {
    using Config = FlowgraphMetricConfig;

    void update(Config config);
    Sakura::Component& component();

 private:
    void sample(F32 fill, std::string colorKey, bool flowing);

    std::string streamId;
    std::deque<Sakura::NodeStreamScope::Sample> history;
    U64 samples = 0;
    std::optional<std::chrono::steady_clock::time_point> sampledAt;
    FlowgraphFieldTooltip fillHelp;
    FlowgraphFieldTooltip rateHelp;
    FlowgraphFieldTooltip lossHelp;
    Sakura::NodeStreamScope scope;
    Sakura::NodeField frame;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_METRICS_STREAM_HH
