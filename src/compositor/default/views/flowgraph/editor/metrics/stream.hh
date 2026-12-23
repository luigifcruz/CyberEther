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
    using Clock = std::chrono::steady_clock;

    void update(Config config);
    Sakura::Component& component();

 private:
    void resetHistory();
    void sample(F32 value, std::string colorKey, Clock::time_point now);
    void sendRate(const Config& config, Sakura::NodeStreamScope::Config& next,
                  Clock::time_point now, bool paused);
    void bufferFill(const Config& config, Sakura::NodeStreamScope::Config& next,
                    Clock::time_point now, bool paused);

    std::string streamId;
    std::string streamMode;
    std::deque<Sakura::NodeStreamScope::Sample> history;
    U64 samples = 0;
    std::optional<Clock::time_point> sampledAt;
    FlowgraphFieldTooltip fillHelp;
    FlowgraphFieldTooltip rateHelp;
    FlowgraphFieldTooltip lossHelp;
    Sakura::NodeStreamScope scope;
    Sakura::NodeField frame;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_METRICS_STREAM_HH
