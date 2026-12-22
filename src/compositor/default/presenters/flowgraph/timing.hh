#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_FLOWGRAPH_TIMING_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_FLOWGRAPH_TIMING_HH

#include "timing_plan.hh"
#include "../context.hh"
#include "../../views/flowgraph/timing.hh"

#include <optional>
#include <string>
#include <unordered_map>

namespace Jetstream {

struct FlowgraphTimingPresenter {
    const PresenterContext& context;

    explicit FlowgraphTimingPresenter(const PresenterContext& context);
    std::optional<FlowgraphTiming::Config> build(const std::string& flowgraphId, bool paused) const;

 private:
    std::string report() const;

    mutable std::unordered_map<std::string, FlowgraphTimingPlan> plans;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_FLOWGRAPH_TIMING_HH
