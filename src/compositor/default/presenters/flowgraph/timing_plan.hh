#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_FLOWGRAPH_TIMING_PLAN_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_FLOWGRAPH_TIMING_PLAN_HH

#include "jetstream/render/sakura/components/node/tree.hh"
#include "jetstream/runtime.hh"

#include <memory>
#include <string>
#include <vector>

namespace Jetstream {

struct FlowgraphTimingPlan {
    std::vector<Runtime::Timing::Stage> stages;
    std::shared_ptr<const Sakura::NodeTree::Rows> rows;
    std::vector<std::string> names;
    std::string title;

    void update(const std::vector<Runtime::Timing::Stage>& stages);
    Sakura::NodeTree::Config tree(const std::string& filter) const;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_FLOWGRAPH_TIMING_PLAN_HH
