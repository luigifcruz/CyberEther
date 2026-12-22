#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_FLOWGRAPH_TIMING_REPORT_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_FLOWGRAPH_TIMING_REPORT_HH

#include "../../views/flowgraph/timing.hh"

#include <string>

namespace Jetstream {

std::string MakeFlowgraphTimingReport(const std::string& title, const FlowgraphTiming::Config& config);

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_FLOWGRAPH_TIMING_REPORT_HH
