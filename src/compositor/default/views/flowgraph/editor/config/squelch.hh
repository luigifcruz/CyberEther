#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_SQUELCH_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_SQUELCH_HH

#include "types.hh"

#include <atomic>
#include <memory>

namespace Jetstream {

struct FlowgraphConfigSquelchField {
    using Config = FlowgraphConfigFieldConfig;

    Result update(Config config);
    Sakura::Component& component();

 private:
    struct PendingThreshold {
        explicit PendingThreshold(F32 value) : value(value) {}
        F32 value = 0.0f;
        std::atomic<bool> complete{false};
    };

    Config config;
    std::shared_ptr<PendingThreshold> pendingThreshold;
    Sakura::NodeSquelch control;
    Sakura::NodeField frame;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_SQUELCH_HH
