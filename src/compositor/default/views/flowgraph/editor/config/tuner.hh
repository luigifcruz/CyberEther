#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_TUNER_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_TUNER_HH

#include "types.hh"

#include "../field_tooltip.hh"

#include <atomic>
#include <memory>

namespace Jetstream {

struct FlowgraphConfigTunerField {
    using Config = FlowgraphConfigFieldConfig;

    Result update(Config config);
    Sakura::Component& component();

 private:
    struct PendingValue {
        explicit PendingValue(F64 value) : value(value) {}
        F64 value = 0.0;
        std::atomic<bool> complete{false};
    };

    bool wide(const std::string& name) const;
    std::any patchValue(const std::string& name, F64 next) const;

    Config config;
    std::shared_ptr<PendingValue> pendingValue;
    std::shared_ptr<PendingValue> pendingStep;
    FlowgraphFieldTooltip help;
    Sakura::NodeTuner control;
    Sakura::NodeField frame;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_TUNER_HH
