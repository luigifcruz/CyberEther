#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_RECORDING_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_RECORDING_HH

#include "types.hh"

#include <atomic>
#include <memory>

namespace Jetstream {

struct FlowgraphConfigRecordingField {
    using Config = FlowgraphConfigFieldConfig;

    Result update(Config config);
    Sakura::Component& component();

 private:
    struct PendingToggle {
        explicit PendingToggle(bool value) : value(value) {}
        bool value = false;
        std::atomic<bool> complete{false};
    };

    Config config;
    std::shared_ptr<PendingToggle> pendingRecording;
    Sakura::NodeRecorder control;
    Sakura::NodeField frame;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_RECORDING_HH
