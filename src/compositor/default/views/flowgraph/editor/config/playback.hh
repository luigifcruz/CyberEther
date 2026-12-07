#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_PLAYBACK_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_PLAYBACK_HH

#include "types.hh"

#include <atomic>
#include <memory>
#include <utility>

namespace Jetstream {

struct FlowgraphConfigPlaybackField {
    using Config = FlowgraphConfigFieldConfig;

    Result update(Config config);
    Sakura::Component& component();

 private:
    template <typename T>
    struct PendingValue {
        explicit PendingValue(T value) : value(std::move(value)) {}
        T value{};
        std::atomic<bool> complete{false};
        std::atomic<bool> failed{false};
    };

    Config config;
    bool playing = true;
    bool loop = true;
    bool seekable = false;
    F32 startPosition = 0.0f;
    F32 endPosition = 1.0f;
    U64 lastSeekApplied = 0;
    U64 pendingSeekBaseline = 0;
    std::shared_ptr<PendingValue<bool>> pendingPlaying;
    std::shared_ptr<PendingValue<bool>> pendingLoop;
    std::shared_ptr<PendingValue<F32>> pendingPosition;
    std::shared_ptr<PendingValue<std::pair<F32, F32>>> pendingBounds;
    Sakura::NodePlayback control;
    Sakura::NodeField frame;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_CONFIG_PLAYBACK_HH
