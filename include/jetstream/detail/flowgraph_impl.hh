#ifndef JETSTREAM_DETAIL_FLOWGRAPH_IMPL_HH
#define JETSTREAM_DETAIL_FLOWGRAPH_IMPL_HH

#include <any>
#include <atomic>
#include <mutex>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "jetstream/flowgraph_environment.hh"
#include "jetstream/flowgraph_metadata.hh"
#include "jetstream/flowgraph_view.hh"

namespace Jetstream {

struct Flowgraph::Impl {
    using ModuleNotificationStates =
        std::unordered_map<std::string, std::unordered_map<std::string, std::unique_ptr<std::any>>>;

    struct EnvironmentEntry {
        U64 start;
        U64 end;
        U64 sequence;
        Parser::Map data;
    };

    std::atomic<bool> created = false;
    std::shared_ptr<std::atomic<bool>> configChangesPending =
        std::make_shared<std::atomic<bool>>(false);
    std::atomic<U64> moduleConfigEdits = 0;
    std::shared_ptr<std::atomic<bool>> notificationsPending =
        std::make_shared<std::atomic<bool>>(false);
    std::atomic<U64> notifyRecreates = 0;
    std::unordered_map<std::string, Parser::Map> blockNotices;
    ModuleNotificationStates moduleNotificationStates;

    std::unique_ptr<Metadata> metadata;
    std::shared_ptr<Environment> environment;
    std::shared_ptr<View> view;

    std::shared_ptr<Instance> instance;
    std::shared_ptr<Render::Window> render;
    std::shared_ptr<Compositor> compositor;
    std::shared_ptr<Scheduler> scheduler;

    std::unordered_map<std::string, std::shared_ptr<Block>> blocks;
    std::unordered_map<std::string, View::BlockData> transientBlocks;
    std::vector<std::string> blockOrder;
    std::unordered_map<std::string, std::vector<std::string>> edges;

    std::string title;
    std::string summary;
    std::string author;
    std::string license;
    std::string description;
    std::string path;

    Parser::Map metadataValues;
    std::unordered_map<std::string, Parser::Map> blockMetadataValues;
    Parser::Map extraValues;

    std::unordered_map<std::string, std::vector<EnvironmentEntry>> environmentValues;
    U64 environmentSequence = 0;
    U64 environmentKeySequence = 0;
    std::atomic<U64> environmentRetrySequence = 0;

    mutable std::recursive_mutex mutationMutex;
    mutable std::recursive_mutex blockMutex;
    mutable std::shared_mutex metadataMutex;
    mutable std::shared_mutex environmentMutex;

    Result resolveInputs(const TensorMap& requested, TensorMap& resolved) const;
    std::vector<std::string> collectDownstream(const std::string& name) const;
    std::optional<std::string> frozenUpstream(const TensorMap& inputs) const;
};

}  // namespace Jetstream

#endif  // JETSTREAM_DETAIL_FLOWGRAPH_IMPL_HH
