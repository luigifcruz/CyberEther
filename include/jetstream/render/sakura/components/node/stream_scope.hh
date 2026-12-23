#ifndef JETSTREAM_RENDER_SAKURA_NODE_STREAM_SCOPE_HH
#define JETSTREAM_RENDER_SAKURA_NODE_STREAM_SCOPE_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/render/sakura/components/node/field.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream::Sakura {

struct NodeStreamScope : public Component {
    static constexpr U64 HistoryCapacity = 128;

    struct Readout {
        std::string label;
        std::string text;
        std::string colorKey;
        std::string textColorKey;
        NodeOverlay tooltip;
        std::string compact;

        bool operator==(const Readout&) const = default;
    };

    struct Sample {
        F32 fill = 0.0f;
        std::string colorKey;

        bool operator==(const Sample&) const = default;
    };

    struct Config {
        std::string id;
        std::vector<Sample> history;
        U64 samples = 0;
        std::optional<F32> threshold;
        std::string thresholdColorKey;
        std::string caption;
        Readout fill;
        Readout rate;
        Readout loss;
        bool compact = false;

        bool operator==(const Config&) const = default;
    };

    NodeStreamScope();
    ~NodeStreamScope();

    void update(Config config);

 protected:
    Extent2D<F32> measure(const Context& ctx, Extent2D<F32> available) override;
    void layout(const Context& ctx) override;
    bool mouseEvent(const MouseEvent& event) override;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Jetstream::Sakura

#endif  // JETSTREAM_RENDER_SAKURA_NODE_STREAM_SCOPE_HH
