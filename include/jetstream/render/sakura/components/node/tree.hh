#ifndef JETSTREAM_RENDER_SAKURA_NODE_TREE_HH
#define JETSTREAM_RENDER_SAKURA_NODE_TREE_HH

#include <jetstream/render/sakura/callback.hh>
#include <jetstream/render/sakura/component.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream::Sakura {

struct NodeTree : public Component {
    struct Detail {
        std::string label;
        std::string value;

        bool operator==(const Detail&) const = default;
    };

    struct Row {
        U64 depth = 0;
        std::string label;
        std::string prefix;
        std::string value;
        std::vector<Detail> details;
        std::string target;
        bool collapsed = false;

        bool operator==(const Row&) const = default;
    };

    using Rows = std::vector<Row>;

    struct Config {
        std::shared_ptr<const Rows> rows;
        std::vector<U64> matches;
        F32 maxHeight = 0.0f;
        Callback<void(const std::string&)> onLocate;

        bool operator==(const Config&) const = default;
    };

    NodeTree();
    ~NodeTree();

    void update(Config config);

 protected:
    Extent2D<F32> measure(const Context& ctx, Extent2D<F32> available) override;
    void layout(const Context& ctx) override;
    bool mouseEvent(const MouseEvent& event) override;
    std::optional<SurfaceCursor> cursorAt(const Extent2D<F32>& point) const override;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Jetstream::Sakura

#endif  // JETSTREAM_RENDER_SAKURA_NODE_TREE_HH
