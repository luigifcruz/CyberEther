#ifndef JETSTREAM_RENDER_SAKURA_TREE_HH
#define JETSTREAM_RENDER_SAKURA_TREE_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/types.hh>

#include <memory>
#include <string>
#include <vector>

namespace Jetstream::Sakura {

struct Tree : public Component {
    struct Node {
        std::string tag;
        std::string tagColorKey;
        std::string label;
        std::vector<std::string> values;
        bool secondary = false;
        std::vector<Node> children;

        bool operator==(const Node&) const = default;
    };

    struct Config {
        std::vector<std::string> columns;
        std::vector<U64> priority;
        std::vector<Node> nodes;

        bool operator==(const Config&) const = default;
    };

    Tree();
    ~Tree();

    void update(Config config);

 protected:
    Extent2D<F32> measure(const Context& ctx, Extent2D<F32> available) override;
    void layout(const Context& ctx) override;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Jetstream::Sakura

#endif  // JETSTREAM_RENDER_SAKURA_TREE_HH
