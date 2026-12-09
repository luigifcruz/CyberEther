#ifndef JETSTREAM_RENDER_SAKURA_NODE_SQUELCH_HH
#define JETSTREAM_RENDER_SAKURA_NODE_SQUELCH_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>

namespace Jetstream::Sakura {

struct NodeSquelch : public Component {
    struct Config {
        std::string id;
        F32 threshold = 0.0f;
        F32 level = 0.0f;
        bool open = false;
        Callback<void(F32)> onThresholdChange;

        bool operator==(const Config&) const = default;
    };

    NodeSquelch();
    ~NodeSquelch();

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

#endif  // JETSTREAM_RENDER_SAKURA_NODE_SQUELCH_HH
