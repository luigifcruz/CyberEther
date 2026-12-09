#ifndef JETSTREAM_RENDER_SAKURA_NODE_TUNER_HH
#define JETSTREAM_RENDER_SAKURA_NODE_TUNER_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>

namespace Jetstream::Sakura {

struct NodeTuner : public Component {
    struct Config {
        std::string id;
        F64 value = 0.0;
        std::optional<F64> step;
        Callback<void(F64)> onChange;
        Callback<void(F64)> onStepChange;

        bool operator==(const Config&) const = default;
    };

    NodeTuner();
    ~NodeTuner();

    void update(Config config);

 protected:
    Extent2D<F32> measure(const Context& ctx, Extent2D<F32> available) override;
    void layout(const Context& ctx) override;
    bool mouseEvent(const MouseEvent& event) override;
    bool keyEvent(const KeyEvent& event) override;
    bool textEvent(const TextEvent& event) override;
    void focusChanged(bool focused) override;
    bool editsText() const override;
    std::optional<SurfaceCursor> cursorAt(const Extent2D<F32>& point) const override;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Jetstream::Sakura

#endif  // JETSTREAM_RENDER_SAKURA_NODE_TUNER_HH
