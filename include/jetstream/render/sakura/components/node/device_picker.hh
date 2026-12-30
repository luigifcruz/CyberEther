#ifndef JETSTREAM_RENDER_SAKURA_NODE_DEVICE_PICKER_HH
#define JETSTREAM_RENDER_SAKURA_NODE_DEVICE_PICKER_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream::Sakura {

struct NodeDevicePicker : public Component {
    struct Option {
        std::string title;
        std::vector<std::string> tags;
        std::string note;
        bool muted = false;
        bool warning = false;
        std::string value;

        bool operator==(const Option&) const = default;
    };

    struct Config {
        std::string id;
        std::vector<Option> options;
        std::optional<U64> selected;
        Option placeholder;
        Callback<void(U64)> onSelect;

        bool operator==(const Config&) const = default;
    };

    NodeDevicePicker();
    ~NodeDevicePicker();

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

#endif  // JETSTREAM_RENDER_SAKURA_NODE_DEVICE_PICKER_HH
