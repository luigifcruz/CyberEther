#ifndef JETSTREAM_RENDER_SAKURA_NODE_AUDIO_OUTPUT_HH
#define JETSTREAM_RENDER_SAKURA_NODE_AUDIO_OUTPUT_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/render/sakura/components/node/level_meter.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>

namespace Jetstream::Sakura {

struct NodeAudioOutput : public Component {
    struct Config {
        std::string id;
        F32 volume = 1.0f;
        F32 minVolume = 0.0f;
        F32 maxVolume = 1.0f;
        NodeLevelMeter::Config meter;
        Callback<void(F32)> onVolumeChange;

        bool operator==(const Config&) const = default;
    };

    NodeAudioOutput();
    ~NodeAudioOutput();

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

#endif  // JETSTREAM_RENDER_SAKURA_NODE_AUDIO_OUTPUT_HH
