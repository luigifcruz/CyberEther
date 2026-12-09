#ifndef JETSTREAM_RENDER_SAKURA_NODE_PLAYBACK_HH
#define JETSTREAM_RENDER_SAKURA_NODE_PLAYBACK_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>

namespace Jetstream::Sakura {

struct NodePlayback : public Component {
    struct Config {
        std::string id;
        bool playing = true;
        bool loop = true;
        bool loaded = false;
        bool streaming = false;
        F32 position = 0.0f;
        F32 startPosition = 0.0f;
        F32 endPosition = 1.0f;
        U64 fileSize = 0;
        U64 currentBytes = 0;
        F32 sampleRate = 0.0f;
        U64 sampleSize = 0;
        F32 throughputMBs = 0.0f;
        Callback<void(bool)> onPlayingChange;
        Callback<void(bool)> onLoopChange;
        Callback<void(F32)> onSeek;
        Callback<void(F32, F32)> onBoundsChange;

        bool operator==(const Config&) const = default;
    };

    NodePlayback();
    ~NodePlayback();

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

#endif  // JETSTREAM_RENDER_SAKURA_NODE_PLAYBACK_HH
