#ifndef JETSTREAM_RENDER_SAKURA_NODE_RECORDER_HH
#define JETSTREAM_RENDER_SAKURA_NODE_RECORDER_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>

namespace Jetstream::Sakura {

struct NodeRecorder : public Component {
    struct Config {
        std::string id;
        bool recording = false;
        bool active = false;
        bool ready = false;
        U64 bytesWritten = 0;
        U64 dataBytes = 0;
        F32 throughputMBs = 0.0f;
        F32 sampleRate = 0.0f;
        U64 sampleSize = 0;
        Callback<void(bool)> onRecordingChange;

        bool operator==(const Config&) const = default;
    };

    NodeRecorder();
    ~NodeRecorder();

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

#endif  // JETSTREAM_RENDER_SAKURA_NODE_RECORDER_HH
