#ifndef JETSTREAM_RENDER_SAKURA_NODE_LEVEL_METER_HH
#define JETSTREAM_RENDER_SAKURA_NODE_LEVEL_METER_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream::Sakura {

struct NodeLevelMeter : public Component {
    struct Config {
        std::string id;
        U64 channels = 0;
        F32 levelLeft = 0.0f;
        F32 levelRight = 0.0f;
        F32 peakLeft = 0.0f;
        F32 peakRight = 0.0f;
        F32 floorDb = -60.0f;
        F32 ceilingDb = 0.0f;
        std::vector<F32> legendDb = {-48.0f, -36.0f, -24.0f, -12.0f, -6.0f, 0.0f};
        std::string litColorKey;
        std::optional<F32> marker;
        bool hold = true;

        bool operator==(const Config&) const = default;
    };

    NodeLevelMeter();
    ~NodeLevelMeter();

    void update(Config config);
    F32 levelAt(F32 x) const;

 protected:
    Extent2D<F32> measure(const Context& ctx, Extent2D<F32> available) override;
    void layout(const Context& ctx) override;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Jetstream::Sakura

#endif  // JETSTREAM_RENDER_SAKURA_NODE_LEVEL_METER_HH
