#ifndef JETSTREAM_RENDER_COMPONENTS_AXIS_HH
#define JETSTREAM_RENDER_COMPONENTS_AXIS_HH

#include <functional>
#include <memory>
#include <string>

#include "jetstream/types.hh"
#include "jetstream/logger.hh"

#include "jetstream/render/base/surface.hh"
#include "jetstream/render/components/generic.hh"
#include "jetstream/render/components/font.hh"

namespace Jetstream::Render::Components {

struct AxisTicks;

class JETSTREAM_API Axis : public Generic {
 public:
    using TickFormatter = std::function<std::string(F32)>;
    using PositionMap = std::function<F32(F64)>;

    static constexpr U64 AttachedMinorTicks = 2;
    static constexpr U64 DetachedMinorTicks = 4;

    struct Config {
        F32 thickness = 1.0f;
        bool showInteriorGrid = true;
        F32 verticalScale = 1.0f;
        bool showFrameTicks = false;
        U64 minorTicks = DetachedMinorTicks;
        F32 majorTickLengthPx = 16.0f;
        F32 minorTickLengthPx = 12.0f;
        F32 minXLabelSpacingPx = 150.0f;
        F32 minYLabelSpacingPx = 150.0f;
        F32 labelCollisionPaddingPx = 4.0f;
        ColorRGBA<F32> gridColor = {0.2f, 0.2f, 0.2f, 1.0f};
        ColorRGBA<F32> majorGridColor = {0.4f, 0.4f, 0.4f, 1.0f};
        ColorRGBA<F32> labelColor = {1.0f, 1.0f, 1.0f, 1.0f};
        std::string xTitle;
        std::string yTitle;
        bool yLabelOnRight = false;
        bool yLabelOutside = false;
        // Multiplies the size of the tick labels and titles, for example by
        // the interface scale.
        F32 labelScale = 1.0f;
        std::shared_ptr<Font> font;
        Extent2D<F32> pixelSize = {0.0f, 0.0f};
    };

    Axis(const Config& config);
    ~Axis();

    Result create(Window* window);
    Result destroy(Window* window);

    Result surfaceUnderlay(Render::Surface::Config& config);
    Result surfaceOverlay(Render::Surface::Config& config);

    Result present();

    Result updatePixelSize(const Extent2D<F32>& pixelSize);
    Result updateVerticalScale(F32 scale);
    // Changes Config::labelScale on a live axis (e.g. on an interface scale change).
    Result updateLabelScale(F32 scale);
    Result updateScissorRect(const Render::ScissorRect& rect);

    Result setShowFrameTicks(bool visible);
    Result setMinorTicks(U64 count);

    Result updateColors(const ColorRGBA<F32>& gridColor,
                        const ColorRGBA<F32>& majorGridColor,
                        const ColorRGBA<F32>& labelColor);

    Result updateTickFormatters(TickFormatter xFormatter,
                                TickFormatter yFormatter = {});

    Result updateTitles(const std::string& xTitle,
                        const std::string& yTitle);

    Result updateXRange(F64 left, F64 right);
    Result clearXRange();

    Result updateYRange(F64 bottom, F64 top, PositionMap toPosition = {}, F64 step = 0.0);
    Result clearYRange();

    const Extent2D<F32>& paddingScale() const;
    const AxisTicks& currentXTicks() const;
    const AxisTicks& currentYTicks() const;
    U64 currentVerticalLineCount() const;
    U64 currentHorizontalLineCount() const;
    F32 yLabelWidth() const;

    constexpr const Config& getConfig() const {
        return config;
    }

 private:
    Config config;

    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

}  // namespace Jetstream::Render::Components

#endif
