#ifndef JETSTREAM_RENDER_COMPONENTS_ANNOTATIONS_HH
#define JETSTREAM_RENDER_COMPONENTS_ANNOTATIONS_HH

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "jetstream/render/base/surface.hh"
#include "jetstream/render/components/generic.hh"

namespace Jetstream::Render::Components {

class JETSTREAM_API Annotations : public Generic {
 public:
    using Point = Extent2D<F64>;
    using Screen = Extent2D<F32>;
    using Project = std::function<std::optional<Screen>(Point)>;
    using ProjectSegment = std::function<bool(Point, Point, Screen&, Screen&)>;
    using Color = ColorRGBA<F32>;

    static constexpr U64 MaxEntries = 128;
    static constexpr U64 MaxLevels = 32;
    static constexpr U64 MaxPoints = 256;

    enum class Space { Pixels, Geographic };
    enum class Kind { Box, Circle, Ellipse, Marker, Polyline, Polygon };
    enum class Symbol : U8 {
        Chevron, Square, Diamond, Hull, Balloon, Tower, Vehicle, Observer, Crosshair, Dot, Arrow,
    };

    struct Style {
        Color color = {1.0f, 0.85f, 0.2f, 1.0f};
        F32 stroke = 1.5f;
    };

    struct Entry : Style {
        Kind kind = Kind::Box;
        Symbol symbol = Symbol::Crosshair;
        F64 x = 0;
        F64 y = 0;
        F64 width = 0;
        F64 height = 0;
        F64 rotation = 0;
        F32 size = 18;
        std::string label;
        std::vector<Point> points;
    };

    struct Contours : Style {
        std::vector<F32> levels;
    };

    struct Config {
        std::shared_ptr<Buffer> field;
        U64 extraLabels = 0;
        U64 extraStrokes = 0;
        U64 extraMarkers = 0;
    };

    struct Raster {
        Extent2D<U64> size;
        Point origin;
        Point span;
        std::array<F32, 4> globe{};
    };

    struct View {
        Screen pixelSize;
        F32 scale;
        Screen clip = {1, 1};
    };

    struct LabelBox {
        F32 x, y, width, height;
    };

    struct Placement {
        LabelBox box;
        U8 direction;
    };

    static std::vector<Point> Outline(const Entry& entry, Space space);
    static Placement PlaceLabel(Screen anchor, Screen size, Screen viewport,
                                std::span<const LabelBox> occupied, U8 preferred = 0);

    explicit Annotations(const Config& config);
    ~Annotations() override;
    Result create(Window* window) override;
    Result destroy(Window* window) override;
    Result surface(Surface::Config& surface);
    Result begin(const View& view);
    Result contours(const Contours& style, const Raster& raster);
    // A segment may still cross the view when either endpoint is hidden.
    Result draw(std::span<const Entry> entries, const Project& project, Space space = Space::Pixels,
                const ProjectSegment& projectSegment = {});
    // Reserve projected positions before placing labels. Radii and strokes use logical pixels.
    void reserveMarker(Screen position, F32 radius);
    // Position is in NDC. Heading is clockwise from screen up in radians.
    // A zero stroke preserves the symbol's intrinsic line weight.
    void marker(Screen position, Symbol symbol, Color color, F32 radius, F32 heading = 0, F32 stroke = 0);
    Result label(const std::string& fill, Screen position, Color color, U8& preferred);
    Result present() override;

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

}  // namespace Jetstream::Render::Components

#endif  // JETSTREAM_RENDER_COMPONENTS_ANNOTATIONS_HH
