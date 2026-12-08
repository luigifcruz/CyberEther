#ifndef JETSTREAM_DOMAINS_VISUALIZATION_MAP_MAP_LAYERS_HH
#define JETSTREAM_DOMAINS_VISUALIZATION_MAP_MAP_LAYERS_HH

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "jetstream/render/components/geomap.hh"

namespace Jetstream::Modules {

enum class MapCategory : U8 {
    Aircraft,
    Ship,
    Balloon,
    Vehicle,
    Station,
    Generic,
};

// Presentation-only snapshot. The module builds it once per frame from the
// environment; all radar overlay passes see the same aircraft.
// Nothing in the map renderer knows this type or depends on the ADS-B decoder.
struct MapTarget {
    U32 key = 0;
    std::string id;
    std::string label;
    MapCategory category = MapCategory::Generic;
    F32 latitude = 0.0f;
    F32 longitude = 0.0f;
    F32 heading = 0.0f;
    F32 altitude = 0.0f;
    F32 speed = 0.0f;
    bool hasAltitude = false;
    bool hasVelocity = false;
    std::optional<F32> positionAgeSeconds;
    std::vector<std::pair<F64, F64>> track;  // latitude, longitude
};

struct MapObserver {
    std::string label;
    F32 latitude = 0.0f;
    F32 longitude = 0.0f;
    std::optional<F32> accuracy;
    std::vector<F32> rings;
};

struct MapCircle {
    std::string label;
    MapCategory category = MapCategory::Generic;
    F32 latitude = 0.0f;
    F32 longitude = 0.0f;
    F32 radius = 0.0f;
};

struct MapState {
    static constexpr U64 MaxTargets = 256;
    static constexpr U64 MaxTrackPoints = 128;
    static constexpr U64 MaxObservers = 4;
    static constexpr U64 MaxRings = 6;
    static constexpr U64 MaxCircles = 16;
    std::vector<MapTarget> targets;
    std::vector<MapObserver> observers;
    std::vector<MapCircle> circles;
};

// One-shot startup policy, retained by the module across surface recreation.
// The explicit steady-clock time keeps the collection window testable without sleeps.
class MapAutoFit {
 public:
    static constexpr U64 CollectionMilliseconds = 2000;
    JETSTREAM_API std::optional<Render::Components::MapContext::Uniforms> update(
        std::span<const MapTarget> targets,
        const Render::Components::MapContext& context,
        std::span<const MouseEvent> mouseEvents, U64 now);
    bool active() const { return pending; }

 private:
    bool pending = true;
    std::optional<U64> firstPositionTimestamp;
};

struct MapScreenTarget {
    U64 index;
    Extent2D<F32> ndc;
    std::optional<F32> heading;  // Radians clockwise from screen north.
};

// CPU helpers shared by the module-owned radar overlay and regression tests.
// Uniform scaling for tracking visuals, independent of map/DPI scale.
inline constexpr F32 MapTrackingScale = 1.25f;
inline constexpr F32 MapStaleSeconds = 15.0f;
inline constexpr F32 MapVisibleSeconds = 120.0f;
JETSTREAM_API bool MapTargetVisible(const MapTarget& target);
JETSTREAM_API std::string FormatMapDataBlock(const MapTarget& target);
JETSTREAM_API std::string FormatMapLabel(const std::string& text);
JETSTREAM_API std::string FormatMapDistance(F32 meters);
JETSTREAM_API std::vector<Extent2D<F32>> MapHistoryDots(
    const MapTarget& target, const Render::Components::MapContext& context);
JETSTREAM_API std::vector<MapScreenTarget> MapVisibleTargets(
    std::span<const MapTarget> targets, const Render::Components::MapContext& context);
JETSTREAM_API std::vector<std::pair<F64, F64>> MapCirclePoints(
    F64 latitude, F64 longitude, F64 radius, U64 count);

struct MapLabelBox {
    F32 x, y, width, height;  // Logical pixels, origin top left.
};
struct MapLabelPlacement {
    MapLabelBox box;
    U8 direction;
};
JETSTREAM_API MapLabelPlacement PlaceMapDataBlock(
    const Extent2D<F32>& anchor, const Extent2D<F32>& size,
    const Extent2D<F32>& viewport, std::span<const MapLabelBox> occupied,
    U8 preferredDirection = 0);

// The module contributes its tracking overlay to an otherwise unchanged base map.
// The same public GeoMap/MapLayer API is available to out-of-tree plugins.
Result AddMapLayers(Render::Components::GeoMap& map,
                    const std::shared_ptr<const MapState>& state);

}  // namespace Jetstream::Modules

#endif
