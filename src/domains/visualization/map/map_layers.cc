#include "map_layers.hh"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include <glm/trigonometric.hpp>

#include "jetstream/render/base.hh"

namespace Jetstream::Modules {

namespace {
using Render::Components::Annotations;
using Render::Components::MapContext;
using Render::Components::MapLayer;
using Symbol = Annotations::Symbol;

constexpr ColorRGBA<F32> kStaleColor{1.0f, 0.68f, 0.30f, 1.0f};
constexpr ColorRGBA<F32> kObserverColor{0.55f, 0.78f, 1.0f, 1.0f};
constexpr F32 kTargetRadius = 10.0f * MapTrackingScale;
constexpr F32 kObserverRadius = 9.0f * MapTrackingScale;
constexpr F32 kTrailRadius = 2.0f * MapTrackingScale;
constexpr F32 kTrailOpacity = 0.60f;
constexpr F32 kTrailFade = 0.08f;
constexpr F32 kObserverLimit = 1.05f;
constexpr F32 kCircleOpacity = 0.75f;
constexpr F32 kAccuracyOpacity = 0.55f;
constexpr F32 kRingOpacity = 0.50f;
constexpr F64 kGridSegmentDegrees = 2.0;
constexpr F64 kGridArcDegrees = 120.0;
constexpr U32 kObserverKeyBase = 0xFF000000u;
constexpr U64 kOverlayLabels = MapState::MaxObservers * (MapState::MaxRings + 2) + MapState::MaxCircles;

ColorRGBA<F32> CategoryColor(const MapCategory category) {
    switch (category) {
        case MapCategory::Aircraft: return {0.35f, 1.0f, 0.55f, 1.0f};
        case MapCategory::Ship: return {0.30f, 0.85f, 1.0f, 1.0f};
        case MapCategory::Balloon: return {1.0f, 0.50f, 0.88f, 1.0f};
        case MapCategory::Vehicle: return {1.0f, 0.90f, 0.35f, 1.0f};
        case MapCategory::Station: return {0.88f, 0.88f, 0.95f, 1.0f};
        case MapCategory::Generic: return {0.72f, 0.78f, 1.0f, 1.0f};
    }
    return {1.0f, 1.0f, 1.0f, 1.0f};
}

Symbol CategorySymbol(const MapCategory category, const bool directional) {
    switch (category) {
        case MapCategory::Aircraft:
        case MapCategory::Generic: return directional ? Symbol::Chevron : Symbol::Diamond;
        case MapCategory::Ship: return directional ? Symbol::Hull : Symbol::Diamond;
        case MapCategory::Balloon: return Symbol::Balloon;
        case MapCategory::Vehicle: return Symbol::Vehicle;
        case MapCategory::Station: return Symbol::Tower;
    }
    return Symbol::Diamond;
}

std::string LeftAlignedBlock(const std::string& fill) {
    // Text centers individual lines within a multiline block. Right-pad this
    // monospace overlay instead of changing Text (and the map's own labels).
    U64 width = 0;
    for (U64 start = 0; start < fill.size();) {
        const auto end = fill.find('\n', start);
        const U64 length = (end == std::string::npos ? fill.size() : end) - start;
        width = std::max(width, length);
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    std::string result;
    for (U64 start = 0; start < fill.size();) {
        const auto end = fill.find('\n', start);
        const U64 length = (end == std::string::npos ? fill.size() : end) - start;
        result.append(fill, start, length);
        result.append(width - length, ' ');
        if (end == std::string::npos) {
            break;
        }
        result += '\n';
        start = end + 1;
    }
    return result;
}

class RadarLayer final : public MapLayer {
 public:
    explicit RadarLayer(std::shared_ptr<const MapState> state) : state(std::move(state)) {}

    Result create(Render::Window* window, const MapContext&) override {
        pixels.resize(MapState::MaxSamples);
        Render::Buffer::Config bufferConfig;
        bufferConfig.size = pixels.size();
        bufferConfig.target = Render::Buffer::Target::STORAGE;
        bufferConfig.elementByteSize = sizeof(F32);
        bufferConfig.buffer = pixels.data();
        JST_CHECK(window->build(fieldBuffer, bufferConfig));

        Annotations::Config config;
        config.field = fieldBuffer;
        config.extraLabels = MapState::MaxTargets + kOverlayLabels;
        config.extraStrokes = kOverlayLabels * MapField::MaxSegments +
                              Annotations::MaxEntries * (MapField::MaxSegments - Annotations::MaxPoints);
        config.extraMarkers = MapState::MaxTargets * (1 + MapState::MaxHistoryDots) + MapState::MaxObservers;
        JST_CHECK(window->build(annotations, config));
        JST_CHECK(window->bind(annotations));

        return Result::SUCCESS;
    }

    Result destroy(Render::Window* window) override {
        if (annotations) {
            JST_CHECK(window->unbind(annotations));
        }
        annotations.reset();
        uploadedField.reset();
        gridEntries.clear();
        fieldBuffer.reset();
        preferredDirections.clear();

        return Result::SUCCESS;
    }

    Result surface(Render::Surface::Config& config) override {
        return annotations->surface(config);
    }

    Result present(const MapContext& context) override {
        JST_CHECK(annotations->begin({context.pixelSize(), context.view.surfaceScale}));
        std::unordered_set<U32> live;
        const auto visible = MapVisibleTargets(state->targets, context);
        for (const auto& target : state->targets) {
            if (MapTargetVisible(target)) {
                live.insert(target.key);
            }
        }
        for (U64 i = 0; i < state->observers.size(); ++i) {
            live.insert(kObserverKeyBase + static_cast<U32>(i));
        }
        for (const auto& target : visible) {
            annotations->reserveMarker(target.ndc, kTargetRadius);
        }

        std::vector<std::pair<Extent2D<F32>, const MapObserver*>> observers;
        for (const auto& observer : state->observers) {
            F32 x, y;
            if (!context.projectLonLat(observer.longitude, observer.latitude, x, y) ||
                std::abs(x) > kObserverLimit || std::abs(y) > kObserverLimit) {
                continue;
            }
            observers.push_back({{x, y}, &observer});
            annotations->reserveMarker({x, y}, kTargetRadius);
        }

        std::erase_if(preferredDirections, [&](const auto& item) { return !live.contains(item.first); });

        JST_CHECK(drawAnnotations(context));

        for (U64 i = 0; i < observers.size(); ++i) {
            const auto& [ndc, observer] = observers[i];
            annotations->marker(ndc, Symbol::Observer, kObserverColor, kObserverRadius);
            const auto fill = FormatMapLabel(observer->label);
            if (fill.empty()) {
                continue;
            }
            JST_CHECK(annotations->label(fill, ndc, kObserverColor,
                                         preferredDirections[kObserverKeyBase + static_cast<U32>(i)]));
        }

        for (const auto& target : visible) {
            const auto& item = state->targets[target.index];
            const bool stale = !item.positionAgeSeconds || *item.positionAgeSeconds >= MapStaleSeconds;
            const auto color = stale ? kStaleColor : CategoryColor(item.category);
            const auto symbol = CategorySymbol(item.category, target.heading.has_value());
            const auto history = MapHistoryDots(item, context);
            for (U64 i = 0; i < history.size(); ++i) {
                auto trail = color;
                trail.a *= kTrailOpacity - static_cast<F32>(i) * kTrailFade;
                annotations->marker(history[i], Symbol::Square, trail, kTrailRadius);
            }
            annotations->marker(target.ndc, symbol, color, kTargetRadius, target.heading.value_or(0.0f));
            JST_CHECK(annotations->label(LeftAlignedBlock(FormatMapDataBlock(item)), target.ndc,
                                         color, preferredDirections[item.key]));
        }

        return annotations->present();
    }

 private:
    Result drawAnnotations(const MapContext& context) {
        const auto project = [&](Annotations::Point p) -> std::optional<Annotations::Screen> {
            Annotations::Screen result;
            if (!context.projectLonLat(p.x, p.y, result.x, result.y)) {
                return std::nullopt;
            }
            return result;
        };
        const auto segment = [&](auto a, auto b, auto& start, auto& end) {
            return context.projectSegment(a, b, start, end);
        };
        const auto draw = [&](const auto& entries) {
            return annotations->draw(entries, project, Annotations::Space::Geographic, segment);
        };
        if (const auto& field = state->field) {
            if (field != uploadedField || gridView != context.view) {
                gridEntries = MapAnnotationGeometry(field->entries, context, field.get());
                gridView = context.view;
            }
            if (field != uploadedField && !field->pixels.empty()) {
                std::copy(field->pixels.begin(), field->pixels.end(), pixels.begin());
                JST_CHECK(fieldBuffer->update(0, field->pixels.size()));
            }
            const auto& bounds = field->bounds;
            JST_CHECK(annotations->contours(field->contours, {
                .size = field->size,
                .origin = {bounds.west - context.view.centerLon, bounds.north - context.view.centerLat},
                .span = {bounds.width, -bounds.height},
                .globe = context.globeProjection(),
            }));
            JST_CHECK(draw(gridEntries));
        }
        uploadedField = state->field;
        JST_CHECK(draw(MapAnnotationGeometry(state->entries, context)));

        std::vector<Annotations::Entry> rings;
        auto circle = [&](F64 latitude, F64 longitude, F64 radius, ColorRGBA<F32> color,
                          F32 opacity, const std::string& label) {
            auto& ring = rings.emplace_back();
            ring.kind = Annotations::Kind::Circle;
            ring.x = longitude;
            ring.y = latitude;
            ring.width = ring.height = 2 * radius;
            ring.color = color;
            ring.color.a = opacity;
            ring.label = label;
        };
        for (const auto& item : state->circles) {
            circle(item.latitude, item.longitude, item.radius, CategoryColor(item.category),
                   kCircleOpacity, FormatMapLabel(item.label));
        }
        for (const auto& observer : state->observers) {
            if (observer.accuracy) {
                circle(observer.latitude, observer.longitude, *observer.accuracy, kObserverColor, kAccuracyOpacity, {});
            }
            for (const auto radius : observer.rings) {
                circle(observer.latitude, observer.longitude, radius, kObserverColor, kRingOpacity, FormatMapDistance(radius));
            }
        }

        return draw(MapAnnotationGeometry(std::move(rings), context));
    }

    std::shared_ptr<const MapState> state;
    std::unordered_map<U32, U8> preferredDirections;
    std::shared_ptr<Render::Buffer> fieldBuffer;
    std::shared_ptr<Annotations> annotations;
    std::vector<F32> pixels;
    std::shared_ptr<const MapField> uploadedField;
    MapContext::Uniforms gridView;
    std::vector<Annotations::Entry> gridEntries;
};
}  // namespace

std::vector<Annotations::Entry> MapAnnotationGeometry(std::vector<Annotations::Entry> entries,
                                                       const MapContext& context, const MapField* grid) {
    const auto position = [&](Annotations::Point p) {
        if (!grid) {
            return p;
        }
        return grid->bounds.position({p.x / grid->size.x, p.y / grid->size.y});
    };
    // Chord error grows quadratically with angular span. Limit it to a
    // fraction of one pixel at the camera's closest point to the globe.
    const auto& view = context.view;
    const auto projection = context.globeProjection();
    const F64 height = projection[2];
    const F64 step = std::min(kGridSegmentDegrees,
                              glm::degrees(std::sqrt(2 * height * projection[1] / view.viewportHeight)));
    // The visible cap's depth is at most twice the camera height. Bound
    // its angle conservatively so distant grid edges need no extra detail.
    const F64 radius = glm::degrees(4 * height * std::hypot(projection[0], projection[1]));
    const F64 latitude = std::abs(view.centerLat) + radius;
    const F64 longitude = latitude >= 90 ? 180 : radius / std::cos(glm::radians(latitude));

    for (auto& entry : entries) {
        if (entry.kind == Annotations::Kind::Marker) {
            const auto point = position({entry.x, entry.y});
            entry.x = point.x;
            entry.y = point.y;
            continue;
        }

        // A straight grid edge follows the unwrapped longitude interval,
        // even if its endpoints coincide on the globe. Subdivide before
        // projection so the horizon clipper follows the intended arc.
        const auto space = grid ? Annotations::Space::Pixels : Annotations::Space::Geographic;
        const auto path = Annotations::Outline(entry, space);
        if (path.size() < 2) {
            continue;
        }
        const bool closed = entry.kind != Annotations::Kind::Polyline;
        // Reserve the minimum arcs for every edge first. Spend the rest on
        // the visible region, independent of the number of short edges.
        const auto arcs = [&](Annotations::Point a, Annotations::Point b) {
            if (!grid) {
                return U64{1};
            }
            const auto span = std::max(std::abs(b.x - a.x), std::abs(b.y - a.y));
            return static_cast<U64>(std::clamp(std::ceil(span / kGridArcDegrees), 1.0, 3.0));
        };
        U64 remaining = MapField::MaxSegments;
        for (U64 i = 1; i < path.size(); ++i) {
            remaining -= arcs(position(path[i - 1]), position(path[i]));
        }
        entry.kind = closed ? Annotations::Kind::Polygon : Annotations::Kind::Polyline;
        entry.points.clear();
        for (U64 i = 1; i < path.size(); ++i) {
            const auto a = position(path[i - 1]);
            const auto b = position(path[i]);
            const auto steps = arcs(a, b);
            const auto append = [&](auto&& self, Annotations::Point p, Annotations::Point q) -> void {
                const F64 dx = std::abs(grid ? q.x - p.x : std::remainder(q.x - p.x, 360.0));
                const F64 dy = std::abs(q.y - p.y);
                if (remaining && std::max(dx, dy) > step) {
                    // Geographic paths follow the shortest great-circle arc.
                    // A chord between distant horizon points can cut across
                    // the viewport even when the arc is entirely outside it.
                    const auto mid = grid ? std::optional{Annotations::Point{(p.x + q.x) * 0.5, (p.y + q.y) * 0.5}}
                                          : MapContext::ArcMidpoint(p, q);
                    if (mid && *mid != p && *mid != q &&
                        std::abs(mid->y - view.centerLat) <= radius + (dx + dy) * 0.5 &&
                        std::abs(std::remainder(mid->x - view.centerLon, 360.0)) <= longitude + dx) {
                        --remaining;
                        self(self, p, *mid);
                        self(self, *mid, q);
                        return;
                    }
                }
                entry.points.push_back(p);
            };
            auto start = a;
            for (U64 j = 0; j < steps; ++j) {
                const Annotations::Point end = j + 1 == steps ? b : Annotations::Point{
                    a.x + (b.x - a.x) * (j + 1) / steps,
                    a.y + (b.y - a.y) * (j + 1) / steps,
                };
                append(append, start, end);
                start = end;
            }
        }
        if (!closed) {
            entry.points.push_back(position(path.back()));
        }
    }
    return entries;
}

Result AddMapLayers(Render::Components::GeoMap& map,
                    const std::shared_ptr<const MapState>& state) {
    if (!state) {
        return Result::ERROR;
    }
    return map.addLayer(std::make_shared<RadarLayer>(state));
}

}  // namespace Jetstream::Modules
