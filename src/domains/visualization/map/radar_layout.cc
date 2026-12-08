#include "map_layers.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <glm/glm.hpp>

namespace Jetstream::Modules {

namespace {
std::optional<F32> ProjectHeading(const MapTarget& target,
                                 const Render::Components::MapContext& context,
                                 const Extent2D<F32>& ndc) {
    if (!target.hasVelocity || !std::isfinite(target.heading)) return std::nullopt;

    const F32 lon = glm::radians(target.longitude);
    const F32 lat = glm::radians(target.latitude);
    const F32 heading = glm::radians(target.heading);
    const glm::vec3 north{-std::sin(lat) * std::sin(lon), std::cos(lat),
                           -std::sin(lat) * std::cos(lon)};
    const glm::vec3 east{std::cos(lon), 0.0f, -std::sin(lon)};
    const glm::vec3 tangent = north * std::cos(heading) + east * std::sin(heading);
    const glm::vec4 direction(context.worldViewProjection * glm::dvec4(glm::dvec3(tangent), 0.0));

    // Differentiate clip.xy / clip.w along the local heading. The common
    // positive 1/clip.w factor cancels in atan2; logical pixels account for
    // viewport aspect ratio. This avoids finite-step jitter at high zoom.
    const auto pixel = context.pixelSize();
    const F32 x = (direction.x - ndc.x * direction.w) / pixel.x;
    const F32 y = (direction.y - ndc.y * direction.w) / pixel.y;
    if (!std::isfinite(x) || !std::isfinite(y) || std::hypot(x, y) < 1e-7f) {
        return std::nullopt;
    }
    return std::atan2(x, y);
}
}  // namespace

bool MapTargetVisible(const MapTarget& target) {
    return !target.positionAgeSeconds ||
           (std::isfinite(*target.positionAgeSeconds) &&
            *target.positionAgeSeconds >= 0 && *target.positionAgeSeconds <= MapVisibleSeconds);
}

std::optional<Render::Components::MapContext::Uniforms> MapAutoFit::update(
    std::span<const MapTarget> targets,
    const Render::Components::MapContext& context,
    std::span<const MouseEvent> mouseEvents, U64 now) {
    if (!pending) return std::nullopt;
    for (const auto& event : mouseEvents) {
        if (!std::isfinite(event.position.x) || !std::isfinite(event.position.y)) continue;
        if ((event.type == MouseEventType::Click && event.button == MouseButton::Left) ||
            (event.type == MouseEventType::Scroll &&
             std::isfinite(event.scroll.y) && event.scroll.y != 0.0f) ||
            (event.type == MouseEventType::Zoom &&
             std::isfinite(event.zoom) && event.zoom > 0.0f && event.zoom != 1.0f)) {
            // Yield to map navigation so the view never moves under the pointer.
            pending = false;
            return std::nullopt;
        }
    }

    std::vector<Extent2D<F32>> positions;
    for (const auto& target : targets) {
        if (!MapTargetVisible(target) || !std::isfinite(target.longitude) ||
            !std::isfinite(target.latitude) || std::abs(target.latitude) > 90.0f) continue;
        positions.push_back({target.longitude, target.latitude});
    }
    if (positions.empty()) {
        firstPositionTimestamp.reset();
        return std::nullopt;
    }
    if (!firstPositionTimestamp || now < *firstPositionTimestamp) firstPositionTimestamp = now;
    if (now - *firstPositionTimestamp < CollectionMilliseconds) return std::nullopt;

    // Leave regional context around a single plane or a very tight cluster.
    auto view = context.fitView(positions, 0.2f, 5.0f);
    if (view) pending = false;
    return view;
}

std::string FormatMapDataBlock(const MapTarget& target) {
    std::string identity;
    // The renderer's fonts are ASCII; never let malformed identification text
    // inject extra data-block rows or imply additional decoded fields.
    for (const char c : target.label) {
        if (identity.size() == 8) { identity.clear(); break; }
        if (c >= 'a' && c <= 'z') identity += static_cast<char>(c - 'a' + 'A');
        else if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == ' ') identity += c;
        else { identity.clear(); break; }
    }
    while (!identity.empty() && identity.back() == ' ') identity.pop_back();
    if (identity.empty()) identity = jst::fmt::format("ICAO {:06X}", target.icao);

    // Compact terminal-style notation, not a flight level or assigned altitude:
    // reported altitude in hundreds of feet and ground speed in tens of knots.
    const bool altitudeValid = target.hasAltitude && std::isfinite(target.altitude) &&
                               target.altitude >= -9900 && target.altitude <= 99900;
    const bool speedValid = target.hasVelocity && std::isfinite(target.speed) &&
                            target.speed >= 0 && target.speed <= 9990;
    const auto altitude = altitudeValid
        ? jst::fmt::format("{:03d}", std::lround(target.altitude / 100.0f)) : "---";
    const auto speed = speedValid
        ? jst::fmt::format("{:02d}", std::lround(target.speed / 10.0f)) : "--";
    std::string result = identity + "\n" + altitude + " " + speed;
    if (!target.positionAgeSeconds) result += "\nAGE ?";
    else if (*target.positionAgeSeconds >= MapStaleSeconds) {
        result += jst::fmt::format("\nSTALE {:.0f}s", *target.positionAgeSeconds);
    }
    return result;
}

std::vector<MapScreenTarget> MapVisibleTargets(
    std::span<const MapTarget> targets, const Render::Components::MapContext& context) {
    std::vector<MapScreenTarget> visible;
    visible.reserve(std::min<U64>(targets.size(), MapState::MaxTargets));
    for (U64 i = 0; i < targets.size() && visible.size() < MapState::MaxTargets; ++i) {
        const auto& target = targets[i];
        if (!MapTargetVisible(target)) continue;
        F32 x, y;
        if (!context.projectLonLat(target.longitude, target.latitude, x, y) ||
            std::abs(x) > 1.05f || std::abs(y) > 1.05f) continue;
        visible.push_back({i, {x, y}, ProjectHeading(target, context, {x, y})});
    }
    return visible;
}

std::vector<Extent2D<F32>> MapHistoryDots(
    const MapTarget& target, const Render::Components::MapContext& context) {
    std::vector<Extent2D<F32>> dots;
    F32 x, y;
    if (!MapTargetVisible(target) ||
        !context.projectLonLat(target.longitude, target.latitude, x, y)) return dots;
    Extent2D<F32> previous{x, y};
    const auto pixel = context.pixelSize();
    for (auto it = target.track.rbegin(); it != target.track.rend() && dots.size() < 6; ++it) {
        if (!context.projectLonLat(it->second, it->first, x, y)) continue;
        const F32 distance = std::hypot((x - previous.x) / pixel.x, (y - previous.y) / pixel.y);
        if (distance < 7.0f * MapTrackingScale) continue;
        dots.push_back({x, y});
        previous = {x, y};
    }
    return dots;
}

MapLabelPlacement PlaceMapDataBlock(
    const Extent2D<F32>& anchor, const Extent2D<F32>& size,
    const Extent2D<F32>& viewport, std::span<const MapLabelBox> occupied,
    U8 preferredDirection) {
    static constexpr std::array<Extent2D<F32>, 8> directions = {{
        {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1},
    }};
    MapLabelPlacement best{};
    F32 bestScore = std::numeric_limits<F32>::max();
    for (U8 i = 0; i < directions.size(); ++i) {
        const U8 direction = (preferredDirection + i) % directions.size();
        const auto d = directions[direction];
        constexpr F32 gap = 24.0f * MapTrackingScale, padding = 6.0f;
        MapLabelBox box{
            anchor.x + (d.x > 0 ? gap : d.x < 0 ? -gap - size.x : -size.x * 0.5f),
            anchor.y + (d.y > 0 ? gap : d.y < 0 ? -gap - size.y : -size.y * 0.5f),
            size.x, size.y,
        };
        box.x = std::clamp(box.x, padding, std::max(padding, viewport.x - size.x - padding));
        box.y = std::clamp(box.y, padding, std::max(padding, viewport.y - size.y - padding));
        F32 overlap = 0;
        for (const auto& other : occupied) {
            overlap += std::max(0.0f, std::min(box.x + box.width, other.x + other.width) - std::max(box.x, other.x)) *
                       std::max(0.0f, std::min(box.y + box.height, other.y + other.height) - std::max(box.y, other.y));
        }
        const F32 score = overlap * 1000 + i;
        if (score < bestScore) { best = {box, direction}; bestScore = score; }
        if (overlap == 0) break; // Preserve prior placement whenever it still fits.
    }
    return best;
}

}  // namespace Jetstream::Modules
