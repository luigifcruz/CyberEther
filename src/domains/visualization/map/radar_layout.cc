#include "map_layers.hh"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>

#include <glm/glm.hpp>

#include "jetstream/constants.hh"

namespace Jetstream::Modules {

namespace {
constexpr U64 kAircraftLabelLength = 8;
constexpr U64 kLabelLength = 20;
constexpr U64 kIcaoLength = 6;
constexpr U64 kMmsiLength = 9;
constexpr F32 kMaxAltitude = 999999.0f;
constexpr F32 kMaxSpeed = 99999.0f;
constexpr F64 kEarthRadiusMeters = 6371008.8;

std::optional<U32> IcaoAddress(const std::string& id) {
    U32 address = 0;
    const auto* end = id.data() + id.size();
    const auto [last, error] = std::from_chars(id.data(), end, address, 16);
    if (id.empty() || id.size() > kIcaoLength || error != std::errc() || last != end) {
        return std::nullopt;
    }
    return address;
}

std::string SanitizeLabel(const std::string& text, const bool strict) {
    const U64 maxLength = strict ? kAircraftLabelLength : kLabelLength;
    std::string result;
    // The renderer's fonts are ASCII; never let malformed identification text
    // inject extra data-block rows or imply additional decoded fields.
    for (const char c : text) {
        if (result.size() == maxLength) {
            return std::string();
        }
        if (c >= 'a' && c <= 'z') {
            result += static_cast<char>(c - 'a' + 'A');
        } else if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == ' ') {
            result += c;
        } else if (!strict && c > ' ' && c <= '~') {
            result += c;
        } else {
            return std::string();
        }
    }
    while (!result.empty() && result.back() == ' ') {
        result.pop_back();
    }
    return result;
}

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
    const bool aircraft = target.category == MapCategory::Aircraft;
    std::string identity = SanitizeLabel(target.label, aircraft);
    if (identity.empty()) {
        const auto id = SanitizeLabel(target.id, false);
        const auto address = aircraft ? IcaoAddress(target.id) : std::nullopt;
        if (address) {
            identity = jst::fmt::format("ICAO {:06X}", *address);
        } else if (id.empty()) {
            identity = "TARGET";
        } else if (target.category == MapCategory::Ship && id.size() == kMmsiLength &&
                   std::all_of(id.begin(), id.end(), [](const char c) { return c >= '0' && c <= '9'; })) {
            identity = "MMSI " + id;
        } else {
            identity = id;
        }
    }

    const bool altitudeValid = target.hasAltitude && std::isfinite(target.altitude) &&
                               target.altitude >= -9900 && target.altitude <= (aircraft ? 99900 : kMaxAltitude);
    const bool speedValid = target.hasVelocity && std::isfinite(target.speed) &&
                            target.speed >= 0 && target.speed <= (aircraft ? 9990 : kMaxSpeed);
    std::string result = identity;
    switch (target.category) {
        case MapCategory::Aircraft: {
            // Compact terminal-style notation, not a flight level or assigned altitude:
            // reported altitude in hundreds of feet and ground speed in tens of knots.
            const auto altitude = altitudeValid
                ? jst::fmt::format("{:03d}", std::lround(target.altitude / 100.0f)) : "---";
            const auto speed = speedValid
                ? jst::fmt::format("{:02d}", std::lround(target.speed / 10.0f)) : "--";
            result += "\n" + altitude + " " + speed;
            break;
        }
        case MapCategory::Ship:
            result += speedValid ? jst::fmt::format("\n{:.1f} KT", target.speed) : "\n-- KT";
            break;
        case MapCategory::Balloon:
            result += altitudeValid ? jst::fmt::format("\n{:.0f} FT", target.altitude) : "\n--- FT";
            break;
        case MapCategory::Station:
            break;
        case MapCategory::Vehicle:
        case MapCategory::Generic:
            if (speedValid) {
                result += jst::fmt::format("\n{:.0f} KT", target.speed);
            }
            break;
    }
    if (!target.positionAgeSeconds) result += "\nAGE ?";
    else if (*target.positionAgeSeconds >= MapStaleSeconds) {
        result += jst::fmt::format("\nSTALE {:.0f}s", *target.positionAgeSeconds);
    }
    return result;
}

std::string FormatMapLabel(const std::string& text) {
    return SanitizeLabel(text, false);
}

std::string FormatMapDistance(const F32 meters) {
    if (meters < 1000.0f) {
        return jst::fmt::format("{:.0f} M", meters);
    }
    auto kilometers = jst::fmt::format("{:.1f}", meters / 1000.0f);
    if (kilometers.ends_with(".0")) {
        kilometers.resize(kilometers.size() - 2);
    }
    return kilometers + " KM";
}

std::vector<std::pair<F64, F64>> MapCirclePoints(const F64 latitude, const F64 longitude,
                                                 const F64 radius, const U64 count) {
    std::vector<std::pair<F64, F64>> points;
    if (count == 0 || !std::isfinite(radius) || radius <= 0.0) {
        return points;
    }
    const F64 distance = radius / kEarthRadiusMeters;
    const F64 lat = glm::radians(latitude);
    const F64 lon = glm::radians(longitude);
    points.reserve(count + 1);
    for (U64 i = 0; i <= count; ++i) {
        const F64 bearing = 2.0 * JST_PI * static_cast<F64>(i) / static_cast<F64>(count);
        const F64 nextLat = std::asin(std::sin(lat) * std::cos(distance) +
                                      std::cos(lat) * std::sin(distance) * std::cos(bearing));
        const F64 nextLon = lon + std::atan2(std::sin(bearing) * std::sin(distance) * std::cos(lat),
                                             std::cos(distance) - std::sin(lat) * std::sin(nextLat));
        points.emplace_back(glm::degrees(nextLat), std::remainder(glm::degrees(nextLon), 360.0));
    }
    return points;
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
