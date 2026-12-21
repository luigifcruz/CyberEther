#include "tools/annotations.hh"

#include <algorithm>
#include <cmath>
#include <limits>

#include "jetstream/parser.hh"
#include "jetstream/render/components/text.hh"
#include "tools/value.hh"

namespace Jetstream::Value {

namespace {

using Render::Components::Annotations;
using Kind = Annotations::Kind;
using Symbol = Annotations::Symbol;
using Space = Annotations::Space;

constexpr F64 kMaxStroke = 64.0;
constexpr F64 kMaxMarkerSize = 256.0;
constexpr F64 kMaxLatitude = 90.0;
constexpr F64 kMaxLongitude = 180.0;
constexpr F64 kFullTurn = 360.0;
constexpr U64 kMinPolylinePoints = 2;
constexpr U64 kMinPolygonPoints = 3;
constexpr U64 kRgbLength = 7;
constexpr U64 kRgbaLength = 9;
constexpr F32 kMaxColorByte = 255.0f;

std::optional<ColorRGBA<F32>> ParseHexColor(const std::string& text) {
    if ((text.size() != kRgbLength && text.size() != kRgbaLength) || text[0] != '#') {
        return std::nullopt;
    }
    std::array<F32, 4> channels = {0.0f, 0.0f, 0.0f, 1.0f};
    for (U64 i = 0; i * 2 + 1 < text.size(); ++i) {
        U32 byte = 0;
        for (U64 j = 1 + i * 2; j < 3 + i * 2; ++j) {
            const char c = text[j];
            byte <<= 4;
            if (c >= '0' && c <= '9') {
                byte |= static_cast<U32>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                byte |= static_cast<U32>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                byte |= static_cast<U32>(c - 'A' + 10);
            } else {
                return std::nullopt;
            }
        }
        channels[i] = static_cast<F32>(byte) / kMaxColorByte;
    }
    return ColorRGBA<F32>{channels[0], channels[1], channels[2], channels[3]};
}

std::optional<ColorRGBA<F32>> ParseColor(const std::any& value) {
    if (const auto* text = std::any_cast<std::string>(&value)) {
        return ParseHexColor(*text);
    }
    const auto numbers = AnyNumbers(value);
    if (!numbers || (numbers->size() != 3 && numbers->size() != 4)) {
        return std::nullopt;
    }
    std::array<F32, 4> channels = {0.0f, 0.0f, 0.0f, 1.0f};
    for (U64 i = 0; i < numbers->size(); ++i) {
        const F64 channel = (*numbers)[i];
        if (!std::isfinite(channel)) {
            return std::nullopt;
        }
        channels[i] = std::clamp(static_cast<F32>(channel), 0.0f, 1.0f);
    }
    return ColorRGBA<F32>{channels[0], channels[1], channels[2], channels[3]};
}

std::optional<F64> Number(const Parser::Map& map, const std::string& key,
                          std::optional<F64> fallback = {}) {
    if (!map.contains(key)) {
        return fallback;
    }
    auto number = AnyNumber(map.at(key));
    if (!number || std::abs(*number) > std::numeric_limits<F32>::max()) {
        return std::nullopt;
    }

    return number;
}

bool ReadStyle(const Parser::Map& map, Annotations::Style& style) {
    if (map.contains("color")) {
        const auto color = ParseColor(map.at("color"));
        if (!color) {
            return false;
        }
        style.color = *color;
    }

    const auto stroke = Number(map, "stroke", style.stroke);
    const auto opacity = Number(map, "opacity", 1.0);
    if (!stroke || *stroke <= 0 || *stroke > kMaxStroke || !opacity || *opacity < 0 || *opacity > 1) {
        return false;
    }
    style.stroke = static_cast<F32>(*stroke);
    style.color.a *= static_cast<F32>(*opacity);

    return true;
}

bool ValidPoint(F64 x, F64 y, Space space) {
    if (space == Space::Geographic) {
        return std::abs(x) <= kMaxLongitude && std::abs(y) <= kMaxLatitude;
    }

    return std::abs(x) <= std::numeric_limits<F32>::max() && std::abs(y) <= std::numeric_limits<F32>::max();
}

std::optional<Annotations::Entry> ParseEntry(Kind kind, const std::any& value, Space space) {
    const auto* map = std::any_cast<Parser::Map>(&value);
    Annotations::Entry entry;
    entry.kind = kind;
    if (!map || !ReadStyle(*map, entry)) {
        return std::nullopt;
    }
    if (map->contains("label")) {
        const auto* label = std::any_cast<std::string>(&map->at("label"));
        if (!label) {
            return std::nullopt;
        }
        entry.label = label->substr(0, Render::Components::Text::Unicode::Advance(*label, 0, MaxAnnotationLabelCharacters));
    }

    const bool geographic = space == Space::Geographic;
    if (kind == Kind::Polygon || kind == Kind::Polyline) {
        if (!map->contains("points")) {
            return std::nullopt;
        }
        const auto* path = std::any_cast<Parser::Sequence>(&map->at("points"));
        if (!path || path->size() < (kind == Kind::Polygon ? kMinPolygonPoints : kMinPolylinePoints) ||
            path->size() > Annotations::MaxPoints) {
            return std::nullopt;
        }
        for (const auto& item : *path) {
            auto point = AnyNumbers(item);
            if (!point || point->size() != 2) {
                return std::nullopt;
            }
            const F64 x = (*point)[geographic ? 1 : 0];
            const F64 y = (*point)[geographic ? 0 : 1];
            if (!ValidPoint(x, y, space)) {
                return std::nullopt;
            }
            entry.points.push_back({x, y});
        }
        return entry;
    }

    const auto x = Number(*map, geographic ? "longitude" : "x");
    const auto y = Number(*map, geographic ? "latitude" : "y");
    const auto rotation = Number(*map, "rotation", 0.0);
    if (!x || !y || !ValidPoint(*x, *y, space) || !rotation) {
        return std::nullopt;
    }
    entry.x = *x;
    entry.y = *y;
    entry.rotation = std::remainder(*rotation, kFullTurn);

    if (kind == Kind::Marker) {
        const auto size = Number(*map, "size", entry.size);
        if (!size || *size <= 0 || *size > kMaxMarkerSize) {
            return std::nullopt;
        }
        entry.size = static_cast<F32>(*size);
        if (map->contains("symbol")) {
            const auto* symbol = std::any_cast<std::string>(&map->at("symbol"));
            if (!symbol) {
                return std::nullopt;
            }
            if (*symbol == "diamond") {
                entry.symbol = Symbol::Diamond;
            } else if (*symbol == "dot") {
                entry.symbol = Symbol::Dot;
            } else if (*symbol == "arrow") {
                entry.symbol = Symbol::Arrow;
            } else if (*symbol != "crosshair") {
                return std::nullopt;
            }
        }
    } else if (kind == Kind::Circle) {
        const auto radius = Number(*map, "radius");
        if (!radius || *radius <= 0) {
            return std::nullopt;
        }
        entry.width = entry.height = 2 * *radius;
    } else {
        const auto width = Number(*map, "width");
        const auto height = Number(*map, "height");
        if (!width || !height || *width < 0 || *height < 0 ||
            (kind == Kind::Ellipse && (*width == 0 || *height == 0))) {
            return std::nullopt;
        }
        entry.width = *width;
        entry.height = *height;
    }

    return entry;
}

}  // namespace

U64 ParseAnnotations(Kind kind,
                     const std::any& value,
                     Space space,
                     std::vector<Annotations::Entry>& entries) {
    if (!value.has_value()) {
        return 0;
    }

    U64 boxes = kind == Kind::Box ? std::ranges::count(entries, Kind::Box, &Annotations::Entry::kind) : 0;
    U64 rejected = 0;
    auto append = [&](const std::any& item) {
        if (entries.size() < Annotations::MaxEntries && (kind != Kind::Box || boxes < MaxAnnotationBoxes)) {
            if (auto entry = ParseEntry(kind, item, space)) {
                entries.push_back(std::move(*entry));
                if (kind == Kind::Box) {
                    ++boxes;
                }
                return;
            }
        }
        ++rejected;
    };
    if (const auto* sequence = std::any_cast<Parser::Sequence>(&value)) {
        for (const auto& item : *sequence) {
            append(item);
        }
    } else {
        append(value);
    }

    return rejected;
}

Annotations::Contours ParseContours(const std::any& value) {
    const auto* map = std::any_cast<Parser::Map>(&value);
    Annotations::Contours result;
    if (!map || !map->contains("levels") || !ReadStyle(*map, result)) {
        return {};
    }
    const auto levels = AnyNumbers(map->at("levels"));
    if (!levels || levels->empty() || levels->size() > Annotations::MaxLevels) {
        return {};
    }
    for (const auto level : *levels) {
        if (!std::isfinite(level) || std::abs(level) > std::numeric_limits<F32>::max()) {
            return {};
        }
        result.levels.push_back(static_cast<F32>(level));
    }

    return result;
}

}  // namespace Jetstream::Value
