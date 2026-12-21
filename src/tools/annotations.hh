#ifndef JETSTREAM_TOOLS_ANNOTATIONS_HH
#define JETSTREAM_TOOLS_ANNOTATIONS_HH

#include <any>
#include <array>
#include <vector>

#include "jetstream/render/components/annotations.hh"

namespace Jetstream::Value {

inline constexpr U64 MaxAnnotationBoxes = 64;
inline constexpr U64 MaxAnnotationLabelCharacters = 48;

struct AnnotationAttribute {
    const char* key;
    Render::Components::Annotations::Kind kind;
    const char* pixelFields;
};

inline constexpr std::array<AnnotationAttribute, 6> AnnotationAttributes = {{
    {"boxes", Render::Components::Annotations::Kind::Box, "x, y, width, and height"},
    {"circles", Render::Components::Annotations::Kind::Circle, "x, y, and a positive radius"},
    {"ellipses", Render::Components::Annotations::Kind::Ellipse, "x, y, and positive width and height"},
    {"markers", Render::Components::Annotations::Kind::Marker, "x and y"},
    {"polylines", Render::Components::Annotations::Kind::Polyline, "at least two coordinate pairs in 'points'"},
    {"polygons", Render::Components::Annotations::Kind::Polygon, "at least three coordinate pairs in 'points'"},
}};

JETSTREAM_API U64 ParseAnnotations(Render::Components::Annotations::Kind kind,
                                   const std::any& value,
                                   Render::Components::Annotations::Space space,
                                   std::vector<Render::Components::Annotations::Entry>& entries);
JETSTREAM_API Render::Components::Annotations::Contours ParseContours(const std::any& value);

}  // namespace Jetstream::Value

#endif  // JETSTREAM_TOOLS_ANNOTATIONS_HH
