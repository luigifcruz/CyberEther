#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(set = 0, binding = 0) uniform ContourUniforms {
    ivec2 size;
    int count;
    float halfWidth;
    vec4 color;
    vec4 transform;
    vec4 globe;
    vec4 clip;
    vec4 levels[8];
} field;

layout(set = 0, binding = 1) readonly buffer FieldBuffer {
    float data[];
};

layout(location = 0) in vec2 ndc;
layout(location = 0) out vec4 outColor;

// Intersect the view ray with the near side of the unit sphere. Work in
// camera-relative angles to keep small rasters stable at high zoom.
vec2 geographicOffset(out bool visible) {
    vec2 ray = ndc * field.globe.xy;
    float height = field.globe.z;
    float k = height * (2.0 + height);
    float discriminant = 1.0 - k * dot(ray, ray);
    visible = discriminant >= 0.0;
    vec2 tangent = ray * (k / (1.0 + height + sqrt(max(discriminant, 0.0))));
    float normal = sqrt(max(1.0 - dot(tangent, tangent), 0.0));
    float c = cos(field.globe.w);
    float s = sin(field.globe.w);
    float east = tangent.x;
    float north = tangent.y;
    float z = normal * c - north * s;
    float horizontal = length(vec2(east, z));
    float difference = z > 0.0 ? east * east / max(horizontal + z, 1e-12) : horizontal - z;
    float latitude = atan(north - s * difference,
                          (normal * s + north * c) * s + horizontal * c);
    float longitude = atan(east, z);
    return degrees(vec2(longitude, latitude));
}

// Screen-space coverage of a level crossing in one linear triangle.
// Put the vertex on the opposite side of the level first.
float triangleCoverage(vec2 a, vec2 b, vec2 c, vec3 values) {
    bvec3 side = greaterThanEqual(values, vec3(0.0));
    if (all(side) || !any(side)) {
        return 0.0;
    }
    if (side.x == side.y) {
        vec2 tmp = a;
        a = c;
        c = tmp;
        values = values.zyx;
    } else if (side.x == side.z) {
        vec2 tmp = a;
        a = b;
        b = tmp;
        values = values.yxz;
    }
    vec2 t = -values.xx / (values.yz - values.xx);
    vec2 start = mix(a, b, t.x);
    vec2 delta = mix(a, c, t.y) - start;
    float fraction = clamp(-dot(start, delta) / max(dot(delta, delta), 1.0e-12), 0.0, 1.0);
    vec2 closest = start + fraction * delta;
    float distance = length(closest);
    float footprint = distance > 0.0 ? (abs(closest.x) + abs(closest.y)) / distance : 1.0;
    return strokeCoverage(distance, field.halfWidth, footprint);
}

// Work in source cells so a peak between screen samples still contributes.
// Clip large magnified cells to the stroke footprint and use the bilinear
// center to connect crossings inside the cell.
float cellCoverage(vec2 lo, vec2 hi, mat2 toScreen, vec4 values) {
    vec2 a = toScreen * lo;
    vec2 b = toScreen * vec2(hi.x, lo.y);
    vec2 c = toScreen * hi;
    vec2 d = toScreen * vec2(lo.x, hi.y);
    vec2 mid = 0.5 * (a + c);
    float mean = dot(values, vec4(0.25));
    float coverage = triangleCoverage(a, b, mid, vec3(values.xy, mean));
    coverage = max(coverage, triangleCoverage(b, c, mid, vec3(values.yz, mean)));
    coverage = max(coverage, triangleCoverage(c, d, mid, vec3(values.zw, mean)));
    return max(coverage, triangleCoverage(d, a, mid, vec3(values.wx, mean)));
}

// Only the four source samples at cell corners are needed. Clamp the
// integer index too, as a large final index may round up in float.
ivec2 sampleIndex(vec2 p) {
    return ivec2(min(uvec2(max(p, vec2(0.0))), uvec2(field.size - 1)));
}

vec4 cellValues(vec2 cell, vec2 stride) {
    ivec2 a = sampleIndex(cell);
    ivec2 b = sampleIndex(cell + stride);
    int row0 = a.y * field.size.x;
    int row1 = b.y * field.size.x;
    return vec4(data[row0 + a.x], data[row0 + b.x], data[row1 + b.x], data[row1 + a.x]);
}

// Interpolate differences from the level so a large shared baseline
// cannot round away a small displacement across a magnified cell.
vec4 levelOffsets(vec4 v, float level, vec2 ref, vec2 lo, vec2 hi) {
    // Leave room for the differences of finite samples near FLT_MAX.
    if (any(greaterThan(abs(v), vec4(1.0e37)))) {
        v *= 0.0625;
        level *= 0.0625;
    }
    vec2 rows = mix(v.xw - level, v.yz - level, ref.x);
    float value = mix(rows.x, rows.y, ref.y);
    float dx = mix(v.y - v.x, v.z - v.w, ref.y);
    float dy = rows.y - rows.x;
    float mixed = (v.z - v.w) - (v.y - v.x);
    vec4 x = vec4(lo.x, hi.x, hi.x, lo.x);
    vec4 y = vec4(lo.yy, hi.yy);
    return value + dx * x + (dy + mixed * x) * y;
}

void main() {
    bool visible = true;
    vec2 size = vec2(field.size);
    vec2 units = size / field.transform.zw;
    vec2 offset = ndc;
    if (field.globe.z > 0.0) {
        offset = geographicOffset(visible);
    }
    // Take derivatives in camera-relative coordinates before adding the
    // position of the grid. At maximum zoom many pixels can share one
    // rounded absolute longitude.
    vec2 dx = dFdx(offset) * units;
    vec2 dy = dFdy(offset) * units;
    offset *= units;
    vec2 anchor = field.transform.xy;
    if (field.globe.z > 0.0) {
        // Only off-center fragments crossing the seam need another wrap.
        float period = (360.0 / field.transform.z) * size.x;
        dx.x -= period * round(dx.x / period);
        dy.x -= period * round(dy.x / period);
        // Measure the distance to each seam before adding the subpixel
        // displacement. Adding it to an absolute longitude can round it away.
        float midpoint = 0.5 * (size.x - 1.0);
        float left = (midpoint - 0.5 * period) - anchor.x;
        float right = (midpoint + 0.5 * period) - anchor.x;
        float displacement = offset.x + field.clip.z;
        if (displacement < left) {
            anchor.x += period;
        } else if (displacement >= right) {
            anchor.x -= period;
        }
    }
    // Keep the view center as the interpolation reference when it is
    // within half a texel. Small offsets must never round into the anchor.
    bvec2 nearby = lessThan(abs(offset), vec2(0.5));
    vec2 center = mix(anchor + offset, anchor, nearby);
    vec2 shift = mix(vec2(0.0), offset, nearby) + field.clip.zw;
    vec2 fromLeft = (center + 0.5) + shift;
    vec2 toRight = (size - 0.5 - center) - shift;
    if (!visible || any(greaterThan(abs(ndc), field.clip.xy)) ||
        any(lessThan(fromLeft, vec2(0.0))) || any(lessThanEqual(toRight, vec2(0.0)))) {
        discard;
    }

    float determinant = dx.x * dy.y - dy.x * dx.y;
    if (determinant == 0.0) {
        discard;
    }
    mat2 toScreen = mat2(dy.y, -dx.y, -dy.x, dx.x) / determinant;
    const float fringe = 0.75 * 1.414214;
    vec2 extent = sqrt(dx * dx + dy * dy) * (field.halfWidth + fringe);
    vec2 lowerEdge = max(-extent, -fromLeft);
    vec2 upperEdge = min(extent, toRight);
    // Bound work when many source samples project to a single pixel.
    const float maxCellRadius = 68.0;
    vec2 stride = max(vec2(1.0), ceil(extent / maxCellRadius));
    vec2 base = floor(center / stride) * stride;
    vec2 origin = base + floor(((center - base) + shift + lowerEdge) / stride) * stride;
    ivec2 count = ivec2(ceil(((center - origin) + shift + upperEdge) / stride));
    float coverage = 0.0;
    for (int y = 0; y < count.y && coverage < 1.0; ++y) {
        for (int x = 0; x < count.x && coverage < 1.0; ++x) {
            vec2 cell = origin + vec2(x, y) * stride;
            vec2 lo = max((cell - center) - shift, lowerEdge);
            vec2 hi = min((cell + stride - center) - shift, upperEdge);
            vec4 values = cellValues(cell, stride);
            if (!all(lessThanEqual(abs(values), vec4(3.402823466e38)))) {
                continue;
            }
            float low = min(min(values.x, values.y), min(values.z, values.w));
            float high = max(max(values.x, values.y), max(values.z, values.w));
            for (int i = 0; i < field.count; ++i) {
                float level = field.levels[i / 4][i % 4];
                if (low < level && level <= high) {
                    vec2 ref = clamp(center - cell, vec2(0.0), stride);
                    vec2 delta = (center - cell - ref) + shift;
                    vec4 distances = levelOffsets(values, level, ref / stride,
                                                  (lo + delta) / stride, (hi + delta) / stride);
                    coverage = max(coverage, cellCoverage(lo, hi, toScreen, distances));
                }
            }
        }
    }
    outColor = vec4(field.color.rgb, field.color.a * coverage);
}
