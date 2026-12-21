#ifndef JETSTREAM_COMMON_COVERAGE_GLSL
#define JETSTREAM_COMMON_COVERAGE_GLSL

// Signed distance is negative inside. Measure the pixel footprint before
// folding a coordinate with abs() or fract() to avoid zero-width edges.
float edgeCoverage(float signedDistance, float footprint) {
    float width = max(0.75 * footprint, 1.0e-8);
    return 1.0 - smoothstep(-width, width, signedDistance);
}

// Map icons specify the opaque core. Center the transition half a pixel
// outside it so small rings and symbols retain their stroke weight.
float symbolCoverage(float signedDistance, float footprint) {
    return edgeCoverage(signedDistance - 0.5 * footprint, footprint);
}

// Both edges contribute when the stroke is narrower than a pixel.
float strokeCoverage(float offset, float halfWidth, float footprint) {
    float distance = abs(offset);
    return edgeCoverage(distance - halfWidth, footprint) -
           edgeCoverage(distance + halfWidth, footprint);
}

// Image and erase masks must agree at pixel-aligned boundaries. A full
// texel stays opaque through successive compositing passes.
float clipCoverage(vec2 local, vec2 size, float cornerRadius) {
    vec2 halfSize = size * 0.5;
    float radius = clamp(cornerRadius, 0.0, min(halfSize.x, halfSize.y));
    vec2 q = abs(local - halfSize) - (halfSize - vec2(radius));
    float distance = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - radius;
    return clamp(0.5 - distance, 0.0, 1.0);
}

#endif
