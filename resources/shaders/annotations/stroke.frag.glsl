#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(location = 0) in vec2 local;
layout(location = 1) flat in vec4 color;
layout(location = 2) flat in vec2 dimensions;
layout(location = 3) in vec2 plot;
layout(location = 0) out vec4 outColor;

void main() {
    float cap = dimensions.x < 0.0 ? 0.0 : max(abs(local.x) - dimensions.x, 0.0);
    float distance = length(vec2(cap, local.y));
    float footprint = max(fwidth(distance), fwidth(local.y));
    float coverage = strokeCoverage(distance, dimensions.y, footprint);
    if (any(greaterThan(abs(plot), vec2(1.0)))) discard;
    outColor = vec4(color.rgb, color.a * coverage);
}
