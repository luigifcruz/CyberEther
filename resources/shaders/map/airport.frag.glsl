#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(location = 0) in vec2 vLocal;
layout(location = 1) in float vOpacity;

layout(location = 0) out vec4 outColor;

void main() {
    float radius = length(vLocal);
    float footprint = fwidth(radius);
    float ring = symbolCoverage(abs(radius - 0.72) - 0.08, footprint);
    float cross = symbolCoverage(min(abs(vLocal.x), abs(vLocal.y)) - 0.08, footprint);
    float mask = max(ring, cross * edgeCoverage(radius - 0.60, footprint));
    if (mask < 0.01) discard;
    outColor = vec4(0.95, 0.78, 0.40, mask * vOpacity);
}
