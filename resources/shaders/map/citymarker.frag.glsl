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
    float background = symbolCoverage(radius - 0.90, footprint);
    float outerRing = symbolCoverage(abs(radius - 0.74) - 0.075, footprint);
    float center = symbolCoverage(radius - 0.20, footprint);
    float foreground = max(outerRing, center);
    float mask = max(background, foreground);
    if (mask < 0.01) discard;
    vec3 color = mix(vec3(0.01, 0.01, 0.01),
                     vec3(1.0, 0.82, 0.34), foreground);
    outColor = vec4(color, mask * vOpacity);
}
