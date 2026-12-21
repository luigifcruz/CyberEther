#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"
#include "camera.glsl"

layout(location = 0) in vec2 vLocal;
layout(location = 1) in float vOpacity;

layout(location = 0) out vec4 outColor;

void main() {
    float radius = length(vLocal);
    float footprint = fwidth(radius);
    float background = symbolCoverage(radius - 0.90, footprint);
    float dot = symbolCoverage(radius - 0.52, footprint);
    if (background < 0.01) discard;
    vec3 color = mix(vec3(0.01, 0.01, 0.01),
                     vec3(uniforms.colorR, uniforms.colorG, uniforms.colorB),
                     dot);
    outColor = vec4(color, background * vOpacity);
}
