#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(set = 0, binding = 0) uniform ShaderUniforms {
    mat4 transform;
    vec2 thickness;
    float zoom;
    uint numberOfPoints;
    vec4 traceColor;
} uniforms;

layout(location = 0) in vec2 fragNormal;

layout(location = 0) out vec4 outColor;

void main() {
    vec3 color = uniforms.traceColor.rgb;

    float offset = length(fragNormal);
    float footprint = length(dFdx(fragNormal)) + length(dFdy(fragNormal));
    float lineAlpha = strokeCoverage(offset, 0.5, footprint);
    float haloAlpha = smoothstep(0.0, 0.5, 1.0 - offset) * 0.15;
    outColor = vec4(color, max(lineAlpha, haloAlpha));
}
