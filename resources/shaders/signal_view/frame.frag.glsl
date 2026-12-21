#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(location = 0) in vec4 inLine;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform ShaderUniforms {
    vec4 color;
    vec4 lineColor;
} uniforms;

void main() {
    float coverage = strokeCoverage(inLine.x, inLine.y, fwidth(inLine.x));
    vec4 color = mix(uniforms.color, uniforms.lineColor, inLine.w);
    outColor = vec4(color.rgb, color.a * inLine.z * coverage);
}
