#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(location = 0) in vec4 inColor;
layout(location = 1) in vec2 inLine;

layout(location = 0) out vec4 outColor;

void main() {
    float coverage = strokeCoverage(inLine.x, inLine.y, fwidth(inLine.x));
    outColor = vec4(inColor.rgb, inColor.a * coverage);
}
