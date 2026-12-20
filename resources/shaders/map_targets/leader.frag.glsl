#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(location = 0) in float inDistance;
layout(location = 1) flat in vec4 inColor;
layout(location = 2) flat in float inHalfWidth;
layout(location = 0) out vec4 outColor;

void main() {
    float alpha = strokeCoverage(inDistance, inHalfWidth, fwidth(inDistance));
    if (alpha < 0.01) discard;
    outColor = vec4(inColor.rgb, inColor.a * alpha);
}
