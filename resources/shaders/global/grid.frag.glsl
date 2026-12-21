#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(location = 0) in vec4 fragColor;
layout(location = 1) in vec2 fragNormal;

layout(location = 0) out vec4 outColor;

void main() {
    float offset = 2.0 * fragNormal.y - 1.0;
    float alpha = strokeCoverage(offset, 0.5, fwidth(offset));
    outColor = vec4(fragColor.rgb, fragColor.a * alpha);
}
