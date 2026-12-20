#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(location = 0) in vec4 inColor;
layout(location = 1) in float inCoverage;

layout(location = 0) out vec4 outColor;

void main() {
    // Keep the transition inside the existing fringe and preserve opacity.
    float footprint = min(fwidth(inCoverage), 2.0 / 3.0);
    float coverage = edgeCoverage(0.5 - inCoverage, footprint);
    float opacity = inColor.a / max(inCoverage, 1.0e-6);
    outColor = vec4(inColor.rgb, opacity * coverage);
}
