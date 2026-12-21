#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"
#include "camera.glsl"

layout(location = 0) in float vOffset;
layout(location = 1) in float vDashCoord;

layout(location = 0) out vec4 outColor;

void main() {
    // Geographic styles include the inward fade in their width. Keep its
    // midpoint while leaving a full pixel for thin lines when available.
    float pixel = 1.0 / uniforms.surfaceScale;
    float width = min(uniforms.lineWidth, max(pixel, uniforms.lineWidth - 0.75 * pixel));
    float alpha = strokeCoverage(vOffset, width * 0.5, fwidth(vOffset));

    if (uniforms.lineStyle > 0.5) {
        float coord = vDashCoord / max(uniforms.dashScale, 1.0) +
                      uniforms.dashPhase;
        float phase = fract(coord + 0.25) - 0.5;
        alpha *= strokeCoverage(phase, 0.25, fwidth(coord));
    }

    outColor = vec4(uniforms.colorR, uniforms.colorG, uniforms.colorB,
                    alpha * uniforms.lineOpacity);
}
