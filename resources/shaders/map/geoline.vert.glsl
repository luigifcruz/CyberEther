#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "line_clip.glsl"
#include "camera.glsl"

// Quad vertex: x = endpoint selector (0 or 1), y = side (-1 or +1).
layout(location = 0) in vec2 inQuad;

// Instance data: (lon1, lat1, lon2, lat2) in degrees.
layout(location = 1) in vec4 inSegment;
// Continuous projected distance along a reference polyline (logical pixels).
layout(location = 2) in vec2 inDashRange;

layout(location = 0) out float vOffset;
layout(location = 1) out float vDashCoord;

void main() {
    vec3 a = mapSphere(inSegment.xy);
    vec3 b = mapSphere(inSegment.zw);
    vec3 a0 = a;
    vec3 b0 = b;
    if (!clipLineToHorizon(a, b, uniforms.targetNormal.xyz,
                          uniforms.targetNormal.w)) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        vOffset = 0.0;
        vDashCoord = 0.0;
        return;
    }

    vec2 start = projectToNdc(clippedLocal(a, a0, inSegment.xy));
    vec2 end = projectToNdc(clippedLocal(b, b0, inSegment.zw));
    vec2 current = mix(start, end, inQuad.x);

    vec2 pixelToNdc = mapPixelSize();
    vec2 direction = (end - start) / pixelToNdc;
    float segmentLength = length(direction);
    vec2 normal = segmentLength > 1e-7 ? vec2(-direction.y, direction.x) / segmentLength : vec2(0.0);
    float fringe = 1.0 / uniforms.surfaceScale;
    vOffset = (uniforms.lineWidth * 0.5 + fringe) * inQuad.y;
    gl_Position = vec4(current + normal * pixelToNdc * vOffset, 0.0, 1.0);
    vDashCoord = mix(inDashRange.x, inDashRange.y, inQuad.x);
}
