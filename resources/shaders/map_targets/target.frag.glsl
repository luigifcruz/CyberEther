#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(location = 0) in vec2 inLocal;
layout(location = 1) flat in vec4 inColor;
layout(location = 2) flat in vec2 inStyle;
layout(location = 0) out vec4 outColor;

float segmentDistance(vec2 p, vec2 a, vec2 b) {
    vec2 d = b - a;
    return length(p - a - d * clamp(dot(p - a, d) / dot(d, d), 0.0, 1.0));
}

vec2 alongHeading(vec2 p, float heading) {
    vec2 forward = vec2(sin(heading), cos(heading));
    vec2 right = vec2(forward.y, -forward.x);
    return vec2(dot(p, right), dot(p, forward));
}

void main() {
    float distance;
    if (inStyle.x < 0.5) {
        // Compact, open directional target. Heading is projected through the
        // globe camera on the CPU, measured clockwise from screen north.
        vec2 local = alongHeading(inLocal, inStyle.y);
        distance = segmentDistance(vec2(abs(local.x), local.y),
                                   vec2(0.0, 0.65), vec2(0.60, -0.45)) - 0.08;
    } else if (inStyle.x < 1.5) {
        distance = max(abs(inLocal.x), abs(inLocal.y)) - 0.75; // history square
    } else if (inStyle.x < 2.5) {
        // No projected heading: a neutral diamond, not a false north heading.
        distance = abs(abs(inLocal.x) + abs(inLocal.y) - 0.7) * 0.7071 - 0.07;
    } else if (inStyle.x < 3.5) {
        vec2 local = alongHeading(inLocal, inStyle.y);
        vec2 side = vec2(abs(local.x), local.y);
        distance = min(min(segmentDistance(side, vec2(0.0, 0.85), vec2(0.36, 0.25)),
                           segmentDistance(side, vec2(0.36, 0.25), vec2(0.36, -0.75))),
                       segmentDistance(side, vec2(0.0, -0.75), vec2(0.36, -0.75))) - 0.08;
    } else if (inStyle.x < 4.5) {
        distance = min(abs(length(inLocal - vec2(0.0, 0.25)) - 0.45),
                       segmentDistance(inLocal, vec2(0.0, -0.2), vec2(0.0, -0.8))) - 0.07;
    } else if (inStyle.x < 5.5) {
        vec2 side = vec2(abs(inLocal.x), inLocal.y);
        distance = min(min(segmentDistance(side, vec2(0.0, 0.8), vec2(0.55, -0.65)),
                           segmentDistance(side, vec2(0.0, -0.65), vec2(0.55, -0.65))),
                       segmentDistance(side, vec2(0.0, 0.8), vec2(0.0, -0.65))) - 0.07;
    } else if (inStyle.x < 6.5) {
        distance = abs(max(abs(inLocal.x), abs(inLocal.y)) - 0.5) - 0.08;
    } else {
        distance = min(length(inLocal) - 0.28, abs(length(inLocal) - 0.78) - 0.07);
    }
    float alpha = symbolCoverage(distance, max(fwidth(distance), 0.01));
    if (alpha < 0.01) discard;
    outColor = vec4(inColor.rgb, inColor.a * alpha);
}
