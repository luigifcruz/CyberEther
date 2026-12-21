#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(location = 0) in vec2 inLocal;
layout(location = 1) flat in vec4 inColor;
layout(location = 2) flat in vec4 inStyle;
layout(location = 3) in vec2 inPlot;
layout(location = 0) out vec4 outColor;

// Matches Annotations::Symbol.
const int Chevron = 0;
const int Square = 1;
const int Diamond = 2;
const int Hull = 3;
const int Balloon = 4;
const int Tower = 5;
const int Vehicle = 6;
const int Observer = 7;
const int Crosshair = 8;
const int Dot = 9;
const int Arrow = 10;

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
    int symbol = int(inStyle.x);
    float halfWidth = inStyle.z;
    vec2 local = alongHeading(inLocal, inStyle.y);
    vec2 side = vec2(abs(local.x), local.y);
    float distance = 1.0;
    if (symbol == Chevron) {
        distance = segmentDistance(side, vec2(0.0, 0.65), vec2(0.60, -0.45)) - 0.08;
    } else if (symbol == Square) {
        distance = max(abs(inLocal.x), abs(inLocal.y)) - 0.75;
    } else if (symbol == Diamond) {
        float extent = halfWidth > 0.0 ? 1.0 : 0.7;
        distance = abs(abs(local.x) + abs(local.y) - extent) * 0.7071;
        if (halfWidth == 0.0) distance -= 0.07;
    } else if (symbol == Hull) {
        distance = min(min(segmentDistance(side, vec2(0.0, 0.85), vec2(0.36, 0.25)),
                           segmentDistance(side, vec2(0.36, 0.25), vec2(0.36, -0.75))),
                       segmentDistance(side, vec2(0.0, -0.75), vec2(0.36, -0.75))) - 0.08;
    } else if (symbol == Balloon) {
        distance = min(abs(length(inLocal - vec2(0.0, 0.25)) - 0.45),
                       segmentDistance(inLocal, vec2(0.0, -0.2), vec2(0.0, -0.8))) - 0.07;
    } else if (symbol == Tower) {
        vec2 upright = vec2(abs(inLocal.x), inLocal.y);
        distance = min(min(segmentDistance(upright, vec2(0.0, 0.8), vec2(0.55, -0.65)),
                           segmentDistance(upright, vec2(0.0, -0.65), vec2(0.55, -0.65))),
                       segmentDistance(upright, vec2(0.0, 0.8), vec2(0.0, -0.65))) - 0.07;
    } else if (symbol == Vehicle) {
        distance = abs(max(abs(inLocal.x), abs(inLocal.y)) - 0.5) - 0.08;
    } else if (symbol == Observer) {
        distance = min(length(inLocal) - 0.28, abs(length(inLocal) - 0.78) - 0.07);
    } else if (symbol == Crosshair) {
        distance = min(segmentDistance(local, vec2(-1.0, 0.0), vec2(1.0, 0.0)),
                       segmentDistance(local, vec2(0.0, -1.0), vec2(0.0, 1.0)));
    } else if (symbol == Dot) {
        distance = length(inLocal);
        halfWidth = 1.0;
    } else if (symbol == Arrow) {
        distance = min(segmentDistance(local, vec2(0.0, 1.0), vec2(0.0, -1.0)),
                       segmentDistance(side, vec2(0.0, 1.0), vec2(0.65, 0.15)));
    }

    // Stroked markers have a specified width. Silhouettes define their opaque core.
    float footprint = fwidth(distance);
    float alpha = halfWidth > 0.0
        ? strokeCoverage(distance, halfWidth, max(footprint, inStyle.w))
        : symbolCoverage(distance, max(footprint, 0.01));
    if (alpha < 0.01 || any(greaterThan(abs(inPlot), vec2(1.0)))) discard;
    outColor = vec4(inColor.rgb, inColor.a * alpha);
}
