#version 450
#extension GL_ARB_separate_shader_objects : enable

layout(set = 0, binding = 0) uniform ScreenUniforms {
    vec2 pixelSize;
    vec2 clip;
} uniforms;

layout(location = 0) in vec2 inQuad;
layout(location = 1) in vec4 inEndpoints;
layout(location = 2) in vec4 inColor;
layout(location = 3) in vec4 inStyle;
layout(location = 0) out vec2 local;
layout(location = 1) flat out vec4 color;
layout(location = 2) flat out vec2 dimensions;
layout(location = 3) out vec2 plot;

void main() {
    vec2 delta = (inEndpoints.zw - inEndpoints.xy) / uniforms.pixelSize;
    float along = length(delta);
    vec2 axis = along > 0.0 ? delta / along : vec2(1.0, 0.0);
    float radius = inStyle.x * 0.5;
    // Adjacent segments share a miter edge, so translucent joins blend once.
    bool joined = inStyle.w > 0.0;
    float extent = radius + 1.0;
    local = vec2(along * 0.5, extent) * inQuad;
    float slope = inQuad.x < 0.0 ? inStyle.y : inStyle.z;
    local.x += joined ? slope * local.y : extent * inQuad.x;
    vec2 offset = axis * local.x + vec2(-axis.y, axis.x) * local.y;
    vec2 ndc = (inEndpoints.xy + inEndpoints.zw) * 0.5 + offset * uniforms.pixelSize;
    gl_Position = vec4(ndc, 0.0, 1.0);
    plot = ndc / uniforms.clip;
    dimensions = vec2(joined ? -1.0 : along * 0.5, radius);
    color = inColor;
}
