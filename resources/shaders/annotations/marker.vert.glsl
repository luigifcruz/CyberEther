#version 450
#extension GL_ARB_separate_shader_objects : enable

layout(set = 0, binding = 0) uniform ScreenUniforms {
    vec2 pixelSize;
    vec2 clip;
} uniforms;

layout(location = 0) in vec2 inQuad;
layout(location = 1) in vec4 inAnchor; // NDC xy, radius in device pixels, clockwise radians
layout(location = 2) in vec4 inColor;
layout(location = 3) in vec4 inStyle; // symbol, stroke in device pixels, surface scale

layout(location = 0) out vec2 outLocal;
layout(location = 1) flat out vec4 outColor;
layout(location = 2) flat out vec4 outStyle;
layout(location = 3) out vec2 outPlot;

void main() {
    float radius = max(inAnchor.z, 1.0e-6);
    float margin = inStyle.y > 0.0 ? 0.7071 * inStyle.y + 1.0 : inStyle.z;
    float reach = radius + margin;
    vec2 ndc = inAnchor.xy + inQuad * reach * uniforms.pixelSize;
    gl_Position = vec4(ndc, 0.0, 1.0);
    outPlot = ndc / uniforms.clip;
    outLocal = inQuad * (reach / radius);
    outColor = inColor;
    outStyle = vec4(inStyle.x, inAnchor.w, 0.5 * inStyle.y / radius, 1.0 / radius);
}
