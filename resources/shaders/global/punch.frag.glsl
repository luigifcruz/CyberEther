#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "../common/coverage.glsl"

layout(set = 0, binding = 0) uniform ShaderUniforms {
    vec4 frame;
    vec4 rect;
    vec4 params;
} uniforms;

layout(location = 0) in vec2 inTexcoord;
layout(location = 1) in vec2 inLocal;

layout(location = 0) out vec4 outColor;

void main() {
    float coverage = clipCoverage(inLocal, uniforms.rect.zw, uniforms.params.x);
    outColor = vec4(0.0, 0.0, 0.0, coverage * uniforms.params.y);
}
