#version 450
#extension GL_ARB_separate_shader_objects : enable

layout(location = 0) in float inDistance;
layout(location = 1) flat in vec4 inColor;
layout(location = 2) flat in float inHalfWidth;
layout(location = 0) out vec4 outColor;

void main() {
    float alpha = clamp(inHalfWidth + 0.5 - abs(inDistance), 0.0, 1.0);
    if (alpha < 0.01) discard;
    outColor = vec4(inColor.rgb, inColor.a * alpha);
}
