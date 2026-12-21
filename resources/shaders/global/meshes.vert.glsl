#version 450
#extension GL_ARB_separate_shader_objects : enable

layout(set = 0, binding = 0) uniform ShaderUniforms {
    vec4 frame;
    vec4 params;
} uniforms;

layout(location = 0) in vec4 inPoint;
layout(location = 1) in vec4 inColor;
layout(location = 2) in vec4 inPlace;

layout(location = 0) out vec4 outColor;
layout(location = 1) out float outCoverage;

void main() {
    vec2 size = max(uniforms.frame.xy, vec2(1.0));
    vec2 position = inPlace.xy + inPoint.xy * inPlace.z;
    gl_Position = vec4(position.x / size.x * 2.0 - 1.0,
                       1.0 - position.y / size.y * 2.0,
                       1.0,
                       1.0);
    // Polyline meshes use transparent vertices for the outer fringe.
    outCoverage = inColor.a > 0.0 ? 1.0 : 0.0;
    outColor = inColor;
}
