#include "camera.glsl"

layout(location = 0) in vec2 inQuad;
// Instance: longitude, latitude, logical pixel radius, opacity.
layout(location = 1) in vec4 inMarker;

layout(location = 0) out vec2 vLocal;
layout(location = 1) out float vOpacity;

void main() {
    vec3 p = mapSphere(inMarker.xy);
    if (dot(p, uniforms.targetNormal.xyz) < uniforms.targetNormal.w) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        vLocal = vec2(0.0);
        vOpacity = 0.0;
        return;
    }

    vOpacity = inMarker.w;
    float radius = inMarker.z;
    float reach = radius + 1.0 / uniforms.surfaceScale;
    vLocal = inQuad * (reach / max(radius, 1.0e-6));
    gl_Position = vec4(projectToNdc(mapLocal(inMarker.xy)) + inQuad * reach * mapPixelSize(), 0.0, 1.0);
}
