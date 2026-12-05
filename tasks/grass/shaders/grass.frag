#version 450
#extension GL_GOOGLE_include_directive : require

#include "gbuffer.glsl"

layout(location = 0) in vec3 bladeNormal;
layout(location = 1) in vec3 bladeTangent;
layout(location = 2) in vec3 surface;

layout(location = 0) out vec4 albedo;
layout(location = 1) out vec2 normal;
layout(location = 2) out vec4 material;

void main()
{
  vec3 n = normalize(bladeNormal + bladeTangent * surface.x * 0.5);
  normal = encodeNormal(gl_FrontFacing ? n : -n);
  vec3 green = mix(vec3(0.055, 0.15, 0.018), vec3(0.19, 0.31, 0.038), surface.z);
  albedo = vec4(green * mix(0.55, 1.0, surface.y), 1);
  float transmission = mix(0.12, 0.65, smoothstep(0.0, 0.35, abs(surface.x)));
  material = vec4(0.52, 0, mix(0.65, 1.0, surface.y), 1.0 - transmission);
}
