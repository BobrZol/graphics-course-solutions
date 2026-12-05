#version 450
#extension GL_GOOGLE_include_directive : require

#include "blade.glsl"

layout(binding = 0, std430) readonly buffer VisibleBlades
{
  Blade blades[];
};

layout(location = 0) out vec3 bladeNormal;
layout(location = 1) out vec3 bladeTangent;
layout(location = 2) out vec3 surface;

vec2 gradient(vec2 cell)
{
  float angle = fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453) * 6.283185;
  return vec2(cos(angle), sin(angle));
}

float gust(vec2 p)
{
  vec2 f = fract(p);
  vec2 cell = floor(p);
  vec2 t = f * f * (3.0 - 2.0 * f);

  return mix(mix(dot(gradient(cell), f), dot(gradient(cell + vec2(1, 0)), f - vec2(1, 0)), t.x),
    mix(dot(gradient(cell + vec2(0, 1)), f - vec2(0, 1)),
        dot(gradient(cell + vec2(1)), f - vec2(1)), t.x), t.y);
}

void main()
{
  Blade blade = blades[gl_InstanceIndex];
  float level = float(gl_VertexIndex / 2) / 4.0;
  float side = gl_VertexIndex == 8 ? 0.0 : float(gl_VertexIndex % 2) * 2.0 - 1.0;
  float height = blade.rootHeight.w;
  vec3 root = blade.rootHeight.xyz;
  vec3 across = vec3(cos(blade.shape.y), 0, sin(blade.shape.y));
  vec2 direction = vec2(cos(grass.wind.x), sin(grass.wind.x));
  float gustValue = gust(root.xz * 0.13 - direction * grass.wind.z * 0.4);
  float sway = 0.4 + gustValue + 0.22 * sin(grass.wind.z + blade.shape.w);
  vec3 bend = vec3(direction.x, 0, direction.y) * grass.wind.y * sway;
  vec3 position = root + across * side * blade.shape.x * (1.0 - level);
  position += height * (vec3(0, level, 0) + bend * level * level);

  bladeNormal = normalize(cross(across, vec3(0, 1, 0) + 2.0 * bend * level));
  bladeTangent = across;
  surface = vec3(side, level, blade.shape.z);
  gl_Position = grass.viewProjection * vec4(position, 1);
}
