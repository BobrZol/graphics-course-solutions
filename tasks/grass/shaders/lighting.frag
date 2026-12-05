#version 450
#extension GL_GOOGLE_include_directive : require

#include "deferred_params.glsl"
#include "gbuffer.glsl"
#include "pbr.glsl"
#include "local_lights.glsl"

layout(set = 0, binding = 0) uniform sampler2D albedoBuffer;
layout(set = 0, binding = 1) uniform sampler2D normalBuffer;
layout(set = 0, binding = 2) uniform sampler2D materialBuffer;
layout(set = 0, binding = 3) uniform sampler2D depthBuffer;

layout(set = 0, binding = 6, std430) readonly buffer ClusterLights
{
  uint entries[];
};

layout(set = 0, binding = 10) uniform samplerCube skyMap;

layout(set = 0, binding = 11) uniform sampler2D shadowMap;

layout(location = 0) out vec4 outColor;

float sunlightVisibility(vec3 position, vec3 normal)
{
  if (scene.shadow.z == 0.0)
    return 1.0;

  vec4 projected = scene.lightProjection * vec4(position, 1);
  vec3 p = projected.xyz / projected.w;
  vec2 uv = p.xy * 0.5 + 0.5;

  if (p.z <= 0.0 || p.z >= 1.0 || any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1))))
    return 1.0;

  float bias = scene.shadow.x + scene.shadow.y *
    (1.0 - max(dot(normal, normalize(scene.sun.xyz)), 0.0));
  vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
  int radius = scene.shadow.w > 0.0 ? 2 : 0;
  float visible = 0.0;

  for (int y = -radius; y <= radius; ++y)
    for (int x = -radius; x <= radius; ++x)
    {
      vec2 sampleUV = uv + vec2(x, y) * texel;
      bool outside = any(lessThan(sampleUV, vec2(0))) || any(greaterThan(sampleUV, vec2(1)));
      visible += outside || p.z - bias <= textureLod(shadowMap, sampleUV, 0).r ? 1.0 : 0.0;
    }

  return visible / float((radius * 2 + 1) * (radius * 2 + 1));
}


void main()
{
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  float depth = texelFetch(depthBuffer, pixel, 0).r;

  if (depth >= 1.0)
  {
    vec3 direction = normalize(reconstructPosition(pixel, 1.0) - scene.cameraExposure.xyz);
    vec3 color = textureLod(skyMap, direction, 0).rgb;
    outColor = vec4(color, 1.0);
    return;
  }

  vec3 position = reconstructPosition(pixel, depth);
  vec3 albedo = texelFetch(albedoBuffer, pixel, 0).rgb;
  vec3 n = decodeNormal(texelFetch(normalBuffer, pixel, 0).rg);
  vec4 material = texelFetch(materialBuffer, pixel, 0);
  vec3 v = normalize(scene.cameraExposure.xyz - position);
  float roughness = max(material.r, 0.045);
  float metallic = material.g;

  float visibility = sunlightVisibility(position, n);
  vec3 color = evaluateBRDF(albedo, roughness, metallic, n, v, normalize(scene.sun.xyz)) *
    scene.light.rgb * scene.sun.w * visibility;
  float transmitted = (1.0 - material.a) * max(dot(-n, normalize(scene.sun.xyz)), 0.0);
  color += albedo * transmitted * scene.light.rgb * scene.sun.w * visibility;
  color += albedo * (1.0 - metallic) * material.b * scene.light.w *
    mix(vec3(0.35, 0.4, 0.5), vec3(0.8, 0.9, 1.0), n.y * 0.5 + 0.5);

  uint offset = clusterIndex(pixel, -(scene.view * vec4(position, 1)).z) * 1025;
  uint count = scene.options.y != 0 ? entries[offset] : uint(scene.options.x);

  for (uint i = 0; i < count; ++i)
  {
    uint index = scene.options.y != 0 ? entries[offset + 1 + i] : i;
    LocalLight source = lights[index];
    vec3 delta = source.positionRadius.xyz - position;
    float distanceSquared = dot(delta, delta);
    float radiusSquared = source.positionRadius.w * source.positionRadius.w;

    if (distanceSquared >= radiusSquared)
      continue;

    float falloff = pow(1.0 - distanceSquared / radiusSquared, 2.0) / max(distanceSquared, 1.0);
    vec3 l = delta * inversesqrt(max(distanceSquared, 0.0001));
    color += evaluateBRDF(albedo, roughness, metallic, n, v, l) *
      source.colorIntensity.rgb * source.colorIntensity.w * falloff;
  }

  outColor = vec4(color, 1);
}
