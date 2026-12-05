struct Blade
{
  vec4 rootHeight;
  vec4 shape;
};

layout(push_constant) uniform GrassSettings
{
  mat4 viewProjection;
  vec4 cameraRadius;
  vec4 terrain;
  vec4 wind;
  ivec4 cells;
} grass;
