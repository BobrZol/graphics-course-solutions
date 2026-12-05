
add_executable(grass_renderer
  GrassRenderer.cpp
  main.cpp
  App.cpp
  Renderer.cpp
  WorldRenderer.cpp
  RockRenderer.cpp
  DeferredRenderer.cpp
)

target_link_libraries(grass_renderer
  PRIVATE glfw etna glm::glm wsi gui scene render_utils)

target_add_shaders(grass_renderer
  shaders/grass.comp
  shaders/grass.vert
  shaders/grass.frag
  shaders/static_mesh.frag
  shaders/static_mesh.vert
  shaders/heightmap.vert
  shaders/heightmap.frag
  shaders/rocks.vert
  shaders/rocks.frag
  shaders/rocks.comp
  shaders/exposure.comp
  shaders/post.frag
  shaders/sky.frag
  shaders/lighting.frag
  shaders/decals.frag
  shaders/clusters.comp
)
