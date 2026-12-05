#pragma once

#include <etna/Buffer.hpp>
#include <etna/ComputePipeline.hpp>
#include <etna/DescriptorSet.hpp>
#include <etna/GraphicsPipeline.hpp>
#include <etna/Image.hpp>
#include <glm/glm.hpp>
#include <array>
#include <optional>

class GrassRenderer
{
public:
  GrassRenderer();

  void loadShaders();
  void setupPipelines();
  void drawGui();
  void updateWind(float time);
  void prepare(vk::CommandBuffer cmd, const etna::Image& heightmap, vk::Sampler heightSampler,
    vk::Sampler maskSampler, const glm::mat4& viewProjection, glm::vec3 camera, glm::vec3 terrain);
  void render(vk::CommandBuffer cmd, bool compact);

private:
  struct Settings
  {
    glm::mat4 viewProjection{1};
    glm::vec4 cameraRadius{0, 0, 0, 100};
    glm::vec4 terrain{256, 75, 32, 1};
    glm::vec4 wind{0, 0.55f, 0, 1};
    glm::ivec4 cells{};
  } settings;

  float direction = 35;
  float speed = 1.8f;
  float previousTime = 0;
  etna::Image mask;
  etna::Buffer blades;
  etna::Buffer command;
  etna::Buffer indices;
  etna::ComputePipeline placement;
  std::array<etna::GraphicsPipeline, 2> pipelines;
  std::optional<etna::DescriptorSet> drawSet;
};
