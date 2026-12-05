#include "GrassRenderer.hpp"
#include "DeferredRenderer.hpp"

#include <etna/BlockingTransferHelper.hpp>
#include <etna/GlobalContext.hpp>
#include <etna/PipelineManager.hpp>
#include <imgui.h>
#include <stb_image.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace
{
constexpr int gridSize = 512;
constexpr std::array<uint32_t, 21> bladeIndices{
  0, 1, 2, 2, 1, 3,
  2, 3, 4, 4, 3, 5,
  4, 5, 6, 6, 5, 7,
  6, 7, 8,
};
}

GrassRenderer::GrassRenderer()
{
  static_assert(sizeof(Settings) == 128);
  auto& ctx = etna::get_context();
  blades = ctx.createBuffer({
    .size = gridSize * gridSize * 2 * sizeof(glm::vec4),
    .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer,
    .name = "grass_instances",
  });
  command = ctx.createBuffer({
    .size = sizeof(vk::DrawIndexedIndirectCommand),
    .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eIndirectBuffer |
      vk::BufferUsageFlagBits::eTransferDst,
    .name = "grass_indirect",
  });
  indices = ctx.createBuffer({
    .size = sizeof(bladeIndices),
    .bufferUsage = vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eTransferDst,
    .name = "grass_indices",
  });

  int width, height, channels;
  std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(stbi_load(
    GRAPHICS_COURSE_RESOURCES_ROOT "/textures/terrain/sparse_grass_mask_1k.jpg",
    &width, &height, &channels, 1), stbi_image_free);
  if (!pixels)
    throw std::runtime_error("Cannot load sparse grass placement mask");

  mask = ctx.createImage({
    .extent = {uint32_t(width), uint32_t(height), 1},
    .name = "grass_mask",
    .format = vk::Format::eR8Unorm,
    .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
  });
  auto commands = ctx.createOneShotCmdMgr();
  size_t bytes = size_t(width) * height;
  etna::BlockingTransferHelper transfer({.stagingSize = bytes});
  transfer.uploadImage(*commands, mask, 0, 0, {reinterpret_cast<const std::byte*>(pixels.get()), bytes});
  transfer.uploadBuffer<uint32_t>(*commands, indices, 0, bladeIndices);
}

void GrassRenderer::loadShaders()
{
  etna::create_program("place_grass", {GRASS_RENDERER_SHADERS_ROOT "grass.comp.spv"});
  etna::create_program("draw_grass", {GRASS_RENDERER_SHADERS_ROOT "grass.vert.spv",
    GRASS_RENDERER_SHADERS_ROOT "grass.frag.spv"});
}

void GrassRenderer::setupPipelines()
{
  auto& manager = etna::get_context().getPipelineManager();
  placement = manager.createComputePipeline("place_grass", {});

  for (size_t i = 0; i < pipelines.size(); ++i)
  {
    etna::GraphicsPipeline::CreateInfo info{};
    info.blendingConfig.logicOp = vk::LogicOp::eCopy;
    info.blendingConfig.attachments.resize(3, info.blendingConfig.attachments.front());
    info.fragmentShaderOutput.colorAttachmentFormats = DeferredRenderer::formats(i != 0);
    info.fragmentShaderOutput.depthAttachmentFormat = vk::Format::eD32Sfloat;
    pipelines[i] = manager.createGraphicsPipeline("draw_grass", info);
  }
}

void GrassRenderer::drawGui()
{
  if (ImGui::CollapsingHeader("Grass", ImGuiTreeNodeFlags_DefaultOpen))
  {
    ImGui::SliderFloat("Grass density", &settings.terrain.w, 0, 1);
    ImGui::SliderFloat("Blade height", &settings.wind.w, 0.15f, 2);
    ImGui::SliderFloat("Grass distance", &settings.cameraRadius.w, 5, 180);
    ImGui::SliderFloat("Wind direction", &direction, -180, 180);
    ImGui::SliderFloat("Wind strength", &settings.wind.y, 0, 1.5f);
    ImGui::SliderFloat("Wind speed", &speed, 0, 5);
  }
}

void GrassRenderer::updateWind(float time)
{
  settings.wind.z += speed * std::clamp(time - previousTime, 0.0f, 0.25f);
  previousTime = time;
}

void GrassRenderer::prepare(vk::CommandBuffer cmd, const etna::Image& heightmap, vk::Sampler heightSampler,
  vk::Sampler maskSampler, const glm::mat4& viewProjection, glm::vec3 camera, glm::vec3 terrain)
{
  settings.viewProjection = viewProjection;
  settings.cameraRadius = glm::vec4(camera, settings.cameraRadius.w);
  settings.terrain = glm::vec4(terrain, settings.terrain.w);
  settings.wind.x = glm::radians(direction);

  glm::vec2 center = (glm::vec2(camera.x, camera.z) / terrain.x + 0.5f) * float(gridSize);
  float radius = settings.cameraRadius.w * gridSize / terrain.x;
  auto first = glm::ivec2(glm::clamp(glm::floor(center - radius), 0.0f, float(gridSize)));
  auto last = glm::ivec2(glm::clamp(glm::ceil(center + radius), 0.0f, float(gridSize)));
  settings.cells = glm::ivec4(first, last - first);

  etna::set_state(cmd, command.get(), vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite);
  etna::flush_barriers(cmd);
  vk::DrawIndexedIndirectCommand indirect{.indexCount = uint32_t(bladeIndices.size())};
  cmd.updateBuffer(command.get(), 0, sizeof(indirect), &indirect);

  etna::set_state(cmd, command.get(), vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
  etna::set_state(cmd, blades.get(), vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageWrite);

  auto program = etna::get_shader_program("place_grass");
  auto set = etna::create_descriptor_set(program.getDescriptorLayoutId(0), cmd, {
    etna::Binding{0, blades.genBinding()},
    etna::Binding{1, command.genBinding()},
    etna::Binding{2, heightmap.genBinding(heightSampler, vk::ImageLayout::eShaderReadOnlyOptimal)},
    etna::Binding{3, mask.genBinding(maskSampler, vk::ImageLayout::eShaderReadOnlyOptimal)},
  });
  etna::flush_barriers(cmd);
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, placement.getVkPipeline());
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, placement.getVkPipelineLayout(), 0, {set.getVkSet()}, {});
  cmd.pushConstants<Settings>(placement.getVkPipelineLayout(), vk::ShaderStageFlagBits::eCompute, 0, {settings});
  cmd.dispatch((settings.cells.z + 7) / 8, (settings.cells.w + 7) / 8, 1);

  etna::set_state(cmd, blades.get(), vk::PipelineStageFlagBits2::eVertexShader, vk::AccessFlagBits2::eShaderStorageRead);
  etna::set_state(cmd, command.get(), vk::PipelineStageFlagBits2::eDrawIndirect, vk::AccessFlagBits2::eIndirectCommandRead);
  etna::set_state(cmd, indices.get(), vk::PipelineStageFlagBits2::eIndexInput, vk::AccessFlagBits2::eIndexRead);
  etna::flush_barriers(cmd);

  drawSet.reset();
  drawSet.emplace(etna::create_descriptor_set(etna::get_shader_program("draw_grass").getDescriptorLayoutId(0),
    cmd, {etna::Binding{0, blades.genBinding()}}));
}

void GrassRenderer::render(vk::CommandBuffer cmd, bool compact)
{
  auto& pipeline = pipelines[compact];
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipeline());
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipelineLayout(), 0,
    {drawSet->getVkSet()}, {});
  cmd.bindIndexBuffer(indices.get(), 0, vk::IndexType::eUint32);
  cmd.pushConstants<Settings>(pipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eVertex, 0, {settings});
  cmd.drawIndexedIndirect(command.get(), 0, 1, sizeof(vk::DrawIndexedIndirectCommand));
}
