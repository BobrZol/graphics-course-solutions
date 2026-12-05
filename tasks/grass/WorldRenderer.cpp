#include "WorldRenderer.hpp"

#include <etna/GlobalContext.hpp>
#include <etna/PipelineManager.hpp>
#include <etna/RenderTargetStates.hpp>
#include <etna/BlockingTransferHelper.hpp>
#include <etna/Profiling.hpp>
#include <glm/ext.hpp>
#include <imgui.h>
#include <stb_image.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>


namespace
{
void generateMipmaps(vk::CommandBuffer cmd, const etna::Image& image)
{
  auto extent = image.getExtent();
  for (uint32_t mip = 1; mip < image.getMipLevelCount(); ++mip)
  {
    etna::set_state(
      cmd, image.get(), vk::PipelineStageFlagBits2::eTransfer,
      vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite,
      vk::ImageLayout::eGeneral, vk::ImageAspectFlagBits::eColor, ForceSetState::eTrue);
    etna::flush_barriers(cmd);

    const auto width = std::max(1u, extent.width / 2);
    const auto height = std::max(1u, extent.height / 2);
    vk::ImageBlit blit{
      .srcSubresource = {
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .mipLevel = mip - 1,
        .layerCount = 4,
      },
      .dstSubresource = {
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .mipLevel = mip,
        .layerCount = 4,
      },
    };
    blit.srcOffsets[1] = vk::Offset3D{
      static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
    blit.dstOffsets[1] = vk::Offset3D{
      static_cast<int32_t>(width), static_cast<int32_t>(height), 1};
    cmd.blitImage(
      image.get(), vk::ImageLayout::eGeneral, image.get(), vk::ImageLayout::eGeneral,
      {blit}, vk::Filter::eLinear);
    extent = vk::Extent3D{width, height, 1};
  }
}
}

WorldRenderer::WorldRenderer()
{
  auto& ctx = etna::get_context();
  shadowMap = ctx.createImage({
    .extent = {4096, 4096, 1},
    .name = "sun_shadow",
    .format = vk::Format::eD32Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
  });
  heightmap = ctx.createImage(etna::Image::CreateInfo{
    .extent = {1024, 1024, 1},
    .name = "terrain_heightmap",
    .format = vk::Format::eR32Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled |
      vk::ImageUsageFlagBits::eTransferSrc,
  });

  heightSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .addressMode = vk::SamplerAddressMode::eClampToEdge,
    .name = "height_sampler",
    .maxLod = 0,
  });

  materialSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .addressMode = vk::SamplerAddressMode::eRepeat,
    .name = "material_sampler",
    .maxLod = 10,
  });

  auto commands = ctx.createOneShotCmdMgr();
  etna::BlockingTransferHelper transfer({.stagingSize = 1024 * 1024 * 4});
  std::vector<uint32_t> meshIndices;
  meshIndices.reserve(256 * 256 * 6);
  for (uint32_t z = 0; z < 256; ++z)
    for (uint32_t x = 0; x < 256; ++x)
    {
      const uint32_t a = z * 257 + x;
      meshIndices.insert(meshIndices.end(), {a, a + 257, a + 1, a + 1, a + 257, a + 258});
    }

  indices = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = meshIndices.size() * sizeof(uint32_t),
    .bufferUsage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndexBuffer,
    .memoryUsage = VMA_MEMORY_USAGE_GPU_ONLY,
    .name = "terrain_indices",
  });

  transfer.uploadBuffer<uint32_t>(*commands, indices, 0, meshIndices);

  const std::array names{"sand_03", "sparse_grass", "rock_06", "snow_01"};
  const std::array suffixes{"diff", "rough", "disp"};
  const std::array images{&albedoMaps, &roughnessMaps, &detailMaps};
  for (size_t map = 0; map < images.size(); ++map)
  {
    *images[map] = ctx.createImage(etna::Image::CreateInfo{
      .extent = {1024, 1024, 1},
      .name = suffixes[map],
      .format = map == 0 ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm,
      .imageUsage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst |
        vk::ImageUsageFlagBits::eTransferSrc,
      .layers = 4,
      .mipLevels = 11,
    });

    for (uint32_t layer = 0; layer < names.size(); ++layer)
    {
      const std::string path = std::string(GRAPHICS_COURSE_RESOURCES_ROOT) +
        "/textures/terrain/" + names[layer] + "_" + suffixes[map] + "_1k.jpg";
      int width = 0;
      int height = 0;
      int channels = 0;
      std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(path.c_str(), &width, &height, &channels, 4), stbi_image_free);
      if (!pixels || width != 1024 || height != 1024)
        throw std::runtime_error("Cannot load 1024x1024 terrain texture: " + path);
      transfer.uploadImage(
        *commands, *images[map], 0, layer,
        {reinterpret_cast<const std::byte*>(pixels.get()), 1024 * 1024 * 4});
    }
  }

  auto cmd = commands->start();
  ETNA_CHECK_VK_RESULT(cmd.begin(vk::CommandBufferBeginInfo{}));
  etna::set_state(cmd, indices.get(), vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite);
  etna::flush_barriers(cmd);
  etna::set_state(cmd, indices.get(), vk::PipelineStageFlagBits2::eVertexInput, vk::AccessFlagBits2::eIndexRead);
  etna::flush_barriers(cmd);

  for (const auto* image : images)
    generateMipmaps(cmd, *image);
  ETNA_CHECK_VK_RESULT(cmd.end());
  commands->submitAndWait(std::move(cmd));
}

void WorldRenderer::allocateResources(glm::uvec2 swapchain_resolution)
{
  resolution = swapchain_resolution;
  deferred.allocateResources(resolution);
}

void WorldRenderer::loadShaders()
{
  grass.loadShaders();
  rocks.loadShaders();
  deferred.loadShaders();
  etna::create_program("terrain_depth", {GRASS_RENDERER_SHADERS_ROOT "static_mesh.vert.spv"});
  etna::create_program(
    "terrain", {GRASS_RENDERER_SHADERS_ROOT "static_mesh.vert.spv",
                GRASS_RENDERER_SHADERS_ROOT "static_mesh.frag.spv"});
  etna::create_program(
    "heightmap", {GRASS_RENDERER_SHADERS_ROOT "heightmap.vert.spv",
                  GRASS_RENDERER_SHADERS_ROOT "heightmap.frag.spv"});
}

void WorldRenderer::setupPipelines(vk::Format swapchain_format)
{
  grass.setupPipelines();
  rocks.setupPipeline();
  shadowRocks.setupPipeline();
  deferred.setupPipelines(swapchain_format);
  auto& manager = etna::get_context().getPipelineManager();
  depthPipeline = manager.createGraphicsPipeline("terrain_depth", {
    .blendingConfig = {.attachments = {}, .logicOp = vk::LogicOp::eCopy},
    .fragmentShaderOutput = {.depthAttachmentFormat = vk::Format::eD32Sfloat},
  });

  for (size_t mode = 0; mode < terrainPipelines.size(); ++mode)
  {
    etna::GraphicsPipeline::CreateInfo info{
      .blendingConfig = {
        .attachments = std::vector<vk::PipelineColorBlendAttachmentState>(3,
          {.colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
            vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA}),
        .logicOp = vk::LogicOp::eCopy,
      },
      .depthConfig = {.depthTestEnable = vk::True, .depthWriteEnable = vk::False,
        .depthCompareOp = vk::CompareOp::eEqual},
      .fragmentShaderOutput = {.colorAttachmentFormats = DeferredRenderer::formats(mode != 0),
        .depthAttachmentFormat = vk::Format::eD32Sfloat},
    };
    terrainPipelines[mode] = manager.createGraphicsPipeline("terrain", info);
  }

  heightmapPipeline = {};
  heightmapPipeline = manager.createGraphicsPipeline("heightmap", etna::GraphicsPipeline::CreateInfo{
    .depthConfig = {.depthTestEnable = vk::False, .depthWriteEnable = vk::False},
    .fragmentShaderOutput = {.colorAttachmentFormats = {vk::Format::eR32Sfloat}},
  });
}

void WorldRenderer::debugInput(const Keyboard& kb)
{
  if (kb[KeyboardKey::kB] == ButtonState::Falling)
    heightmapDirty = true;
}

void WorldRenderer::update(const FramePacket& packet)
{
  grass.updateWind(packet.currentTime);
  deferred.update(packet);
  params.projView = packet.mainCam.projTm(float(resolution.x) / float(resolution.y)) *
    packet.mainCam.viewTm();
  params.cameraExposure = glm::vec4(packet.mainCam.position, params.cameraExposure.w);
}

void WorldRenderer::drawGui()
{
  ImGui::SetNextWindowSize({330, 650}, ImGuiCond_FirstUseEver);
  ImGui::Begin("Terrain");
  ImGui::BeginDisabled(std::getenv("ROCK_BENCHMARK") != nullptr ||
    std::getenv("DEFERRED_BENCHMARK") != nullptr);
  grass.drawGui();
  deferred.drawGui();
  rocks.drawGui();
  if (ImGui::CollapsingHeader("Noise / island", ImGuiTreeNodeFlags_DefaultOpen))
  {
    heightmapDirty |= ImGui::SliderFloat("Frequency", &noiseParams.noise.x, 1, 12);
    heightmapDirty |= ImGui::SliderFloat("Persistence", &noiseParams.noise.y, 0.2f, 0.8f);
    heightmapDirty |= ImGui::SliderFloat("Lacunarity", &noiseParams.noise.z, 1.5f, 3);
    int octaves = static_cast<int>(noiseParams.noise.w);
    heightmapDirty |= ImGui::SliderInt("Octaves", &octaves, 1, 10);
    noiseParams.noise.w = static_cast<float>(octaves);
    int seed = static_cast<int>(noiseParams.island.w);
    heightmapDirty |= ImGui::SliderInt("Seed", &seed, 0, 1000);
    noiseParams.island.w = static_cast<float>(seed);
    heightmapDirty |= ImGui::SliderFloat("Island radius", &noiseParams.island.x, 0.5f, 1);
    heightmapDirty |= ImGui::SliderFloat("Coast width", &noiseParams.island.y, 0.15f, 0.8f);
    heightmapDirty |= ImGui::SliderFloat("Height curve", &noiseParams.island.z, 0.7f, 3);
    ImGui::SliderFloat("Height", &params.terrainSettings.y, 10, 120);
  }
  if (ImGui::CollapsingHeader("Materials", ImGuiTreeNodeFlags_DefaultOpen))
  {
    ImGui::SliderFloat("Texture tiling", &params.terrainSettings.z, 4, 100);
    ImGui::SliderFloat("Height detail", &params.terrainSettings.w, 0, 1);
  }
  if (ImGui::CollapsingHeader("Lighting", ImGuiTreeNodeFlags_DefaultOpen))
  {
    ImGui::SliderFloat("Sun azimuth", &sunAzimuth, -180, 180);
    ImGui::SliderFloat("Sun elevation", &sunElevation, 5, 90);
    ImGui::SliderFloat("Sun intensity", &params.sun.w, 0, 10);
    ImGui::ColorEdit3("Sun color", &params.light.x);
    ImGui::SliderFloat("Ambient", &params.light.w, 0, 1);
    ImGui::SliderFloat("Exposure", &params.cameraExposure.w, 0.2f, 3);
  }
  ImGui::TextUnformatted("WASD: move | R/F: up/down\nRMB: mouse look | Shift: faster\nWheel: FOV | Esc: close");
  ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
  ImGui::EndDisabled();
  ImGui::End();
}

void WorldRenderer::generateHeightmap(vk::CommandBuffer cmd)
{
  etna::RenderTargetState targets(
    cmd, {{0, 0}, {1024, 1024}},
    {{.image = heightmap.get(), .view = heightmap.getView({})}}, {});
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, heightmapPipeline.getVkPipeline());
  cmd.pushConstants<NoiseParams>(
    heightmapPipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eFragment, 0, {noiseParams});
  cmd.draw(3, 1, 0, 0);
  heightmapDirty = false;
}

void WorldRenderer::renderWorld(
  vk::CommandBuffer cmd, vk::Image target_image, vk::ImageView target_image_view)
{
  ETNA_PROFILE_GPU(cmd, renderWorld);
  if (heightmapDirty)
    generateHeightmap(cmd);

  deferred.begin(cmd);
  deferred.timestamp(cmd, 9);
  grass.prepare(cmd, heightmap, heightSampler.get(), materialSampler.get(), params.projView,
    glm::vec3(params.cameraExposure), glm::vec3(params.terrainSettings));
  deferred.timestamp(cmd, 10);
  rocks.upload(cmd, heightmap, heightSampler.get());
  shadowRocks.upload(cmd, heightmap, heightSampler.get());

  const auto shader = etna::get_shader_program("terrain");
  auto set = etna::create_descriptor_set(shader.getDescriptorLayoutId(0), cmd, {
    etna::Binding{0, heightmap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
    etna::Binding{1, albedoMaps.genBinding(materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal,
      {.type = vk::ImageViewType::e2DArray})},
    etna::Binding{2, roughnessMaps.genBinding(materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal,
      {.type = vk::ImageViewType::e2DArray})},
    etna::Binding{3, detailMaps.genBinding(materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal,
      {.type = vk::ImageViewType::e2DArray})},
  });

  auto depthSet = etna::create_descriptor_set(
    etna::get_shader_program("terrain_depth").getDescriptorLayoutId(0), cmd, {
      etna::Binding{0, heightmap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
    });

  {
    etna::RenderTargetState target(cmd, {{0, 0}, {4096, 4096}}, {},
      {.image = shadowMap.get(), .view = shadowMap.getView({})});
    auto shadowParams = params;
    shadowParams.projView = lightProjection;

    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, depthPipeline.getVkPipeline());
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, depthPipeline.getVkPipelineLayout(),
      0, {depthSet.getVkSet()}, {});
    cmd.bindIndexBuffer(indices.get(), 0, vk::IndexType::eUint32);
    cmd.pushConstants<PushConstants>(depthPipeline.getVkPipelineLayout(),
      vk::ShaderStageFlagBits::eVertex, 0, {shadowParams});
    cmd.drawIndexed(256 * 256 * 6, 1, 0, 0, 0);
    shadowRocks.render(cmd, std::as_bytes(std::span{&shadowParams, size_t{1}}), true, deferred.isCompact());
  }

  deferred.timestamp(cmd, 1);

  for (int pass = 0; pass < 2; ++pass)
  {
    const bool depthOnly = pass == 0;
    auto& pipeline = depthOnly ? depthPipeline : terrainPipelines[deferred.isCompact()];
    auto drawParams = params;
    auto stages = depthOnly ? vk::ShaderStageFlagBits::eVertex :
      vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;

    {
      etna::RenderTargetState targets(cmd, {{0, 0}, {resolution.x, resolution.y}},
        depthOnly ? std::vector<etna::RenderTargetState::AttachmentParams>{} : deferred.attachments(),
        deferred.depthAttachment(!depthOnly));
      cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipeline());
      cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
        pipeline.getVkPipelineLayout(), 0, {depthOnly ? depthSet.getVkSet() : set.getVkSet()}, {});
      cmd.bindIndexBuffer(indices.get(), 0, vk::IndexType::eUint32);
      cmd.pushConstants<PushConstants>(pipeline.getVkPipelineLayout(), stages, 0, {drawParams});
      cmd.drawIndexed(256 * 256 * 6, 1, 0, 0, 0);

      drawParams.terrainSettings.y = -1;
      cmd.pushConstants<PushConstants>(pipeline.getVkPipelineLayout(), stages, 0, {drawParams});
      cmd.draw(6, 1, 0, 0);

      drawParams.terrainSettings = params.terrainSettings;
      rocks.render(cmd, std::as_bytes(std::span{&drawParams, size_t{1}}), depthOnly, deferred.isCompact());

      if (!depthOnly)
      {
        deferred.timestamp(cmd, 11);
        grass.render(cmd, deferred.isCompact());
        deferred.timestamp(cmd, 12);
      }
    }

    deferred.timestamp(cmd, pass + 2);
  }

  deferred.finish(cmd, target_image, target_image_view, params.cameraExposure, params.sun, params.light,
    albedoMaps, roughnessMaps, detailMaps, materialSampler.get(), shadowMap, lightProjection);
}

void WorldRenderer::prepareFrame()
{
  deferred.beginFrame();
  rocks.beginFrame();
  shadowRocks.beginFrame();
  if (heightmapDirty)
    heightValues.clear();

  if (!rocks.isGpuMode() && (heightmapDirty || heightValues.empty()))
  {
    auto& ctx = etna::get_context();
    auto device = ctx.getDevice();
    vk::UniqueDeviceMemory memory;
    auto buffer = etna::unwrap_vk_result(device.createBufferUnique(vk::BufferCreateInfo{
      .size = 1024 * 1024 * sizeof(float),
      .usage = vk::BufferUsageFlagBits::eTransferDst,
      .sharingMode = vk::SharingMode::eExclusive,
    }));

    const auto requirements = device.getBufferMemoryRequirements(buffer.get());
    const auto properties = ctx.getPhysicalDevice().getMemoryProperties();
    uint32_t memoryType = 0;
    while (memoryType < properties.memoryTypeCount)
    {
      if ((requirements.memoryTypeBits & (1u << memoryType)) &&
          (properties.memoryTypes[memoryType].propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible))
        break;
      ++memoryType;
    }
    if (memoryType == properties.memoryTypeCount)
      throw std::runtime_error("No host-visible memory for terrain height readback");

    memory = etna::unwrap_vk_result(device.allocateMemoryUnique(vk::MemoryAllocateInfo{
      .allocationSize = requirements.size,
      .memoryTypeIndex = memoryType,
    }));
    ETNA_CHECK_VK_RESULT(device.bindBufferMemory(buffer.get(), memory.get(), 0));

    auto commands = ctx.createOneShotCmdMgr();

    auto cmd = commands->start();
    ETNA_CHECK_VK_RESULT(cmd.begin(vk::CommandBufferBeginInfo{}));
    if (heightmapDirty)
      generateHeightmap(cmd);
    etna::set_state(cmd, heightmap.get(), vk::PipelineStageFlagBits2::eTransfer,
      vk::AccessFlagBits2::eTransferRead, vk::ImageLayout::eTransferSrcOptimal,
      vk::ImageAspectFlagBits::eColor);
    etna::flush_barriers(cmd);

    cmd.copyImageToBuffer(heightmap.get(), vk::ImageLayout::eTransferSrcOptimal, buffer.get(),
      {vk::BufferImageCopy{
        .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
        .imageExtent = {1024, 1024, 1},
      }});

    const vk::MemoryBarrier2 barrier{
      .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
      .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
      .dstStageMask = vk::PipelineStageFlagBits2::eHost,
      .dstAccessMask = vk::AccessFlagBits2::eHostRead,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
    ETNA_CHECK_VK_RESULT(cmd.end());
    commands->submitAndWait(std::move(cmd));

    const void* mapped = etna::unwrap_vk_result(device.mapMemory(memory.get(), 0, vk::WholeSize));
    ETNA_CHECK_VK_RESULT(device.invalidateMappedMemoryRanges(
      {vk::MappedMemoryRange{.memory = memory.get(), .offset = 0, .size = vk::WholeSize}}));

    heightValues.resize(1024 * 1024);
    std::memcpy(heightValues.data(), mapped, heightValues.size() * sizeof(float));
    device.unmapMemory(memory.get());
  }

  const float elevation = glm::radians(sunElevation);
  const float azimuth = glm::radians(sunAzimuth);
  params.sun = glm::vec4(std::cos(elevation) * std::cos(azimuth), std::sin(elevation),
    std::cos(elevation) * std::sin(azimuth), params.sun.w);

  const glm::vec3 center{0, params.terrainSettings.y * 0.5f, 0};
  const float radius = glm::length(glm::vec3(params.terrainSettings.x * 0.5f,
    params.terrainSettings.y * 0.5f, params.terrainSettings.x * 0.5f)) + 30;
  const glm::vec3 sunDirection{params.sun};
  const glm::vec3 up = std::abs(sunDirection.y) > 0.99f ? glm::vec3{0, 0, 1} : glm::vec3{0, 1, 0};
  auto projection = glm::orthoRH_ZO(-radius, radius, -radius, radius, 1.0f, radius * 4);
  projection[1][1] *= -1;
  lightProjection = projection * glm::lookAtRH(center + sunDirection * radius * 2.0f, center, up);

  shadowRocks.useShadowSettings(rocks);
  shadowRocks.update({}, glm::vec2(params.terrainSettings), center, lightProjection);

  rocks.update(heightValues, glm::vec2(params.terrainSettings),
    glm::vec3(params.cameraExposure), params.projView);
}
