#include "gfx/wave_simulation.hpp"

#include "core/log.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace grphx::gfx
{

namespace
{

constexpr VkFormat kSpectrumFormat = VK_FORMAT_R32G32B32A32_SFLOAT; // FFT input needs the range
constexpr VkFormat kOutputFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkPipelineStageFlags2 kShaderStages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

// Barrier on some mip levels of an image that stays in the GENERAL layout.
void mipBarrier(
    VkCommandBuffer cmd,
    VkImage image,
    uint32_t firstMip,
    uint32_t mipCount,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess)
{
    VkImageMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {
        VK_IMAGE_ASPECT_COLOR_BIT, firstMip, mipCount, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

// Compute writes to an image, made visible to the next compute pass.
void computeToCompute(VkCommandBuffer cmd, VkImage image)
{
    mipBarrier(
        cmd,
        image,
        0,
        VK_REMAINING_MIP_LEVELS,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

} // namespace

WaveSimulation::WaveSimulation(Context &context, Bindless &bindless) :
    d_context(context),
    d_bindless(bindless)
{
    // The push constants' layout, as waves.slang reads them (float4s on 16 bytes).
    static_assert(offsetof(Push, wind) == 16 and offsetof(Push, bodies) == 96);
    static_assert(sizeof(Push) <= Bindless::kPushConstantSize);

    VkImageUsageFlags const usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageUsageFlags const outputUsage =
        usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkExtent2D const extent{kSize, kSize};

    d_initial =
        context.createImage(extent, kSpectrumFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT, kCascades);
    d_initialStorage = addLayerStorage(d_initial, kCascades);
    d_initialTexture = bindless.addTextureArray(d_initial.view, VK_IMAGE_LAYOUT_GENERAL);
    for (size_t idx = 0; idx != d_spectrum.size(); ++idx)
    {
        d_spectrum[idx] = context.createImage(
            extent, kSpectrumFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT, 2 * kCascades);
        d_spectrumStorage[idx] = addLayerStorage(d_spectrum[idx], 2 * kCascades);
        d_spectrumTexture[idx] =
            bindless.addTextureArray(d_spectrum[idx].view, VK_IMAGE_LAYOUT_GENERAL);
    }

    // The three outputs' layers take consecutive storage slots, as assembleMain expects.
    for (Image *image : {&d_displacement, &d_derivatives, &d_moments})
        *image = context.createImage(
            extent, kOutputFormat, outputUsage, VK_IMAGE_ASPECT_COLOR_BIT, kCascades, kMips);
    d_outputStorage = addLayerStorage(d_displacement, kCascades);
    uint32_t const derivatives = addLayerStorage(d_derivatives, kCascades);
    uint32_t const moments = addLayerStorage(d_moments, kCascades);
    if (derivatives != d_outputStorage + kCascades or moments != derivatives + kCascades)
        fatal("Wave textures did not get consecutive storage slots");
    d_textures.displacement =
        bindless.addTextureArray(d_displacement.view, VK_IMAGE_LAYOUT_GENERAL);
    d_textures.derivatives = bindless.addTextureArray(d_derivatives.view, VK_IMAGE_LAYOUT_GENERAL);
    d_textures.moments = bindless.addTextureArray(d_moments.view, VK_IMAGE_LAYOUT_GENERAL);

    d_ripples = context.createImage(
        {kRippleSize, kRippleSize},
        kOutputFormat,
        usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        3);
    d_rippleStorage = addLayerStorage(d_ripples, 3);
    d_textures.ripples = bindless.addTextureArray(d_ripples.view, VK_IMAGE_LAYOUT_GENERAL);
    for (size_t idx = 0; idx != kCascades; ++idx)
        d_textures.scales[static_cast<glm::length_t>(idx)] = 1.0f / kTileSizes[idx];
    for (Buffer &buffer : d_bodyBuffers)
        buffer = context.createBuffer(kMaxBodies * sizeof(GpuBody), 0, MemoryUsage::Upload);
}

WaveSimulation::~WaveSimulation()
{
    for (VkImageView view : d_layerViews)
        vkDestroyImageView(d_context.device(), view, nullptr);
    for (Buffer &buffer : d_bodyBuffers)
        d_context.destroyBuffer(buffer);
    for (Image *image :
         {&d_initial,
          &d_spectrum[0],
          &d_spectrum[1],
          &d_displacement,
          &d_derivatives,
          &d_moments,
          &d_ripples})
        d_context.destroyImage(*image);
}

// Registers each layer (mip 0) as a storage image; the shaders address them as first + layer.
uint32_t WaveSimulation::addLayerStorage(Image const &image, uint32_t layers)
{
    uint32_t first = 0;
    for (uint32_t layer = 0; layer != layers; ++layer)
    {
        VkImageView const view = d_context.createLayerView(image, VK_IMAGE_ASPECT_COLOR_BIT, layer);
        d_layerViews.push_back(view);
        uint32_t const index = d_bindless.addStorageImage(view);
        if (layer == 0)
            first = index;
        else if (index != first + layer)
            fatal("Wave textures did not get consecutive storage slots");
    }
    return first;
}

// First use: every image to GENERAL, and zero what carries over between frames (foam, ripples).
void WaveSimulation::clear(VkCommandBuffer cmd)
{
    for (Image const *image :
         {&d_initial,
          &d_spectrum[0],
          &d_spectrum[1],
          &d_displacement,
          &d_derivatives,
          &d_moments,
          &d_ripples})
        imageBarrier(
            cmd,
            image->image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_CLEAR_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkClearColorValue const zero{};
    VkImageSubresourceRange const all{
        VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    for (Image const *image : {&d_moments, &d_ripples})
        vkCmdClearColorImage(cmd, image->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
    // The lower wave mips are first written by blits, while mip zero is written by compute.
    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_CLEAR_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
    d_cleared = true;
}

void WaveSimulation::dispatch(
    VkCommandBuffer cmd, VkPipeline pipeline, Push const &push, glm::uvec3 groups) const
{
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, groups.x, groups.y, groups.z);
}

void WaveSimulation::update(
    RenderSettings const &settings,
    float time,
    glm::vec3 center,
    std::span<WaterBody const> bodies,
    float waterLevel)
{
    float const frameTime = d_lastTime < 0.0f ? 0.0f : std::clamp(time - d_lastTime, 0.0f, 0.1f);
    d_lastTime = time;

    constexpr float kRepeatPeriod = 200.0f; // waves.slang
    glm::vec3 const wind{
        settings.windSpeed, glm::radians(settings.windDirectionDegrees), settings.waveFetch};
    d_rebuildSpectrum = wind != d_spectrumWind;
    d_spectrumWind = wind;
    d_windPush = {};
    d_windPush.size = kSize;
    d_windPush.wind = {wind, std::fmod(time, kRepeatPeriod)};
    d_windPush.tiles = {kTileSizes[0], kTileSizes[1], kTileSizes[2], frameTime};
    d_windPush.shape = {settings.waveChoppiness, settings.waterFoam, 0.9f, 0.0f};
    planRipples(center, bodies, waterLevel, frameTime);
}

void WaveSimulation::record(VkCommandBuffer cmd, WavePipelines const &pipelines)
{
    if (not d_cleared)
        clear(cmd);
    recordWindWaves(cmd, pipelines);
    recordRipples(cmd, pipelines);
}

void WaveSimulation::recordWindWaves(VkCommandBuffer cmd, WavePipelines const &pipelines)
{
    Push push = d_windPush;
    glm::uvec3 const texels{kSize / 8, kSize / 8, kCascades};

    // Mips of last frame's outputs are still being read by last frame's water: wait for it.
    for (Image const *image : {&d_displacement, &d_derivatives, &d_moments})
        mipBarrier(
            cmd,
            image->image,
            0,
            VK_REMAINING_MIP_LEVELS,
            kShaderStages | VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_TRANSFER_WRITE_BIT);

    if (d_rebuildSpectrum)
    {
        push.target = d_initialStorage;
        dispatch(cmd, pipelines.initial, push, texels);
        computeToCompute(cmd, d_initial.image);
    }

    push.source = d_initialTexture;
    push.target = d_spectrumStorage[0];
    dispatch(cmd, pipelines.spectrum, push, texels);
    computeToCompute(cmd, d_spectrum[0].image);

    // Rows from ping into pong, then columns back.
    for (uint32_t pass = 0; pass != 2; ++pass)
    {
        push.source = d_spectrumTexture[pass];
        push.target = d_spectrumStorage[1 - pass];
        push.aux = pass;
        dispatch(cmd, pipelines.fft, push, {kSize, kCascades, 1});
        computeToCompute(cmd, d_spectrum[1 - pass].image);
    }

    push.source = d_spectrumTexture[0];
    push.target = d_outputStorage;
    push.aux = d_textures.moments;
    dispatch(cmd, pipelines.assemble, push, texels);
    recordMips(cmd);
}

// Each output's mip chain, by downscaling with linear filtering, so distant water samples a
// filtered surface and the moments turn into slope variance.
void WaveSimulation::recordMips(VkCommandBuffer cmd)
{
    for (Image const *image : {&d_displacement, &d_derivatives, &d_moments})
    {
        mipBarrier(
            cmd,
            image->image,
            0,
            1,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
        for (uint32_t mip = 1; mip != kMips; ++mip)
        {
            auto const size = [](uint32_t level) { return static_cast<int32_t>(kSize >> level); };
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, kCascades};
            blit.srcOffsets[1] = {size(mip - 1), size(mip - 1), 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, kCascades};
            blit.dstOffsets[1] = {size(mip), size(mip), 1};
            vkCmdBlitImage(
                cmd,
                image->image,
                VK_IMAGE_LAYOUT_GENERAL,
                image->image,
                VK_IMAGE_LAYOUT_GENERAL,
                1,
                &blit,
                VK_FILTER_LINEAR);
            mipBarrier(
                cmd,
                image->image,
                mip,
                1,
                VK_PIPELINE_STAGE_2_BLIT_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_BLIT_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT);
        }
        mipBarrier(
            cmd,
            image->image,
            0,
            VK_REMAINING_MIP_LEVELS,
            VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            kShaderStages,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
}

// The ripple steps since the last frame: fixed steps, so the ripples move at the same speed at
// any frame rate (a few per frame at most: after a hitch they skip ahead instead of catching up).
void WaveSimulation::planRipples(
    glm::vec3 center, std::span<WaterBody const> bodies, float waterLevel, float frameTime)
{
    float const texel = kRippleArea / static_cast<float>(kRippleSize);
    float const courant = kRippleSpeed * kRippleStep / texel;

    // This frame's bodies, with velocities from where they were last frame (none on the first
    // frame, or when the list changed). The GPU still reads the other buffer's frame.
    d_bodyBuffer = 1 - d_bodyBuffer;
    Buffer const &buffer = d_bodyBuffers[d_bodyBuffer];
    size_t const count = std::min(bodies.size(), kMaxBodies);
    bool const tracked = frameTime > 0.0f and d_lastBodies.size() == count;
    auto *gpu = static_cast<GpuBody *>(buffer.mapped);
    for (size_t idx = 0; idx != count; ++idx)
    {
        WaterBody const &body = bodies[idx];
        glm::vec3 const velocity =
            tracked ? (body.base - d_lastBodies[idx]) / frameTime : glm::vec3(0.0f);
        gpu[idx] = {glm::vec4(body.base, body.radius), glm::vec4(velocity, body.height)};
    }
    d_context.flush(buffer);
    d_lastBodies.resize(count);
    for (size_t idx = 0; idx != count; ++idx)
        d_lastBodies[idx] = bodies[idx].base;

    Push push{};
    push.source = d_textures.ripples;
    push.target = d_rippleStorage;
    push.size = kRippleSize;
    push.ripples = {courant * courant, 0.996f, 0.008f, 0.0f};
    push.bodies = buffer.address;
    push.bodyCount = static_cast<uint32_t>(count);
    push.level = waterLevel;
    push.area = {0.0f, 0.0f, kRippleArea, 0.0f};

    d_rippleSteps.clear();
    d_rippleClock = std::min(d_rippleClock + frameTime, 4.0f * kRippleStep);
    while (d_rippleClock >= kRippleStep)
    {
        d_rippleClock -= kRippleStep;
        glm::ivec2 const corner{
            static_cast<int>(std::floor(center.x / texel)) - static_cast<int>(kRippleSize / 2),
            static_cast<int>(std::floor(center.z / texel)) - static_cast<int>(kRippleSize / 2)};
        push.aux = d_rippleLayer;
        push.shift = {glm::vec2(corner - d_rippleCorner), glm::vec2(corner - d_previousCorner)};
        push.area.x = static_cast<float>(corner.x) * texel;
        push.area.y = static_cast<float>(corner.y) * texel;
        d_rippleSteps.push_back(push);
        d_previousCorner = d_rippleCorner;
        d_rippleCorner = corner;
        d_rippleLayer = (d_rippleLayer + 1) % 3;
    }
    d_textures.rippleArea = {
        static_cast<float>(d_rippleCorner.x) * texel,
        static_cast<float>(d_rippleCorner.y) * texel,
        kRippleArea,
        static_cast<float>(d_rippleLayer)};
}

void WaveSimulation::recordRipples(VkCommandBuffer cmd, WavePipelines const &pipelines)
{
    for (Push const &step : d_rippleSteps)
    {
        dispatch(cmd, pipelines.ripples, step, {kRippleSize / 8, kRippleSize / 8, 1});
        computeToCompute(cmd, d_ripples.image);
    }
    mipBarrier(
        cmd,
        d_ripples.image,
        0,
        1,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        kShaderStages,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

} // namespace grphx::gfx
