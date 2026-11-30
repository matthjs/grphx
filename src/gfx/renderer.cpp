#include "gfx/renderer.hpp"

#include "core/log.hpp"
#include "gfx/pipelines.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <stb_image_write.h>
#include <tracy/Tracy.hpp>

#include <cstddef>
#include <cstring>
#include <vector>

namespace grphx::gfx
{

namespace
{

// --- Data shared with shaders. Must match shaders/common.slang exactly. ---

struct alignas(16) SceneData
{
    glm::mat4 viewProj;
    glm::mat4 invViewProj;
    glm::vec4 cameraPos;
    glm::vec4 sunDir;     // xyz: direction towards the sun
    glm::vec4 sunColor;   // rgb: color * intensity
    glm::vec4 skyZenith;
    glm::vec4 skyHorizon;
    glm::vec4 groundColor;
    glm::vec4 blobShadow; // xyz position, w radius
    float     time;
    float     fogDensity;
    int       shadingStyle;
    int       debugView;
};

// Push constants per shader (max 128 bytes).
struct SkyPush
{
    VkDeviceAddress scene;
};
struct MeshPush
{
    VkDeviceAddress scene;
    VkDeviceAddress vertices;
    glm::mat4       model;
};
struct SkinnedPush
{
    VkDeviceAddress scene;
    VkDeviceAddress vertices;
    VkDeviceAddress joints;
    VkDeviceAddress padding; // shader-side matrices are 16-byte aligned: model starts at 32
    glm::mat4       model;
};
static_assert(offsetof(MeshPush, model) == 16 and offsetof(SkinnedPush, model) == 32);
struct PresentPush
{
    uint32_t hdrTexture;
    uint32_t sampler;
    float    exposure;
    int      tonemapper;
    int      encodeSrgb;
};
static_assert(sizeof(SkinnedPush) <= Bindless::kPushConstantSize);

} // namespace

Renderer::Renderer(Context &context, VkExtent2D windowExtent, bool vsync) :
    d_context(context),
    d_bindless(context),
    d_shaders(GRPHX_SHADER_DIR)
{
    d_swapchain = std::make_unique<Swapchain>(context, windowExtent, vsync);

    // Per-frame command buffers, semaphores and constant buffers.
    for (Frame &frame : d_frames)
    {
        VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = context.graphicsQueueFamily()};
        VK_CHECK(vkCreateCommandPool(context.device(), &poolInfo, nullptr, &frame.commandPool));

        VkCommandBufferAllocateInfo allocInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = frame.commandPool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1};
        VK_CHECK(vkAllocateCommandBuffers(context.device(), &allocInfo, &frame.commandBuffer));

        VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(
            vkCreateSemaphore(context.device(), &semaphoreInfo, nullptr, &frame.imageAvailable));

        frame.sceneData = context.createBuffer(sizeof(SceneData), 0, MemoryUsage::Upload);
        frame.joints = context.createBuffer(kMaxJoints * sizeof(glm::mat4), 0, MemoryUsage::Upload);
    }

    // One timeline semaphore tracks frame completion: frame N signals value N.
    VkSemaphoreTypeCreateInfo timelineInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0};
    VkSemaphoreCreateInfo semaphoreInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &timelineInfo};
    VK_CHECK(vkCreateSemaphore(context.device(), &semaphoreInfo, nullptr, &d_frameTimeline));

    VkQueryPoolCreateInfo queryInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2 * kFramesInFlight};
    VK_CHECK(vkCreateQueryPool(context.device(), &queryInfo, nullptr, &d_timestampPool));

    VkSamplerCreateInfo samplerInfo{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(context.device(), &samplerInfo, nullptr, &d_linearSampler));
    d_linearSamplerIndex = d_bindless.addSampler(d_linearSampler);

    createRenderTargets(d_swapchain->extent());

    if (not reloadShaders())
        fatal(std::format("Initial shader compilation failed:\n{}", d_shaderError));
}

Renderer::~Renderer()
{
    d_context.waitIdle();
    destroyPipelines(d_pipelines);
    destroyRenderTargets();
    for (GpuMesh &mesh : d_meshes)
    {
        d_context.destroyBuffer(mesh.vertices);
        d_context.destroyBuffer(mesh.indices);
    }
    d_context.destroyBuffer(d_captureBuffer);
    vkDestroySampler(d_context.device(), d_linearSampler, nullptr);
    vkDestroyQueryPool(d_context.device(), d_timestampPool, nullptr);
    vkDestroySemaphore(d_context.device(), d_frameTimeline, nullptr);
    for (Frame &frame : d_frames)
    {
        vkDestroySemaphore(d_context.device(), frame.imageAvailable, nullptr);
        vkDestroyCommandPool(d_context.device(), frame.commandPool, nullptr);
        d_context.destroyBuffer(frame.sceneData);
        d_context.destroyBuffer(frame.joints);
    }
    d_swapchain.reset();
}

void Renderer::createRenderTargets(VkExtent2D extent)
{
    // The scene renders into an HDR image; a final pass tonemaps it into the swapchain.
    // (Later this is where upscalers like DLSS/FSR slot in: render small, output big.)
    d_hdrTarget = d_context.createImage(
        extent,
        kHdrFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    d_depthTarget = d_context.createImage(
        extent,
        kDepthFormat,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    // Register in the bindless table once; after a resize, point the same slot at the new image.
    if (d_hdrTextureIndex == kInvalidIndex)
        d_hdrTextureIndex = d_bindless.addSampledImage(d_hdrTarget.view);
    else
        d_bindless.updateSampledImage(d_hdrTextureIndex, d_hdrTarget.view);
}

void Renderer::destroyRenderTargets()
{
    d_context.destroyImage(d_hdrTarget);
    d_context.destroyImage(d_depthTarget);
}

MeshId Renderer::uploadMesh(MeshData const &data)
{
    // Upload memory is GPU-visible host memory (device-local on GPUs with resizable BAR); good
    // enough for now.
    GpuMesh mesh;
    mesh.skinned = data.skinned();
    size_t const vertexBytes = mesh.skinned ? data.skinnedVertices.size() * sizeof(SkinnedVertex)
                                            : data.vertices.size() * sizeof(Vertex);
    void const *vertexData = mesh.skinned ? static_cast<void const *>(data.skinnedVertices.data())
                                          : static_cast<void const *>(data.vertices.data());
    mesh.vertices = d_context.createBuffer(
        vertexBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::Upload);
    std::memcpy(mesh.vertices.mapped, vertexData, vertexBytes);
    d_context.flush(mesh.vertices);

    size_t const indexBytes = data.indices.size() * sizeof(uint32_t);
    mesh.indices =
        d_context.createBuffer(indexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, MemoryUsage::Upload);
    std::memcpy(mesh.indices.mapped, data.indices.data(), indexBytes);
    d_context.flush(mesh.indices);
    mesh.indexCount = static_cast<uint32_t>(data.indices.size());

    d_meshes.push_back(mesh);
    return static_cast<MeshId>(d_meshes.size() - 1);
}

bool Renderer::reloadShaders()
{
    ZoneScoped;
    static constexpr char const *kStages[] = {"vertexMain", "fragmentMain"};

    auto sky = d_shaders.compile("sky", kStages);
    auto mesh = sky ? d_shaders.compile("mesh", kStages) : sky;
    auto skinned = mesh ? d_shaders.compile("skinned", kStages) : mesh;
    auto present = skinned ? d_shaders.compile("present", kStages) : skinned;
    if (not present)
    {
        d_shaderError = present.error();
        log::error("Shader compilation failed:\n{}", d_shaderError);
        return false;
    }

    Pipelines fresh;
    VkPipelineLayout const layout = d_bindless.pipelineLayout();

    GraphicsPipelineDesc desc{};
    desc.vertex = &(*sky)[0];
    desc.fragment = &(*sky)[1];
    desc.colorFormat = kHdrFormat;
    desc.depthFormat = kDepthFormat;
    fresh.sky = createGraphicsPipeline(d_context.device(), layout, desc);

    desc.vertex = &(*mesh)[0];
    desc.fragment = &(*mesh)[1];
    desc.depthTest = true;
    desc.depthWrite = true;
    fresh.mesh = createGraphicsPipeline(d_context.device(), layout, desc);
    desc.polygonMode = VK_POLYGON_MODE_LINE;
    fresh.meshWireframe = createGraphicsPipeline(d_context.device(), layout, desc);

    desc.vertex = &(*skinned)[0];
    desc.fragment = &(*skinned)[1];
    desc.polygonMode = VK_POLYGON_MODE_FILL;
    fresh.skinned = createGraphicsPipeline(d_context.device(), layout, desc);
    desc.polygonMode = VK_POLYGON_MODE_LINE;
    fresh.skinnedWireframe = createGraphicsPipeline(d_context.device(), layout, desc);

    GraphicsPipelineDesc presentDesc{};
    presentDesc.vertex = &(*present)[0];
    presentDesc.fragment = &(*present)[1];
    presentDesc.colorFormat = d_swapchain->format();
    fresh.present = createGraphicsPipeline(d_context.device(), layout, presentDesc);

    d_context.waitIdle(); // old pipelines may still be in use by frames in flight
    destroyPipelines(d_pipelines);
    d_pipelines = fresh;
    d_shaderError.clear();
    log::info("Shaders compiled");
    return true;
}

void Renderer::destroyPipelines(Pipelines &pipelines)
{
    for (VkPipeline pipeline :
         {pipelines.sky,
          pipelines.mesh,
          pipelines.meshWireframe,
          pipelines.skinned,
          pipelines.skinnedWireframe,
          pipelines.present})
        if (pipeline)
            vkDestroyPipeline(d_context.device(), pipeline, nullptr);
    pipelines = {};
}

void Renderer::recreateSwapchain(VkExtent2D extent, bool vsync)
{
    VkFormat const oldFormat = d_swapchain->format();
    d_swapchain->recreate(extent, vsync);
    destroyRenderTargets();
    createRenderTargets(d_swapchain->extent());
    if (d_swapchain->format() != oldFormat)
        reloadShaders(); // the present pipeline depends on the swapchain format
}

void Renderer::render(FrameInput const &input)
{
    ZoneScoped;
    RenderSettings const &settings = *input.settings;

    if (input.windowExtent.width == 0 or input.windowExtent.height == 0)
        return; // minimized

    VkExtent2D const current = d_swapchain->extent();
    if (input.windowExtent.width != current.width or input.windowExtent.height != current.height or
        settings.vsync != d_swapchain->vsync())
        recreateSwapchain(input.windowExtent, settings.vsync);

    ++d_frameNumber;
    uint32_t const slot = d_frameNumber % kFramesInFlight;
    Frame &frame = d_frames[slot];

    // Wait until the GPU finished the frame that last used this slot.
    if (d_frameNumber > kFramesInFlight)
    {
        ZoneScopedN("Wait for GPU");
        uint64_t const waitValue = d_frameNumber - kFramesInFlight;
        VkSemaphoreWaitInfo waitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &d_frameTimeline,
            .pValues = &waitValue};
        VK_CHECK(vkWaitSemaphores(d_context.device(), &waitInfo, UINT64_MAX));

        uint64_t timestamps[2]{};
        if (vkGetQueryPoolResults(
                d_context.device(),
                d_timestampPool,
                slot * 2,
                2,
                sizeof(timestamps),
                timestamps,
                sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            d_gpuFrameMs = static_cast<float>(timestamps[1] - timestamps[0]) *
                d_context.properties().limits.timestampPeriod / 1e6f;
    }

    uint32_t imageIndex = 0;
    VkResult acquire = vkAcquireNextImageKHR(
        d_context.device(),
        d_swapchain->handle(),
        UINT64_MAX,
        frame.imageAvailable,
        VK_NULL_HANDLE,
        &imageIndex);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR)
    {
        --d_frameNumber; // this frame never reaches the GPU, so it must not be waited on later
        recreateSwapchain(input.windowExtent, settings.vsync);
        return;
    }
    if (acquire != VK_SUCCESS and acquire != VK_SUBOPTIMAL_KHR)
        VK_CHECK(acquire);

    // --- Per-frame constants ---
    VkExtent2D const extent = d_swapchain->extent();
    glm::mat4 const viewProj = input.projection * input.view;
    SceneData scene{};
    scene.viewProj = viewProj;
    scene.invViewProj = glm::inverse(viewProj);
    scene.cameraPos = glm::vec4(input.cameraPosition, 1.0f);
    scene.sunDir = glm::vec4(settings.sunDirection(), 0.0f);
    scene.sunColor = glm::vec4(settings.sunColor * settings.sunIntensity, 1.0f);
    scene.skyZenith = glm::vec4(settings.skyZenith, 1.0f);
    scene.skyHorizon = glm::vec4(settings.skyHorizon, 1.0f);
    scene.groundColor = glm::vec4(settings.groundColor, 1.0f);
    scene.blobShadow = input.blobShadow;
    scene.time = input.time;
    scene.fogDensity = settings.fogDensity;
    scene.shadingStyle = static_cast<int>(settings.shadingStyle);
    scene.debugView = static_cast<int>(settings.debugView);
    std::memcpy(frame.sceneData.mapped, &scene, sizeof(scene));
    d_context.flush(frame.sceneData);

    size_t const jointCount = std::min<size_t>(input.joints.size(), kMaxJoints);
    if (jointCount > 0)
    {
        std::memcpy(frame.joints.mapped, input.joints.data(), jointCount * sizeof(glm::mat4));
        d_context.flush(frame.joints);
    }

    // --- Record ---
    VK_CHECK(vkResetCommandPool(d_context.device(), frame.commandPool, 0));
    VkCommandBuffer cmd = frame.commandBuffer;
    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));
    vkCmdResetQueryPool(cmd, d_timestampPool, slot * 2, 2);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, d_timestampPool, slot * 2);

    d_bindless.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

    VkViewport const viewport{
        0.0f,
        0.0f,
        static_cast<float>(extent.width),
        static_cast<float>(extent.height),
        0.0f,
        1.0f};
    VkRect2D const scissor{{0, 0}, extent};

    // Scene pass: sky + meshes into the HDR target.
    imageBarrier(
        cmd,
        d_hdrTarget.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    imageBarrier(
        cmd,
        d_depthTarget.image,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    {
        VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color.imageView = d_hdrTarget.view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; // the sky covers every pixel
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingAttachmentInfo depth{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depth.imageView = d_depthTarget.view;
        depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.clearValue.depthStencil = {0.0f, 0}; // reverse-Z: 0 is infinitely far away

        VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea = scissor;
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        rendering.pDepthAttachment = &depth;
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);

        SkyPush const skyPush{frame.sceneData.address};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.sky);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(skyPush), &skyPush);
        vkCmdDraw(cmd, 3, 1, 0, 0); // fullscreen triangle

        // Opaque geometry. Each draw: pick the pipeline, push the GPU pointers + model matrix, draw
        // indexed.
        VkPipeline bound = VK_NULL_HANDLE;
        for (DrawItem const &draw : input.draws)
        {
            GpuMesh const &mesh = d_meshes[draw.mesh];
            VkPipeline const pipeline = mesh.skinned
                ? (settings.wireframe ? d_pipelines.skinnedWireframe : d_pipelines.skinned)
                : (settings.wireframe ? d_pipelines.meshWireframe : d_pipelines.mesh);
            if (pipeline != bound)
            {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                bound = pipeline;
            }
            if (mesh.skinned)
            {
                SkinnedPush const push{
                    frame.sceneData.address,
                    mesh.vertices.address,
                    frame.joints.address + draw.jointOffset * sizeof(glm::mat4),
                    0,
                    draw.model};
                vkCmdPushConstants(
                    cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            }
            else
            {
                MeshPush const push{frame.sceneData.address, mesh.vertices.address, draw.model};
                vkCmdPushConstants(
                    cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            }
            vkCmdBindIndexBuffer(cmd, mesh.indices.buffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
        }

        vkCmdEndRendering(cmd);
    }

    // Present pass: tonemap HDR into the swapchain image, then draw the dev UI on top.
    VkImage const swapImage = d_swapchain->image(imageIndex);
    imageBarrier(
        cmd,
        d_hdrTarget.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    imageBarrier(
        cmd,
        swapImage,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    {
        VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color.imageView = d_swapchain->view(imageIndex);
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea = scissor;
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);

        bool const unormSwapchain = d_swapchain->format() == VK_FORMAT_B8G8R8A8_UNORM or
            d_swapchain->format() == VK_FORMAT_R8G8B8A8_UNORM;
        PresentPush const push{
            d_hdrTextureIndex,
            d_linearSamplerIndex,
            settings.exposure,
            static_cast<int>(settings.tonemapper),
            unormSwapchain ? 1 : 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.present);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        if (input.overlay)
            input.overlay(cmd);
        vkCmdEndRendering(cmd);
    }

    if (input.capturePath)
    {
        VkDeviceSize const size = VkDeviceSize{extent.width} * extent.height * 4;
        if (d_captureBuffer.size != size)
        {
            d_context.destroyBuffer(d_captureBuffer);
            d_captureBuffer = d_context.createBuffer(
                size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Readback);
        }
        imageBarrier(
            cmd,
            swapImage,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {extent.width, extent.height, 1};
        vkCmdCopyImageToBuffer(
            cmd,
            swapImage,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            d_captureBuffer.buffer,
            1,
            &region);
        imageBarrier(
            cmd,
            swapImage,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_NONE,
            VK_ACCESS_2_NONE);
    }
    else
    {
        imageBarrier(
            cmd,
            swapImage,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_NONE,
            VK_ACCESS_2_NONE);
    }

    vkCmdWriteTimestamp2(
        cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, d_timestampPool, slot * 2 + 1);
    VK_CHECK(vkEndCommandBuffer(cmd));

    // --- Submit: wait for the swapchain image, signal "render finished" + the frame timeline ---
    VkSemaphoreSubmitInfo waitInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = frame.imageAvailable,
        .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT};
    std::array<VkSemaphoreSubmitInfo, 2> signalInfos{{
        {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = d_swapchain->renderFinished(imageIndex),
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
        {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = d_frameTimeline,
         .value = d_frameNumber,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
    }};
    VkCommandBufferSubmitInfo cmdInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
    VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &waitInfo;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdInfo;
    submit.signalSemaphoreInfoCount = static_cast<uint32_t>(signalInfos.size());
    submit.pSignalSemaphoreInfos = signalInfos.data();
    VK_CHECK(vkQueueSubmit2(d_context.graphicsQueue(), 1, &submit, VK_NULL_HANDLE));

    VkSemaphore const renderFinished = d_swapchain->renderFinished(imageIndex);
    VkSwapchainKHR const swapchainHandle = d_swapchain->handle();
    VkPresentInfoKHR present{.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &renderFinished;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchainHandle;
    present.pImageIndices = &imageIndex;
    VkResult const presentResult = vkQueuePresentKHR(d_context.graphicsQueue(), &present);
    if (presentResult == VK_ERROR_OUT_OF_DATE_KHR or presentResult == VK_SUBOPTIMAL_KHR or
        acquire == VK_SUBOPTIMAL_KHR)
        recreateSwapchain(input.windowExtent, settings.vsync);
    else if (presentResult != VK_SUCCESS)
        VK_CHECK(presentResult);

    if (input.capturePath)
    {
        d_context.waitIdle();
        writePng(*input.capturePath, extent, d_swapchain->format());
    }
}

void Renderer::writePng(std::filesystem::path const &path, VkExtent2D extent, VkFormat format)
{
    d_context.invalidate(d_captureBuffer);
    auto *pixels = static_cast<uint8_t *>(d_captureBuffer.mapped);
    bool const bgra = format == VK_FORMAT_B8G8R8A8_UNORM or format == VK_FORMAT_B8G8R8A8_SRGB;
    std::vector<uint8_t> rgba(static_cast<size_t>(extent.width) * extent.height * 4);
    for (size_t i = 0; i < rgba.size(); i += 4)
    {
        rgba[i + 0] = pixels[i + (bgra ? 2 : 0)];
        rgba[i + 1] = pixels[i + 1];
        rgba[i + 2] = pixels[i + (bgra ? 0 : 2)];
        rgba[i + 3] = 255;
    }
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    if (stbi_write_png(
            path.string().c_str(),
            static_cast<int>(extent.width),
            static_cast<int>(extent.height),
            4,
            rgba.data(),
            static_cast<int>(extent.width * 4)))
        log::info("Saved screenshot: {}", path.string());
    else
        log::error("Failed to write screenshot: {}", path.string());
}

} // namespace grphx::gfx
