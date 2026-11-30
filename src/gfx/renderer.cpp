#include "gfx/renderer.hpp"

#include "core/log.hpp"
#include "gfx/pipelines.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <stb_image_write.h>
#include <tracy/Tracy.hpp>

#include <cstddef>
#include <cstring>
#include <vector>

namespace grphx::gfx {

namespace {

// --- Data shared with shaders. Must match shaders/common.slang exactly. ---

struct alignas(16) SceneData {
    glm::mat4 viewProj;
    glm::mat4 invViewProj;
    glm::vec4 cameraPos;
    glm::vec4 sunDir;     // xyz: direction towards the sun
    glm::vec4 sunColor;   // rgb: color * intensity
    glm::vec4 skyZenith;
    glm::vec4 skyHorizon;
    glm::vec4 groundColor;
    glm::vec4 blobShadow; // xyz position, w radius
    float time;
    float fogDensity;
    int shadingStyle;
    int debugView;
};

// Push constants per shader (max 128 bytes).
struct SkyPush {
    VkDeviceAddress scene;
};
struct MeshPush {
    VkDeviceAddress scene;
    VkDeviceAddress vertices;
    glm::mat4 model;
};
struct SkinnedPush {
    VkDeviceAddress scene;
    VkDeviceAddress vertices;
    VkDeviceAddress joints;
    alignas(16) glm::mat4 model; // shader-side matrices are 16-byte aligned: offset 32, not 24
};
static_assert(offsetof(MeshPush, model) == 16 && offsetof(SkinnedPush, model) == 32);
struct PresentPush {
    uint32_t hdrTexture;
    uint32_t sampler;
    float exposure;
    int tonemapper;
    int encodeSrgb;
};
static_assert(sizeof(SkinnedPush) <= Bindless::kPushConstantSize);

} // namespace

Renderer::Renderer(Context& context, VkExtent2D windowExtent, bool vsync)
    : context_(context), bindless_(context), shaders_(GRPHX_SHADER_DIR) {
    swapchain_ = std::make_unique<Swapchain>(context, windowExtent, vsync);

    // Per-frame command buffers, semaphores and constant buffers.
    for (Frame& frame : frames_) {
        VkCommandPoolCreateInfo poolInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                         .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
                                         .queueFamilyIndex = context.graphicsQueueFamily};
        VK_CHECK(vkCreateCommandPool(context.device, &poolInfo, nullptr, &frame.commandPool));

        VkCommandBufferAllocateInfo allocInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                              .commandPool = frame.commandPool,
                                              .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                              .commandBufferCount = 1};
        VK_CHECK(vkAllocateCommandBuffers(context.device, &allocInfo, &frame.commandBuffer));

        VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(context.device, &semaphoreInfo, nullptr, &frame.imageAvailable));

        frame.sceneData = context.createBuffer(sizeof(SceneData), 0, MemoryUsage::Upload);
        frame.joints = context.createBuffer(kMaxJoints * sizeof(glm::mat4), 0, MemoryUsage::Upload);
    }

    // One timeline semaphore tracks frame completion: frame N signals value N.
    VkSemaphoreTypeCreateInfo timelineInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                           .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
                                           .initialValue = 0};
    VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &timelineInfo};
    VK_CHECK(vkCreateSemaphore(context.device, &semaphoreInfo, nullptr, &frameTimeline_));

    VkQueryPoolCreateInfo queryInfo{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                    .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                    .queryCount = 2 * kFramesInFlight};
    VK_CHECK(vkCreateQueryPool(context.device, &queryInfo, nullptr, &timestampPool_));

    VkSamplerCreateInfo samplerInfo{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(context.device, &samplerInfo, nullptr, &linearSampler_));
    linearSamplerIndex_ = bindless_.addSampler(linearSampler_);

    createRenderTargets(swapchain_->extent());

    if (!reloadShaders())
        fatal(std::format("Initial shader compilation failed:\n{}", shaderError_));
}

Renderer::~Renderer() {
    context_.waitIdle();
    destroyPipelines(pipelines_);
    destroyRenderTargets();
    for (GpuMesh& mesh : meshes_) {
        context_.destroyBuffer(mesh.vertices);
        context_.destroyBuffer(mesh.indices);
    }
    context_.destroyBuffer(captureBuffer_);
    vkDestroySampler(context_.device, linearSampler_, nullptr);
    vkDestroyQueryPool(context_.device, timestampPool_, nullptr);
    vkDestroySemaphore(context_.device, frameTimeline_, nullptr);
    for (Frame& frame : frames_) {
        vkDestroySemaphore(context_.device, frame.imageAvailable, nullptr);
        vkDestroyCommandPool(context_.device, frame.commandPool, nullptr);
        context_.destroyBuffer(frame.sceneData);
        context_.destroyBuffer(frame.joints);
    }
    swapchain_.reset();
}

void Renderer::createRenderTargets(VkExtent2D extent) {
    // The scene renders into an HDR image; a final pass tonemaps it into the swapchain.
    // (Later this is where upscalers like DLSS/FSR slot in: render small, output big.)
    hdrTarget_ = context_.createImage(extent, kHdrFormat,
                                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                      VK_IMAGE_ASPECT_COLOR_BIT);
    depthTarget_ = context_.createImage(extent, kDepthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                        VK_IMAGE_ASPECT_DEPTH_BIT);
    // Register in the bindless table once; after a resize, point the same slot at the new image.
    if (hdrTextureIndex_ == kInvalidIndex)
        hdrTextureIndex_ = bindless_.addSampledImage(hdrTarget_.view);
    else
        bindless_.updateSampledImage(hdrTextureIndex_, hdrTarget_.view);
}

void Renderer::destroyRenderTargets() {
    context_.destroyImage(hdrTarget_);
    context_.destroyImage(depthTarget_);
}

MeshId Renderer::uploadMesh(const MeshData& data) {
    // Upload memory is GPU-visible host memory (device-local on GPUs with resizable BAR); good enough for now.
    GpuMesh mesh;
    mesh.skinned = data.skinned();
    const size_t vertexBytes =
        mesh.skinned ? data.skinnedVertices.size() * sizeof(SkinnedVertex) : data.vertices.size() * sizeof(Vertex);
    const void* vertexData = mesh.skinned ? static_cast<const void*>(data.skinnedVertices.data())
                                          : static_cast<const void*>(data.vertices.data());
    mesh.vertices = context_.createBuffer(vertexBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::Upload);
    std::memcpy(mesh.vertices.mapped, vertexData, vertexBytes);
    context_.flush(mesh.vertices);

    const size_t indexBytes = data.indices.size() * sizeof(uint32_t);
    mesh.indices = context_.createBuffer(indexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, MemoryUsage::Upload);
    std::memcpy(mesh.indices.mapped, data.indices.data(), indexBytes);
    context_.flush(mesh.indices);
    mesh.indexCount = static_cast<uint32_t>(data.indices.size());

    meshes_.push_back(mesh);
    return static_cast<MeshId>(meshes_.size() - 1);
}

bool Renderer::reloadShaders() {
    ZoneScoped;
    static constexpr const char* kStages[] = {"vertexMain", "fragmentMain"};

    auto sky = shaders_.compile("sky", kStages);
    auto mesh = sky ? shaders_.compile("mesh", kStages) : sky;
    auto skinned = mesh ? shaders_.compile("skinned", kStages) : mesh;
    auto present = skinned ? shaders_.compile("present", kStages) : skinned;
    if (!present) {
        shaderError_ = present.error();
        log::error("Shader compilation failed:\n{}", shaderError_);
        return false;
    }

    Pipelines fresh;
    const VkPipelineLayout layout = bindless_.pipelineLayout();

    GraphicsPipelineDesc desc{};
    desc.vertex = &(*sky)[0];
    desc.fragment = &(*sky)[1];
    desc.colorFormat = kHdrFormat;
    desc.depthFormat = kDepthFormat;
    fresh.sky = createGraphicsPipeline(context_.device, layout, desc);

    desc.vertex = &(*mesh)[0];
    desc.fragment = &(*mesh)[1];
    desc.depthTest = true;
    desc.depthWrite = true;
    fresh.mesh = createGraphicsPipeline(context_.device, layout, desc);
    desc.polygonMode = VK_POLYGON_MODE_LINE;
    fresh.meshWireframe = createGraphicsPipeline(context_.device, layout, desc);

    desc.vertex = &(*skinned)[0];
    desc.fragment = &(*skinned)[1];
    desc.polygonMode = VK_POLYGON_MODE_FILL;
    fresh.skinned = createGraphicsPipeline(context_.device, layout, desc);
    desc.polygonMode = VK_POLYGON_MODE_LINE;
    fresh.skinnedWireframe = createGraphicsPipeline(context_.device, layout, desc);

    GraphicsPipelineDesc presentDesc{};
    presentDesc.vertex = &(*present)[0];
    presentDesc.fragment = &(*present)[1];
    presentDesc.colorFormat = swapchain_->format();
    fresh.present = createGraphicsPipeline(context_.device, layout, presentDesc);

    context_.waitIdle(); // old pipelines may still be in use by frames in flight
    destroyPipelines(pipelines_);
    pipelines_ = fresh;
    shaderError_.clear();
    log::info("Shaders compiled");
    return true;
}

void Renderer::destroyPipelines(Pipelines& pipelines) {
    for (VkPipeline pipeline : {pipelines.sky, pipelines.mesh, pipelines.meshWireframe, pipelines.skinned,
                                pipelines.skinnedWireframe, pipelines.present})
        if (pipeline)
            vkDestroyPipeline(context_.device, pipeline, nullptr);
    pipelines = {};
}

void Renderer::recreateSwapchain(VkExtent2D extent, bool vsync) {
    const VkFormat oldFormat = swapchain_->format();
    swapchain_->recreate(extent, vsync);
    destroyRenderTargets();
    createRenderTargets(swapchain_->extent());
    if (swapchain_->format() != oldFormat)
        reloadShaders(); // the present pipeline depends on the swapchain format
}

void Renderer::render(const FrameInput& input) {
    ZoneScoped;
    const RenderSettings& settings = *input.settings;

    if (input.windowExtent.width == 0 || input.windowExtent.height == 0)
        return; // minimized

    const VkExtent2D current = swapchain_->extent();
    if (input.windowExtent.width != current.width || input.windowExtent.height != current.height ||
        settings.vsync != swapchain_->vsync())
        recreateSwapchain(input.windowExtent, settings.vsync);

    ++frameNumber_;
    const uint32_t slot = frameNumber_ % kFramesInFlight;
    Frame& frame = frames_[slot];

    // Wait until the GPU finished the frame that last used this slot.
    if (frameNumber_ > kFramesInFlight) {
        ZoneScopedN("Wait for GPU");
        const uint64_t waitValue = frameNumber_ - kFramesInFlight;
        VkSemaphoreWaitInfo waitInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                     .semaphoreCount = 1,
                                     .pSemaphores = &frameTimeline_,
                                     .pValues = &waitValue};
        VK_CHECK(vkWaitSemaphores(context_.device, &waitInfo, UINT64_MAX));

        uint64_t timestamps[2]{};
        if (vkGetQueryPoolResults(context_.device, timestampPool_, slot * 2, 2, sizeof(timestamps), timestamps,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            gpuFrameMs_ = static_cast<float>(timestamps[1] - timestamps[0]) *
                          context_.properties.limits.timestampPeriod / 1e6f;
    }

    uint32_t imageIndex = 0;
    VkResult acquire = vkAcquireNextImageKHR(context_.device, swapchain_->handle(), UINT64_MAX,
                                             frame.imageAvailable, VK_NULL_HANDLE, &imageIndex);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        --frameNumber_; // this frame never reaches the GPU, so it must not be waited on later
        recreateSwapchain(input.windowExtent, settings.vsync);
        return;
    }
    if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR)
        VK_CHECK(acquire);

    // --- Per-frame constants ---
    const VkExtent2D extent = swapchain_->extent();
    const glm::mat4 viewProj = input.projection * input.view;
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
    context_.flush(frame.sceneData);

    const size_t jointCount = std::min<size_t>(input.joints.size(), kMaxJoints);
    if (jointCount > 0) {
        std::memcpy(frame.joints.mapped, input.joints.data(), jointCount * sizeof(glm::mat4));
        context_.flush(frame.joints);
    }

    // --- Record ---
    VK_CHECK(vkResetCommandPool(context_.device, frame.commandPool, 0));
    VkCommandBuffer cmd = frame.commandBuffer;
    VkCommandBufferBeginInfo beginInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                       .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));
    vkCmdResetQueryPool(cmd, timestampPool_, slot * 2, 2);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, timestampPool_, slot * 2);

    bindless_.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height),
                              0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, extent};

    // Scene pass: sky + meshes into the HDR target.
    imageBarrier(cmd, hdrTarget_.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                 VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    imageBarrier(cmd, depthTarget_.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    {
        VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color.imageView = hdrTarget_.view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; // the sky covers every pixel
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingAttachmentInfo depth{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depth.imageView = depthTarget_.view;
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

        const SkyPush skyPush{frame.sceneData.address};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines_.sky);
        vkCmdPushConstants(cmd, bindless_.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(skyPush), &skyPush);
        vkCmdDraw(cmd, 3, 1, 0, 0); // fullscreen triangle

        // Opaque geometry. Each draw: pick the pipeline, push the GPU pointers + model matrix, draw indexed.
        VkPipeline bound = VK_NULL_HANDLE;
        for (const DrawItem& draw : input.draws) {
            const GpuMesh& mesh = meshes_[draw.mesh];
            const VkPipeline pipeline = mesh.skinned
                                            ? (settings.wireframe ? pipelines_.skinnedWireframe : pipelines_.skinned)
                                            : (settings.wireframe ? pipelines_.meshWireframe : pipelines_.mesh);
            if (pipeline != bound) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                bound = pipeline;
            }
            if (mesh.skinned) {
                const SkinnedPush push{frame.sceneData.address, mesh.vertices.address,
                                       frame.joints.address + draw.jointOffset * sizeof(glm::mat4), draw.model};
                vkCmdPushConstants(cmd, bindless_.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            } else {
                const MeshPush push{frame.sceneData.address, mesh.vertices.address, draw.model};
                vkCmdPushConstants(cmd, bindless_.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            }
            vkCmdBindIndexBuffer(cmd, mesh.indices.buffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
        }

        vkCmdEndRendering(cmd);
    }

    // Present pass: tonemap HDR into the swapchain image, then draw the dev UI on top.
    const VkImage swapImage = swapchain_->image(imageIndex);
    imageBarrier(cmd, hdrTarget_.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    imageBarrier(cmd, swapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    {
        VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color.imageView = swapchain_->view(imageIndex);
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

        const bool unormSwapchain = swapchain_->format() == VK_FORMAT_B8G8R8A8_UNORM ||
                                    swapchain_->format() == VK_FORMAT_R8G8B8A8_UNORM;
        const PresentPush push{hdrTextureIndex_, linearSamplerIndex_, settings.exposure,
                               static_cast<int>(settings.tonemapper), unormSwapchain ? 1 : 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines_.present);
        vkCmdPushConstants(cmd, bindless_.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        if (input.overlay)
            input.overlay(cmd);
        vkCmdEndRendering(cmd);
    }

    if (input.capturePath) {
        const VkDeviceSize size = VkDeviceSize{extent.width} * extent.height * 4;
        if (captureBuffer_.size != size) {
            context_.destroyBuffer(captureBuffer_);
            captureBuffer_ = context_.createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Readback);
        }
        imageBarrier(cmd, swapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {extent.width, extent.height, 1};
        vkCmdCopyImageToBuffer(cmd, swapImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, captureBuffer_.buffer, 1,
                               &region);
        imageBarrier(cmd, swapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_NONE,
                     VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    } else {
        imageBarrier(cmd, swapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    }

    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, timestampPool_, slot * 2 + 1);
    VK_CHECK(vkEndCommandBuffer(cmd));

    // --- Submit: wait for the swapchain image, signal "render finished" + the frame timeline ---
    VkSemaphoreSubmitInfo waitInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                   .semaphore = frame.imageAvailable,
                                   .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT};
    std::array<VkSemaphoreSubmitInfo, 2> signalInfos{{
        {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = swapchain_->renderFinished(imageIndex),
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
        {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = frameTimeline_,
         .value = frameNumber_,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
    }};
    VkCommandBufferSubmitInfo cmdInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
    VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &waitInfo;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdInfo;
    submit.signalSemaphoreInfoCount = static_cast<uint32_t>(signalInfos.size());
    submit.pSignalSemaphoreInfos = signalInfos.data();
    VK_CHECK(vkQueueSubmit2(context_.graphicsQueue, 1, &submit, VK_NULL_HANDLE));

    const VkSemaphore renderFinished = swapchain_->renderFinished(imageIndex);
    const VkSwapchainKHR swapchainHandle = swapchain_->handle();
    VkPresentInfoKHR present{.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &renderFinished;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchainHandle;
    present.pImageIndices = &imageIndex;
    const VkResult presentResult = vkQueuePresentKHR(context_.graphicsQueue, &present);
    if (presentResult == VK_ERROR_OUT_OF_DATE_KHR || presentResult == VK_SUBOPTIMAL_KHR || acquire == VK_SUBOPTIMAL_KHR)
        recreateSwapchain(input.windowExtent, settings.vsync);
    else if (presentResult != VK_SUCCESS)
        VK_CHECK(presentResult);

    if (input.capturePath) {
        context_.waitIdle();
        writePng(*input.capturePath, extent, swapchain_->format());
    }
}

void Renderer::writePng(const std::filesystem::path& path, VkExtent2D extent, VkFormat format) {
    context_.invalidate(captureBuffer_);
    auto* pixels = static_cast<uint8_t*>(captureBuffer_.mapped);
    const bool bgra = format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
    std::vector<uint8_t> rgba(static_cast<size_t>(extent.width) * extent.height * 4);
    for (size_t i = 0; i < rgba.size(); i += 4) {
        rgba[i + 0] = pixels[i + (bgra ? 2 : 0)];
        rgba[i + 1] = pixels[i + 1];
        rgba[i + 2] = pixels[i + (bgra ? 0 : 2)];
        rgba[i + 3] = 255;
    }
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    if (stbi_write_png(path.string().c_str(), static_cast<int>(extent.width), static_cast<int>(extent.height), 4,
                       rgba.data(), static_cast<int>(extent.width) * 4))
        log::info("Saved screenshot: {}", path.string());
    else
        log::error("Failed to write screenshot: {}", path.string());
}

} // namespace grphx::gfx
