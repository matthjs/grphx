#include "gfx/renderer.hpp"

#include "core/log.hpp"
#include "gfx/pipelines.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <stb_image_write.h>
#include <tracy/Tracy.hpp>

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
    float time;
    float fogDensity;
    int shadingStyle;
    int debugView;
};

struct Vertex {
    glm::vec4 position;
    glm::vec4 normal;
    glm::vec4 color;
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
struct PresentPush {
    uint32_t hdrTexture;
    uint32_t sampler;
    float exposure;
    int tonemapper;
    int encodeSrgb;
};
static_assert(sizeof(MeshPush) <= Bindless::kPushConstantSize);

void appendQuad(std::vector<Vertex>& out, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d, glm::vec3 normal,
                glm::vec3 color) {
    for (glm::vec3 p : {a, b, c, a, c, d})
        out.push_back({glm::vec4(p, 1.0f), glm::vec4(normal, 0.0f), glm::vec4(color, 1.0f)});
}

void appendCube(std::vector<Vertex>& out, glm::vec3 color) {
    const float s = 0.5f;
    appendQuad(out, {-s, -s, s}, {s, -s, s}, {s, s, s}, {-s, s, s}, {0, 0, 1}, color);      // front
    appendQuad(out, {s, -s, -s}, {-s, -s, -s}, {-s, s, -s}, {s, s, -s}, {0, 0, -1}, color); // back
    appendQuad(out, {s, -s, s}, {s, -s, -s}, {s, s, -s}, {s, s, s}, {1, 0, 0}, color);      // right
    appendQuad(out, {-s, -s, -s}, {-s, -s, s}, {-s, s, s}, {-s, s, -s}, {-1, 0, 0}, color); // left
    appendQuad(out, {-s, s, s}, {s, s, s}, {s, s, -s}, {-s, s, -s}, {0, 1, 0}, color);      // top
    appendQuad(out, {-s, -s, -s}, {s, -s, -s}, {s, -s, s}, {-s, -s, s}, {0, -1, 0}, color); // bottom
}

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
    createTestScene();

    if (!reloadShaders())
        fatal(std::format("Initial shader compilation failed:\n{}", shaderError_));
}

Renderer::~Renderer() {
    context_.waitIdle();
    destroyPipelines(pipelines_);
    destroyRenderTargets();
    context_.destroyBuffer(vertexBuffer_);
    context_.destroyBuffer(captureBuffer_);
    vkDestroySampler(context_.device, linearSampler_, nullptr);
    vkDestroyQueryPool(context_.device, timestampPool_, nullptr);
    vkDestroySemaphore(context_.device, frameTimeline_, nullptr);
    for (Frame& frame : frames_) {
        vkDestroySemaphore(context_.device, frame.imageAvailable, nullptr);
        vkDestroyCommandPool(context_.device, frame.commandPool, nullptr);
        context_.destroyBuffer(frame.sceneData);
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

void Renderer::createTestScene() {
    // Temporary scene: a large ground plane and a white cube as a size reference.
    std::vector<Vertex> vertices;
    const float g = 500.0f;
    appendQuad(vertices, {-g, 0, g}, {g, 0, g}, {g, 0, -g}, {-g, 0, -g}, {0, 1, 0}, {0.30f, 0.62f, 0.22f});
    groundMesh_ = {0, static_cast<uint32_t>(vertices.size())};

    const auto cubeStart = static_cast<uint32_t>(vertices.size());
    appendCube(vertices, {0.92f, 0.90f, 0.86f});
    cubeMesh_ = {cubeStart, static_cast<uint32_t>(vertices.size()) - cubeStart};

    vertexBuffer_ = context_.createBuffer(vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemoryUsage::Upload);
    std::memcpy(vertexBuffer_.mapped, vertices.data(), vertices.size() * sizeof(Vertex));
    context_.flush(vertexBuffer_);
}

bool Renderer::reloadShaders() {
    ZoneScoped;
    static constexpr const char* kStages[] = {"vertexMain", "fragmentMain"};

    auto sky = shaders_.compile("sky", kStages);
    auto mesh = sky ? shaders_.compile("mesh", kStages) : sky;
    auto present = mesh ? shaders_.compile("present", kStages) : mesh;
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
    for (VkPipeline pipeline : {pipelines.sky, pipelines.mesh, pipelines.meshWireframe, pipelines.present})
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
    scene.time = input.time;
    scene.fogDensity = settings.fogDensity;
    scene.shadingStyle = static_cast<int>(settings.shadingStyle);
    scene.debugView = static_cast<int>(settings.debugView);
    std::memcpy(frame.sceneData.mapped, &scene, sizeof(scene));
    context_.flush(frame.sceneData);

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

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          settings.wireframe ? pipelines_.meshWireframe : pipelines_.mesh);
        auto drawMesh = [&](const MeshRange& mesh, const glm::mat4& model) {
            const MeshPush push{frame.sceneData.address, vertexBuffer_.address, model};
            vkCmdPushConstants(cmd, bindless_.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            vkCmdDraw(cmd, mesh.vertexCount, 1, mesh.firstVertex, 0);
        };
        drawMesh(groundMesh_, glm::mat4(1.0f));
        glm::mat4 cube = glm::translate(glm::mat4(1.0f), {0.0f, 1.0f, 0.0f});
        cube = glm::rotate(cube, input.time * 0.4f, {0.0f, 1.0f, 0.0f});
        drawMesh(cubeMesh_, glm::scale(cube, glm::vec3(2.0f)));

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
