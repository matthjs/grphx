#pragma once

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/mesh.hpp"
#include "gfx/render_settings.hpp"
#include "gfx/shader_compiler.hpp"
#include "gfx/swapchain.hpp"

#include <glm/glm.hpp>

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace grphx::gfx
{

struct FrameInput
{
    glm::mat4                   view{1.0f};
    glm::mat4                   projection{1.0f};
    glm::vec3                   cameraPosition{0.0f};
    float                       time = 0.0f;
    VkExtent2D                  windowExtent{};
    RenderSettings const       *settings = nullptr;
    std::span<DrawItem const>   draws;
    std::span<glm::mat4 const>  joints; // skinning matrices referenced by DrawItem::jointOffset
    // xyz = position casting a soft round shadow, w = radius
    glm::vec4                   blobShadow{0.0f};
    // Draws on top of the final image (used by the dev mode UI).
    std::function<void(VkCommandBuffer)> overlay;
    // If set, the final image of this frame is saved as a PNG.
    std::optional<std::filesystem::path> capturePath;
};

class Renderer
{
    static constexpr uint32_t kFramesInFlight = 2;
    static constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    static constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
    static constexpr uint32_t kMaxJoints = 4096;
    static constexpr uint32_t kInvalidIndex = ~0u;

    struct Frame
    {
        VkCommandPool   commandPool = VK_NULL_HANDLE;
        VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
        VkSemaphore     imageAvailable = VK_NULL_HANDLE;
        Buffer          sceneData; // per-frame constants, read by shaders through a GPU pointer
        Buffer          joints;    // per-frame skinning matrices
    };

    struct Pipelines
    {
        VkPipeline sky = VK_NULL_HANDLE;
        VkPipeline mesh = VK_NULL_HANDLE;
        VkPipeline meshWireframe = VK_NULL_HANDLE;
        VkPipeline skinned = VK_NULL_HANDLE;
        VkPipeline skinnedWireframe = VK_NULL_HANDLE;
        VkPipeline present = VK_NULL_HANDLE;
    };

    struct GpuMesh
    {
        Buffer   vertices;
        Buffer   indices;
        uint32_t indexCount = 0;
        bool     skinned = false;
    };

    Context                    &d_context;
    Bindless                    d_bindless;
    ShaderCompiler              d_shaders;
    std::unique_ptr<Swapchain>  d_swapchain;

    std::array<Frame, kFramesInFlight> d_frames{};
    // value N = frame N finished on the GPU
    VkSemaphore                        d_frameTimeline = VK_NULL_HANDLE;
    uint64_t                           d_frameNumber = 0;

    Image     d_hdrTarget;
    Image     d_depthTarget;
    uint32_t  d_hdrTextureIndex = kInvalidIndex;
    VkSampler d_linearSampler = VK_NULL_HANDLE;
    uint32_t  d_linearSamplerIndex = 0;

    Pipelines            d_pipelines;
    std::string          d_shaderError;
    std::vector<GpuMesh> d_meshes;

    Buffer      d_captureBuffer;
    VkQueryPool d_timestampPool = VK_NULL_HANDLE;
    float       d_gpuFrameMs = 0.0f;

    public:
        Renderer(Context &context, VkExtent2D windowExtent, bool vsync);
        ~Renderer();
        Renderer(Renderer const &) = delete;
        Renderer &operator=(Renderer const &) = delete;

        void render(FrameInput const &input);

        // Uploads a mesh to the GPU once; draw it by passing the returned id in a DrawItem.
        MeshId uploadMesh(MeshData const &mesh);

        // Recompiles all shaders and rebuilds pipelines. On failure the old pipelines stay active.
        bool reloadShaders();
        ShaderCompiler &shaderCompiler() { return d_shaders; }
        std::string const &shaderError() const { return d_shaderError; }

        Swapchain const &swapchain() const { return *d_swapchain; }
        float gpuFrameMs() const { return d_gpuFrameMs; }

    private:
        void createRenderTargets(VkExtent2D extent);
        void destroyRenderTargets();
        void destroyPipelines(Pipelines &pipelines);
        void recreateSwapchain(VkExtent2D extent, bool vsync);
        void writePng(std::filesystem::path const &path, VkExtent2D extent, VkFormat format);
};

} // namespace grphx::gfx
