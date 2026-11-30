#pragma once

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/mesh.hpp"
#include "gfx/render_settings.hpp"
#include "gfx/shaders.hpp"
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

namespace grphx::gfx {

struct FrameInput {
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::vec3 cameraPosition{0.0f};
    float time = 0.0f;
    VkExtent2D windowExtent{};
    const RenderSettings* settings = nullptr;
    std::span<const DrawItem> draws;
    std::span<const glm::mat4> joints; // skinning matrices referenced by DrawItem::jointOffset
    glm::vec4 blobShadow{0.0f};        // xyz = position casting a soft round shadow, w = radius
    // Draws on top of the final image (used by the dev mode UI).
    std::function<void(VkCommandBuffer)> overlay;
    // If set, the final image of this frame is saved as a PNG.
    std::optional<std::filesystem::path> capturePath;
};

class Renderer {
public:
    Renderer(Context& context, VkExtent2D windowExtent, bool vsync);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void render(const FrameInput& input);

    // Uploads a mesh to the GPU once; draw it by passing the returned id in a DrawItem.
    MeshId uploadMesh(const MeshData& mesh);

    // Recompiles all shaders and rebuilds pipelines. On failure the old pipelines stay active.
    bool reloadShaders();
    ShaderCompiler& shaderCompiler() { return shaders_; }
    const std::string& shaderError() const { return shaderError_; }

    const Swapchain& swapchain() const { return *swapchain_; }
    float gpuFrameMs() const { return gpuFrameMs_; }

private:
    static constexpr uint32_t kFramesInFlight = 2;
    static constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    static constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
    static constexpr uint32_t kMaxJoints = 4096;

    struct Frame {
        VkCommandPool commandPool = VK_NULL_HANDLE;
        VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
        VkSemaphore imageAvailable = VK_NULL_HANDLE;
        Buffer sceneData; // per-frame constants, read by shaders through a GPU pointer
        Buffer joints;    // per-frame skinning matrices
    };

    struct Pipelines {
        VkPipeline sky = VK_NULL_HANDLE;
        VkPipeline mesh = VK_NULL_HANDLE;
        VkPipeline meshWireframe = VK_NULL_HANDLE;
        VkPipeline skinned = VK_NULL_HANDLE;
        VkPipeline skinnedWireframe = VK_NULL_HANDLE;
        VkPipeline present = VK_NULL_HANDLE;
    };

    struct GpuMesh {
        Buffer vertices;
        Buffer indices;
        uint32_t indexCount = 0;
        bool skinned = false;
    };

    void createRenderTargets(VkExtent2D extent);
    void destroyRenderTargets();
    void destroyPipelines(Pipelines& pipelines);
    void recreateSwapchain(VkExtent2D extent, bool vsync);
    void writePng(const std::filesystem::path& path, VkExtent2D extent, VkFormat format);

    Context& context_;
    Bindless bindless_;
    ShaderCompiler shaders_;
    std::unique_ptr<Swapchain> swapchain_;

    std::array<Frame, kFramesInFlight> frames_{};
    VkSemaphore frameTimeline_ = VK_NULL_HANDLE; // value N = frame N finished on the GPU
    uint64_t frameNumber_ = 0;

    Image hdrTarget_;
    Image depthTarget_;
    static constexpr uint32_t kInvalidIndex = ~0u;
    uint32_t hdrTextureIndex_ = kInvalidIndex;
    VkSampler linearSampler_ = VK_NULL_HANDLE;
    uint32_t linearSamplerIndex_ = 0;

    Pipelines pipelines_;
    std::string shaderError_;

    std::vector<GpuMesh> meshes_;

    Buffer captureBuffer_;
    VkQueryPool timestampPool_ = VK_NULL_HANDLE;
    float gpuFrameMs_ = 0.0f;
};

} // namespace grphx::gfx
