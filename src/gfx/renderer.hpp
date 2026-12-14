#pragma once

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/dlss.hpp"
#include "gfx/mesh.hpp"
#include "gfx/metal_fx.hpp"
#include "gfx/render_graph.hpp"
#include "gfx/render_settings.hpp"
#include "gfx/shader_compiler.hpp"
#include "gfx/swapchain.hpp"
#include "gfx/transient_memory.hpp"
#include "gfx/wave_simulation.hpp"

#include <glm/glm.hpp>

#include <array>
#include <chrono>
#include <expected>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace grphx::gfx
{

struct SceneData; // per-frame constants, defined in renderer.cpp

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
    std::span<WaterBody const>  waterBodies; // what makes ripples (same order every frame)
    // xyz: player position (grass bends away from it), w: interaction radius (0 = no player).
    glm::vec4 player{0.0f};
    // Draws on top of the final image (used by the dev mode UI).
    std::function<void(VkCommandBuffer)> overlay;
    // If set, the final image of this frame is saved as a PNG.
    std::optional<std::filesystem::path> capturePath;
    // If set, receives the final image of this frame (RGBA), after it has rendered.
    std::function<void(ImageData const &)> onCapture;
};

// The terrain the grass grows on: a heightmap plus a rectangle where no grass grows.
struct GrassField
{
    std::vector<float> heights;
    uint32_t           samples = 0;  // per side
    float              spacing = 1.0f;
    glm::vec2          origin{0.0f}; // world x/z of sample (0, 0)
    glm::vec2          bareCenter{0.0f};
    glm::vec2          bareHalfSize{0.0f};
};

// A lake: still water at `level`, drawn over a square around `center`. The terrain must hide the
// water wherever the square reaches beyond the shore.
struct Lake
{
    glm::vec2 center{0.0f}; // world x, z
    float     halfSize = 0.0f;
    float     level = 0.0f;
};

// The meshes, textures and materials a scope made (Renderer::beginResourceScope).
struct ResourceScope
{
    std::vector<MeshId>   meshes;
    std::vector<uint32_t> textures;
    uint32_t              firstMaterial = 0;
    uint32_t              materialCount = 0;
};

// Saves an RGBA image (ImageData::rgba) as a PNG, logging the outcome. False if it failed.
bool writePng(std::filesystem::path const &path, ImageData const &image);

class Renderer
{
    static constexpr uint32_t kFramesInFlight = 2;
    static constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    static constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
    static constexpr VkFormat kShadowFormat16 = VK_FORMAT_D16_UNORM;     // ShadowDepth::Unorm16
    static constexpr VkFormat kAoFormat = VK_FORMAT_R16G16B16A16_SFLOAT; // bounce + visibility
    // xy: motion in UV units, zw: the smooth surface normal for ambient occlusion
    static constexpr VkFormat kMotionFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    static constexpr uint32_t kMaxDraws = 4096;  // with a transform per frame (DrawTransforms)
    static constexpr uint32_t kJitterPhases = 8; // TAA: Halton (2, 3) points, then repeat
    static constexpr float    kMinRenderScale = 0.25f;
    static constexpr uint32_t kCascadeCount = 4;
    // The shadow map's last layer: a tight map around the animated characters only.
    static constexpr uint32_t   kCharacterShadowLayer = kCascadeCount;
    static constexpr uint32_t   kShadowLayers = kCascadeCount + 1;
    static constexpr uint32_t   kScenePass = kShadowLayers; // recordDraws: the camera's view
    static constexpr uint32_t   kReflectionPass = kShadowLayers + 1; // recordDraws: a mirror
    static constexpr uint32_t   kShadowResolution = 2048;
    static constexpr uint32_t   kBloomMips = 6;
    static constexpr VkExtent2D kTransmittanceSize{256, 64};
    static constexpr VkExtent2D kSkyViewSize{192, 108};
    static constexpr uint32_t   kCloudNoiseSize = 64;
    static constexpr VkExtent2D kCloudShadowSize{512, 512};
    static constexpr VkExtent2D kCloudEnvironmentSize{64, 64}; // clouds for the environment map
    static constexpr uint32_t   kEnvironmentSize = 128; // octahedral sky map, mip 0
    static constexpr uint32_t   kEnvironmentMips = 6; // roughness 0, 0.2, ... 1 (lighting.slang)
    static constexpr uint32_t   kBrdfLutSize = 64;
    static constexpr float      kCloudShadowArea = 6000.0f; // metres covered around the camera
    static constexpr uint32_t   kInvalidIndex = ~0u;
    static constexpr uint32_t   kMaxMaterials = 512;

    struct Frame
    {
        VkSemaphore imageAvailable = VK_NULL_HANDLE;
        Buffer      sceneData;     // per-frame constants, read by shaders through a GPU pointer
        Buffer      mirrorScene;   // the same, seen by the mirror's camera
        Buffer      waterScene;    // and by the water reflection's camera
        Buffer      joints;        // skinning matrices: this frame's, then last frame's
        Buffer      transforms;    // DrawTransforms per draw (renderer.cpp)
        Buffer      grassBlades;   // visible blades, written by grass culling
        Buffer      grassCommands; // one indirect draw per grass ring
        Buffer      exposure;      // this frame's exposure, copied back for the CPU
    };

    // The pipelines one pass draws its meshes with, by kind of mesh.
    struct DrawPipelines
    {
        VkPipeline plain = VK_NULL_HANDLE;    // static meshes with vertex colours
        VkPipeline textured = VK_NULL_HANDLE; // static meshes with materials
        VkPipeline masked = VK_NULL_HANDLE;   // the same, cut out by alpha
        VkPipeline skinned = VK_NULL_HANDLE;
    };

    struct ScenePipelines
    {
        VkPipeline sky = VK_NULL_HANDLE;
        VkPipeline mesh = VK_NULL_HANDLE;
        VkPipeline texturedMesh = VK_NULL_HANDLE; // meshes with materials (TexturedVertex)
        VkPipeline maskedMesh = VK_NULL_HANDLE;   // the same, cut out by alpha (foliage)
        VkPipeline meshWireframe = VK_NULL_HANDLE;
        VkPipeline skinned = VK_NULL_HANDLE;
        VkPipeline skinnedWireframe = VK_NULL_HANDLE;
        VkPipeline grass = VK_NULL_HANDLE;
    };

    struct Pipelines
    {
        ScenePipelines direct;
        ScenePipelines occluded;
        ScenePipelines bounced;
        VkPipeline     reflectedSky = VK_NULL_HANDLE;
        VkPipeline     reflectedMesh = VK_NULL_HANDLE;
        VkPipeline     reflectedTexturedMesh = VK_NULL_HANDLE;
        VkPipeline     reflectedMaskedMesh = VK_NULL_HANDLE;
        VkPipeline     reflectedSkinned = VK_NULL_HANDLE;
        VkPipeline     reflectedGrass = VK_NULL_HANDLE;
        VkPipeline     grassCulling = VK_NULL_HANDLE;
        VkPipeline     shadowMesh = VK_NULL_HANDLE;
        VkPipeline     shadowSkinned = VK_NULL_HANDLE;
        VkPipeline     shadowMesh16 = VK_NULL_HANDLE;     // the same, for a 16-bit shadow map
        VkPipeline     shadowMasked = VK_NULL_HANDLE;     // cut out by alpha
        VkPipeline     shadowMasked16 = VK_NULL_HANDLE;
        VkPipeline     shadowSkinned16 = VK_NULL_HANDLE;
        VkPipeline     ambientOcclusion = VK_NULL_HANDLE; // SSAO
        VkPipeline     ambientOcclusionBitmask = VK_NULL_HANDLE;
        VkPipeline     exposure = VK_NULL_HANDLE;
        VkPipeline     bloomDownsample = VK_NULL_HANDLE;
        VkPipeline     bloomUpsample = VK_NULL_HANDLE;
        VkPipeline     transmittanceLut = VK_NULL_HANDLE;
        VkPipeline     skyViewLut = VK_NULL_HANDLE;
        VkPipeline     clouds = VK_NULL_HANDLE;
        VkPipeline     cloudShadow = VK_NULL_HANDLE;
        VkPipeline     cloudEnvironment = VK_NULL_HANDLE;
        VkPipeline     cloudOverlay = VK_NULL_HANDLE;
        VkPipeline     environmentCapture = VK_NULL_HANDLE;
        VkPipeline     environmentPrefilter = VK_NULL_HANDLE;
        VkPipeline     skyIrradiance = VK_NULL_HANDLE;
        VkPipeline     brdfLut = VK_NULL_HANDLE;
        VkPipeline     indirect = VK_NULL_HANDLE;
        VkPipeline     water = VK_NULL_HANDLE;
        VkPipeline     underwater = VK_NULL_HANDLE;
        VkPipeline     present = VK_NULL_HANDLE;
        VkPipeline     taa = VK_NULL_HANDLE;
        WavePipelines  waves;
    };

    // Reflections combine all lighting in one colour target and need no motion history.
    struct ReflectionTargets
    {
        Image       color;                        // with a mip chain if blurred for rough surfaces
        VkImageView colorTarget = VK_NULL_HANDLE; // its mip 0, rendered into
        Image       depth;
    };

    // A planar reflection's images as the render graph knows them this frame.
    struct ReflectionHandles
    {
        ImageHandle color;
        ImageHandle depth;
    };

    // This frame's images and buffers as the render graph knows them. Handles of what doesn't
    // take part this frame stay invalid; passes ignore those.
    struct FrameResources
    {
        bool                       mirrorPass = false;
        bool                       waterPass = false;
        bool                       waterReflectionPass = false;
        ImageHandle                transmittance;
        ImageHandle                skyView;
        ImageHandle                clouds;
        ImageHandle                cloudShadow;
        ImageHandle                cloudEnvironment;
        ImageHandle                cloudNoise;
        ImageHandle                reflectionClouds;
        ImageHandle                environment;
        ImageHandle                skyIrradiance;
        ImageHandle                brdfLut;
        ImageHandle                shadowMap;
        ImageHandle                hdr;
        ImageHandle                depth;
        ImageHandle                indirectDiffuse;
        ImageHandle                indirectSpecular;
        ImageHandle                indirectReflectance;
        ImageHandle                ao;
        ImageHandle                bloom;
        ImageHandle                sceneCopy;
        ImageHandle                motion;
        ImageHandle                metalFxMotion; // RG16F copy of the motion, for MetalFX
        ImageHandle                history; // TAA: last frame's result
        ImageHandle                resolved; // the finished light: TAA's result, or the HDR image
        ImageHandle                swapchain;
        ReflectionHandles          mirror;
        ReflectionHandles          waterReflection;
        std::array<ImageHandle, 4> waves; // displacement, derivatives, moments, ripples
        BufferHandle               grassBlades;
        BufferHandle               grassCommands;
        BufferHandle               exposure;
        BufferHandle               exposureReadback;
        BufferHandle               capture;
    };

    struct DrawBounds
    {
        glm::vec3 center;
        glm::vec3 halfSize;
    };

    struct GpuMesh
    {
        Buffer vertices; // skinned: PackedSkinnedVertex (gfx/vertex_packing.hpp)
        Buffer textured; // static with materials: TexturedVertex per vertex
        // skinned: PackedMorph, for the vertices with expression offsets
        Buffer                morphs;
        Buffer                indices;
        VkIndexType           indexType = VK_INDEX_TYPE_UINT32; // 16-bit where the vertices allow
        uint32_t              indexCount = 0;
        bool                  skinned = false;
        bool                  masked = false; // cut out by alpha: its own pipelines
        std::optional<MeshId> coarser; // drawn instead beyond `coarserFrom` radii away
        float                 coarserFrom = 0.0f;
        glm::vec3             boundsCenter{0.0f}; // in mesh space
        glm::vec3             boundsHalfSize{0.0f};
        float                 boundsRadius = 0.0f;
    };

    Context                    &d_context;
    Bindless                    d_bindless;
    ShaderCompiler              d_shaders;
    std::unique_ptr<Swapchain>  d_swapchain;
    WaveSimulation              d_waves;
    RenderGraph                 d_graph;
    TransientMemory             d_transient; // frame-local images that share memory
    Dlss                        d_dlss;
    MetalFx                     d_metalFx;

    std::array<Frame, kFramesInFlight> d_frames{};
    uint64_t                           d_frameNumber = 0;

    // Presentation timing (VK_GOOGLE_display_timing): when the display showed each frame.
    uint32_t d_presentId = 0;
    uint64_t d_lastPresentTime = 0;
    uint64_t d_presentedFrames = 0;
    float    d_presentedFrameMs = 0.0f;
    bool     d_presentTimingSeen = false;

    // Fixed-size planar reflection, independent of the window resolution.
    // The reflection is rendered at about the size the mirror covers on screen, up to this.
    static constexpr VkExtent2D kMirrorMaxSize{1024, 1536};
    ReflectionTargets           d_mirror;
    uint32_t                    d_mirrorTexture = kInvalidIndex;
    MeshId                      d_mirrorMesh = kInvalidIndex;
    glm::vec3                   d_mirrorCenter{0.0f};
    glm::vec2                   d_mirrorHalfSize{0.0f};
    glm::mat4                   d_mirrorViewProj{1.0f};
    bool                        d_mirrorVisible = false;
    VkExtent2D                  d_mirrorExtent{256, 384}; // the part of the textures in use

    // The lake (shaders/water.slang): a grid over its square, waves from d_waves, a planar
    // reflection at half the screen resolution, and a copy of the scene to refract.
    static constexpr uint32_t kWaterCells = 288; // grid cells per side
    static constexpr uint32_t kWaterReflectionMips = 7; // blurred copies for rough water
    Lake                      d_lake;
    bool                      d_hasLake = false;
    Buffer                    d_waterIndices;
    uint32_t                  d_waterIndexCount = 0;
    bool                      d_waterVisible = false;
    bool                      d_waterReflectionVisible = false;
    bool                      d_cameraUnderwater = false;
    glm::mat4                 d_waterViewProj{1.0f};
    ReflectionTargets         d_waterReflection;
    Image                     d_reflectionClouds; // the clouds as the reflection camera sees them
    Image                     d_sceneCopy;
    uint32_t                  d_waterReflectionTexture = kInvalidIndex;
    uint32_t                  d_waterReflectionDepthTexture = kInvalidIndex;
    uint32_t                  d_reflectionCloudTexture = kInvalidIndex;
    uint32_t                  d_reflectionCloudStorage = kInvalidIndex;
    uint32_t                  d_sceneCopyTexture = kInvalidIndex;

    // Screen-sized targets, recreated on resize; bindless slots stay the same. They have the
    // render size: the window's scaled by the render scale (upscaled to the window at the end).
    VkExtent2D              d_renderExtent{};
    float                   d_renderScale = 1.0f; // the one the targets were made for
    std::optional<DlssMode> d_dlssMode;           // set while DLSS picks the render size
    // Set while MetalFX upscales (temporal also reads the motion image).
    std::optional<MetalFxMode> d_metalFxMode;
    // DLSS's or MetalFX's result, the window's size (only while one of them is on).
    Image    d_upscaled;
    uint32_t d_upscaledTexture = kInvalidIndex;
    Image    d_hdrTarget;
    Image    d_depthTarget;
    Image    d_aoTarget;
    uint32_t d_hdrTextureIndex = kInvalidIndex;
    uint32_t d_depthTextureIndex = kInvalidIndex;
    uint32_t d_depthReadTexture = kInvalidIndex; // the same, while it is also depth tested
    uint32_t d_aoTextureIndex = kInvalidIndex;
    uint32_t d_aoStorageIndex = kInvalidIndex;
    uint32_t d_hdrStorageIndex = kInvalidIndex;
    // Sky light, kept apart until ambient occlusion is known (shaders/indirect.slang).
    Image    d_indirectDiffuse;     // rgb: diffuse sky light, a: n.v
    Image    d_indirectSpecular;    // rgb: sky reflection, a: roughness
    Image    d_indirectReflectance; // rgb: diffuse reflectance, for the bounce light
    uint32_t d_indirectDiffuseIndex = kInvalidIndex;
    uint32_t d_indirectSpecularIndex = kInvalidIndex;
    uint32_t d_indirectReflectanceIndex = kInvalidIndex;

    // Temporal anti-aliasing (shaders/taa.slang). The scene writes motion vectors; TAA blends
    // each frame into a history kept in two images, written in turn (rgb: light, a: depth).
    Image                      d_motionTarget;
    uint32_t                   d_motionTextureIndex = kInvalidIndex;
    Image                      d_metalFxMotion; // RG16F motion, packed for MetalFX (temporal)
    std::array<Image, 2>       d_history;
    std::array<uint32_t, 2>    d_historyTexture{kInvalidIndex, kInvalidIndex};
    std::array<uint32_t, 2>    d_historyStorage{kInvalidIndex, kInvalidIndex};
    bool                       d_historyValid = false;
    float                      d_historyPreExposure = 1.0f; // the history's light is in these units
    AntiAliasing               d_lastAntiAliasing = AntiAliasing::Off; // a new method starts over
    std::optional<MetalFxMode> d_lastMetalFxMode; // temporal or spatial changed
    glm::vec2                  d_jitter{0.0f}; // this frame's, in pixels
    // Last frame, for motion vectors: camera (without jitter), its position and time, the
    // player, every moving draw's transform by motion key, and the skinning matrices.
    glm::mat4                              d_previousViewProj{1.0f};
    glm::vec4                              d_previousCamera{0.0f};
    glm::vec4                              d_previousPlayer{0.0f};
    bool                                   d_hasPrevious = false;
    std::vector<DrawBounds>                d_drawBounds;
    std::unordered_map<uint64_t, DrawItem> d_previousDraws;
    std::vector<glm::mat4>                 d_previousJoints;

    // Exposure (shaders/exposure.slang). The GPU meters and eases it; the scene's lights are
    // multiplied by the last exposure the CPU read back (pre-exposure), so the HDR image stays
    // within half-float range. Present applies what changed since.
    Buffer d_exposure;           // ExposureState, kept on the GPU between frames
    float  d_preExposure = 0.0f; // this frame's; 0 until the first frame sets it
    float  d_ev100 = 15.0f;      // last read back, for the dev panel
    float  d_meteredEv100 = 15.0f;
    float  d_lastTime = 0.0f;

    // Bloom: a quarter-resolution chain of mips, each half the size of the previous one.
    Image                               d_bloom;
    std::array<VkImageView, kBloomMips> d_bloomViews{};
    std::array<uint32_t, kBloomMips>    d_bloomTextures{};
    std::array<uint32_t, kBloomMips>    d_bloomStorage{};

    // Atmosphere lookup tables and volumetric clouds (rebuilt every frame).
    Image     d_transmittanceLut;
    Image     d_skyViewLut;
    Image     d_cloudTarget;      // half resolution, resized with the screen
    Image     d_cloudNoise;       // tileable 3D noise as a texture array
    Image     d_cloudShadow;      // top-down: sunlight let through by the clouds
    Image     d_cloudEnvironment; // octahedral: the clouds in every direction
    uint32_t  d_transmittanceTexture = kInvalidIndex;
    uint32_t  d_transmittanceStorage = kInvalidIndex;
    uint32_t  d_skyViewTexture = kInvalidIndex;
    uint32_t  d_skyViewStorage = kInvalidIndex;
    uint32_t  d_cloudTexture = kInvalidIndex;
    uint32_t  d_cloudStorage = kInvalidIndex;
    uint32_t  d_cloudNoiseIndex = kInvalidIndex;
    uint32_t  d_cloudShadowTexture = kInvalidIndex;
    uint32_t  d_cloudEnvironmentTexture = kInvalidIndex;
    uint32_t  d_cloudEnvironmentStorage = kInvalidIndex;
    uint32_t  d_cloudShadowStorage = kInvalidIndex;
    VkSampler d_repeatSampler = VK_NULL_HANDLE;
    uint32_t  d_repeatSamplerIndex = 0;

    // Image-based lighting from the sky (environment.slang): rebuilt every frame, except the
    // BRDF table, which only changes with the shaders.
    Image                                     d_environment;
    std::array<VkImageView, kEnvironmentMips> d_environmentViews{};
    std::array<uint32_t, kEnvironmentMips>    d_environmentStorage{};
    uint32_t                                  d_environmentTexture = kInvalidIndex; // all mips
    uint32_t                                  d_environmentSource = kInvalidIndex;  // mip 0
    Image                                     d_skyIrradiance;
    uint32_t                                  d_skyIrradianceTexture = kInvalidIndex;
    uint32_t                                  d_skyIrradianceStorage = kInvalidIndex;
    Image                                     d_brdfLut;
    uint32_t                                  d_brdfLutTexture = kInvalidIndex;
    uint32_t                                  d_brdfLutStorage = kInvalidIndex;
    bool                                      d_brdfLutStale = true;
    bool                                      d_transmittanceStale = true;

    // Cascaded shadow map: one array layer per cascade.
    Image                                  d_shadowMap;
    std::array<VkImageView, kShadowLayers> d_shadowLayerViews{};
    uint32_t                               d_shadowMapIndex = kInvalidIndex;
    VkSampler                              d_shadowSampler = VK_NULL_HANDLE;
    uint32_t                               d_shadowSamplerIndex = 0;
    bool                                   d_shadow16 = false; // the GPU can filter 16-bit depth

    VkSampler d_linearSampler = VK_NULL_HANDLE;
    uint32_t  d_linearSamplerIndex = 0;
    // Model textures: repeating, mipmapped, anisotropic.
    VkSampler d_materialSampler = VK_NULL_HANDLE;
    uint32_t  d_materialSamplerIndex = 0;
    // The wave textures: repeating, mipmapped, a little anisotropic (LEAN mapping turns what
    // the filtering averages away into roughness, so little anisotropy is needed).
    VkSampler                           d_waveSampler = VK_NULL_HANDLE;
    uint32_t                            d_waveSamplerIndex = 0;
    std::unordered_map<uint32_t, Image> d_textures;  // by bindless slot
    std::optional<ResourceScope>        d_scope;     // being recorded
    std::vector<MeshId>                 d_freeMeshes;
    Buffer                              d_materials; // TexturedMaterial[kMaxMaterials], mapped
    uint32_t                            d_materialCount = 0;

    Buffer             d_grassHeights;
    std::vector<float> d_terrainHeights;     // CPU copy, level 0 of the max-height pyramid
    uint32_t           d_terrainPyramidLevels = 1;
    glm::vec4          d_grassTerrain{0.0f}; // origin x, origin z, spacing, samples
    glm::vec4          d_grassBareArea{0.0f};
    uint32_t           d_grassCapacity = 0;  // blades per frame buffer

    Pipelines                                          d_pipelines;
    std::future<std::expected<Pipelines, std::string>> d_pendingPipelines;
    bool                                               d_reloadQueued = false;
    std::chrono::steady_clock::time_point              d_reloadStarted;
    std::string                                        d_shaderError;
    std::vector<GpuMesh>                               d_meshes;

    Buffer    d_captureBuffer;
    glm::mat4 d_viewProj{1.0f};
    std::array<glm::mat4, kShadowLayers>
        d_shadowViewProj{};         // the cascades, then the characters
    bool d_characterShadow = false; // its layer is in use
    // What each cascade was last drawn for (they aren't all redrawn every frame).
    std::array<float, kCascadeCount>     d_cascadeTexels{};     // world-space size of a texel
    std::array<glm::vec4, kCascadeCount> d_cascadeSpheres{};    // xyz: slice centre, w: radius
    uint32_t                             d_shadowLayersDue = 0; // bit per layer: drawn this frame
    uint64_t                             d_shadowFrame = 0;     // the last frame with a shadow pass
    // settings.shadowDistance they were drawn with
    float d_cascadeDistance = 0.0f;
    // d_characterShadow when they were drawn
    bool d_cascadeCharacterLayer = false;
    // after frustum culling, for the dev panel
    uint32_t d_sceneDraws = 0;
    uint32_t d_shadowDraws = 0;
    // CPU time inside render(), per step (milliseconds, last frame).
    std::array<PassTiming, 5> d_cpuTimings{{
        {"Wait for GPU", 0.0f},
        {"Acquire image", 0.0f},
        {"Declare passes", 0.0f},
        {"Record + submit", 0.0f},
        {"Present", 0.0f},
    }};

    public:
        Renderer(Context &context, VkExtent2D windowExtent, bool vsync, bool offscreen);
        ~Renderer();
        Renderer(Renderer const &) = delete;
        Renderer &operator=(Renderer const &) = delete;

        void render(FrameInput const &input);

        // Uploads a mesh to the GPU once; draw it by passing the returned id in a DrawItem.
        MeshId uploadMesh(MeshData const &mesh);
        // Draws `coarse` in place of `fine` once the camera is more than `ratio` times the
        // draw's radius away (a level of detail; chains: `coarse` may have its own).
        void setLevelOfDetail(MeshId fine, MeshId coarse, float ratio);
        // Uploads an sRGB colour texture with mipmaps; returns its bindless index.
        uint32_t uploadTexture(ImageData const &image);
        // Everything uploaded between these (meshes, textures, materials) belongs to one scope,
        // freed together: a level's assets, loaded when it is entered.
        void beginResourceScope();
        ResourceScope endResourceScope();
        // Waits for the GPU, then frees the scope's resources. Materials go as a stack: no
        // other material may have been added after the scope's.
        void releaseResources(ResourceScope &scope);
        // Adds a material for textured meshes (TexturedVertex::texcoord.z); returns its index.
        uint32_t addMaterial(TexturedMaterial const &material);
        // Textures may be given as BC7 mip chains (ImageData::bc7) on this GPU.
        bool compressedTextures() const { return d_context.bc7(); }
        void setMirror(MeshId glass, glm::vec3 center, glm::vec2 halfSize);
        // No mirror (before its glass is freed: the id may be reused for another mesh).
        void clearMirror() { d_mirrorMesh = kInvalidIndex; }
        void setGrassField(GrassField const &field);
        void setLake(Lake const &lake);

        // Recompiles all shaders and rebuilds the pipelines on a background thread; they are
        // swapped in when ready. On failure the old pipelines stay active.
        void requestShaderReload();
        bool shadersCompiling() const { return d_pendingPipelines.valid(); }
        ShaderCompiler &shaderCompiler() { return d_shaders; }
        std::string const &shaderError() const { return d_shaderError; }

        Swapchain const &swapchain() const { return *d_swapchain; }
        float gpuFrameMs() const { return d_graph.gpuFrameMs(); }
        // True once the display reports presentation times; the FPS reading then uses them.
        bool presentTiming() const { return d_context.displayTiming() and d_presentTimingSeen; }
        float presentedFrameMs() const { return d_presentedFrameMs; }
        uint64_t presentedFrames() const { return d_presentedFrames; }
        std::span<PassTiming const> passTimings() const { return d_graph.timings(); }
        RenderGraph &graph() { return d_graph; }
        Dlss const &dlss() const { return d_dlss; }
        MetalFx const &metalFx() const { return d_metalFx; }
        // The size the scene renders at (the window's, or smaller when upscaled).
        VkExtent2D renderExtent() const { return d_renderExtent; }
        // Memory of the frame-local images: shared, and what it would be without sharing.
        VkDeviceSize transientMemory() const { return d_transient.size(); }
        VkDeviceSize transientMemoryUnshared() const { return d_transient.separateSize(); }
        std::span<PassTiming const> cpuTimings() const { return d_cpuTimings; }
        // Draw calls in the last frame after frustum culling: camera, and all shadow cascades.
        uint32_t sceneDraws() const { return d_sceneDraws; }
        uint32_t shadowDraws() const { return d_shadowDraws; }
        // The exposure in use and the one the scene asks for (EV100), as last read back.
        float ev100() const { return d_ev100; }
        float meteredEv100() const { return d_meteredEv100; }

    private:
        // The render size: DLSS's for d_dlssMode, or the window's scaled by d_renderScale.
        VkExtent2D scaledExtent() const;
        void createRenderTargets(VkExtent2D extent);
        void destroyRenderTargets();
        void createShadowMap(VkFormat format);
        void destroyShadowMap();
        // Recreates the shadow map when settings.shadowDepth changes.
        void applyShadowDepth(RenderSettings const &settings);
        uint32_t shadowLayersDue(
            RenderSettings const &settings, std::array<glm::vec4, kCascadeCount> const &spheres);
        void createSkyResources();
        void destroyPipelines(Pipelines &pipelines);
        std::expected<Pipelines, std::string> buildPipelines(VkFormat swapchainFormat);
        void collectShaderReload(bool wait);
        void recreateSwapchain(VkExtent2D extent, bool vsync);

        void updateSceneData(Frame &frame, FrameInput const &input);
        void updateWaterData(SceneData &scene, FrameInput const &input);
        float terrainHeight(float x, float z) const;
        // Whether a horizontal area at `center.y` can be seen from `eye` over the terrain.
        bool visibleOverTerrain(glm::vec3 eye, glm::vec3 center, float halfSize) const;
        glm::vec4 fitCharacterShadow(FrameInput const &input);
        void updateMotionData(SceneData &scene, FrameInput const &input);
        void updateDrawTransforms(Frame &frame, FrameInput const &input);
        void updateJoints(Frame &frame, FrameInput const &input);

        // The frame as render graph passes (see docs/engine/03-vulkan.md and gfx/render_graph).
        FrameResources
        importResources(Frame const &frame, RenderSettings const &settings, uint32_t imageIndex);
        ReflectionHandles importReflection(
            std::array<char const *, 2> const &names, ReflectionTargets const &targets);
        ImageHandle importTransient(char const *name, Image const &image, bool storage);
        void readSceneInputs(
            RenderGraph::PassBuilder &pass,
            FrameResources const &res,
            RenderSettings const &settings) const;
        void addSkyPasses(FrameResources const &res, Frame const &frame, FrameInput const &input);
        void
        addGeometryPasses(FrameResources const &res, Frame const &frame, FrameInput const &input);
        void
        addLightingPasses(FrameResources const &res, Frame const &frame, FrameInput const &input);
        void addOutputPasses(
            FrameResources const &res,
            Frame const &frame,
            FrameInput const &input,
            uint32_t imageIndex);

        void recordShadowPass(VkCommandBuffer cmd, Frame const &frame, FrameInput const &input);
        void recordReflection(
            VkCommandBuffer cmd,
            Frame const &frame,
            FrameInput const &input,
            ReflectionTargets const &targets,
            VkExtent2D extent,
            glm::mat4 const &viewProj,
            bool grass);
        void recordWater(VkCommandBuffer cmd, Frame const &frame);
        void recordSceneCopy(VkCommandBuffer cmd);
        void addReflectionTargets(
            std::array<char const *, 2> const &names,
            ReflectionTargets &targets,
            VkExtent2D extent,
            uint32_t mips);
        void finishReflectionTargets(ReflectionTargets &targets);
        void destroyReflectionTargets(ReflectionTargets &targets);
        void setTexture(uint32_t &slot, VkImageView view, bool storage);
        void setStorageImage(uint32_t &slot, VkImageView view);
        void declareFrame(
            FrameResources &res, Frame &frame, FrameInput const &input, uint32_t imageIndex);
        void destroyImage(Image &image);
        void recordScenePass(VkCommandBuffer cmd, Frame const &frame, FrameInput const &input);
        uint32_t recordDraws(
            VkCommandBuffer cmd,
            Frame const &frame,
            FrameInput const &input,
            DrawPipelines const &pipelines,
            glm::mat4 const &viewProj,
            uint32_t cascade);
        void prepareGrassBuffers(RenderSettings const &settings);
        void
        recordGrassCulling(VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings);
        void recordGrass(
            VkCommandBuffer cmd,
            Frame const &frame,
            RenderSettings const &settings,
            VkPipeline pipeline,
            size_t firstRing);
        void recordAmbientOcclusion(
            VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings);
        void recordBloom(VkCommandBuffer cmd, RenderSettings const &settings);
        void recordTaa(VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings);
        void recordDlss(VkCommandBuffer cmd);
        void recordMetalFxMotion(VkCommandBuffer cmd, FrameResources const &res);
        // DLSS or MetalFX is chosen, and this GPU has it (Retro shading keeps its aliased look).
        bool taaEnabled(RenderSettings const &settings) const;
        // Makes the render targets match the render scale or DLSS mode in `settings`.
        void applyRenderSize(RenderSettings const &settings);
        // The finished light the passes after TAA read: TAA's result, or the HDR image.
        uint32_t resolvedTexture(RenderSettings const &settings) const;
        // The history image written this frame (the other holds last frame's).
        size_t historySlot() const { return static_cast<size_t>(d_frameNumber % 2); }
        void recordExposure(VkCommandBuffer cmd, Frame const &frame, FrameInput const &input);
        void readExposure(Frame const &frame, RenderSettings const &settings);
        void createEnvironmentResources();
        void recordIndirect(VkCommandBuffer cmd, RenderSettings const &settings);
        void recordEnvironment(VkCommandBuffer cmd, Frame const &frame);
        void recordAtmosphere(VkCommandBuffer cmd, Frame const &frame, bool rebuildTransmittance);
        void recordClouds(VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings);
        // Clouds in front of geometry, over the lit scene; only near a low cloud layer.
        void
        recordCloudOverlay(VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings);
        void recordBrdfLut(VkCommandBuffer cmd);
        void recordPresentPass(VkCommandBuffer cmd, FrameInput const &input, uint32_t imageIndex);
        void recordCapture(VkCommandBuffer cmd, uint32_t imageIndex);
        void present(uint32_t imageIndex, FrameInput const &input);
        void collectPresentTimings();
        ImageData readCapture(VkExtent2D extent, VkFormat format);
};

} // namespace grphx::gfx
