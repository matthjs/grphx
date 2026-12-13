#include "gfx/renderer.hpp"

#include "core/log.hpp"
#include "core/paths.hpp"
#include "gfx/cloud_noise.hpp"
#include "gfx/pipeline_cache.hpp"
#include "gfx/pipelines.hpp"
#include "gfx/vertex_packing.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <stb_image_write.h>
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <future>
#include <limits>
#include <numbers>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace grphx::gfx
{

namespace
{

// Milliseconds since `start`, and restarts the clock.
float lap(std::chrono::steady_clock::time_point &start)
{
    auto const now = std::chrono::steady_clock::now();
    float const ms = std::chrono::duration<float, std::milli>(now - start).count();
    start = now;
    return ms;
}

// Push constants per shader (max 128 bytes). Matrices are 16-byte aligned on the GPU.
struct SkyPush
{
    VkDeviceAddress scene;
};

// A draw's transform this frame and last frame (motion vectors); one per draw in Frame::transforms.
struct DrawTransforms
{
    glm::mat4 model;
    glm::mat4 previous;
    glm::vec4 expression;
    glm::vec4 tissueOffset;
    glm::vec4 mouth;      // x: this frame, y: last frame; zw unused
    glm::vec4 tissueSize; // xy: upper/lower this frame, zw: last frame
};
static_assert(sizeof(DrawTransforms) == 192);
static_assert(sizeof(PackedSkinnedVertex) == 48);
static_assert(sizeof(PackedMorph) == 64);

struct MeshPush
{
    VkDeviceAddress scene;
    VkDeviceAddress vertices;
    VkDeviceAddress transforms; // this draw's DrawTransforms
    VkDeviceAddress textured;   // TexturedVertex per vertex, or 0
    VkDeviceAddress materials;  // TexturedMaterial table
    uint32_t        cascade;    // shadow pass only
    uint32_t        sampler;    // for material textures
};

struct SkinnedPush
{
    VkDeviceAddress scene;
    VkDeviceAddress vertices;
    VkDeviceAddress morphs;
    VkDeviceAddress joints;
    VkDeviceAddress previousJoints;
    VkDeviceAddress transforms; // this draw's DrawTransforms
    uint32_t        cascade;    // shadow pass only
    uint32_t        sampler;    // for the model's textures
};

struct TaaPush
{
    VkDeviceAddress scene;
    uint32_t        color;        // bindless textures
    uint32_t        depth;
    uint32_t        motion;
    uint32_t        history;
    uint32_t        target;       // bindless storage image
    uint32_t        sampler;
    uint32_t        width;
    uint32_t        height;
    glm::vec2       jitter;       // pixels
    float           historyScale; // pre-exposure now / when the history was made
    int             flags;        // bit 0: history valid, bit 1: k-DOP clipping
};
static_assert(offsetof(TaaPush, jitter) == 40);

struct GrassPush
{
    VkDeviceAddress scene;
    VkDeviceAddress heights;
    VkDeviceAddress blades;       // this ring's part of the visible blade list
    VkDeviceAddress command;      // this ring's indirect draw command
    glm::vec4       terrain;      // origin x, origin z, sample spacing, samples per side
    glm::vec4       ring;         // inner radius, outer radius, cell size, cells per side
    glm::vec4       blade;        // width, height, segments, wind strength
    glm::vec4       bareArea;     // center x, center z, half size x, half size z
    glm::vec4       flowers;      // x: share of blades that flower
    uint32_t        levels;       // max-height pyramid levels (level 0 is the heightmap)
    uint32_t        mainViewOnly; // 0: the water reflection also consumes this ring
};

struct AoPush
{
    VkDeviceAddress scene;
    uint32_t        depthTexture;
    uint32_t        aoImage;
    float           radius;
    float           strength;
    uint32_t        width;
    uint32_t        height;
    uint32_t        hdrTexture;    // visibility bitmask only: the light to bounce
    uint32_t        diffuseTexture;
    float           thickness;
    int             bounce;
    uint32_t        normalTexture; // the motion target: its zw hold the surface normal
};

struct PresentPush
{
    VkDeviceAddress exposure;      // ExposureState
    uint32_t        hdrTexture;
    uint32_t        sampler;
    float           preExposure;
    int             tonemapper;
    int             encodeSrgb;
    float           saturation;
    uint32_t        aoTexture;
    uint32_t        depthTexture;
    int             aoMode;        // 2: AO only, 3: bounce light only (indirect.slang applies both)
    uint32_t        bloomTexture;
    float           bloomStrength; // 0: off
    float           warmth;
    float           shadowLift;
    float           vignette;
    int             retro;         // bit 0: Retro shading, bit 1: dither to 16 bits
    uint32_t        motionTexture; // debug view
};

// Kept on the GPU between frames; see shaders/exposure.slang.
struct ExposureState
{
    float ev100;
    float exposure;
    float valid;
    float metered;
};

struct ExposurePush
{
    VkDeviceAddress state;
    uint32_t        hdrTexture;
    uint32_t        depthTexture;
    uint32_t        width;
    uint32_t        height;
    float           preExposure;
    float           deltaTime;
    float           compensation;
    float           minEv;
    float           maxEv;
    float           speed;
    float           manualEv;
    int             automatic;
};

// What a camera set to `ev100` multiplies luminance (cd/m^2) by: 1 / (1.2 * 2^EV100), so that
// an 18% grey card in sunlight lands near the middle of the image (Lagarde and de Rousiers 2014).
float exposureFromEv100(float ev100)
{
    return 1.0f / (1.2f * std::exp2(ev100));
}

// Diagnostic views with synthetic colors use a fixed exposure.
bool metersScene(RenderSettings const &settings)
{
    return settings.debugView == DebugView::Lit or settings.debugView == DebugView::BounceLight;
}

constexpr float kDiagnosticEv100 = 15.0f;

// Retro shading draws the whole frame as a 90s card would (shaders/retro.slang): none of the
// shadow maps, ambient occlusion, exposure, bloom or reflections of the modern path.
bool retroFrame(RenderSettings const &settings)
{
    return settings.shadingStyle == ShadingStyle::Retro;
}

// Element `index` (from 1) of the Halton sequence in `base`: points that cover [0, 1) evenly
// however many are taken, so the jitter samples a pixel evenly within a few frames.
float halton(uint32_t index, uint32_t base)
{
    float fraction = 1.0f;
    float result = 0.0f;
    while (index > 0)
    {
        fraction /= static_cast<float>(base);
        result += fraction * static_cast<float>(index % base);
        index /= base;
    }
    return result;
}

bool aoEnabled(RenderSettings const &settings)
{
    return settings.ambientOcclusion and settings.debugView != DebugView::Furnace and
        not retroFrame(settings);
}

// Bounce gathers source normals packed by the scene pass (see shaders/lighting.slang).
bool bounceEnabled(RenderSettings const &settings)
{
    return aoEnabled(settings) and settings.aoMethod == AoMethod::VisibilityBitmask and
        settings.bounceLight > 0.0f;
}

// Characters follow the world into Retro shading; on its own it is no per-surface style (it
// needs the frame around it), so a character style of Retro alone falls back to Soft.
ShadingStyle characterStyle(RenderSettings const &settings)
{
    if (retroFrame(settings) or settings.charactersMatchShading)
        return settings.shadingStyle;
    if (settings.characterShadingStyle == ShadingStyle::Retro)
        return ShadingStyle::Soft;
    return settings.characterShadingStyle;
}

struct LutPush
{
    VkDeviceAddress scene;
    uint32_t        target; // bindless storage image
    uint32_t        width;
    uint32_t        height;
};

struct IndirectPush
{
    uint32_t target;
    uint32_t diffuse;
    uint32_t specular;
    uint32_t reflectance;
    uint32_t ao;
    uint32_t depth;
    uint32_t width;
    uint32_t height;
    float    bounce;
};

struct EnvironmentPush
{
    VkDeviceAddress scene;
    uint32_t        source; // bindless texture
    uint32_t        target; // bindless storage image
    uint32_t        sampler;
    uint32_t        size;   // of the target, square
    float           roughness;
};

struct CloudPush
{
    VkDeviceAddress scene;
    uint32_t        target;  // bindless storage image
    uint32_t        noise;   // bindless texture array
    uint32_t        sampler; // repeating
    uint32_t        width;
    uint32_t        height;
    uint32_t        steps;   // raymarch steps; shape starts at 32 bytes, as in the shader
    glm::vec4       shape;   // coverage, base altitude, thickness, density
    glm::vec4       motion;  // x: wind speed, y: scale
    uint32_t        depth;   // overlay: bindless scene depth
};
static_assert(offsetof(CloudPush, shape) == 32);
// A camera this far below the cloud base or closer can see geometry inside the layer.
constexpr float kCloudOverlayReach = 400.0f;

struct BloomPush
{
    uint32_t source; // bindless texture
    uint32_t target; // bindless storage image
    uint32_t sampler;
    uint32_t mode;   // 0: first downsample (from the scene), 1: downsample, 2: upsample and add
    uint32_t width;
    uint32_t height;
};

struct WaterPush
{
    VkDeviceAddress scene;
    VkDeviceAddress heights;    // terrain heightmap
    glm::vec4       terrain;    // origin x, origin z, sample spacing, samples per side
    glm::vec4       grid;       // origin x, origin z, cell size, cells per side
    glm::vec4       screen;     // xy: size in pixels, zw: 1 / size
    uint32_t        sceneColor; // bindless textures
    uint32_t        sceneDepth;
};

static_assert(sizeof(WaterPush) <= Bindless::kPushConstantSize);
static_assert(sizeof(TaaPush) <= Bindless::kPushConstantSize);
static_assert(sizeof(SkinnedPush) <= Bindless::kPushConstantSize);
static_assert(sizeof(GrassPush) <= Bindless::kPushConstantSize);
static_assert(sizeof(PresentPush) <= Bindless::kPushConstantSize);
static_assert(sizeof(ExposurePush) <= Bindless::kPushConstantSize);

// Inside a pass: make one dispatch's writes visible to the next dispatch's reads. (Between
// passes the render graph places the barriers.)
void computeToCompute(VkCommandBuffer cmd)
{
    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

// One ring of grass around the camera. Further rings use larger cells and simpler blades.
struct GrassRing
{
    float inner;
    float outer;
    float cellSize;
    float segments;
};

constexpr std::array<GrassRing, 4> kGrassRings{{
    {0.0f, 18.0f, 0.10f, 6.0f},
    {12.0f, 44.0f, 0.20f, 4.0f},
    {32.0f, 96.0f, 0.42f, 2.0f},
    {76.0f, 170.0f, 0.85f, 1.0f},
}};

// The render graph and transient memory use the same names for colour and depth.
// Reflections pick coarser levels of detail as if this many times farther away (they are
// blurred, and drawn a second time).
constexpr float kReflectionDetailBias = 2.0f;
// Cut-out meshes smaller than this (bounding radius, m) stay out of shadows and reflections.
constexpr float kSmallPlant = 1.0f;
constexpr std::array<char const *, 2> kMirrorNames{"Mirror", "Mirror depth"};
constexpr std::array<char const *, 2> kWaterReflectionNames{
    "Water reflection", "Water reflection depth"};

constexpr VkDeviceSize kBladeSize = 48; // struct Blade in grass.slang

// Grid layout of one grass ring at the current density.
struct GrassRingLayout
{
    float    cellSize;
    uint32_t cells;    // per side
    uint32_t capacity; // maximum blades inside the ring
    uint32_t segments;
    float    width;
};

GrassRingLayout grassRingLayout(GrassRing const &ring, float density)
{
    float const densityScale = 1.0f / std::sqrt(std::max(density, 0.05f));
    float const cellSize = ring.cellSize * densityScale;
    float const width = 0.045f * cellSize / kGrassRings[0].cellSize * densityScale;
    // Every accepted root occupies a distinct unit cell in grid space. Extending the ring
    // by two cells on both edges covers each whole cell, including its diagonal and rounding.
    double const outer = static_cast<double>(ring.outer) / cellSize + 2.0;
    double const inner = std::max(0.0, static_cast<double>(ring.inner) / cellSize - 2.0);
    double const area = std::numbers::pi * (outer * outer - inner * inner);
    return {
        cellSize,
        static_cast<uint32_t>(std::ceil(2.0f * ring.outer / cellSize)) + 1,
        static_cast<uint32_t>(std::ceil(area)),
        static_cast<uint32_t>(ring.segments),
        std::min(width, 0.25f)};
}

struct Cascades
{
    std::array<glm::mat4, 4> viewProj;
    std::array<glm::vec4, 4> spheres; // xyz: centre of the slice, w: radius
    glm::vec4                splits;
    glm::vec4                texels;
};

// Can depth in this format be rendered, then sampled with filtering (comparison sampling)?
bool filterableDepth(VkPhysicalDevice device, VkFormat format)
{
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(device, format, &properties);
    VkFormatFeatureFlags const needed = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return (properties.optimalTilingFeatures & needed) == needed;
}

// Rotates world space into the sun's view: it looks along the sunlight.
glm::mat4 sunRotation(glm::vec3 sunDirection)
{
    glm::vec3 const up = std::abs(sunDirection.y) > 0.99f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
    return glm::lookAt(glm::vec3(0.0f), -sunDirection, up);
}

// Fits one orthographic shadow map around each slice of the camera frustum. Slices grow with
// distance (a blend of logarithmic and uniform splits). Each map is snapped to whole texels so
// shadows don't shimmer when the camera moves.
Cascades computeCascades(
    glm::mat4 const &view,
    glm::mat4 const &projection,
    glm::vec3 sunDirection,
    float shadowDistance,
    float resolution)
{
    constexpr float kNear = 0.1f;
    constexpr float kLambda = 0.8f;
    constexpr float kCasterReach = 300.0f; // casters this far towards the sun still cast shadows

    float const tanHalfX = 1.0f / projection[0][0];
    float const tanHalfY = -1.0f / projection[1][1];
    glm::mat4 const cameraToWorld = glm::inverse(view);
    glm::mat4 const lightRotation = sunRotation(sunDirection);

    Cascades cascades{};
    float sliceStart = kNear;
    for (size_t idx = 0; idx != 4; ++idx)
    {
        float const fraction = static_cast<float>(idx + 1) / 4.0f;
        float const logarithmic = kNear * std::pow(shadowDistance / kNear, fraction);
        float const uniform = kNear + (shadowDistance - kNear) * fraction;
        float const sliceEnd = glm::mix(uniform, logarithmic, kLambda);

        // Bounding sphere of the frustum slice: its size doesn't change as the camera turns.
        std::array<glm::vec3, 8> corners{};
        glm::vec3 center(0.0f);
        for (size_t corner = 0; corner != 8; ++corner)
        {
            float const depth = corner < 4 ? sliceStart : sliceEnd;
            float const x = (corner & 1) ? tanHalfX : -tanHalfX;
            float const y = (corner & 2) ? tanHalfY : -tanHalfY;
            glm::vec4 const world = cameraToWorld * glm::vec4(x * depth, y * depth, -depth, 1.0f);
            corners[corner] = glm::vec3(world);
            center += corners[corner] / 8.0f;
        }
        float radius = 0.0f;
        for (glm::vec3 const &corner : corners)
            radius = std::max(radius, glm::length(corner - center));
        radius = std::ceil(radius * 16.0f) / 16.0f;

        float const texel = 2.0f * radius / resolution;
        glm::vec3 lightCenter = glm::vec3(lightRotation * glm::vec4(center, 1.0f));
        lightCenter.x = std::floor(lightCenter.x / texel) * texel;
        lightCenter.y = std::floor(lightCenter.y / texel) * texel;

        glm::mat4 const projectionLight = glm::ortho(
            lightCenter.x - radius,
            lightCenter.x + radius,
            lightCenter.y - radius,
            lightCenter.y + radius,
            -lightCenter.z - radius - kCasterReach,
            -lightCenter.z + radius);

        cascades.viewProj[idx] = projectionLight * lightRotation;
        cascades.spheres[idx] = glm::vec4(center, radius);
        cascades.splits[static_cast<glm::length_t>(idx)] = sliceEnd;
        cascades.texels[static_cast<glm::length_t>(idx)] = texel;
        sliceStart = sliceEnd;
    }
    return cascades;
}

// How many pixels to render the mirror's reflection with: about one texel per screen pixel the
// glass covers, in steps of 64 rows so the size doesn't change every frame, within the texture.
VkExtent2D
mirrorRenderSize(glm::mat4 const &viewProj, VkExtent2D screen, glm::vec3 center, glm::vec2 halfSize)
{
    constexpr uint32_t kMaxWidth = 1024; // Renderer::kMirrorMaxSize
    constexpr uint32_t kMaxHeight = 1536;
    glm::vec2 lowest{1e9f};
    glm::vec2 highest{-1e9f};
    for (float const x : {-1.0f, 1.0f})
    {
        for (float const y : {-1.0f, 1.0f})
        {
            glm::vec4 const clip = viewProj *
                glm::vec4(center + glm::vec3(x * halfSize.x, y * halfSize.y, 0.0f), 1.0f);
            if (clip.w <= 1e-3f) // a corner behind the camera: we are right in front of it
                return {kMaxWidth, kMaxHeight};
            glm::vec2 const pixel =
                (glm::vec2(clip) / clip.w * 0.5f + 0.5f) * glm::vec2(screen.width, screen.height);
            lowest = glm::min(lowest, pixel);
            highest = glm::max(highest, pixel);
        }
    }
    glm::vec2 const covered = highest - lowest;
    float const rows = std::max(covered.y, covered.x * static_cast<float>(kMaxHeight) / kMaxWidth);
    uint32_t const height =
        std::clamp<uint32_t>((static_cast<uint32_t>(rows) + 63u) / 64u * 64u, 256u, kMaxHeight);
    return {height * kMaxWidth / kMaxHeight, height};
}

// The camera of the water's planar reflection: the main camera mirrored below the surface
// y = level, looking up through it. Its near plane is tilted onto the surface (Lengyel's oblique
// frustum, here for reverse-Z with an infinite far plane), so nothing below the water shows.
struct ReflectionCamera
{
    glm::mat4 viewProj;
    glm::vec3 position;
};

ReflectionCamera
waterReflectionCamera(glm::mat4 const &view, glm::mat4 const &projection, float level)
{
    glm::mat4 const cameraToWorld = glm::inverse(view);
    auto const mirror = [level](glm::vec3 v, float w)
    { return glm::vec3(v.x, w * 2.0f * level - v.y, v.z); };
    glm::vec3 const position = mirror(glm::vec3(cameraToWorld[3]), 1.0f);
    glm::vec3 const forward = mirror(-glm::vec3(cameraToWorld[2]), 0.0f);
    glm::vec3 const up = mirror(glm::vec3(cameraToWorld[1]), 0.0f);
    glm::mat4 const mirroredView = glm::lookAt(position, position + forward, up);

    // The clip plane in view space, facing up out of the water (a little below the surface, so
    // nothing is missing right at the waterline).
    glm::vec4 const plane =
        glm::transpose(glm::inverse(mirroredView)) * glm::vec4(0.0f, 1.0f, 0.0f, 0.03f - level);
    // Reverse-Z clips at z = w (near) and z = 0 (far). Rewriting z as w - a (plane . p) turns the
    // near plane into the clip plane; a is chosen so z stays >= 0 for everything in view, out to
    // infinity along each corner of the frustum.
    float const tanX = 1.0f / projection[0][0];
    float const tanY = -1.0f / projection[1][1];
    float largest = 1e-4f;
    for (float const x : {-tanX, tanX})
        for (float const y : {-tanY, tanY})
            largest = std::max(largest, glm::dot(glm::vec3(plane), glm::vec3(x, y, -1.0f)));
    glm::mat4 oblique = projection;
    for (glm::length_t column = 0; column != 4; ++column)
        oblique[column][2] = projection[column][3] - plane[column] / largest;
    return {oblique * mirroredView, position};
}

// Frustum planes (xyz: normal pointing inwards, w: distance) of a view-projection matrix, in the
// order left, right, bottom, top, z >= 0, z <= w. The last plane clips reflections.
std::array<glm::vec4, 6> frustumPlanes(glm::mat4 const &m)
{
    auto const row = [&](glm::length_t r) { return glm::vec4(m[0][r], m[1][r], m[2][r], m[3][r]); };
    std::array<glm::vec4, 6> planes{
        row(3) + row(0),
        row(3) - row(0),
        row(3) + row(1),
        row(3) - row(1),
        row(2),
        row(3) - row(2)};
    for (glm::vec4 &plane : planes)
    {
        float const length = glm::length(glm::vec3(plane));
        if (length > 0.0f) // the infinite far plane has no normal
            plane /= length;
    }
    return planes;
}

// `planeCount` 4 tests only the sides (our camera has an infinite far plane), 6 tests all.
bool sphereVisible(
    std::array<glm::vec4, 6> const &planes, size_t planeCount, glm::vec3 center, float radius)
{
    for (size_t idx = 0; idx != planeCount; ++idx)
        if (glm::dot(glm::vec3(planes[idx]), center) + planes[idx].w < -radius)
            return false;
    return true;
}

// Fills the mip chain of an image whose mip 0 was just rendered, by halving it step by step.
// The whole image stays in `layout` (the render graph's choice for a pass that both reads and
// writes it by blits); between the steps, each blit's result is made visible to the next.
void generateMips(VkCommandBuffer cmd, Image const &image, VkImageLayout layout)
{
    auto const size = [&](uint32_t mip)
    {
        return VkOffset3D{
            std::max(1, static_cast<int32_t>(image.extent.width >> mip)),
            std::max(1, static_cast<int32_t>(image.extent.height >> mip)),
            1};
    };
    for (uint32_t mip = 1; mip != image.mipLevels; ++mip)
    {
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, 1};
        blit.srcOffsets[1] = size(mip - 1);
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1};
        blit.dstOffsets[1] = size(mip);
        vkCmdBlitImage(cmd, image.image, layout, image.image, layout, 1, &blit, VK_FILTER_LINEAR);
        memoryBarrier(
            cmd,
            VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    }
}

VkRenderingAttachmentInfo
depthAttachment(VkImageView view, VkImageLayout layout, VkAttachmentStoreOp store, float clear)
{
    VkRenderingAttachmentInfo depth{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth.imageView = view;
    depth.imageLayout = layout;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = store;
    depth.clearValue.depthStencil = {clear, 0};
    return depth;
}

void setViewport(VkCommandBuffer cmd, VkExtent2D extent)
{
    VkViewport const viewport{
        0.0f,
        0.0f,
        static_cast<float>(extent.width),
        static_cast<float>(extent.height),
        0.0f,
        1.0f};
    VkRect2D const scissor{{0, 0}, extent};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
}

} // namespace

// Per-frame constants shared with shaders. Must match shaders/common.slang exactly.

struct alignas(16) SceneData
{
    glm::mat4 viewProj;
    glm::mat4 invViewProj;
    glm::vec4 cameraPos;
    glm::vec4 sunDir;   // xyz: direction towards the sun
    glm::vec4 sunColor; // rgb: color * intensity
    glm::vec4 groundColor;
    glm::vec4 player;   // xyz: player position, w: grass interaction radius
    glm::vec4
        lighting; // x: sky light, y: fog height falloff, z: cloud coverage, w: cloud speed
    float time;
    float fogDensity;
    int   shadingStyle;
    int   debugView;

    glm::mat4 shadowViewProj[5]; // the cascades, then the characters' own map
    glm::vec4 cascadeSplits;    // view depth where each cascade ends
    glm::vec4 cascadeTexels;    // world-space size of one shadow texel per cascade
    glm::vec4 shadowParams;     // x: enabled, y: filter radius in texels, z: 1 / resolution
    glm::vec4 characterShadow;  // x: 1 = in use, y: texel size, z: filter radius (metres)
    uint32_t  shadowMap;
    uint32_t  shadowSampler;
    uint32_t  transmittanceLut; // bindless textures, see shaders/atmosphere.slang
    uint32_t  skyViewLut;
    uint32_t  clouds;
    uint32_t  linearSampler;
    uint32_t  cloudShadowMap;   // top-down sunlight let through by the clouds
    uint32_t  mirrorTexture;
    glm::vec4 atmosphere;       // x: stylization, y: sky brightness, z: sky saturation
    glm::vec4 cloudShadow;      // xy: area center (x, z), z: area size, w: strength
    int       characterShadingStyle;
    uint32_t  environmentMap;   // see shaders/environment.slang
    uint32_t  skyIrradiance;
    uint32_t  brdfLut;
    int       skyLighting;      // bits: see shaders/lighting.slang
    float     retroFogStart;    // Retro shading: linear fog, in metres from the camera
    float     retroFogEnd;
    float     retroAmbient;     // Retro shading: global ambient light (also fills to 16 bytes)
    glm::vec4 mirrorUv;         // xy: share of the mirror texture rendered, zw: half a texel
    // Water (see shaders/water.slang and gfx/wave_simulation.hpp)
    glm::mat4 reflectionViewProj;   // the water reflection's camera
    glm::mat4 reflectionInvViewProj;
    glm::vec4 water;                // x: level, y: choppiness, z: foam, w: 1 = there is water
    glm::vec4 waveScales;           // xyz: 1 / tile size of each wave cascade, w: refraction
    glm::vec4 waterAbsorption;      // rgb: per metre
    glm::vec4 waterScattering;      // rgb: per metre
    glm::vec4 ripples;              // xy: corner of the ripple area (x, z), z: its size, w: layer
    uint32_t  waveDisplacement;     // bindless texture arrays, one layer per cascade
    uint32_t  waveDerivatives;
    uint32_t  waveMoments;
    uint32_t  waterReflection;      // bindless texture (~0u: none, use the environment map)
    uint32_t  rippleTexture;        // bindless texture array
    uint32_t  waveSampler;          // repeating, anisotropic
    uint32_t  waterReflectionDepth; // bindless texture
    uint32_t  padding3;
    glm::vec4 lake;                 // xy: centre (x, z), z: half the side of its square
    // Motion vectors for TAA: viewProj includes the jitter, these don't.
    glm::vec4 pixelToNdc;       // xy scale and zw offset remove jitter from fragment positions
    glm::mat4 previousViewProj; // last frame's camera, without jitter
    glm::vec4 previousCamera;   // xyz: last frame's camera position, w: last frame's time
    glm::vec4 previousPlayer;   // last frame's `player`
    glm::vec4 jitter;           // xy: jitter in NDC, z: texture LOD bias, w: velocity needed
};

Renderer::Renderer(Context &context, VkExtent2D windowExtent, bool vsync, bool offscreen) :
    d_context(context),
    d_bindless(context),
    d_shaders(paths::shaderDirectory()),
    d_waves(context, d_bindless),
    d_graph(context),
    d_transient(context),
    d_dlss(context),
    d_metalFx(context)
{
    // The scene pass writes five colour targets (SceneOutput in shaders/lighting.slang). Vulkan
    // only promises four, but every desktop GPU and Apple's offer eight.
    if (context.properties().limits.maxColorAttachments < 5)
        fatal("The GPU supports fewer than 5 colour attachments; grphx needs 5");
    d_swapchain = std::make_unique<Swapchain>(context, windowExtent, vsync, offscreen);
    // Every command buffer the graph starts sees the bindless set (compute only on a compute
    // queue, which has no graphics bind point).
    d_graph.setCommandBufferSetup(
        [this](VkCommandBuffer cmd, QueueType queue)
        {
            if (queue == QueueType::Graphics)
                d_bindless.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
            d_bindless.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
        });

    // Per-frame semaphores and constant buffers.
    for (Frame &frame : d_frames)
    {
        VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(
            vkCreateSemaphore(context.device(), &semaphoreInfo, nullptr, &frame.imageAvailable));

        frame.mirrorScene = context.createBuffer(sizeof(SceneData), 0, MemoryUsage::Upload);
        frame.waterScene = context.createBuffer(sizeof(SceneData), 0, MemoryUsage::Upload);
        frame.sceneData = context.createBuffer(sizeof(SceneData), 0, MemoryUsage::Upload);
        frame.transforms =
            context.createBuffer(kMaxDraws * sizeof(DrawTransforms), 0, MemoryUsage::Upload);
        frame.exposure = context.createBuffer(
            sizeof(ExposureState), VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Readback);
    }
    d_exposure = context.createBuffer(
        sizeof(ExposureState),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        MemoryUsage::GpuOnly);
    context.submitNow(
        [&](VkCommandBuffer cmd)
        {
            vkCmdFillBuffer(cmd, d_exposure.buffer, 0, VK_WHOLE_SIZE, 0);
            memoryBarrier(
                cmd,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        });

    VkSamplerCreateInfo samplerInfo{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(context.device(), &samplerInfo, nullptr, &d_linearSampler));
    d_linearSamplerIndex = d_bindless.addSampler(d_linearSampler);
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.anisotropyEnable = VK_TRUE;
    samplerInfo.maxAnisotropy = 8.0f;
    VK_CHECK(vkCreateSampler(context.device(), &samplerInfo, nullptr, &d_materialSampler));
    d_materialSamplerIndex = d_bindless.addSampler(d_materialSampler);
    d_materials = context.createBuffer(
        kMaxMaterials * sizeof(TexturedMaterial),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        MemoryUsage::Upload);
    samplerInfo.maxAnisotropy = 2.0f;
    VK_CHECK(vkCreateSampler(context.device(), &samplerInfo, nullptr, &d_waveSampler));
    d_waveSamplerIndex = d_bindless.addSampler(d_waveSampler);

    d_bloomTextures.fill(kInvalidIndex); // registered by createRenderTargets
    d_bloomStorage.fill(kInvalidIndex);
    // Shadow map: hardware depth comparison with bilinear filtering, for smooth shadow edges for
    // free.
    VkSamplerCreateInfo comparisonInfo{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    comparisonInfo.magFilter = VK_FILTER_LINEAR;
    comparisonInfo.minFilter = VK_FILTER_LINEAR;
    comparisonInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    comparisonInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    comparisonInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    comparisonInfo.compareEnable = VK_TRUE;
    comparisonInfo.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VK_CHECK(vkCreateSampler(d_context.device(), &comparisonInfo, nullptr, &d_shadowSampler));
    d_shadowSamplerIndex = d_bindless.addComparisonSampler(d_shadowSampler);
    d_shadow16 = filterableDepth(context.physicalDevice(), kShadowFormat16);
    createShadowMap(kDepthFormat);
    createSkyResources();
    createEnvironmentResources();

    // Compiles in the background; the first frame waits for it (see render()).
    requestShaderReload();
}

// Only Vulkan calls and logging; if those throw during shutdown there is nothing left to recover.
// NOLINTNEXTLINE(bugprone-exception-escape)
Renderer::~Renderer()
{
    // A background shader compile may still be running: wait for it and drop its result.
    if (d_pendingPipelines.valid())
    {
        try
        {
            std::expected<Pipelines, std::string> unused = d_pendingPipelines.get();
            if (unused)
                destroyPipelines(*unused);
        }
        catch (...) // a destructor must not throw; the compile failed, nothing to clean up
        {
            log::warn("Background shader compile failed during shutdown");
        }
    }
    d_context.waitIdle();
    destroyPipelines(d_pipelines);
    destroyRenderTargets();
    destroyShadowMap();
    d_context.destroyBuffer(d_waterIndices);
    d_context.destroyImage(d_transmittanceLut);
    d_context.destroyImage(d_skyViewLut);
    d_context.destroyImage(d_cloudShadow);
    d_context.destroyImage(d_cloudEnvironment);
    d_context.destroyImage(d_cloudNoise);
    for (VkImageView view : d_environmentViews)
        vkDestroyImageView(d_context.device(), view, nullptr);
    d_context.destroyImage(d_environment);
    d_context.destroyImage(d_skyIrradiance);
    d_context.destroyImage(d_brdfLut);
    vkDestroySampler(d_context.device(), d_repeatSampler, nullptr);
    for (GpuMesh &mesh : d_meshes)
    {
        d_context.destroyBuffer(mesh.vertices);
        d_context.destroyBuffer(mesh.morphs);
        d_context.destroyBuffer(mesh.indices);
        d_context.destroyBuffer(mesh.textured);
    }
    d_context.destroyBuffer(d_grassHeights);
    d_context.destroyBuffer(d_materials);
    d_context.destroyBuffer(d_captureBuffer);
    vkDestroySampler(d_context.device(), d_linearSampler, nullptr);
    vkDestroySampler(d_context.device(), d_materialSampler, nullptr);
    vkDestroySampler(d_context.device(), d_waveSampler, nullptr);
    for (auto &[index, texture] : d_textures)
        d_context.destroyImage(texture);
    vkDestroySampler(d_context.device(), d_shadowSampler, nullptr);
    for (Frame &frame : d_frames)
    {
        vkDestroySemaphore(d_context.device(), frame.imageAvailable, nullptr);
        d_context.destroyBuffer(frame.mirrorScene);
        d_context.destroyBuffer(frame.waterScene);
        d_context.destroyBuffer(frame.sceneData);
        d_context.destroyBuffer(frame.joints);
        d_context.destroyBuffer(frame.transforms);
        d_context.destroyBuffer(frame.grassBlades);
        d_context.destroyBuffer(frame.grassCommands);
        d_context.destroyBuffer(frame.exposure);
    }
    d_context.destroyBuffer(d_exposure);
    d_swapchain.reset();
}

void Renderer::setMirror(MeshId glass, glm::vec3 center, glm::vec2 halfSize)
{
    bool const first = d_mirrorMesh == kInvalidIndex;
    d_mirrorMesh = glass;
    d_mirrorCenter = center;
    d_mirrorHalfSize = halfSize;
    if (not first or d_renderExtent.width == 0)
        return;
    // Its targets are frame-local images like the others: create them all again.
    d_graph.waitIdle();
    destroyRenderTargets();
    createRenderTargets(scaledExtent());
}
// The mip-zero view follows once transient memory has placed the images.
void Renderer::addReflectionTargets(
    std::array<char const *, 2> const &names,
    ReflectionTargets &targets,
    VkExtent2D extent,
    uint32_t mips)
{
    VkImageUsageFlags const blit =
        mips > 1 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0;
    d_transient.add(
        names[0],
        {extent,
         kHdrFormat,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | blit,
         VK_IMAGE_ASPECT_COLOR_BIT,
         1,
         mips},
        targets.color);
    // The water reads its reflection's depth to find what each distorted ray hits.
    d_transient.add(
        names[1],
        {extent,
         kDepthFormat,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         VK_IMAGE_ASPECT_DEPTH_BIT},
        targets.depth);
}

void Renderer::finishReflectionTargets(ReflectionTargets &targets)
{
    targets.colorTarget = d_context.createMipView(targets.color, VK_IMAGE_ASPECT_COLOR_BIT, 0);
}
void Renderer::destroyReflectionTargets(ReflectionTargets &targets)
{
    if (targets.colorTarget)
        vkDestroyImageView(d_context.device(), targets.colorTarget, nullptr);
    targets.colorTarget = VK_NULL_HANDLE;
}

// Points a bindless slot at a view: registered the first time, updated after that (e.g. when
// render targets are created again on a resize).
void Renderer::setTexture(uint32_t &slot, VkImageView view, bool storage)
{
    if (slot == kInvalidIndex)
        slot = d_bindless.addTexture(view, d_graph.sampledLayout(storage));
    else
        d_bindless.updateTexture(slot, view, d_graph.sampledLayout(storage));
}

void Renderer::setStorageImage(uint32_t &slot, VkImageView view)
{
    if (slot == kInvalidIndex)
        slot = d_bindless.addStorageImage(view);
    else
        d_bindless.updateStorageImage(slot, view);
}
// Destroys an image the render graph may know: a new image can get the same handle.
void Renderer::destroyImage(Image &image)
{
    d_graph.forget(image.image);
    d_context.destroyImage(image);
}

void Renderer::setLake(Lake const &lake)
{
    d_lake = lake;
    d_hasLake = true;
    // A square grid; water.slang places each vertex from its index.
    std::vector<uint32_t> indices;
    uint32_t const row = kWaterCells + 1;
    for (uint32_t z = 0; z != kWaterCells; ++z)
    {
        for (uint32_t x = 0; x != kWaterCells; ++x)
        {
            uint32_t const i = z * row + x;
            indices.insert(indices.end(), {i, i + row, i + 1, i + 1, i + row, i + row + 1});
        }
    }
    d_context.destroyBuffer(d_waterIndices);
    d_waterIndices = d_context.createBufferWithData(
        indices.data(), indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    d_waterIndexCount = static_cast<uint32_t>(indices.size());
}

void Renderer::createShadowMap(VkFormat format)
{
    d_shadowMap = d_context.createImage(
        {kShadowResolution, kShadowResolution},
        format,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        kShadowLayers);
    for (uint32_t layer = 0; layer != kShadowLayers; ++layer)
        d_shadowLayerViews[layer] =
            d_context.createLayerView(d_shadowMap, VK_IMAGE_ASPECT_DEPTH_BIT, layer);
    VkImageLayout const sampled = d_graph.sampledLayout(false);
    if (d_shadowMapIndex == kInvalidIndex)
        d_shadowMapIndex = d_bindless.addTextureArray(d_shadowMap.view, sampled);
    else
        d_bindless.updateTextureArray(d_shadowMapIndex, d_shadowMap.view, sampled);
    d_shadowFrame = 0; // nothing drawn into it yet
}

void Renderer::destroyShadowMap()
{
    for (VkImageView &view : d_shadowLayerViews)
    {
        vkDestroyImageView(d_context.device(), view, nullptr);
        view = VK_NULL_HANDLE;
    }
    d_graph.forget(d_shadowMap.image);
    d_context.destroyImage(d_shadowMap);
}

void Renderer::applyShadowDepth(RenderSettings const &settings)
{
    VkFormat const format = settings.shadowDepth == ShadowDepth::Unorm16 and d_shadow16
        ? kShadowFormat16
        : kDepthFormat;
    if (format == d_shadowMap.format)
        return;
    d_graph.waitIdle();
    destroyShadowMap();
    createShadowMap(format);
}

void Renderer::createSkyResources()
{
    VkImageUsageFlags const usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    d_transmittanceLut =
        d_context.createImage(kTransmittanceSize, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_skyViewLut =
        d_context.createImage(kSkyViewSize, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_transmittanceTexture =
        d_bindless.addTexture(d_transmittanceLut.view, d_graph.sampledLayout(true));
    d_transmittanceStorage = d_bindless.addStorageImage(d_transmittanceLut.view);
    d_skyViewTexture = d_bindless.addTexture(d_skyViewLut.view, d_graph.sampledLayout(true));
    d_skyViewStorage = d_bindless.addStorageImage(d_skyViewLut.view);
    // Only red is sampled. The bindless storage shader writes without a format qualifier.
    VkFormatProperties3 features{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 properties{
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &features};
    vkGetPhysicalDeviceFormatProperties2(
        d_context.physicalDevice(), VK_FORMAT_R16_SFLOAT, &properties);
    constexpr VkFormatFeatureFlags2 kNeeded = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
        VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
    VkFormat const shadowFormat =
        (features.optimalTilingFeatures & kNeeded) == kNeeded ? VK_FORMAT_R16_SFLOAT : kHdrFormat;
    d_cloudShadow =
        d_context.createImage(kCloudShadowSize, shadowFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_cloudShadowTexture = d_bindless.addTexture(d_cloudShadow.view, d_graph.sampledLayout(true));
    d_cloudShadowStorage = d_bindless.addStorageImage(d_cloudShadow.view);
    d_cloudEnvironment =
        d_context.createImage(kCloudEnvironmentSize, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_cloudEnvironmentTexture =
        d_bindless.addTexture(d_cloudEnvironment.view, d_graph.sampledLayout(true));
    d_cloudEnvironmentStorage = d_bindless.addStorageImage(d_cloudEnvironment.view);

    std::vector<uint8_t> const noise = generateCloudNoise(kCloudNoiseSize);
    d_cloudNoise = d_context.createTextureWithData(
        {kCloudNoiseSize, kCloudNoiseSize},
        VK_FORMAT_R8G8B8A8_UNORM,
        kCloudNoiseSize,
        noise.data(),
        noise.size());
    d_cloudNoiseIndex = d_bindless.addTextureArray(d_cloudNoise.view, d_graph.sampledLayout(false));

    VkSamplerCreateInfo samplerInfo{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VK_CHECK(vkCreateSampler(d_context.device(), &samplerInfo, nullptr, &d_repeatSampler));
    d_repeatSamplerIndex = d_bindless.addSampler(d_repeatSampler);
}

void Renderer::createEnvironmentResources()
{
    VkImageUsageFlags const usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    d_environment = d_context.createImage(
        {kEnvironmentSize, kEnvironmentSize},
        kHdrFormat,
        usage,
        VK_IMAGE_ASPECT_COLOR_BIT,
        1,
        kEnvironmentMips);
    d_environmentTexture = d_bindless.addTexture(d_environment.view, d_graph.sampledLayout(true));
    for (uint32_t mip = 0; mip != kEnvironmentMips; ++mip)
    {
        d_environmentViews[mip] =
            d_context.createMipView(d_environment, VK_IMAGE_ASPECT_COLOR_BIT, mip);
        d_environmentStorage[mip] = d_bindless.addStorageImage(d_environmentViews[mip]);
    }
    d_environmentSource = d_bindless.addTexture(d_environmentViews[0], d_graph.sampledLayout(true));

    d_skyIrradiance = d_context.createImage({9, 1}, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_skyIrradianceTexture =
        d_bindless.addTexture(d_skyIrradiance.view, d_graph.sampledLayout(true));
    d_skyIrradianceStorage = d_bindless.addStorageImage(d_skyIrradiance.view);

    d_brdfLut = d_context.createImage(
        {kBrdfLutSize, kBrdfLutSize}, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_brdfLutTexture = d_bindless.addTexture(d_brdfLut.view, d_graph.sampledLayout(true));
    d_brdfLutStorage = d_bindless.addStorageImage(d_brdfLut.view);
}

// The screen-sized images, recreated on resize. The frame-local images that only the graphics
// queue touches go through the transient memory, where those never alive at the same time
// share memory; bindless slots stay the same.
VkExtent2D Renderer::scaledExtent() const
{
    VkExtent2D const window = d_swapchain->extent();
    if (d_dlssMode)
        return d_dlss.renderExtent(window, *d_dlssMode);
    auto const scaled = [this](uint32_t size)
    {
        float const pixels = std::round(static_cast<float>(size) * d_renderScale);
        return std::max(1u, static_cast<uint32_t>(pixels));
    };
    return {scaled(window.width), scaled(window.height)};
}

bool Renderer::taaEnabled(RenderSettings const &settings) const
{
    return not retroFrame(settings) and
        (settings.antiAliasing == AntiAliasing::Taa or
         (settings.antiAliasing == AntiAliasing::Dlss and not d_dlssMode) or
         (settings.antiAliasing == AntiAliasing::MetalFx and not d_metalFxMode));
}

void Renderer::applyRenderSize(RenderSettings const &settings)
{
    std::optional<DlssMode> dlssMode;
    if (settings.antiAliasing == AntiAliasing::Dlss and not retroFrame(settings) and
        d_dlss.prepare(d_swapchain->extent(), settings.dlssMode, settings.dlssPreset))
        dlssMode = settings.dlssMode;
    float const renderScale =
        dlssMode ? 1.0f : std::clamp(settings.renderScale, kMinRenderScale, 1.0f);
    std::optional<MetalFxMode> metalFxMode;
    if (settings.antiAliasing == AntiAliasing::MetalFx and not retroFrame(settings) and
        d_metalFx.available() and d_metalFx.supportsRenderScale(settings.metalFxMode, renderScale))
        metalFxMode = settings.metalFxMode;
    if (d_renderExtent.width == 0 or renderScale != d_renderScale or dlssMode != d_dlssMode or
        metalFxMode != d_metalFxMode) // the targets change size
    {
        d_renderScale = renderScale;
        d_dlssMode = dlssMode;
        d_metalFxMode = metalFxMode;
        if (d_renderExtent.width != 0)
        {
            d_graph.waitIdle();
            destroyRenderTargets();
        }
        createRenderTargets(scaledExtent());
    }
}

void Renderer::createRenderTargets(VkExtent2D extent)
{
    d_renderExtent = extent;
    log::info("Scene resolution {}x{}", extent.width, extent.height);
    VkExtent2D const half{std::max(1u, extent.width / 2), std::max(1u, extent.height / 2)};
    VkExtent2D const quarter{std::max(1u, half.width / 2), std::max(1u, half.height / 2)};
    constexpr VkImageUsageFlags kTarget =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    constexpr VkImageUsageFlags kStorage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    // The scene renders into an HDR image; a final pass tonemaps it into the swapchain. DLSS
    // and MetalFX read it and write the window-sized result instead.
    d_transient.add(
        "HDR",
        {.extent = extent,
         .format = kHdrFormat,
         .usage = kTarget | VK_IMAGE_USAGE_STORAGE_BIT |
             VK_IMAGE_USAGE_TRANSFER_SRC_BIT, // copied for water
         .metalExport = d_metalFx.available()},
        d_hdrTarget);
    d_transient.add("Indirect diffuse", {extent, kHdrFormat, kTarget}, d_indirectDiffuse);
    d_transient.add("Indirect specular", {extent, kHdrFormat, kTarget}, d_indirectSpecular);
    d_transient.add("Indirect reflectance", {extent, kHdrFormat, kTarget}, d_indirectReflectance);
    d_transient.add(
        "Depth",
        {.extent = extent,
         .format = kDepthFormat,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
         .metalExport = d_metalFx.available()},
        d_depthTarget);
    d_transient.add(
        "Motion",
        {.extent = extent,
         .format = kMotionFormat,
         .usage = kTarget | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, // also packed for MetalFX
         .metalExport = d_metalFx.available()},
        d_motionTarget);
    // MetalFX's temporal scaler reads RG16F motion vectors; the scene's target keeps the surface
    // normals in .zw, so its .xy are packed into one for MetalFX.
    if (d_metalFxMode == MetalFxMode::Temporal)
        d_transient.add(
            "MetalFX motion",
            {.extent = extent,
             .format = VK_FORMAT_R16G16_SFLOAT,
             .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
             .metalExport = true},
            d_metalFxMotion);
    // Ambient occlusion is computed at half resolution and upsampled using the scene depth.
    d_transient.add("Ambient occlusion", {half, kAoFormat, kStorage}, d_aoTarget);
    d_transient.add(
        "Bloom",
        {quarter, kHdrFormat, kStorage, VK_IMAGE_ASPECT_COLOR_BIT, 1, kBloomMips},
        d_bloom);
    d_transient.add(
        "Scene copy",
        {extent, kHdrFormat, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
        d_sceneCopy);
    addReflectionTargets(kWaterReflectionNames, d_waterReflection, half, kWaterReflectionMips);
    if (d_mirrorMesh != kInvalidIndex)
        addReflectionTargets(kMirrorNames, d_mirror, kMirrorMaxSize, 1);
    d_transient.setEnabled(d_graph.options().aliasing);
    d_transient.create();
    finishReflectionTargets(d_waterReflection);
    if (d_mirrorMesh != kInvalidIndex)
    {
        finishReflectionTargets(d_mirror);
        setTexture(d_mirrorTexture, d_mirror.color.view, false);
    }
    for (uint32_t mip = 0; mip != kBloomMips; ++mip)
        d_bloomViews[mip] = d_context.createMipView(d_bloom, VK_IMAGE_ASPECT_COLOR_BIT, mip);

    // Written on the async compute queue: memory of their own.
    d_cloudTarget = d_context.createImage(half, kHdrFormat, kStorage, VK_IMAGE_ASPECT_COLOR_BIT);
    // TAA's history outlives the frame: memory of its own too. Its contents start over.
    for (size_t idx = 0; idx != d_history.size(); ++idx)
    {
        d_history[idx] =
            d_context.createImage(extent, kHdrFormat, kStorage, VK_IMAGE_ASPECT_COLOR_BIT);
        setTexture(d_historyTexture[idx], d_history[idx].view, true);
        setStorageImage(d_historyStorage[idx], d_history[idx].view);
    }
    d_historyValid = false;
    setTexture(d_motionTextureIndex, d_motionTarget.view, false);
    // DLSS and MetalFX write the window-sized result (render graph: a storage image). MetalFX
    // also needs it to be a render target (MTLTextureUsageRenderTarget).
    if (d_dlssMode or d_metalFxMode)
    {
        d_upscaled = d_context.createImage(
            d_swapchain->extent(),
            kHdrFormat,
            kStorage | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
            1,
            d_metalFx.available());
        setTexture(d_upscaledTexture, d_upscaled.view, true);
    }
    d_reflectionClouds = d_context.createImage(
        {std::max(1u, half.width / 2), std::max(1u, half.height / 2)},
        kHdrFormat,
        kStorage,
        VK_IMAGE_ASPECT_COLOR_BIT);

    setTexture(d_cloudTexture, d_cloudTarget.view, true);
    setStorageImage(d_cloudStorage, d_cloudTarget.view);
    setTexture(d_hdrTextureIndex, d_hdrTarget.view, true);
    setStorageImage(d_hdrStorageIndex, d_hdrTarget.view);
    setTexture(d_indirectDiffuseIndex, d_indirectDiffuse.view, false);
    setTexture(d_indirectSpecularIndex, d_indirectSpecular.view, false);
    setTexture(d_indirectReflectanceIndex, d_indirectReflectance.view, false);
    setTexture(d_depthTextureIndex, d_depthTarget.view, false);
    if (d_depthReadTexture == kInvalidIndex)
        d_depthReadTexture = d_bindless.addTexture(d_depthTarget.view, d_graph.depthReadLayout());
    else
        d_bindless.updateTexture(d_depthReadTexture, d_depthTarget.view, d_graph.depthReadLayout());
    setTexture(d_aoTextureIndex, d_aoTarget.view, true);
    setStorageImage(d_aoStorageIndex, d_aoTarget.view);
    for (uint32_t mip = 0; mip != kBloomMips; ++mip)
    {
        setTexture(d_bloomTextures[mip], d_bloomViews[mip], true);
        setStorageImage(d_bloomStorage[mip], d_bloomViews[mip]);
    }
    setTexture(d_waterReflectionTexture, d_waterReflection.color.view, false);
    setTexture(d_waterReflectionDepthTexture, d_waterReflection.depth.view, false);
    setTexture(d_reflectionCloudTexture, d_reflectionClouds.view, true);
    setStorageImage(d_reflectionCloudStorage, d_reflectionClouds.view);
    setTexture(d_sceneCopyTexture, d_sceneCopy.view, false);

    // The Metal textures are exported from the images just made; a new size or mode needs a new
    // scaler (and one old scaler can't outlive its images).
    if (d_metalFxMode and
        not d_metalFx.prepare(
            d_hdrTarget,
            d_depthTarget,
            *d_metalFxMode == MetalFxMode::Temporal ? &d_metalFxMotion : nullptr,
            d_upscaled,
            *d_metalFxMode))
        d_metalFxMode.reset(); // TAA takes over (taaEnabled)
}
// The water's screen-sized images: its reflection (half resolution), the clouds for that
// reflection (half of that again, like the main clouds) and the copy of the scene it refracts.

void Renderer::destroyRenderTargets()
{
    if (d_renderExtent.width == 0)
        return;
    d_renderExtent = {};
    d_metalFx.release(); // the Metal textures refer to the images destroyed below
    for (Image const *image :
         {&d_hdrTarget,
          &d_indirectDiffuse,
          &d_indirectSpecular,
          &d_indirectReflectance,
          &d_depthTarget,
          &d_motionTarget,
          &d_metalFxMotion,
          &d_aoTarget,
          &d_bloom,
          &d_sceneCopy,
          &d_waterReflection.color,
          &d_waterReflection.depth,
          &d_mirror.color,
          &d_mirror.depth})
        d_graph.forget(image->image);
    for (ReflectionTargets *targets : {&d_waterReflection, &d_mirror})
        destroyReflectionTargets(*targets);
    for (VkImageView view : d_bloomViews)
        vkDestroyImageView(d_context.device(), view, nullptr);
    d_bloomViews = {};
    d_transient.destroy();
    destroyImage(d_cloudTarget);
    destroyImage(d_reflectionClouds);
    for (Image &history : d_history)
        destroyImage(history);
    if (d_upscaled.image)
        destroyImage(d_upscaled);
}

MeshId Renderer::uploadMesh(MeshData const &data)
{
    GpuMesh mesh;
    mesh.skinned = data.skinned();
    mesh.masked = data.masked;

    // A tight box for static geometry and a sphere for animated meshes.
    glm::vec3 lo(std::numeric_limits<float>::max());
    glm::vec3 hi(std::numeric_limits<float>::lowest());
    auto const grow = [&](glm::vec4 const &position)
    {
        lo = glm::min(lo, glm::vec3(position));
        hi = glm::max(hi, glm::vec3(position));
    };
    for (Vertex const &vertex : data.vertices)
        grow(vertex.position);
    for (SkinnedVertex const &vertex : data.skinnedVertices)
        grow(vertex.position);
    mesh.boundsCenter = (lo + hi) * 0.5f;
    mesh.boundsHalfSize = (hi - lo) * 0.5f;
    mesh.boundsRadius = glm::length(mesh.boundsHalfSize);

    // GPU-only memory through a staging copy: the fastest to read on every GPU.
    if (mesh.skinned)
    {
        PackedSkinnedMesh const packed = packSkinnedVertices(data.skinnedVertices);
        mesh.vertices = d_context.createBufferWithData(
            packed.vertices.data(),
            packed.vertices.size() * sizeof(PackedSkinnedVertex),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        if (not packed.morphs.empty())
            mesh.morphs = d_context.createBufferWithData(
                packed.morphs.data(),
                packed.morphs.size() * sizeof(PackedMorph),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }
    else
        mesh.vertices = d_context.createBufferWithData(
            data.vertices.data(),
            data.vertices.size() * sizeof(Vertex),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if (not data.textured.empty())
    {
        if (data.textured.size() != data.vertices.size())
            fatal("A textured mesh needs one TexturedVertex per vertex");
        mesh.textured = d_context.createBufferWithData(
            data.textured.data(),
            data.textured.size() * sizeof(TexturedVertex),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }

    size_t const vertexCount = mesh.skinned ? data.skinnedVertices.size() : data.vertices.size();
    if (vertexCount <= size_t{std::numeric_limits<uint16_t>::max()} + 1)
    {
        std::vector<uint16_t> const indices(data.indices.begin(), data.indices.end());
        mesh.indexType = VK_INDEX_TYPE_UINT16;
        mesh.indices = d_context.createBufferWithData(
            indices.data(), indices.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    }
    else
        mesh.indices = d_context.createBufferWithData(
            data.indices.data(),
            data.indices.size() * sizeof(uint32_t),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    mesh.indexCount = static_cast<uint32_t>(data.indices.size());

    MeshId id = 0;
    if (d_freeMeshes.empty())
    {
        d_meshes.push_back(mesh);
        id = static_cast<MeshId>(d_meshes.size() - 1);
    }
    else
    {
        id = d_freeMeshes.back();
        d_freeMeshes.pop_back();
        d_meshes[id] = mesh;
    }
    if (d_scope)
        d_scope->meshes.push_back(id);
    return id;
}

void Renderer::setLevelOfDetail(MeshId fine, MeshId coarse, float ratio)
{
    d_meshes[fine].coarser = coarse;
    d_meshes[fine].coarserFrom = ratio;
}

uint32_t Renderer::uploadTexture(ImageData const &image)
{
    Image texture = image.bc7.empty()
        ? d_context.createMipmappedTexture(
              {image.width, image.height},
              image.linear ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R8G8B8A8_SRGB,
              image.rgba.data())
        : d_context.createBc7Texture(
              {image.width, image.height}, image.mipLevels, image.bc7, image.linear);
    uint32_t const index = d_bindless.addTexture(texture.view);
    d_textures.emplace(index, texture);
    if (d_scope)
        d_scope->textures.push_back(index);
    return index;
}

void Renderer::beginResourceScope()
{
    d_scope = ResourceScope{.firstMaterial = d_materialCount};
}

ResourceScope Renderer::endResourceScope()
{
    if (not d_scope)
        return {};
    ResourceScope scope = std::move(*d_scope);
    scope.materialCount = d_materialCount - scope.firstMaterial;
    d_scope.reset();
    return scope;
}

void Renderer::releaseResources(ResourceScope &scope)
{
    d_context.waitIdle();
    for (MeshId const id : scope.meshes)
    {
        GpuMesh &mesh = d_meshes[id];
        d_context.destroyBuffer(mesh.vertices);
        d_context.destroyBuffer(mesh.textured);
        d_context.destroyBuffer(mesh.morphs);
        d_context.destroyBuffer(mesh.indices);
        mesh = {};
        d_freeMeshes.push_back(id);
    }
    for (uint32_t const index : scope.textures)
    {
        auto const found = d_textures.find(index);
        d_context.destroyImage(found->second);
        d_textures.erase(found);
        d_bindless.releaseTexture(index);
    }
    if (scope.materialCount != 0)
    {
        if (scope.firstMaterial + scope.materialCount != d_materialCount)
            fatal("Materials released out of order");
        d_materialCount = scope.firstMaterial;
    }
    scope = {};
}

uint32_t Renderer::addMaterial(TexturedMaterial const &material)
{
    if (d_materialCount == kMaxMaterials)
        fatal("Too many materials");
    // Written once, before any frame uses this entry: no synchronisation needed.
    static_cast<TexturedMaterial *>(d_materials.mapped)[d_materialCount] = material;
    return d_materialCount++;
}

void Renderer::setGrassField(GrassField const &field)
{
    d_context.waitIdle();
    d_context.destroyBuffer(d_grassHeights);
    d_terrainHeights = field.heights;

    // Max-height pyramid: the grass cull uses it to skip terrain that cannot block a blade.
    std::vector<float> pyramid = field.heights;
    uint32_t side = field.samples;
    uint32_t levels = 1;
    while (side > 1)
    {
        uint32_t const next = (side + 1) / 2;
        size_t const previous = pyramid.size() - static_cast<size_t>(side) * side;
        size_t const base = pyramid.size();
        pyramid.resize(base + static_cast<size_t>(next) * next);
        auto const at = [&](uint32_t x, uint32_t y)
        { return pyramid[previous + static_cast<size_t>(y) * side + x]; };
        for (uint32_t y = 0; y != next; ++y)
            for (uint32_t x = 0; x != next; ++x)
            {
                float maximum = at(x * 2, y * 2);
                if (x * 2 + 1 < side)
                    maximum = std::max(maximum, at(x * 2 + 1, y * 2));
                if (y * 2 + 1 < side)
                {
                    maximum = std::max(maximum, at(x * 2, y * 2 + 1));
                    if (x * 2 + 1 < side)
                        maximum = std::max(maximum, at(x * 2 + 1, y * 2 + 1));
                }
                pyramid[base + static_cast<size_t>(y) * next + x] = maximum;
            }
        side = next;
        ++levels;
    }
    d_terrainPyramidLevels = levels;
    d_grassHeights = d_context.createBufferWithData(
        pyramid.data(), pyramid.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    d_grassTerrain = {
        field.origin.x, field.origin.y, field.spacing, static_cast<float>(field.samples)};
    d_grassBareArea = {
        field.bareCenter.x, field.bareCenter.y, field.bareHalfSize.x, field.bareHalfSize.y};
}

std::expected<Renderer::Pipelines, std::string> Renderer::buildPipelines(VkFormat swapchainFormat)
{
    ZoneScoped;
    static constexpr char const *kStages[] = {"vertexMain", "fragmentMain"};
    static constexpr char const *kSkyStages[] = {
        "vertexMain", "fragmentMain", "reflectionMain", "occludedMain", "directMain"};
    static constexpr char const *kStagesWithShadow[] = {
        "vertexMain",
        "fragmentMain",
        "shadowVertexMain",
        "reflectionVertex",
        "reflectionMain",
        "occludedMain",
        "directMain"};
    static constexpr char const *kCompute[] = {"computeMain"};
    // mesh.slang's entries for meshes with materials, in the order of kStagesWithShadow (no
    // shadow entry: shadows need only positions).
    static constexpr char const *kTexturedStages[] = {
        "texturedVertexMain",
        "texturedFragmentMain",
        "texturedReflectionVertex",
        "texturedReflectionMain",
        "texturedOccludedMain",
        "texturedDirectMain",
        "maskedFragmentMain",
        "maskedReflectionMain",
        "maskedOccludedMain",
        "maskedDirectMain",
        "maskedShadowVertex",
        "maskedShadowMain"};

    static constexpr char const *kGrassStages[] = {
        "vertexMain",
        "fragmentMain",
        "cullMain",
        "reflectionVertex",
        "reflectionMain",
        "occludedMain",
        "directMain"};
    static constexpr char const *kBloomStages[] = {"downsampleMain", "upsampleMain"};
    static constexpr char const *kAoStages[] = {"ssaoMain", "bitmaskMain"};

    // All modules compile in parallel.
    static constexpr char const *kLutStages[] = {"transmittanceMain", "skyViewMain"};
    static constexpr char const *kCloudStages[] = {
        "computeMain", "shadowMain", "environmentMain", "overlayMain"};
    static constexpr char const *kEnvironmentStages[] = {
        "captureMain", "prefilterMain", "irradianceMain", "brdfLutMain"};
    static constexpr char const *kWaterStages[] = {
        "vertexMain", "fragmentMain", "underwaterVertex", "underwaterFragment"};
    static constexpr char const *kWaveStages[] = {
        "initialMain", "spectrumMain", "fftMain", "assembleMain", "rippleMain"};
    // What the scene pass and the water write (SceneOutput in shaders/lighting.slang).
    static constexpr std::array<VkFormat, 5> kSceneFormats{
        kHdrFormat, kHdrFormat, kHdrFormat, kHdrFormat, kMotionFormat};
    static constexpr std::array<VkFormat, 2> kWaterFormats{kHdrFormat, kMotionFormat};
    std::array<ShaderRequest, 16> const requests{{
        {"sky_luts", kLutStages},
        {"clouds", kCloudStages},
        {"sky", kSkyStages},
        {"mesh", kStagesWithShadow},
        {"skinned", kStagesWithShadow},
        {"grass", kGrassStages},
        {"ambient_occlusion", kAoStages},
        {"bloom", kBloomStages},
        {"present", kStages},
        {"environment", kEnvironmentStages},
        {"indirect", kCompute},
        {"water", kWaterStages},
        {"waves", kWaveStages},
        {"exposure", kCompute},
        {"taa", kCompute},
        {"mesh", kTexturedStages},
    }};
    std::vector<ShaderResult> const compiled = d_shaders.compileAll(requests);
    for (ShaderResult const &result : compiled)
        if (not result)
            return std::unexpected(result.error());
    auto const &luts = compiled[0];
    auto const &clouds = compiled[1];
    auto const &sky = compiled[2];
    auto const &mesh = compiled[3];
    auto const &skinned = compiled[4];
    auto const &grass = compiled[5];
    auto const &ao = compiled[6];
    auto const &bloom = compiled[7];
    auto const &present = compiled[8];
    auto const &environment = compiled[9];
    auto const &indirect = compiled[10];
    auto const &water = compiled[11];
    auto const &waves = compiled[12];
    auto const &exposure = compiled[13];
    auto const &taa = compiled[14];
    auto const &texturedMesh = compiled[15];

    Pipelines fresh;
    VkDevice const device = d_context.device();
    PipelineCache cache(device, d_context.properties());
    VkPipelineLayout const layout = d_bindless.pipelineLayout();

    // Each fragment entry emits exactly the attachments consumed by its lighting path.
    auto buildScene = [&](ScenePipelines &scene,
                          std::span<VkFormat const> formats,
                          size_t fragment,
                          size_t skyFragment,
                          size_t texturedFragment,
                          size_t maskedFragment)
    {
        GraphicsPipelineDesc desc{};
        desc.vertex = &(*sky)[0];
        desc.fragmentEntry = kStagesWithShadow[fragment];
        desc.fragment = &(*sky)[skyFragment];
        desc.colorFormats = formats;
        desc.depthFormat = kDepthFormat;
        desc.depthTest = true; // the sky triangle at reverse-Z zero fills only uncovered pixels
        scene.sky = createGraphicsPipeline(device, cache.handle(), layout, desc);

        desc.depthWrite = true;
        for (auto const &[shaders, solid, wireframe] :
             {std::tuple{&*mesh, &scene.mesh, &scene.meshWireframe},
              std::tuple{&*skinned, &scene.skinned, &scene.skinnedWireframe}})
        {
            desc.vertex = &(*shaders)[0];
            desc.fragment = &(*shaders)[fragment];
            desc.polygonMode = VK_POLYGON_MODE_FILL;
            *solid = createGraphicsPipeline(device, cache.handle(), layout, desc);
            desc.polygonMode = VK_POLYGON_MODE_LINE;
            if (d_context.wireframe()) // optional: without it the wireframe view draws solid
                *wireframe = createGraphicsPipeline(device, cache.handle(), layout, desc);
        }
        desc.polygonMode = VK_POLYGON_MODE_FILL;
        desc.vertexEntry = kTexturedStages[0];
        desc.fragmentEntry = kTexturedStages[texturedFragment];
        desc.vertex = &(*texturedMesh)[0];
        desc.fragment = &(*texturedMesh)[texturedFragment];
        scene.texturedMesh = createGraphicsPipeline(device, cache.handle(), layout, desc);
        desc.fragmentEntry = kTexturedStages[maskedFragment];
        desc.fragment = &(*texturedMesh)[maskedFragment];
        scene.maskedMesh = createGraphicsPipeline(device, cache.handle(), layout, desc);
        desc.vertexEntry = "vertexMain";
        desc.fragmentEntry = kStagesWithShadow[fragment];

        desc.vertex = &(*grass)[0];
        desc.fragment = &(*grass)[fragment];
        desc.polygonMode = VK_POLYGON_MODE_FILL;
        desc.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; // one strip per blade (instance)
        scene.grass = createGraphicsPipeline(device, cache.handle(), layout, desc);
    };
    static constexpr std::array<VkFormat, 4> kOccludedFormats{
        kHdrFormat, kHdrFormat, kHdrFormat, kMotionFormat};
    static constexpr std::array<VkFormat, 2> kDirectFormats{kHdrFormat, kMotionFormat};
    buildScene(fresh.bounced, kSceneFormats, 1, 1, 1, 6);
    buildScene(fresh.occluded, kOccludedFormats, 5, 3, 4, 8);
    buildScene(fresh.direct, kDirectFormats, 6, 4, 5, 9);

    // Planar reflections shade directly into one target. No indirect buffers or motion.
    GraphicsPipelineDesc reflection{};
    reflection.colorFormats = {&kHdrFormat, 1};
    reflection.depthFormat = kDepthFormat;
    reflection.depthTest = true;
    reflection.fragmentEntry = "reflectionMain";
    reflection.vertex = &(*sky)[0];
    reflection.fragment = &(*sky)[2];
    fresh.reflectedSky = createGraphicsPipeline(device, cache.handle(), layout, reflection);
    reflection.vertexEntry = "reflectionVertex";
    reflection.depthWrite = true;
    reflection.vertex = &(*mesh)[3];
    reflection.fragment = &(*mesh)[4];
    fresh.reflectedMesh = createGraphicsPipeline(device, cache.handle(), layout, reflection);
    reflection.vertexEntry = kTexturedStages[2];
    reflection.fragmentEntry = kTexturedStages[3];
    reflection.vertex = &(*texturedMesh)[2];
    reflection.fragment = &(*texturedMesh)[3];
    fresh.reflectedTexturedMesh =
        createGraphicsPipeline(device, cache.handle(), layout, reflection);
    reflection.fragmentEntry = kTexturedStages[7];
    reflection.fragment = &(*texturedMesh)[7];
    fresh.reflectedMaskedMesh = createGraphicsPipeline(device, cache.handle(), layout, reflection);
    reflection.vertexEntry = "reflectionVertex";
    reflection.fragmentEntry = "reflectionMain";
    reflection.vertex = &(*skinned)[3];
    reflection.fragment = &(*skinned)[4];
    fresh.reflectedSkinned = createGraphicsPipeline(device, cache.handle(), layout, reflection);
    reflection.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    reflection.vertex = &(*grass)[3];
    reflection.fragment = &(*grass)[4];
    fresh.reflectedGrass = createGraphicsPipeline(device, cache.handle(), layout, reflection);

    // Shadow maps: depth only, standard depth (0 = near the sun), biased against shadow acne.
    GraphicsPipelineDesc shadowDesc{};
    shadowDesc.vertexEntry = "shadowVertexMain";
    shadowDesc.depthFormat = kDepthFormat;
    shadowDesc.depthTest = true;
    shadowDesc.depthWrite = true;
    shadowDesc.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
    shadowDesc.depthBias = true;
    shadowDesc.depthBiasConstant = 1.5f;
    shadowDesc.depthBiasSlope = 2.0f;
    shadowDesc.vertex = &(*mesh)[2];
    fresh.shadowMesh = createGraphicsPipeline(device, cache.handle(), layout, shadowDesc);
    shadowDesc.vertex = &(*skinned)[2];
    fresh.shadowSkinned = createGraphicsPipeline(device, cache.handle(), layout, shadowDesc);
    // A 16-bit map: the constant bias, in steps of the format, is then about 1.5 steps of 1/65536
    // (32-bit float steps are far finer, so there it hardly adds to the slope bias).
    shadowDesc.depthFormat = kShadowFormat16;
    shadowDesc.vertex = &(*mesh)[2];
    fresh.shadowMesh16 = createGraphicsPipeline(device, cache.handle(), layout, shadowDesc);
    shadowDesc.vertex = &(*skinned)[2];
    fresh.shadowSkinned16 = createGraphicsPipeline(device, cache.handle(), layout, shadowDesc);
    // Masked meshes test alpha in a fragment shader, which the other shadow pipelines don't have.
    shadowDesc.vertexEntry = kTexturedStages[10];
    shadowDesc.fragmentEntry = kTexturedStages[11];
    shadowDesc.vertex = &(*texturedMesh)[10];
    shadowDesc.fragment = &(*texturedMesh)[11];
    fresh.shadowMasked16 = createGraphicsPipeline(device, cache.handle(), layout, shadowDesc);
    shadowDesc.depthFormat = kDepthFormat;
    fresh.shadowMasked = createGraphicsPipeline(device, cache.handle(), layout, shadowDesc);

    fresh.grassCulling =
        createComputePipeline(device, cache.handle(), layout, (*grass)[2], "cullMain");
    fresh.transmittanceLut =
        createComputePipeline(device, cache.handle(), layout, (*luts)[0], "transmittanceMain");
    fresh.skyViewLut =
        createComputePipeline(device, cache.handle(), layout, (*luts)[1], "skyViewMain");
    fresh.clouds =
        createComputePipeline(device, cache.handle(), layout, (*clouds)[0], "computeMain");
    fresh.cloudShadow =
        createComputePipeline(device, cache.handle(), layout, (*clouds)[1], "shadowMain");
    fresh.cloudEnvironment =
        createComputePipeline(device, cache.handle(), layout, (*clouds)[2], "environmentMain");
    fresh.cloudOverlay =
        createComputePipeline(device, cache.handle(), layout, (*clouds)[3], "overlayMain");
    fresh.ambientOcclusion =
        createComputePipeline(device, cache.handle(), layout, (*ao)[0], "ssaoMain");
    fresh.ambientOcclusionBitmask =
        createComputePipeline(device, cache.handle(), layout, (*ao)[1], "bitmaskMain");
    fresh.exposure =
        createComputePipeline(device, cache.handle(), layout, (*exposure)[0], "computeMain");
    fresh.taa = createComputePipeline(device, cache.handle(), layout, (*taa)[0], "computeMain");
    fresh.bloomDownsample =
        createComputePipeline(device, cache.handle(), layout, (*bloom)[0], "downsampleMain");
    fresh.bloomUpsample =
        createComputePipeline(device, cache.handle(), layout, (*bloom)[1], "upsampleMain");
    fresh.environmentCapture =
        createComputePipeline(device, cache.handle(), layout, (*environment)[0], "captureMain");
    fresh.environmentPrefilter =
        createComputePipeline(device, cache.handle(), layout, (*environment)[1], "prefilterMain");
    fresh.skyIrradiance =
        createComputePipeline(device, cache.handle(), layout, (*environment)[2], "irradianceMain");
    fresh.brdfLut =
        createComputePipeline(device, cache.handle(), layout, (*environment)[3], "brdfLutMain");
    fresh.indirect =
        createComputePipeline(device, cache.handle(), layout, (*indirect)[0], "computeMain");
    fresh.waves.initial =
        createComputePipeline(device, cache.handle(), layout, (*waves)[0], "initialMain");
    fresh.waves.spectrum =
        createComputePipeline(device, cache.handle(), layout, (*waves)[1], "spectrumMain");
    fresh.waves.fft = createComputePipeline(device, cache.handle(), layout, (*waves)[2], "fftMain");
    fresh.waves.assemble =
        createComputePipeline(device, cache.handle(), layout, (*waves)[3], "assembleMain");
    fresh.waves.ripples =
        createComputePipeline(device, cache.handle(), layout, (*waves)[4], "rippleMain");

    // Water: drawn over the finished scene, which it samples. It tests against the scene's
    // depth without writing it, so the hardware skips the water that terrain hides.
    GraphicsPipelineDesc waterDesc{};
    waterDesc.vertex = &(*water)[0];
    waterDesc.fragment = &(*water)[1];
    waterDesc.colorFormats = kWaterFormats;
    waterDesc.depthFormat = kDepthFormat;
    waterDesc.depthTest = true;
    fresh.water = createGraphicsPipeline(device, cache.handle(), layout, waterDesc);
    waterDesc.depthTest = false; // underwater: the full screen, in front of everything
    waterDesc.vertex = &(*water)[2];
    waterDesc.fragment = &(*water)[3];
    waterDesc.vertexEntry = "underwaterVertex";
    waterDesc.fragmentEntry = "underwaterFragment";
    waterDesc.writtenAttachments = 1; // the light only: the motion of what lies behind stays
    fresh.underwater = createGraphicsPipeline(device, cache.handle(), layout, waterDesc);

    GraphicsPipelineDesc presentDesc{};
    presentDesc.vertex = &(*present)[0];
    presentDesc.fragment = &(*present)[1];
    presentDesc.colorFormats = {&swapchainFormat, 1};
    fresh.present = createGraphicsPipeline(device, cache.handle(), layout, presentDesc);

    cache.save();
    return fresh;
}

void Renderer::requestShaderReload()
{
    if (d_pendingPipelines.valid())
    {
        d_reloadQueued = true; // shaders changed again while compiling: go once more afterwards
        return;
    }
    VkFormat const format = d_swapchain->format();
    d_reloadStarted = std::chrono::steady_clock::now();
    d_pendingPipelines =
        std::async(std::launch::async, [this, format] { return buildPipelines(format); });
}

void Renderer::collectShaderReload(bool wait)
{
    if (not d_pendingPipelines.valid())
        return;
    if (not wait and
        d_pendingPipelines.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return;

    std::expected<Pipelines, std::string> result = d_pendingPipelines.get();
    if (not result)
    {
        d_shaderError = result.error();
        log::error("Shader compilation failed:\n{}", d_shaderError);
        if (d_pipelines.present == VK_NULL_HANDLE)
            fatal(std::format("Initial shader compilation failed:\n{}", d_shaderError));
    }
    else
    {
        d_context.waitIdle(); // old pipelines may still be in use by frames in flight
        destroyPipelines(d_pipelines);
        d_pipelines = *result;
        d_transmittanceStale = true;
        d_brdfLutStale = true; // the BRDF table's shader may have changed
        d_shaderError.clear();
        log::info("Shaders compiled in {:.0f} ms", lap(d_reloadStarted));
    }
    if (d_reloadQueued)
    {
        d_reloadQueued = false;
        requestShaderReload();
    }
}

void Renderer::destroyPipelines(Pipelines &pipelines)
{
    for (ScenePipelines const *scene : {&pipelines.direct, &pipelines.occluded, &pipelines.bounced})
        for (VkPipeline pipeline :
             {scene->sky,
              scene->mesh,
              scene->texturedMesh,
              scene->maskedMesh,
              scene->meshWireframe,
              scene->skinned,
              scene->skinnedWireframe,
              scene->grass})
            if (pipeline)
                vkDestroyPipeline(d_context.device(), pipeline, nullptr);
    for (VkPipeline pipeline :
         {pipelines.reflectedSky,
          pipelines.reflectedMesh,
          pipelines.reflectedTexturedMesh,
          pipelines.reflectedMaskedMesh,
          pipelines.reflectedSkinned,
          pipelines.reflectedGrass,
          pipelines.grassCulling,
          pipelines.shadowMesh,
          pipelines.shadowSkinned,
          pipelines.shadowMesh16,
          pipelines.shadowSkinned16,
          pipelines.shadowMasked,
          pipelines.shadowMasked16,
          pipelines.ambientOcclusion,
          pipelines.ambientOcclusionBitmask,
          pipelines.exposure,
          pipelines.bloomDownsample,
          pipelines.bloomUpsample,
          pipelines.transmittanceLut,
          pipelines.skyViewLut,
          pipelines.clouds,
          pipelines.cloudShadow,
          pipelines.cloudEnvironment,
          pipelines.cloudOverlay,
          pipelines.environmentCapture,
          pipelines.environmentPrefilter,
          pipelines.skyIrradiance,
          pipelines.brdfLut,
          pipelines.indirect,
          pipelines.water,
          pipelines.underwater,
          pipelines.waves.initial,
          pipelines.waves.spectrum,
          pipelines.waves.fft,
          pipelines.waves.assemble,
          pipelines.waves.ripples,
          pipelines.taa,
          pipelines.present})
        if (pipeline)
            vkDestroyPipeline(d_context.device(), pipeline, nullptr);
    pipelines = {};
}

void Renderer::recreateSwapchain(VkExtent2D extent, bool vsync)
{
    VkFormat const oldFormat = d_swapchain->format();
    d_swapchain->recreate(extent, vsync);
    d_lastPresentTime = 0; // the display's present timeline starts over
    destroyRenderTargets();
    if (d_swapchain->format() != oldFormat)
    {
        requestShaderReload(); // the present pipeline depends on the swapchain format
        collectShaderReload(true);
    }
}

void Renderer::render(FrameInput const &input)
{
    ZoneScoped;
    RenderSettings const &settings = *input.settings;

    // Swap in freshly compiled shaders; the very first frame has to wait for them.
    collectShaderReload(d_pipelines.present == VK_NULL_HANDLE);

    if (input.windowExtent.width == 0 or input.windowExtent.height == 0)
        return; // minimized

    VkExtent2D const current = d_swapchain->extent();
    if (input.windowExtent.width != current.width or input.windowExtent.height != current.height or
        settings.vsync != d_swapchain->vsync())
        recreateSwapchain(input.windowExtent, settings.vsync);
    applyRenderSize(settings);
    applyShadowDepth(settings);

    auto clock = std::chrono::steady_clock::now();
    ++d_frameNumber;
    uint32_t const slot = d_frameNumber % kFramesInFlight;
    Frame &frame = d_frames[slot];

    // Waits until the GPU finished the frame that last used this slot.
    d_graph.beginFrame(slot);
    readExposure(frame, settings);
    d_cpuTimings[0].milliseconds = lap(clock);

    uint32_t imageIndex = slot;
    VkResult const acquire = d_swapchain->offscreen() ? VK_SUCCESS
                                                      : vkAcquireNextImageKHR(
                                                            d_context.device(),
                                                            d_swapchain->handle(),
                                                            UINT64_MAX,
                                                            frame.imageAvailable,
                                                            VK_NULL_HANDLE,
                                                            &imageIndex);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR)
    {
        --d_frameNumber; // this frame never reaches the GPU
        recreateSwapchain(input.windowExtent, settings.vsync);
        return;
    }
    if (acquire != VK_SUCCESS and acquire != VK_SUBOPTIMAL_KHR)
        VK_CHECK(acquire);
    d_cpuTimings[1].milliseconds = lap(clock);

    // The frame, declared as passes; the graph then orders, synchronises and records them.
    updateSceneData(frame, input);
    prepareGrassBuffers(settings);
    FrameResources res;
    declareFrame(res, frame, input, imageIndex);
    // Frame-local images that this frame keeps alive together must not share memory: if the
    // current placement lets them (or aliasing was switched), place them again first.
    bool const aliasingChanged = d_transient.enabled() != d_graph.options().aliasing;
    if (d_transient.learn(d_graph.aliveTogether()) or aliasingChanged)
    {
        ZoneScopedN("Place transient images");
        d_graph.waitIdle();
        destroyRenderTargets();
        createRenderTargets(scaledExtent());
        d_graph.restart();
        declareFrame(res, frame, input, imageIndex);
    }
    d_cpuTimings[2].milliseconds = lap(clock);
    d_graph.execute();
    d_cpuTimings[3].milliseconds = lap(clock);

    VkExtent2D const capturedExtent = d_swapchain->extent();
    VkFormat const capturedFormat = d_swapchain->format();
    if (not d_swapchain->offscreen())
        present(imageIndex, input);
    d_cpuTimings[4].milliseconds = lap(clock);
    if (acquire == VK_SUBOPTIMAL_KHR)
        recreateSwapchain(input.windowExtent, settings.vsync);

    if (input.capturePath or input.onCapture)
    {
        d_graph.waitIdle();
        ImageData const image = readCapture(capturedExtent, capturedFormat);
        if (input.capturePath)
            writePng(*input.capturePath, image);
        if (input.onCapture)
            input.onCapture(image);
    }
}

void Renderer::declareFrame(
    FrameResources &res, Frame &frame, FrameInput const &input, uint32_t imageIndex)
{
    res = importResources(frame, *input.settings, imageIndex);
    addSkyPasses(res, frame, input);
    addGeometryPasses(res, frame, input);
    addLightingPasses(res, frame, input);
    addOutputPasses(res, frame, input, imageIndex);
    d_graph.compile();
}

// A frame-local image in the transient memory: the graph orders it after the images whose
// memory it shares.
ImageHandle Renderer::importTransient(char const *name, Image const &image, bool storage)
{
    auto const aspect = static_cast<VkImageAspectFlags>(
        image.format == kDepthFormat ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT);
    return d_graph.importImage(
        name,
        {.image = image.image,
         .aspect = aspect,
         .storage = storage,
         .transient = true,
         .aliases = d_transient.aliases(image.image)});
}

// Tells the render graph about this frame's images and buffers. Only what is rebuilt every
// frame is frame-local; the rest (persistent) keeps contents a later frame reads.
Renderer::FrameResources
Renderer::importResources(Frame const &frame, RenderSettings const &settings, uint32_t imageIndex)
{
    auto const image = [&](char const *name, Image const &target, bool storage)
    { return d_graph.importImage(name, {.image = target.image, .storage = storage}); };
    auto const persistent = [&](char const *name, VkImage target, VkImageLayout initial)
    {
        return d_graph.importImage(
            name, {.image = target, .storage = true, .persistent = true, .initialLayout = initial});
    };
    FrameResources res;
    res.transmittance =
        persistent("Transmittance LUT", d_transmittanceLut.image, VK_IMAGE_LAYOUT_UNDEFINED);
    res.skyView = image("Sky view LUT", d_skyViewLut, true);
    res.clouds = image("Clouds", d_cloudTarget, true);
    res.cloudShadow = image("Cloud shadow", d_cloudShadow, true);
    res.cloudEnvironment = image("Cloud environment", d_cloudEnvironment, true);
    res.cloudNoise = d_graph.importImage(
        "Cloud noise",
        {.image = d_cloudNoise.image,
         .persistent = true,
         .initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
    res.environment = image("Environment", d_environment, true);
    res.skyIrradiance = image("Sky irradiance", d_skyIrradiance, true);
    res.brdfLut = persistent("BRDF LUT", d_brdfLut.image, VK_IMAGE_LAYOUT_UNDEFINED);
    res.shadowMap = d_graph.importImage(
        "Shadow map", // far cascades are kept from earlier frames
        {.image = d_shadowMap.image, .aspect = VK_IMAGE_ASPECT_DEPTH_BIT, .persistent = true});
    res.hdr = importTransient("HDR", d_hdrTarget, true);
    res.depth = importTransient("Depth", d_depthTarget, false);
    res.indirectDiffuse = importTransient("Indirect diffuse", d_indirectDiffuse, false);
    res.indirectSpecular = importTransient("Indirect specular", d_indirectSpecular, false);
    res.indirectReflectance = importTransient("Indirect reflectance", d_indirectReflectance, false);
    res.ao = importTransient("Ambient occlusion", d_aoTarget, true);
    res.bloom = importTransient("Bloom", d_bloom, true);
    res.sceneCopy = importTransient("Scene copy", d_sceneCopy, false);
    res.motion = importTransient("Motion", d_motionTarget, false);
    if (d_metalFxMode == MetalFxMode::Temporal)
        res.metalFxMotion = importTransient("MetalFX motion", d_metalFxMotion, false);
    res.resolved = res.hdr;
    if (d_dlssMode)
        res.resolved =
            d_graph.importImage("DLSS output", {.image = d_upscaled.image, .storage = true});
    else if (d_metalFxMode)
        res.resolved =
            d_graph.importImage("MetalFX output", {.image = d_upscaled.image, .storage = true});
    else if (taaEnabled(settings))
    {
        // The two history images take turns: one is read, the other written.
        size_t const current = historySlot();
        res.history = d_graph.importImage(
            "TAA history",
            {.image = d_history[1 - current].image, .storage = true, .persistent = true});
        res.resolved = d_graph.importImage(
            "TAA result", {.image = d_history[current].image, .storage = true, .persistent = true});
    }
    res.reflectionClouds = image("Reflection clouds", d_reflectionClouds, true);
    // The first graph only plans memory. Include off-screen reflections and water so
    // turning towards them won't force a GPU drain and a rebuild of every render target.
    bool const planning = d_transient.planning();
    res.mirrorPass = d_mirrorVisible or (planning and d_mirrorMesh != kInvalidIndex);
    res.waterPass =
        d_hasLake and settings.water and (planning or d_waterVisible or d_cameraUnderwater);
    res.waterReflectionPass = d_waterReflectionVisible or
        (planning and res.waterPass and settings.waterReflections and not retroFrame(settings));
    if (res.mirrorPass)
        res.mirror = importReflection(kMirrorNames, d_mirror);
    if (res.waterReflectionPass)
        res.waterReflection = importReflection(kWaterReflectionNames, d_waterReflection);
    std::array<char const *, 4> const waveNames{
        "Wave displacement", "Wave derivatives", "Wave moments", "Ripples"};
    std::array<VkImage, 4> const waves = d_waves.outputs();
    for (size_t idx = 0; idx != waves.size(); ++idx)
        res.waves[idx] = persistent(waveNames[idx], waves[idx], VK_IMAGE_LAYOUT_UNDEFINED);
    res.swapchain = d_graph.importSwapchain(
        d_swapchain->image(imageIndex),
        d_swapchain->offscreen() ? VK_NULL_HANDLE : frame.imageAvailable,
        d_swapchain->renderFinished(imageIndex));

    if (frame.grassBlades.buffer)
    {
        res.grassBlades =
            d_graph.importBuffer("Grass blades", {.buffer = frame.grassBlades.buffer});
        res.grassCommands =
            d_graph.importBuffer("Grass draws", {.buffer = frame.grassCommands.buffer});
    }
    res.exposure =
        d_graph.importBuffer("Exposure state", {.buffer = d_exposure.buffer, .persistent = true});
    res.exposureReadback = d_graph.importBuffer(
        "Exposure readback", {.buffer = frame.exposure.buffer, .persistent = true});
    return res;
}

Renderer::ReflectionHandles Renderer::importReflection(
    std::array<char const *, 2> const &names, ReflectionTargets const &targets)
{
    ReflectionHandles handles;
    handles.color = importTransient(names[0], targets.color, false);
    handles.depth = importTransient(names[1], targets.depth, false);
    return handles;
}

// What the scene's shaders read besides their own inputs: the sky, its lighting and the
// shadows (shaders/lighting.slang, atmosphere.slang, shadows.slang).
void Renderer::readSceneInputs(
    RenderGraph::PassBuilder &pass, FrameResources const &res, RenderSettings const &settings) const
{
    pass.read(res.transmittance, Access::Sampled)
        .read(res.skyView, Access::Sampled)
        .read(res.cloudShadow, Access::Sampled)
        .read(res.environment, Access::Sampled)
        .read(res.skyIrradiance, Access::Sampled)
        .read(res.brdfLut, Access::Sampled);
    if (settings.shadows and not retroFrame(settings))
        pass.read(res.shadowMap, Access::Sampled);
}

// The atmosphere, clouds and image-based lighting: compute work that depends only on the
// frame's constants, so it may run on the async compute queue beside the shadow pass.
void Renderer::addSkyPasses(FrameResources const &res, Frame const &frame, FrameInput const &input)
{
    RenderSettings const &settings = *input.settings;
    RenderGraph::PassBuilder atmosphere = d_graph.addPass("Atmosphere LUTs", PassType::Compute);
    // On separate queue families a full overwrite avoids returning the previous frame's LUT
    // from graphics to compute. That transfer costs an extra submission.
    bool const rebuildTransmittance = d_transmittanceStale or
        (d_graph.options().asyncCompute and d_context.computeQueue() != VK_NULL_HANDLE and
         d_context.computeQueueFamily() != d_context.graphicsQueueFamily());
    if (rebuildTransmittance)
        atmosphere.write(res.transmittance, Access::StorageWrite);
    else
        atmosphere.read(res.transmittance, Access::Sampled);
    atmosphere.write(res.skyView, Access::StorageWrite)
        .async()
        .record([this, &frame, rebuildTransmittance](VkCommandBuffer cmd)
                { recordAtmosphere(cmd, frame, rebuildTransmittance); });

    RenderGraph::PassBuilder clouds = d_graph.addPass("Clouds", PassType::Compute);
    clouds.read(res.transmittance, Access::Sampled)
        .read(res.skyView, Access::Sampled)
        .read(res.cloudNoise, Access::Sampled)
        .write(res.clouds, Access::StorageWrite)
        .write(res.cloudShadow, Access::StorageWrite)
        .write(res.cloudEnvironment, Access::StorageWrite)
        .async()
        .record([this, &frame, &settings](VkCommandBuffer cmd)
                { recordClouds(cmd, frame, settings); });
    if (res.waterReflectionPass)
        clouds.write(res.reflectionClouds, Access::StorageWrite);

    if (d_brdfLutStale)
    {
        d_graph.addPass("BRDF LUT", PassType::Compute)
            .write(res.brdfLut, Access::StorageWrite)
            .async()
            .record(
                [this](VkCommandBuffer cmd)
                {
                    recordBrdfLut(cmd);
                    d_brdfLutStale = false; // only once recorded: a frame may be declared twice
                });
    }

    d_graph.addPass("Environment", PassType::Compute)
        .read(res.transmittance, Access::Sampled)
        .read(res.skyView, Access::Sampled)
        .read(res.cloudEnvironment, Access::Sampled)
        .write(res.environment, Access::StorageReadWrite) // mips read mip 0
        .write(res.skyIrradiance, Access::StorageWrite)
        .async()
        .record([this, &frame](VkCommandBuffer cmd) { recordEnvironment(cmd, frame); });
}

// Shadows, grass culling, the planar reflections and the scene itself.
void Renderer::addGeometryPasses(
    FrameResources const &res, Frame const &frame, FrameInput const &input)
{
    RenderSettings const &settings = *input.settings;
    if (d_shadowLayersDue != 0)
    {
        RenderGraph::PassBuilder pass = d_graph.addPass("Shadows", PassType::Graphics);
        if (d_shadowLayersDue == (1u << kShadowLayers) - 1) // every layer drawn over
            pass.write(res.shadowMap, Access::DepthAttachment);
        else // the layers not drawn are kept
            pass.modify(res.shadowMap, Access::DepthAttachment);
        pass.record([this, &frame, &input](VkCommandBuffer cmd)
                    { recordShadowPass(cmd, frame, input); });
    }

    bool const grass = settings.grass and d_grassHeights.buffer and frame.grassBlades.buffer;
    if (grass)
        d_graph.addPass("Grass culling", PassType::Compute)
            .write(res.grassBlades, Access::StorageWrite)
            .write(res.grassCommands, Access::TransferWrite) // reset, then counted up
            .write(res.grassCommands, Access::StorageReadWrite)
            .async()
            .record([this, &frame, &settings](VkCommandBuffer cmd)
                    { recordGrassCulling(cmd, frame, settings); });

    auto const reflection = [&](char const *name,
                                ReflectionTargets const &targets,
                                ReflectionHandles const &handles,
                                Buffer const &scene,
                                VkExtent2D extent,
                                glm::mat4 const &viewProj,
                                bool withGrass)
    {
        RenderGraph::PassBuilder pass = d_graph.addPass(name, PassType::Graphics);
        readSceneInputs(pass, res, settings);
        pass.write(handles.color, Access::ColorAttachment)
            .write(handles.depth, Access::DepthAttachment);
        if (withGrass)
            pass.read(res.grassBlades, Access::StorageRead)
                .read(res.grassCommands, Access::IndirectRead)
                .read(res.grassCommands, Access::StorageRead);
        if (&targets == &d_waterReflection)
            pass.read(res.reflectionClouds, Access::Sampled);
        pass.record(
            [this, &frame, &input, &targets, &scene, extent, viewProj, withGrass](
                VkCommandBuffer cmd)
            {
                Frame mirrored = frame;
                mirrored.sceneData = scene;
                recordReflection(cmd, mirrored, input, targets, extent, viewProj, withGrass);
            });
    };
    if (res.mirrorPass)
        reflection(
            "Mirror reflection",
            d_mirror,
            res.mirror,
            frame.mirrorScene,
            d_mirrorExtent,
            d_mirrorViewProj,
            false);
    if (res.waterReflectionPass)
    {
        reflection(
            "Water reflection",
            d_waterReflection,
            res.waterReflection,
            frame.waterScene,
            d_waterReflection.color.extent,
            d_waterViewProj,
            grass);
        // Blurred copies for rough water: every mip from the one above, by blits.
        ImageHandle const color = res.waterReflection.color;
        d_graph.addPass("Water reflection mips", PassType::Transfer)
            .modify(color, Access::TransferRead)
            .modify(color, Access::TransferWrite)
            .record([this, color](VkCommandBuffer cmd)
                    { generateMips(cmd, d_waterReflection.color, d_graph.layout(color)); });
    }

    RenderGraph::PassBuilder scene = d_graph.addPass("Scene", PassType::Graphics);
    readSceneInputs(scene, res, settings);
    scene.read(res.clouds, Access::Sampled)
        .write(res.hdr, Access::ColorAttachment)
        .write(res.motion, Access::ColorAttachment)
        .write(res.depth, Access::DepthAttachment)
        .record([this, &frame, &input](VkCommandBuffer cmd)
                { recordScenePass(cmd, frame, input); });
    if (aoEnabled(settings))
        scene.write(res.indirectDiffuse, Access::ColorAttachment)
            .write(res.indirectSpecular, Access::ColorAttachment);
    if (bounceEnabled(settings))
        scene.write(res.indirectReflectance, Access::ColorAttachment);
    if (res.mirrorPass)
        scene.read(res.mirror.color, Access::Sampled);
    if (grass)
        scene.read(res.grassBlades, Access::StorageRead)
            .read(res.grassCommands, Access::IndirectRead)
            .read(res.grassCommands, Access::StorageRead);
}

// Sky light with ambient occlusion, then the lake.
void Renderer::addLightingPasses(
    FrameResources const &res, Frame const &frame, FrameInput const &input)
{
    RenderSettings const &settings = *input.settings;
    bool const ao = aoEnabled(settings);
    if (ao)
    {
        RenderGraph::PassBuilder pass = d_graph.addPass("Ambient occlusion", PassType::Compute);
        pass.read(res.depth, Access::Sampled)
            .read(res.motion, Access::Sampled)
            .write(res.ao, Access::StorageWrite)
            .record([this, &frame, &settings](VkCommandBuffer cmd)
                    { recordAmbientOcclusion(cmd, frame, settings); });
        if (bounceEnabled(settings)) // gathers the light (and packed normals) to bounce
            pass.read(res.hdr, Access::Sampled).read(res.indirectDiffuse, Access::Sampled);

        RenderGraph::PassBuilder indirect = d_graph.addPass("Indirect light", PassType::Compute);
        indirect.modify(res.hdr, Access::StorageReadWrite)
            .read(res.indirectDiffuse, Access::Sampled)
            .read(res.indirectSpecular, Access::Sampled)
            .read(res.depth, Access::Sampled)
            .record([this, &settings](VkCommandBuffer cmd) { recordIndirect(cmd, settings); });
        if (bounceEnabled(settings))
            indirect.read(res.indirectReflectance, Access::Sampled);
        indirect.read(res.ao, Access::Sampled);
    }

    if (not res.waterPass)
        return;
    RenderGraph::PassBuilder waves = d_graph.addPass("Waves", PassType::Compute);
    for (ImageHandle const wave : res.waves) // written, and the lower mips by blits
        waves.modify(wave, Access::StorageReadWrite).modify(wave, Access::TransferWrite);
    waves.record([this](VkCommandBuffer cmd) { d_waves.record(cmd, d_pipelines.waves); });

    // The water refracts the finished scene, so it reads a copy of the image it draws into.
    d_graph.addPass("Scene copy", PassType::Transfer)
        .read(res.hdr, Access::TransferRead)
        .write(res.sceneCopy, Access::TransferWrite)
        .record([this](VkCommandBuffer cmd) { recordSceneCopy(cmd); });
    RenderGraph::PassBuilder water = d_graph.addPass("Water", PassType::Graphics);
    readSceneInputs(water, res, settings);
    water.modify(res.hdr, Access::ColorAttachment)
        .modify(res.motion, Access::ColorAttachment)
        .read(res.sceneCopy, Access::Sampled)
        .read(res.depth, Access::DepthRead) // hidden water is rejected before it is shaded
        .record([this, &frame](VkCommandBuffer cmd) { recordWater(cmd, frame); });
    for (ImageHandle const wave : res.waves)
        water.read(wave, Access::Sampled);
    if (res.waterReflectionPass)
        water.read(res.waterReflection.color, Access::Sampled)
            .read(res.waterReflection.depth, Access::Sampled);
}

// Anti-aliasing, exposure, bloom, the final image, and what the CPU reads back.
void Renderer::addOutputPasses(
    FrameResources const &res, Frame const &frame, FrameInput const &input, uint32_t imageIndex)
{
    RenderSettings const &settings = *input.settings;
    if (input.cameraPosition.y > settings.cloudAltitude - kCloudOverlayReach)
        d_graph.addPass("Cloud overlay", PassType::Compute)
            .modify(res.hdr, Access::StorageReadWrite)
            .read(res.clouds, Access::Sampled)
            .read(res.depth, Access::Sampled)
            .read(res.transmittance, Access::Sampled)
            .read(res.skyView, Access::Sampled)
            .read(res.cloudNoise, Access::Sampled)
            .record([this, &frame, &settings](VkCommandBuffer cmd)
                    { recordCloudOverlay(cmd, frame, settings); });
    if (taaEnabled(settings))
        d_graph.addPass("TAA", PassType::Compute)
            .read(res.hdr, Access::Sampled)
            .read(res.depth, Access::Sampled)
            .read(res.motion, Access::Sampled)
            .read(res.history, Access::Sampled)
            .write(res.resolved, Access::StorageWrite)
            .record([this, &frame, &settings](VkCommandBuffer cmd)
                    { recordTaa(cmd, frame, settings); });
    if (d_dlssMode)
        d_graph.addPass("DLSS", PassType::Compute)
            .read(res.hdr, Access::Sampled)
            .read(res.depth, Access::Sampled)
            .read(res.motion, Access::Sampled)
            .write(res.resolved, Access::StorageWrite)
            .write(res.resolved, Access::TransferWrite) // NGX may clear the output
            .record([this](VkCommandBuffer cmd) { recordDlss(cmd); });
    if (d_metalFxMode)
    {
        // MetalFX's temporal scaler takes RG16F motion vectors; the scene's target also stores
        // the surface normals in .zw, so copy its .xy into the image MetalFX reads.
        if (*d_metalFxMode == MetalFxMode::Temporal)
            d_graph.addPass("MetalFX motion", PassType::Transfer)
                .read(res.motion, Access::TransferRead)
                .write(res.metalFxMotion, Access::TransferWrite)
                .record([this, res](VkCommandBuffer cmd) { recordMetalFxMotion(cmd, res); });

        MetalFxFrame const frame{
            .color = &d_hdrTarget,
            .depth = &d_depthTarget,
            .motion = *d_metalFxMode == MetalFxMode::Temporal ? &d_metalFxMotion : nullptr,
            .output = &d_upscaled,
            .jitter = d_jitter,
            .reset = not d_historyValid};
        ExternalSubmission submission = d_metalFx.schedule(frame);
        RenderGraph::PassBuilder pass = d_graph.addPass("MetalFX", PassType::Compute);
        pass.read(res.hdr, Access::Sampled).write(res.resolved, Access::StorageWrite);
        if (*d_metalFxMode == MetalFxMode::Temporal)
            pass.read(res.depth, Access::Sampled).read(res.metalFxMotion, Access::Sampled);
        pass.external(std::move(submission));
        d_historyValid = true;
    }

    bool const retro = retroFrame(settings); // retro light is display-ready already
    if (not retro)
        d_graph.addPass("Exposure", PassType::Compute)
            .read(res.resolved, Access::Sampled)
            .read(res.depth, Access::Sampled)
            .modify(res.exposure, Access::StorageReadWrite)
            .modify(res.exposure, Access::TransferRead)
            .write(res.exposureReadback, Access::TransferWrite)
            .record([this, &frame, &input](VkCommandBuffer cmd)
                    { recordExposure(cmd, frame, input); });
    bool const bloom = settings.bloom and not retro;
    if (bloom)
        d_graph.addPass("Bloom", PassType::Compute)
            .read(res.resolved, Access::Sampled)
            .write(res.bloom, Access::StorageReadWrite) // each mip reads the one before
            .record([this, &settings](VkCommandBuffer cmd) { recordBloom(cmd, settings); });

    RenderGraph::PassBuilder output = d_graph.addPass("Present + UI", PassType::Graphics);
    output.read(res.resolved, Access::Sampled)
        .read(res.exposure, Access::StorageRead)
        .write(res.swapchain, Access::ColorAttachment)
        .record([this, &input, imageIndex](VkCommandBuffer cmd)
                { recordPresentPass(cmd, input, imageIndex); });
    if (bloom)
        output.read(res.bloom, Access::Sampled);
    if (aoEnabled(settings) and
        (settings.debugView == DebugView::AmbientOcclusion or
         settings.debugView == DebugView::BounceLight))
        output.read(res.ao, Access::Sampled).read(res.depth, Access::Sampled);
    if (settings.debugView == DebugView::Motion)
        output.read(res.motion, Access::Sampled);

    BufferHandle capture;
    if (input.capturePath or input.onCapture)
    {
        VkExtent2D const extent = d_swapchain->extent();
        VkDeviceSize const size = VkDeviceSize{extent.width} * extent.height * 4;
        if (d_captureBuffer.size != size)
        {
            d_graph.waitIdle();
            d_graph.forget(d_captureBuffer.buffer);
            d_context.destroyBuffer(d_captureBuffer);
            d_captureBuffer = d_context.createBuffer(
                size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Readback);
        }
        capture = d_graph.importBuffer(
            "Screenshot", {.buffer = d_captureBuffer.buffer, .persistent = true});
        d_graph.addPass("Screenshot", PassType::Transfer)
            .read(res.swapchain, Access::TransferRead)
            .write(capture, Access::TransferWrite)
            .record([this, imageIndex](VkCommandBuffer cmd) { recordCapture(cmd, imageIndex); });
    }
    // Make what the CPU reads after the frame visible to it (no commands of its own).
    RenderGraph::PassBuilder readback = d_graph.addPass("CPU readback", PassType::Transfer);
    readback.read(capture, Access::HostRead).sideEffects();
    if (not retro)
        readback.read(res.exposureReadback, Access::HostRead);
    if (d_swapchain->offscreen())
        return;
    // Hand the image to the display (a layout change, no commands of its own).
    d_graph.addPass("Present", PassType::Graphics)
        .read(res.swapchain, Access::Present)
        .sideEffects();
}

void Renderer::updateSceneData(Frame &frame, FrameInput const &input)
{
    RenderSettings const &settings = *input.settings;
    glm::mat4 const viewProj = input.projection * input.view;

    SceneData scene{};
    updateMotionData(scene, input); // viewProj (jittered for TAA) and last frame's camera
    scene.cameraPos = glm::vec4(input.cameraPosition, 1.0f);
    scene.sunDir = glm::vec4(settings.sunDirection(), 0.0f);
    // Physical units: the sun in lux, pre-exposed (see d_preExposure). The sky, clouds and every
    // light derived from them scale with it.
    scene.sunColor = glm::vec4(settings.sunColor * settings.sunIlluminance * d_preExposure, 1.0f);
    scene.groundColor = glm::vec4(settings.groundColor, 1.0f);
    scene.player = input.player;
    scene.lighting = glm::vec4(
        settings.skyLightIntensity,
        settings.fogHeightFalloff,
        settings.cloudCoverage,
        settings.cloudSpeed);
    scene.time = input.time;
    scene.fogDensity = settings.fogDensity;
    scene.shadingStyle = static_cast<int>(settings.shadingStyle);
    scene.characterShadingStyle = static_cast<int>(characterStyle(settings));
    scene.retroFogStart = settings.retroFogStart;
    scene.retroFogEnd = settings.retroFogEnd;
    scene.retroAmbient = settings.retroAmbient;
    scene.environmentMap = d_environmentTexture;
    scene.skyIrradiance = d_skyIrradianceTexture;
    scene.brdfLut = d_brdfLutTexture;
    // Bit 2: sky light goes to its own targets for the AO pass (not in the mirror, see below).
    scene.skyLighting = (settings.skyIrradiance ? 1 : 0) | (settings.skyReflections ? 2 : 0) |
        (aoEnabled(settings) ? 4 : 0) | (settings.eonDiffuse ? 8 : 0) |
        (bounceEnabled(settings) ? 32 : 0);
    scene.debugView = static_cast<int>(settings.debugView);

    Cascades const cascades = computeCascades(
        input.view,
        input.projection,
        settings.sunDirection(),
        settings.shadowDistance,
        static_cast<float>(kShadowResolution));
    scene.characterShadow = fitCharacterShadow(input);
    d_shadowLayersDue = shadowLayersDue(settings, cascades.spheres);
    for (size_t idx = 0; idx != kCascadeCount; ++idx)
    {
        if (not(d_shadowLayersDue & (1u << idx)))
            continue; // receivers keep using what it was drawn with
        auto const component = static_cast<glm::length_t>(idx);
        d_shadowViewProj[idx] = cascades.viewProj[idx];
        d_cascadeTexels[idx] = cascades.texels[component];
        d_cascadeSpheres[idx] = cascades.spheres[idx];
    }
    for (size_t idx = 0; idx != kShadowLayers; ++idx)
        scene.shadowViewProj[idx] = d_shadowViewProj[idx];
    d_viewProj = viewProj;
    scene.cascadeSplits = cascades.splits;
    scene.cascadeTexels =
        glm::vec4(d_cascadeTexels[0], d_cascadeTexels[1], d_cascadeTexels[2], d_cascadeTexels[3]);
    scene.shadowParams = {
        settings.shadows ? 1.0f : 0.0f,
        settings.shadowSoftness,
        1.0f / static_cast<float>(kShadowResolution),
        0.0f};
    scene.shadowMap = d_shadowMapIndex;
    scene.shadowSampler = d_shadowSamplerIndex;
    scene.transmittanceLut = d_transmittanceTexture;
    scene.skyViewLut = d_skyViewTexture;
    scene.clouds = d_cloudTexture;
    scene.linearSampler = d_linearSamplerIndex;
    scene.atmosphere = {settings.stylization, settings.skyBrightness, settings.skySaturation, 0.0f};
    // The cloud shadow map covers an area around the camera, snapped to whole texels so the
    // shadows don't shimmer as it follows.
    float const texel = kCloudShadowArea / static_cast<float>(kCloudShadowSize.width);
    scene.cloudShadowMap = d_cloudShadowTexture;
    scene.cloudShadow = {
        std::floor(input.cameraPosition.x / texel) * texel,
        std::floor(input.cameraPosition.z / texel) * texel,
        kCloudShadowArea,
        settings.cloudShadows};

    float const distance = d_mirrorCenter.z - input.cameraPosition.z;
    // Only when drawn: levels other than the one with the mirror leave it out.
    bool const mirrorDrawn = std::ranges::any_of(
        input.draws, [&](DrawItem const &draw) { return draw.mesh == d_mirrorMesh; });
    d_mirrorVisible = d_mirrorMesh != kInvalidIndex and mirrorDrawn and distance > 0.001f and
        sphereVisible(frustumPlanes(viewProj), 4, d_mirrorCenter, glm::length(d_mirrorHalfSize));
    scene.mirrorTexture = d_mirrorVisible ? d_mirrorTexture : kInvalidIndex;
    if (d_mirrorVisible)
        d_mirrorExtent =
            mirrorRenderSize(viewProj, d_renderExtent, d_mirrorCenter, d_mirrorHalfSize);
    scene.mirrorUv = {
        static_cast<float>(d_mirrorExtent.width) / static_cast<float>(kMirrorMaxSize.width),
        static_cast<float>(d_mirrorExtent.height) / static_cast<float>(kMirrorMaxSize.height),
        0.5f / static_cast<float>(kMirrorMaxSize.width),
        0.5f / static_cast<float>(kMirrorMaxSize.height)};
    updateWaterData(scene, input);
    std::memcpy(frame.sceneData.mapped, &scene, sizeof(scene));
    d_context.flush(frame.sceneData);

    if (d_waterReflectionVisible)
    {
        SceneData reflected = scene;
        reflected.viewProj = d_waterViewProj;
        reflected.invViewProj = glm::inverse(d_waterViewProj);
        reflected.cameraPos = glm::vec4(
            input.cameraPosition.x,
            2.0f * d_lake.level - input.cameraPosition.y,
            input.cameraPosition.z,
            1.0f);
        reflected.clouds = d_reflectionCloudTexture;
        reflected.mirrorTexture = kInvalidIndex;
        // No ambient occlusion pass, and no sun disk: the water draws its own sun highlight.
        reflected.skyLighting = (reflected.skyLighting & ~4) | 16;
        std::memcpy(frame.waterScene.mapped, &reflected, sizeof(reflected));
        d_context.flush(frame.waterScene);
    }

    if (d_mirrorVisible)
    {
        // Off-axis reverse-Z frustum. The mirror itself is the near clipping plane.
        glm::vec3 eye = input.cameraPosition;
        eye.z += 2.0f * distance;
        glm::mat4 projection{0.0f};
        projection[0][0] = distance / d_mirrorHalfSize.x;
        projection[1][1] = -distance / d_mirrorHalfSize.y;
        projection[2][0] = (d_mirrorCenter.x - eye.x) / d_mirrorHalfSize.x;
        projection[2][1] = (eye.y - d_mirrorCenter.y) / d_mirrorHalfSize.y;
        projection[2][3] = -1.0f;
        projection[3][2] = distance;
        d_mirrorViewProj = projection * glm::translate(glm::mat4(1.0f), -eye);
        scene.viewProj = d_mirrorViewProj;
        scene.invViewProj = glm::inverse(d_mirrorViewProj);
        scene.cameraPos = glm::vec4(eye, 1.0f);
        scene.clouds = kInvalidIndex; // the cloud buffer uses the main camera's projection
        scene.mirrorTexture = kInvalidIndex;
        scene.skyLighting &= ~4; // the reflection gets no ambient occlusion pass
        std::memcpy(frame.mirrorScene.mapped, &scene, sizeof(scene));
        d_context.flush(frame.mirrorScene);
    }
    updateDrawTransforms(frame, input);
    updateJoints(frame, input);
}

// The camera with TAA's sub-pixel jitter for this frame, and what motion vectors need of the
// last frame: its camera (without jitter), camera position, time and player.
// Fits the characters' shadow map around every animated mesh. A person then gets texels of about
// a millimetre instead of the first cascade's centimetre, so clothing casts crisp, stable shadows
// on the body under it. Returns SceneData::characterShadow.
glm::vec4 Renderer::fitCharacterShadow(FrameInput const &input)
{
    constexpr float kMotionMargin = 1.3f; // animated meshes reach outside their bind-pose bounds
    constexpr float kMaxRadius = 4.0f;    // characters far apart: leave them to the cascades
    RenderSettings const &settings = *input.settings;
    d_characterShadow = false;
    if (not settings.shadows or not settings.characterShadows)
        return glm::vec4(0.0f);

    glm::vec3 low(std::numeric_limits<float>::max());
    glm::vec3 high(std::numeric_limits<float>::lowest());
    size_t const count = std::min<size_t>(input.draws.size(), kMaxDraws);
    for (size_t idx = 0; idx != count; ++idx)
    {
        DrawItem const &draw = input.draws[idx];
        GpuMesh const &mesh = d_meshes[draw.mesh];
        if (not mesh.skinned or draw.reflectionOnly)
            continue;
        glm::vec3 const center = glm::vec3(draw.model * glm::vec4(mesh.boundsCenter, 1.0f));
        float const scale = std::max(
            {glm::length(glm::vec3(draw.model[0])),
             glm::length(glm::vec3(draw.model[1])),
             glm::length(glm::vec3(draw.model[2]))});
        float const radius = mesh.boundsRadius * scale * kMotionMargin;
        low = glm::min(low, center - radius);
        high = glm::max(high, center + radius);
    }
    if (low.x > high.x)
        return glm::vec4(0.0f);
    float radius = 0.5f * glm::length(high - low);
    if (radius > kMaxRadius)
        return glm::vec4(0.0f);
    radius = std::ceil(radius * 16.0f) / 16.0f; // steady size: the texels don't resize

    // As the cascades: snapped to whole texels, so a character standing still doesn't shimmer.
    glm::mat4 const lightRotation = sunRotation(settings.sunDirection());
    float const texel = 2.0f * radius / static_cast<float>(kShadowResolution);
    glm::vec3 center = glm::vec3(lightRotation * glm::vec4(0.5f * (low + high), 1.0f));
    center.x = std::floor(center.x / texel) * texel;
    center.y = std::floor(center.y / texel) * texel;
    // Only the characters cast into it; receivers beyond its far plane are clamped to it.
    glm::mat4 const projection = glm::ortho(
        center.x - radius,
        center.x + radius,
        center.y - radius,
        center.y + radius,
        -center.z - radius,
        -center.z + radius);
    d_shadowViewProj[kCharacterShadowLayer] = projection * lightRotation;
    d_characterShadow = true;
    return {1.0f, texel, settings.characterShadowSoftness, 0.0f};
}

void Renderer::updateMotionData(SceneData &scene, FrameInput const &input)
{
    RenderSettings const &settings = *input.settings;
    glm::mat4 const viewProj = input.projection * input.view;
    VkExtent2D const extent = d_renderExtent; // the jitter moves by the scene's pixels
    float const upscale = static_cast<float>(d_swapchain->extent().width) /
        static_cast<float>(std::max(1u, extent.width));

    // A new method (or none) starts its history over.
    AntiAliasing method = AntiAliasing::Off;
    if (d_dlssMode)
        method = AntiAliasing::Dlss;
    else if (d_metalFxMode)
        method = AntiAliasing::MetalFx;
    else if (taaEnabled(settings))
        method = AntiAliasing::Taa;
    if (method != d_lastAntiAliasing or method == AntiAliasing::Off or
        d_metalFxMode != d_lastMetalFxMode)
        d_historyValid = false;
    d_lastAntiAliasing = method;
    d_lastMetalFxMode = d_metalFxMode;

    d_jitter = glm::vec2(0.0f);
    float lodBias = 0.0f;
    bool const spatial = d_metalFxMode == MetalFxMode::Spatial;
    if (method != AntiAliasing::Off and not spatial)
    {
        // DLSS wants enough points to cover a pixel of the output as well: 8 per output pixel
        // in each render pixel, and at least 16 (NVIDIA's programming guide). MetalFX's guide
        // asks for ceil(8 * scale^2), at least 8.
        uint32_t phases = kJitterPhases;
        if (method == AntiAliasing::Dlss)
            phases = std::max(16u, static_cast<uint32_t>(std::ceil(8.0f * upscale * upscale)));
        else if (method == AntiAliasing::MetalFx)
            phases = std::max(8u, static_cast<uint32_t>(std::ceil(8.0f * upscale * upscale)));
        uint32_t const phase = static_cast<uint32_t>(d_frameNumber % phases) + 1;
        d_jitter = {halton(phase, 2) - 0.5f, halton(phase, 3) - 0.5f};
    }
    if (method == AntiAliasing::Dlss or (method == AntiAliasing::MetalFx and not spatial))
        lodBias = -std::log2(upscale) - 1.0f; // textures as sharp as the output

    glm::vec2 const ndc = 2.0f * d_jitter /
        glm::vec2(static_cast<float>(extent.width), static_cast<float>(extent.height));
    // The jitter moves the whole image after projection: a translation in NDC.
    glm::mat4 const jittered = glm::translate(glm::mat4(1.0f), glm::vec3(ndc, 0.0f)) * viewProj;
    scene.viewProj = jittered;
    scene.invViewProj = glm::inverse(jittered);
    scene.pixelToNdc =
        glm::vec4(2.0f / glm::vec2(extent.width, extent.height), glm::vec2(-1.0f) - ndc);
    // AO still needs motion.zw (normals) when no temporal pass reads the velocity.
    bool const motion =
        (method != AntiAliasing::Off and not spatial) or settings.debugView == DebugView::Motion;
    scene.jitter = glm::vec4(ndc, lodBias, motion ? 1.0f : 0.0f);

    glm::vec4 const camera(input.cameraPosition, input.time);
    if (not d_hasPrevious) // the first frame: nothing moved
    {
        d_previousViewProj = viewProj;
        d_previousCamera = camera;
        d_previousPlayer = input.player;
        d_hasPrevious = true;
    }
    scene.previousViewProj = d_previousViewProj;
    scene.previousCamera = d_previousCamera;
    scene.previousPlayer = d_previousPlayer;
    d_previousViewProj = viewProj;
    d_previousCamera = camera;
    d_previousPlayer = input.player;
}

// Each draw's transform with last frame's, found by its motion key (draws without one stand
// still, and so do the ones that just appeared).
void Renderer::updateDrawTransforms(Frame &frame, FrameInput const &input)
{
    size_t const count = std::min<size_t>(input.draws.size(), kMaxDraws);
    d_drawBounds.resize(count);
    std::unordered_map<uint64_t, DrawItem> current;
    current.reserve(d_previousDraws.size());
    auto *transforms = static_cast<DrawTransforms *>(frame.transforms.mapped);
    for (size_t idx = 0; idx != count; ++idx)
    {
        DrawItem const &draw = input.draws[idx];
        // Transform each box once for the camera, reflections and every shadow cascade.
        GpuMesh const &mesh = d_meshes[draw.mesh];
        DrawBounds &bounds = d_drawBounds[idx];
        bounds.center = glm::vec3(draw.model * glm::vec4(mesh.boundsCenter, 1.0f));
        glm::vec3 const x(draw.model[0]);
        glm::vec3 const y(draw.model[1]);
        glm::vec3 const z(draw.model[2]);
        if (mesh.skinned)
        {
            // Animated vertices can move outside their bind pose in any direction.
            float const scale = std::max({glm::length(x), glm::length(y), glm::length(z)});
            bounds.halfSize = glm::vec3(1.5f * mesh.boundsRadius * scale);
        }
        else
        {
            glm::vec3 const half = mesh.boundsHalfSize;
            bounds.halfSize = glm::abs(x) * half.x + glm::abs(y) * half.y + glm::abs(z) * half.z;
        }
        DrawItem const *previous = &draw;
        if (draw.motionKey != 0)
        {
            auto const found = d_previousDraws.find(draw.motionKey);
            if (found != d_previousDraws.end() and found->second.mesh == draw.mesh)
                previous = &found->second;
            current.emplace(draw.motionKey, draw);
        }
        transforms[idx] = {
            draw.model,
            previous->model,
            {draw.blink, previous->blink, draw.relaxed, previous->relaxed},
            glm::vec4(draw.tissueOffset, previous->tissueOffset),
            {draw.mouth, previous->mouth, 0.0f, 0.0f},
            glm::vec4(draw.tissueSize, previous->tissueSize)};
    }
    d_context.flush(frame.transforms);
    d_previousDraws = std::move(current);
}

// This frame's skinning matrices, then last frame's (the same if the palette changed size).
void Renderer::updateJoints(Frame &frame, FrameInput const &input)
{
    std::span<glm::mat4 const> const current = input.joints;
    if (current.empty())
        return;
    // This frame slot has retired. Grow both palettes together before publishing their addresses.
    if (frame.joints.size < 2 * current.size_bytes())
    {
        Buffer replacement =
            d_context.createBuffer(2 * current.size_bytes(), 0, MemoryUsage::Upload);
        d_context.destroyBuffer(frame.joints);
        frame.joints = replacement;
    }
    auto *joints = static_cast<glm::mat4 *>(frame.joints.mapped);
    std::memcpy(joints, current.data(), current.size_bytes());
    bool const matches = d_previousJoints.size() == current.size();
    std::memcpy(
        joints + frame.joints.size / (2 * sizeof(glm::mat4)),
        matches ? d_previousJoints.data() : current.data(),
        current.size_bytes());
    d_context.flush(frame.joints);
    d_previousJoints.assign(current.begin(), current.end());
}

// The lake's part of the frame constants, its visibility and its reflection camera.
// Bilinear terrain height from the CPU copy of the heightmap (the grass field's).
float Renderer::terrainHeight(float x, float z) const
{
    int const samples = static_cast<int>(d_grassTerrain.w);
    if (samples < 2 or d_terrainHeights.empty())
        return 0.0f;
    float const spacing = d_grassTerrain.z;
    glm::vec2 const grid =
        (glm::vec2(x, z) - glm::vec2(d_grassTerrain.x, d_grassTerrain.y)) / spacing;
    glm::ivec2 const cell =
        glm::clamp(glm::ivec2(glm::floor(grid)), glm::ivec2(0), glm::ivec2(samples - 2));
    glm::vec2 const f = glm::clamp(grid - glm::vec2(cell), 0.0f, 1.0f);
    auto const row =
        static_cast<size_t>(cell.y) * static_cast<size_t>(samples) + static_cast<size_t>(cell.x);
    float const h00 = d_terrainHeights[row];
    float const h10 = d_terrainHeights[row + 1];
    float const h01 = d_terrainHeights[row + samples];
    float const h11 = d_terrainHeights[row + samples + 1];
    return glm::mix(glm::mix(h00, h10, f.x), glm::mix(h01, h11, f.x), f.y);
}

// Whether a horizontal area at `center.y` can be seen from `eye` over the terrain. The frustum
// test only knows an object's bounds: a hill can hide it entirely while its sphere intersects
// the view.
bool Renderer::visibleOverTerrain(glm::vec3 eye, glm::vec3 center, float halfSize) const
{
    if (d_terrainHeights.empty())
        return true;
    auto const visible = [&](glm::vec3 point)
    {
        float const distance = glm::length(point - eye);
        int const steps = glm::clamp(static_cast<int>(std::ceil(distance / 2.0f)), 8, 96);
        for (int step = 1; step != steps; ++step)
        {
            float const t = static_cast<float>(step) / static_cast<float>(steps);
            glm::vec3 const at = glm::mix(eye, point, t);
            if (terrainHeight(at.x, at.z) > at.y + 0.2f)
                return false;
        }
        return true;
    };
    if (visible(center))
        return true;
    constexpr int kDirections = 12;
    constexpr std::array<float, 3> kRadii{0.3f, 0.6f, 0.88f};
    constexpr float kTwoPi = 6.28318530718f;
    for (float const radius : kRadii)
        for (int direction = 0; direction != kDirections; ++direction)
        {
            float const angle =
                kTwoPi * static_cast<float>(direction) / static_cast<float>(kDirections);
            glm::vec2 const offset =
                glm::vec2(std::cos(angle), std::sin(angle)) * (halfSize * radius);
            if (visible({center.x + offset.x, center.y, center.z + offset.y}))
                return true;
        }
    return false;
}

void Renderer::updateWaterData(SceneData &scene, FrameInput const &input)
{
    RenderSettings const &settings = *input.settings;
    bool const water = d_hasLake and settings.water;
    d_waterVisible = false;
    d_waterReflectionVisible = false;
    d_cameraUnderwater = false;
    scene.water = {d_lake.level, settings.waveChoppiness, settings.waterFoam, water ? 1.0f : 0.0f};
    scene.lake = {d_lake.center, d_lake.halfSize, 0.0f};
    scene.waterReflection = kInvalidIndex;
    if (not water)
        return;

    // The debug views other than normals show the scene's own data: no water.
    bool const view = settings.debugView == DebugView::Lit or
        settings.debugView == DebugView::Normals or retroFrame(settings); // retro: no debug views
    glm::vec3 const center{d_lake.center.x, d_lake.level, d_lake.center.y};
    d_waterVisible = view and
        sphereVisible(frustumPlanes(d_viewProj), 4, center, d_lake.halfSize * 1.42f) and
        visibleOverTerrain(input.cameraPosition, center, d_lake.halfSize);
    glm::vec2 const fromCenter =
        glm::abs(glm::vec2(input.cameraPosition.x, input.cameraPosition.z) - d_lake.center);
    d_cameraUnderwater = view and input.cameraPosition.y < d_lake.level and
        fromCenter.x < d_lake.halfSize and fromCenter.y < d_lake.halfSize;

    // Only the water pass reads the waves, so they are simulated only while it draws.
    if (d_waterVisible or d_cameraUnderwater)
        d_waves.update(
            settings, input.time, glm::vec3(input.player), input.waterBodies, d_lake.level);
    else
        d_waves.pause();
    WaveTextures const &waves = d_waves.textures();
    scene.waveScales = glm::vec4(waves.scales, settings.refraction);
    scene.waterAbsorption = glm::vec4(settings.waterAbsorption, 0.0f);
    scene.waterScattering = glm::vec4(settings.waterScattering, 0.0f);
    scene.ripples = waves.rippleArea;
    scene.waveDisplacement = waves.displacement;
    scene.waveDerivatives = waves.derivatives;
    scene.waveMoments = waves.moments;
    scene.rippleTexture = waves.ripples;
    scene.waveSampler = d_waveSamplerIndex;

    d_waterReflectionVisible = d_waterVisible and settings.waterReflections and
        not retroFrame(settings) and input.cameraPosition.y > d_lake.level + 0.05f;
    if (not d_waterReflectionVisible)
        return;
    d_waterViewProj = waterReflectionCamera(input.view, input.projection, d_lake.level).viewProj;
    scene.reflectionViewProj = d_waterViewProj;
    scene.reflectionInvViewProj = glm::inverse(d_waterViewProj);
    scene.waterReflection = d_waterReflectionTexture;
    scene.waterReflectionDepth = d_waterReflectionDepthTexture;
}

// The shadow layers to draw this frame. Distant shadows change little from frame to frame, so,
// as many engines do, the far cascades are redrawn less often: the nearest every frame, the second
// every 2nd frame, the outer two every 4th in turn. A cascade is redrawn at once when the camera
// has moved well away from where it was drawn (receivers it no longer reaches use the next one),
// and all are after anything that changes what they hold.
uint32_t Renderer::shadowLayersDue(
    RenderSettings const &settings, std::array<glm::vec4, kCascadeCount> const &spheres)
{
    constexpr uint32_t kAllLayers = (1u << kShadowLayers) - 1;
    if (not settings.shadows or retroFrame(settings))
        return 0; // no shadow pass
    bool const fresh = d_shadowFrame == 0 or d_shadowFrame + 1 != d_frameNumber or
        not settings.staggeredCascades or settings.shadowDistance != d_cascadeDistance or
        d_characterShadow != d_cascadeCharacterLayer; // characters moved in or out of them
    d_cascadeDistance = settings.shadowDistance;
    d_cascadeCharacterLayer = d_characterShadow;
    if (fresh)
        return kAllLayers;

    uint64_t const phase = d_frameNumber % 4;
    uint32_t due = 1u | (1u << kCharacterShadowLayer);
    if (phase % 2 == 0)
        due |= 1u << 1;
    if (phase == 1)
        due |= 1u << 2;
    if (phase == 3)
        due |= 1u << 3;
    for (size_t idx = 0; idx != kCascadeCount; ++idx)
    {
        float const moved =
            glm::distance(glm::vec3(spheres[idx]), glm::vec3(d_cascadeSpheres[idx]));
        if (moved > 0.25f * spheres[idx].w)
            due |= 1u << idx;
    }
    return due;
}

void Renderer::recordShadowPass(VkCommandBuffer cmd, Frame const &frame, FrameInput const &input)
{
    ZoneScoped;
    d_shadowDraws = 0;
    VkImageLayout const layout = d_graph.layout(d_shadowMap.image);
    bool const unorm16 = d_shadowMap.format == kShadowFormat16;
    d_shadowFrame = d_frameNumber; // only now drawn: a frame may end before its passes run
    for (uint32_t layer = 0; layer != kShadowLayers; ++layer)
    {
        if (not(d_shadowLayersDue & (1u << layer)))
            continue;
        VkRenderingAttachmentInfo const depth =
            depthAttachment(d_shadowLayerViews[layer], layout, VK_ATTACHMENT_STORE_OP_STORE, 1.0f);
        VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea = {{0, 0}, {kShadowResolution, kShadowResolution}};
        rendering.layerCount = 1;
        rendering.pDepthAttachment = &depth;
        vkCmdBeginRendering(cmd, &rendering);
        setViewport(cmd, {kShadowResolution, kShadowResolution});
        d_shadowDraws += recordDraws(
            cmd,
            frame,
            input,
            DrawPipelines{
                unorm16 ? d_pipelines.shadowMesh16 : d_pipelines.shadowMesh,
                unorm16 ? d_pipelines.shadowMesh16 : d_pipelines.shadowMesh, // positions only
                unorm16 ? d_pipelines.shadowMasked16 : d_pipelines.shadowMasked,
                unorm16 ? d_pipelines.shadowSkinned16 : d_pipelines.shadowSkinned},
            d_shadowViewProj[layer],
            layer);
        vkCmdEndRendering(cmd);
    }
}
// A planar reflection: the scene from a mirrored camera (whose constants are in
// frame.sceneData), into `targets`. The mirror glass itself is left out, and so is the water.
void Renderer::recordReflection(
    VkCommandBuffer cmd,
    Frame const &frame,
    FrameInput const &input,
    ReflectionTargets const &targets,
    VkExtent2D extent,
    glm::mat4 const &viewProj,
    bool grass)
{
    ZoneScoped;
    VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = targets.colorTarget;
    color.imageLayout = d_graph.layout(targets.color.image);
    color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    bool const blurred = targets.color.mipLevels > 1; // the water's: its depth is read too
    VkRenderingAttachmentInfo const depth = depthAttachment(
        targets.depth.view,
        d_graph.layout(targets.depth.image),
        blurred ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
        0.0f);
    VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(cmd, &rendering);
    setViewport(cmd, extent);
    recordDraws(
        cmd,
        frame,
        input,
        DrawPipelines{
            d_pipelines.reflectedMesh,
            d_pipelines.reflectedTexturedMesh,
            d_pipelines.reflectedMaskedMesh,
            d_pipelines.reflectedSkinned},
        viewProj,
        kReflectionPass);
    // The blades the main camera kept: the blurred reflection shows only the far rings.
    if (grass)
        recordGrass(cmd, frame, *input.settings, d_pipelines.reflectedGrass, 2);
    SkyPush const sky{frame.sceneData.address};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.reflectedSky);
    vkCmdPushConstants(cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(sky), &sky);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
}
void Renderer::recordScenePass(VkCommandBuffer cmd, Frame const &frame, FrameInput const &input)
{
    ZoneScoped;
    RenderSettings const &settings = *input.settings;
    VkExtent2D const extent = d_renderExtent;

    // The sky fills the gaps after geometry. Reserve the other attachments for
    // indirect light, reflectance and motion (SceneOutput in shaders/lighting.slang).
    std::array<VkRenderingAttachmentInfo, 5> colors{};
    uint32_t count = 0;
    auto attach = [&](Image const &target)
    {
        VkRenderingAttachmentInfo &color = colors[count++];
        color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color.imageView = target.view;
        color.imageLayout = d_graph.layout(target.image);
        color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    };
    attach(d_hdrTarget);
    if (aoEnabled(settings))
    {
        attach(d_indirectDiffuse);
        attach(d_indirectSpecular);
    }
    if (bounceEnabled(settings))
        attach(d_indirectReflectance);
    attach(d_motionTarget);
    // Reverse-Z: 0 is infinitely far away. Depth is kept for ambient occlusion.
    VkRenderingAttachmentInfo const depth = depthAttachment(
        d_depthTarget.view,
        d_graph.layout(d_depthTarget.image),
        VK_ATTACHMENT_STORE_OP_STORE,
        0.0f);

    VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = count;
    rendering.pColorAttachments = colors.data();
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(cmd, &rendering);
    setViewport(cmd, extent);

    ScenePipelines const &scene = bounceEnabled(settings) ? d_pipelines.bounced
        : aoEnabled(settings)                             ? d_pipelines.occluded
                                                          : d_pipelines.direct;
    bool const wireframe = settings.wireframe and scene.meshWireframe;
    d_sceneDraws = recordDraws(
        cmd,
        frame,
        input,
        wireframe
            ? DrawPipelines{scene.meshWireframe, scene.meshWireframe, scene.meshWireframe, scene.skinnedWireframe}
            : DrawPipelines{scene.mesh, scene.texturedMesh, scene.maskedMesh, scene.skinned},
        d_viewProj,
        kScenePass);
    if (settings.grass and d_grassHeights.buffer and frame.grassCommands.buffer)
        recordGrass(cmd, frame, settings, scene.grass, 0);
    SkyPush const skyPush{frame.sceneData.address};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene.sky);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(skyPush), &skyPush);
    vkCmdDraw(cmd, 3, 1, 0, 0); // fullscreen triangle
    vkCmdEndRendering(cmd);
}
uint32_t Renderer::recordDraws(
    VkCommandBuffer cmd,
    Frame const &frame,
    FrameInput const &input,
    DrawPipelines const &pipelines,
    glm::mat4 const &viewProj,
    uint32_t cascade)
{
    // Skip what can't be seen. Shadow cascades test all six sides (their near plane reaches
    // towards the sun, so casters outside the view still count); the camera has no far plane.
    bool const shadowPass = cascade < kShadowLayers;
    // Animated characters cast only into their own map, which is far sharper; the cascades
    // still hold everything else (receivers multiply the two).
    bool const characterPass = cascade == kCharacterShadowLayer;
    std::array<glm::vec4, 6> const planes = frustumPlanes(viewProj);
    uint32_t drawn = 0;

    // Each draw: pick the pipeline, push the GPU pointers (its transforms among them), draw
    // indexed.
    VkPipeline bound = VK_NULL_HANDLE;
    size_t const count = std::min<size_t>(input.draws.size(), kMaxDraws);
    for (size_t idx = 0; idx != count; ++idx)
    {
        DrawItem const &draw = input.draws[idx];
        VkDeviceAddress const transforms = frame.transforms.address + idx * sizeof(DrawTransforms);
        bool const mirrorPass = cascade == kReflectionPass;
        if ((mirrorPass and draw.mesh == d_mirrorMesh) or (draw.reflectionOnly and not mirrorPass))
            continue;
        if (shadowPass and d_meshes[draw.mesh].skinned != characterPass and d_characterShadow)
            continue;
        if (characterPass and not d_characterShadow)
            continue;
        DrawBounds const &bounds = d_drawBounds[idx];
        if (std::ranges::any_of(
                planes,
                [&](glm::vec4 const &plane)
                {
                    glm::vec3 const normal(plane);
                    float const radius = glm::dot(glm::abs(normal), bounds.halfSize);
                    return glm::dot(normal, bounds.center) + plane.w < -radius;
                }))
            continue;
        // The level of detail by the camera's distance (shadows and reflections too, so they
        // match), coarser sooner in the blurred reflection.
        float const radius = glm::length(bounds.halfSize);
        float const distance = glm::distance(bounds.center, input.cameraPosition) *
            (mirrorPass ? kReflectionDetailBias : 1.0f);
        MeshId id = draw.mesh;
        for (std::optional<MeshId> coarser = d_meshes[id].coarser;
             coarser and distance > d_meshes[id].coarserFrom * radius;
             coarser = d_meshes[id].coarser)
            id = *coarser;
        GpuMesh const &mesh = d_meshes[id];
        // Small cut-out plants: lost in the reflection's blur and too small for the shadow map.
        if (mesh.masked and (mirrorPass or shadowPass) and radius < kSmallPlant)
            continue;
        VkPipeline const pipeline = mesh.skinned ? pipelines.skinned
            : mesh.masked                        ? pipelines.masked
            : mesh.textured.buffer               ? pipelines.textured
                                                 : pipelines.plain;
        ++drawn;
        if (pipeline != bound)
        {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            bound = pipeline;
        }
        if (mesh.skinned)
        {
            VkDeviceAddress const joints =
                frame.joints.address + draw.jointOffset * sizeof(glm::mat4);
            SkinnedPush const push{
                frame.sceneData.address,
                mesh.vertices.address,
                mesh.morphs.address, // 0 without expression offsets (never read then)
                joints,
                joints + frame.joints.size / 2, // previous pose in this frame slot
                transforms,
                cascade,
                d_materialSamplerIndex};
            vkCmdPushConstants(
                cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        }
        else
        {
            MeshPush const push{
                frame.sceneData.address,
                mesh.vertices.address,
                transforms,
                mesh.textured.address,
                d_materials.address,
                cascade,
                d_materialSamplerIndex};
            vkCmdPushConstants(
                cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        }
        vkCmdBindIndexBuffer(cmd, mesh.indices.buffer, 0, mesh.indexType);
        vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
    }
    return drawn;
}

// Only grow the buffers when a new density needs more space.
void Renderer::prepareGrassBuffers(RenderSettings const &settings)
{
    if (not settings.grass or not d_grassHeights.buffer)
        return;
    uint32_t capacity = 0;
    for (GrassRing const &ring : kGrassRings)
    {
        GrassRingLayout const layout = grassRingLayout(ring, settings.grassDensity);
        capacity += layout.capacity;
    }
    if (capacity <= d_grassCapacity)
        return;
    d_graph.waitIdle();
    for (Frame &each : d_frames)
    {
        d_graph.forget(each.grassBlades.buffer);
        d_graph.forget(each.grassCommands.buffer);
        d_context.destroyBuffer(each.grassBlades);
        d_context.destroyBuffer(each.grassCommands);
        each.grassBlades = d_context.createBuffer(
            capacity * kBladeSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly);
        each.grassCommands = d_context.createBuffer(
            kGrassRings.size() * sizeof(VkDrawIndirectCommand),
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            MemoryUsage::GpuOnly);
    }
    d_grassCapacity = capacity;
}

void Renderer::recordGrassCulling(
    VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings)
{
    ZoneScoped;
    std::array<GrassRingLayout, kGrassRings.size()> layouts{};
    for (size_t idx = 0; idx != kGrassRings.size(); ++idx)
        layouts[idx] = grassRingLayout(kGrassRings[idx], settings.grassDensity);

    // Reset the draws: blade shape per ring, no blades yet.
    std::array<VkDrawIndirectCommand, kGrassRings.size()> commands{};
    for (size_t idx = 0; idx != kGrassRings.size(); ++idx)
        commands[idx] = {2 * layouts[idx].segments + 1, 0, 0, 0}; // two per level + tip
    vkCmdUpdateBuffer(cmd, frame.grassCommands.buffer, 0, sizeof(commands), commands.data());
    // Culling counts the blades up from the reset (inside this pass: the graph only orders
    // passes).
    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.grassCulling);
    VkDeviceSize offset = 0;
    for (size_t idx = 0; idx != kGrassRings.size(); ++idx)
    {
        GrassRing const &ring = kGrassRings[idx];
        GrassRingLayout const &layout = layouts[idx];
        uint32_t const patches = (layout.cells + 7) / 8;
        GrassPush const push{
            frame.sceneData.address,
            d_grassHeights.address,
            frame.grassBlades.address + offset * kBladeSize,
            frame.grassCommands.address + idx * sizeof(VkDrawIndirectCommand),
            d_grassTerrain,
            {ring.inner, ring.outer, layout.cellSize, static_cast<float>(layout.cells)},
            {layout.width, settings.grassHeight, ring.segments, settings.windStrength},
            d_grassBareArea,
            {settings.flowerDensity, 0.0f, 0.0f, 0.0f},
            d_terrainPyramidLevels,
            // Rings 2-3 are shared with the water reflection, which has its own view.
            static_cast<uint32_t>(idx < 2 or not d_waterReflectionVisible)};
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, patches, patches, 1);
        offset += layout.capacity;
    }
}
void Renderer::recordGrass(
    VkCommandBuffer cmd,
    Frame const &frame,
    RenderSettings const &settings,
    VkPipeline pipeline,
    size_t firstRing)
{
    ZoneScoped;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    // Only the blades the culling pass kept: the GPU wrote how many into each draw command.
    VkDeviceSize offset = 0;
    for (size_t idx = 0; idx != kGrassRings.size(); ++idx)
    {
        GrassRing const &ring = kGrassRings[idx];
        GrassRingLayout const layout = grassRingLayout(ring, settings.grassDensity);
        VkDeviceSize const ringOffset = offset;
        offset += layout.capacity;
        if (idx < firstRing)
            continue;
        GrassPush const push{
            frame.sceneData.address,
            d_grassHeights.address,
            frame.grassBlades.address + ringOffset * kBladeSize,
            frame.grassCommands.address + idx * sizeof(VkDrawIndirectCommand),
            d_grassTerrain,
            {ring.inner, ring.outer, layout.cellSize, static_cast<float>(layout.cells)},
            {layout.width, settings.grassHeight, ring.segments, settings.windStrength},
            d_grassBareArea,
            {settings.flowerDensity, 0.0f, 0.0f, 0.0f},
            d_terrainPyramidLevels,
            0u};
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDrawIndirect(
            cmd,
            frame.grassCommands.buffer,
            idx * sizeof(VkDrawIndirectCommand),
            1,
            sizeof(VkDrawIndirectCommand));
    }
}

void Renderer::recordAmbientOcclusion(
    VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings)
{
    ZoneScoped;
    VkExtent2D const extent = d_aoTarget.extent;
    bool const bitmask = settings.aoMethod == AoMethod::VisibilityBitmask;
    AoPush const push{
        frame.sceneData.address,
        d_depthTextureIndex,
        d_aoStorageIndex,
        settings.aoRadius,
        settings.aoStrength,
        extent.width,
        extent.height,
        d_hdrTextureIndex,
        d_indirectDiffuseIndex,
        settings.aoThickness,
        bounceEnabled(settings) ? 1 : 0,
        d_motionTextureIndex};
    vkCmdBindPipeline(
        cmd,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        bitmask ? d_pipelines.ambientOcclusionBitmask : d_pipelines.ambientOcclusion);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
}
// Adds the sky light onto the HDR scene, occluded by the AO; see shaders/indirect.slang.
void Renderer::recordIndirect(VkCommandBuffer cmd, RenderSettings const &settings)
{
    ZoneScoped;
    VkExtent2D const extent = d_hdrTarget.extent;
    IndirectPush const push{
        d_hdrStorageIndex,
        d_indirectDiffuseIndex,
        d_indirectSpecularIndex,
        d_indirectReflectanceIndex,
        d_aoTextureIndex,
        d_depthTextureIndex,
        extent.width,
        extent.height,
        bounceEnabled(settings) ? settings.bounceLight : 0.0f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.indirect);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
}
// The lake: this frame's waves, then the water surface over a copy of the finished scene (it
// refracts what lies below, so it can't render into the image it reads).
// The copy of the finished scene the water refracts (a pass can't read the image it draws into).
void Renderer::recordSceneCopy(VkCommandBuffer cmd)
{
    VkExtent2D const extent = d_hdrTarget.extent;
    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {extent.width, extent.height, 1};
    vkCmdCopyImage(
        cmd,
        d_hdrTarget.image,
        d_graph.layout(d_hdrTarget.image),
        d_sceneCopy.image,
        d_graph.layout(d_sceneCopy.image),
        1,
        &region);
}

// The lake's surface (and, under water, the water in front of everything) over the scene.
void Renderer::recordWater(VkCommandBuffer cmd, Frame const &frame)
{
    ZoneScoped;
    VkExtent2D const extent = d_hdrTarget.extent;
    // Light and motion vectors, both over what the scene pass wrote.
    std::array<VkRenderingAttachmentInfo, 2> colors{};
    std::array<Image const *, 2> const targets{&d_hdrTarget, &d_motionTarget};
    for (size_t idx = 0; idx != colors.size(); ++idx)
    {
        colors[idx].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colors[idx].imageView = targets[idx]->view;
        colors[idx].imageLayout = d_graph.layout(targets[idx]->image);
        colors[idx].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        colors[idx].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    // The scene's depth, tested but kept as it is: later passes still read it.
    VkRenderingAttachmentInfo depth{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth.imageView = d_depthTarget.view;
    depth.imageLayout = d_graph.layout(d_depthTarget.image);
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
    VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = static_cast<uint32_t>(colors.size());
    rendering.pColorAttachments = colors.data();
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(cmd, &rendering);
    setViewport(cmd, extent);

    float const cell = 2.0f * d_lake.halfSize / static_cast<float>(kWaterCells);
    WaterPush const push{
        frame.sceneData.address,
        d_grassHeights.address,
        d_grassTerrain,
        {d_lake.center.x - d_lake.halfSize,
         d_lake.center.y - d_lake.halfSize,
         cell,
         static_cast<float>(kWaterCells)},
        {static_cast<float>(extent.width),
         static_cast<float>(extent.height),
         1.0f / static_cast<float>(extent.width),
         1.0f / static_cast<float>(extent.height)},
        d_sceneCopyTexture,
        d_depthReadTexture};
    if (d_cameraUnderwater) // first the water in front of everything, then the surface on top
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.underwater);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDraw(cmd, 3, 1, 0, 0);
    }
    if (d_waterVisible)
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.water);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdBindIndexBuffer(cmd, d_waterIndices.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, d_waterIndexCount, 1, 0, 0, 0);
    }
    vkCmdEndRendering(cmd);
}

// The atmosphere's lookup tables: transmittance first, since the sky view reads it.
void Renderer::recordAtmosphere(VkCommandBuffer cmd, Frame const &frame, bool rebuildTransmittance)
{
    ZoneScoped;
    auto const lut = [&](VkPipeline pipeline, uint32_t target, VkExtent2D size)
    {
        LutPush const push{frame.sceneData.address, target, size.width, size.height};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (size.width + 7) / 8, (size.height + 7) / 8, 1);
    };
    if (rebuildTransmittance)
    {
        lut(d_pipelines.transmittanceLut, d_transmittanceStorage, kTransmittanceSize);
        computeToCompute(cmd);
        d_transmittanceStale = false;
    }
    lut(d_pipelines.skyViewLut, d_skyViewStorage, kSkyViewSize);
}

// The clouds as the camera sees them, the shadow they cast, the clouds in every direction (for
// the environment map) and, for the water's reflection, the clouds as its camera sees them.
void Renderer::recordClouds(VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings)
{
    ZoneScoped;
    auto const clouds = [&](VkDeviceAddress scene, uint32_t target, VkExtent2D size, uint32_t steps)
    {
        CloudPush const push{
            scene,
            target,
            d_cloudNoiseIndex,
            d_repeatSamplerIndex,
            size.width,
            size.height,
            steps,
            {settings.cloudCoverage,
             settings.cloudAltitude,
             settings.cloudThickness,
             settings.cloudDensity},
            {settings.cloudSpeed, settings.cloudScale, 0.0f, 0.0f},
            d_depthTextureIndex};
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (size.width + 7) / 8, (size.height + 7) / 8, 1);
    };
    VkDeviceAddress const scene = frame.sceneData.address;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.clouds);
    clouds(scene, d_cloudStorage, d_cloudTarget.extent, 40);
    // The reflection is blurred by the water: fewer steps are plenty.
    if (d_waterReflectionVisible)
        clouds(frame.waterScene.address, d_reflectionCloudStorage, d_reflectionClouds.extent, 24);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.cloudShadow);
    clouds(scene, d_cloudShadowStorage, kCloudShadowSize, 8);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.cloudEnvironment);
    clouds(scene, d_cloudEnvironmentStorage, kCloudEnvironmentSize, 32);
}

void Renderer::recordCloudOverlay(
    VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings)
{
    ZoneScoped;
    VkExtent2D const extent = d_hdrTarget.extent;
    CloudPush const push{
        frame.sceneData.address,
        d_hdrStorageIndex,
        d_cloudNoiseIndex,
        d_repeatSamplerIndex,
        extent.width,
        extent.height,
        24,
        {settings.cloudCoverage,
         settings.cloudAltitude,
         settings.cloudThickness,
         settings.cloudDensity},
        {settings.cloudSpeed, settings.cloudScale, 0.0f, 0.0f},
        d_depthTextureIndex};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.cloudOverlay);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
}

// The split-sum BRDF table (shaders/environment.slang); only when the shaders changed.
void Renderer::recordBrdfLut(VkCommandBuffer cmd)
{
    EnvironmentPush const push{0, 0, d_brdfLutStorage, 0, kBrdfLutSize, 0.0f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.brdfLut);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (kBrdfLutSize + 7) / 8, (kBrdfLutSize + 7) / 8, 1);
}
// Image-based lighting from this frame's sky; see shaders/environment.slang.
// Image-based lighting from this frame's sky; see shaders/environment.slang.
void Renderer::recordEnvironment(VkCommandBuffer cmd, Frame const &frame)
{
    ZoneScoped;
    auto const dispatch = [&](VkPipeline pipeline, EnvironmentPush const &push, uint32_t groups)
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, groups, groups, 1);
    };
    auto const groupsFor = [](uint32_t size) { return (size + 7) / 8; };

    VkDeviceAddress const scene = frame.sceneData.address;
    dispatch(
        d_pipelines.environmentCapture,
        {scene,
         d_cloudEnvironmentTexture,
         d_environmentStorage[0],
         d_linearSamplerIndex,
         kEnvironmentSize,
         0.0f},
        groupsFor(kEnvironmentSize));
    computeToCompute(cmd);

    // Every further mip and the irradiance read only mip 0, so they can run without barriers.
    for (uint32_t mip = 1; mip != kEnvironmentMips; ++mip)
    {
        uint32_t const size = kEnvironmentSize >> mip;
        float const roughness = static_cast<float>(mip) / static_cast<float>(kEnvironmentMips - 1);
        dispatch(
            d_pipelines.environmentPrefilter,
            {scene,
             d_environmentSource,
             d_environmentStorage[mip],
             d_linearSamplerIndex,
             size,
             roughness},
            groupsFor(size));
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.skyIrradiance);
    EnvironmentPush const irradiance{
        scene, d_environmentSource, d_skyIrradianceStorage, d_linearSamplerIndex, 9, 0.0f};
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(irradiance), &irradiance);
    vkCmdDispatch(cmd, 1, 1, 1); // one group of 64 threads sums all samples
}

// Meters the finished HDR scene and eases the exposure towards it (shaders/exposure.slang), then
// copies the result back for the CPU, which pre-exposes a later frame's lights with it.
void Renderer::recordExposure(VkCommandBuffer cmd, Frame const &frame, FrameInput const &input)
{
    ZoneScoped;
    RenderSettings const &settings = *input.settings;
    float const deltaTime = std::clamp(input.time - d_lastTime, 0.0f, 0.25f);
    d_lastTime = input.time;

    VkExtent2D const resolved =
        (d_dlssMode or d_metalFxMode) ? d_upscaled.extent : d_hdrTarget.extent;
    ExposurePush const push{
        d_exposure.address,
        resolvedTexture(settings),
        d_depthTextureIndex,
        resolved.width,
        resolved.height,
        d_preExposure,
        deltaTime,
        metersScene(settings) ? settings.exposureCompensation : 0.0f,
        settings.minEv100,
        settings.maxEv100,
        settings.adaptationSpeed,
        metersScene(settings) ? settings.manualEv100 : kDiagnosticEv100,
        settings.autoExposure and metersScene(settings) ? 1 : 0};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.exposure);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, 1, 1, 1);
    memoryBarrier( // within the pass: the copy reads what the dispatch wrote
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy const region{.size = sizeof(ExposureState)};
    vkCmdCopyBuffer(cmd, d_exposure.buffer, frame.exposure.buffer, 1, &region);
}
// Picks this frame's pre-exposure: with auto exposure, what the GPU settled on the last time this
// frame slot ran (two frames ago); otherwise the manual exposure.
void Renderer::readExposure(Frame const &frame, RenderSettings const &settings)
{
    bool const meter = metersScene(settings);
    float const manualEv =
        meter ? settings.manualEv100 - settings.exposureCompensation : kDiagnosticEv100;
    float exposure = exposureFromEv100(manualEv);
    d_ev100 = manualEv;
    if (d_frameNumber > kFramesInFlight) // the slot's buffer holds a finished frame's result
    {
        d_context.invalidate(frame.exposure);
        ExposureState state{};
        std::memcpy(&state, frame.exposure.mapped, sizeof(state));
        if (std::isfinite(state.exposure) and state.exposure > 0.0f)
        {
            d_meteredEv100 = state.metered;
            if (settings.autoExposure and meter)
            {
                exposure = state.exposure;
                d_ev100 = state.ev100;
            }
        }
    }

    // Leave room for the sun disk, specular highlights and bloom in half-float scene targets.
    // Present applies any additional gain when the requested camera exposure exceeds this.
    float const maxPreExposure = 128.0f / std::max(settings.sunIlluminance, 1.0f);
    d_preExposure = std::min(exposure, maxPreExposure);
}

uint32_t Renderer::resolvedTexture(RenderSettings const &settings) const
{
    if (d_dlssMode or d_metalFxMode)
        return d_upscaledTexture;
    return taaEnabled(settings) ? d_historyTexture[historySlot()] : d_hdrTextureIndex;
}

// Copies the motion vectors (and not the normals stored in .zw) into the RG16F image MetalFX
// reads.
void Renderer::recordMetalFxMotion(VkCommandBuffer cmd, FrameResources const &res)
{
    ZoneScoped;
    VkOffset3D const end{
        static_cast<int32_t>(d_motionTarget.extent.width),
        static_cast<int32_t>(d_motionTarget.extent.height),
        1};
    VkImageBlit const region{
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{0, 0, 0}, end},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffsets = {{0, 0, 0}, end}};
    vkCmdBlitImage(
        cmd,
        d_motionTarget.image,
        d_graph.layout(res.motion),
        d_metalFxMotion.image,
        d_graph.layout(res.metalFxMotion),
        1,
        &region,
        VK_FILTER_NEAREST);
}

// DLSS upscales this frame into d_upscaled, using its own history.
void Renderer::recordDlss(VkCommandBuffer cmd)
{
    ZoneScoped;
    d_dlss.evaluate(
        cmd,
        {.color = &d_hdrTarget,
         .depth = &d_depthTarget,
         .motion = &d_motionTarget,
         .output = &d_upscaled,
         .jitter = d_jitter,
         .preExposure = d_preExposure,
         .reset = not d_historyValid});
    d_historyValid = true;
    // DLSS binds its own pipelines and descriptor sets: give the passes after it ours back.
    d_bindless.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
    d_bindless.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
}

// Blends this frame into the history (shaders/taa.slang), into the other history image.
void Renderer::recordTaa(VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings)
{
    ZoneScoped;
    size_t const current = historySlot();
    VkExtent2D const extent = d_hdrTarget.extent;
    int const flags =
        (d_historyValid ? 1 : 0) | (settings.taaClipping == TaaClipping::KDop ? 2 : 0);
    TaaPush const push{
        frame.sceneData.address,
        d_hdrTextureIndex,
        d_depthTextureIndex,
        d_motionTextureIndex,
        d_historyTexture[1 - current],
        d_historyStorage[current],
        d_linearSamplerIndex,
        extent.width,
        extent.height,
        d_jitter,
        d_preExposure / d_historyPreExposure, // exposure changed: the history's light follows
        flags};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.taa);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
    d_historyValid = true;
    d_historyPreExposure = d_preExposure;
}

void Renderer::recordBloom(VkCommandBuffer cmd, RenderSettings const &settings)
{
    ZoneScoped;
    uint32_t const scene = resolvedTexture(settings);
    auto dispatch = [&](VkPipeline pipeline, uint32_t source, uint32_t mip, uint32_t mode)
    {
        uint32_t const width = std::max(1u, d_bloom.extent.width >> mip);
        uint32_t const height = std::max(1u, d_bloom.extent.height >> mip);
        BloomPush const push{
            source, d_bloomStorage[mip], d_linearSamplerIndex, mode, width, height};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        computeToCompute(cmd); // the next step reads this mip
    };

    // Down: each mip is a filtered, half-size copy of the one above (the first from the scene).
    for (uint32_t mip = 0; mip != kBloomMips; ++mip)
        dispatch(
            d_pipelines.bloomDownsample,
            mip == 0 ? scene : d_bloomTextures[mip - 1],
            mip,
            mip == 0 ? 0 : 1);
    // Up: add each smaller, blurrier mip onto the next larger one; mip 0 ends up with all of them.
    for (uint32_t mip = kBloomMips - 1; mip-- != 0;)
        dispatch(d_pipelines.bloomUpsample, d_bloomTextures[mip + 1], mip, 2);
}
void Renderer::recordPresentPass(VkCommandBuffer cmd, FrameInput const &input, uint32_t imageIndex)
{
    ZoneScoped;
    RenderSettings const &settings = *input.settings;
    VkExtent2D const extent = d_swapchain->extent();

    VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = d_swapchain->view(imageIndex);
    color.imageLayout = d_graph.layout(d_swapchain->image(imageIndex));
    color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;
    vkCmdBeginRendering(cmd, &rendering);
    setViewport(cmd, extent);

    bool const unormSwapchain = d_swapchain->format() == VK_FORMAT_B8G8R8A8_UNORM or
        d_swapchain->format() == VK_FORMAT_R8G8B8A8_UNORM;
    // The AO views need this frame's AO (not computed in some modes, e.g. Retro).
    int aoMode = 0;
    if (aoEnabled(settings) and settings.debugView == DebugView::AmbientOcclusion)
        aoMode = 2;
    if (aoEnabled(settings) and settings.debugView == DebugView::BounceLight)
        aoMode = 3;
    if (settings.debugView == DebugView::Motion)
        aoMode = 4;
    PresentPush const push{
        d_exposure.address,
        resolvedTexture(settings),
        d_linearSamplerIndex,
        d_preExposure,
        static_cast<int>(settings.tonemapper),
        unormSwapchain ? 1 : 0,
        settings.saturation,
        d_aoTextureIndex,
        d_depthTextureIndex,
        aoMode,
        d_bloomTextures[0],
        settings.bloom and aoMode == 0 ? settings.bloomIntensity : 0.0f,
        settings.warmth,
        settings.shadowLift,
        settings.vignette,
        (retroFrame(settings) ? 1 : 0) | (settings.retroDithering ? 2 : 0),
        d_motionTextureIndex};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.present);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);

    if (input.overlay)
        input.overlay(cmd);
    vkCmdEndRendering(cmd);
}
void Renderer::recordCapture(VkCommandBuffer cmd, uint32_t imageIndex)
{
    VkExtent2D const extent = d_swapchain->extent();
    VkImage const image = d_swapchain->image(imageIndex);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {extent.width, extent.height, 1};
    vkCmdCopyImageToBuffer(cmd, image, d_graph.layout(image), d_captureBuffer.buffer, 1, &region);
}
void Renderer::present(uint32_t imageIndex, FrameInput const &input)
{
    VkSemaphore const renderFinished = d_swapchain->renderFinished(imageIndex);
    VkSwapchainKHR const swapchainHandle = d_swapchain->handle();
    VkPresentInfoKHR present{.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &renderFinished;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchainHandle;
    present.pImageIndices = &imageIndex;
    VkPresentTimeGOOGLE const time{++d_presentId, 0}; // 0: present as soon as the display can
    VkPresentTimesInfoGOOGLE const times{
        .sType = VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE, .swapchainCount = 1, .pTimes = &time};
    if (d_context.displayTiming())
        present.pNext = &times;
    VkResult const result = vkQueuePresentKHR(d_context.graphicsQueue(), &present);
    if (result == VK_SUCCESS or result == VK_SUBOPTIMAL_KHR)
        collectPresentTimings();
    if (result == VK_ERROR_OUT_OF_DATE_KHR or result == VK_SUBOPTIMAL_KHR)
        recreateSwapchain(input.windowExtent, input.settings->vsync);
    else if (result != VK_SUCCESS)
        VK_CHECK(result);
}

// The display's timestamps for recently shown frames. Their intervals are the frame times a
// platform FPS overlay shows; the render loop's own interval can look steadier than the display.
void Renderer::collectPresentTimings()
{
    if (not d_context.displayTiming())
        return;
    std::array<VkPastPresentationTimingGOOGLE, 8> timings{};
    auto count = static_cast<uint32_t>(timings.size());
    VkResult const result = d_context.getPastPresentationTiming()(
        d_context.device(), d_swapchain->handle(), &count, timings.data());
    if (result != VK_SUCCESS and result != VK_INCOMPLETE)
        return;
    std::ranges::sort(
        timings.begin(),
        timings.begin() + count,
        {},
        &VkPastPresentationTimingGOOGLE::actualPresentTime);
    for (uint32_t idx = 0; idx != count; ++idx)
    {
        uint64_t const time = timings[idx].actualPresentTime;
        if (time == 0)
            continue;
        if (d_lastPresentTime != 0 and time > d_lastPresentTime)
        {
            auto const interval =
                static_cast<float>(static_cast<double>(time - d_lastPresentTime) * 1e-6);
            if (interval > 0.0f and interval < 1000.0f)
            {
                d_presentedFrameMs = interval;
                ++d_presentedFrames;
                d_presentTimingSeen = true;
            }
        }
        d_lastPresentTime = time;
    }
}

ImageData Renderer::readCapture(VkExtent2D extent, VkFormat format)
{
    d_context.invalidate(d_captureBuffer);
    auto const *pixels = static_cast<uint8_t const *>(d_captureBuffer.mapped);
    bool const bgra = format == VK_FORMAT_B8G8R8A8_UNORM or format == VK_FORMAT_B8G8R8A8_SRGB;
    ImageData image{.width = extent.width, .height = extent.height};
    image.rgba.resize(static_cast<size_t>(extent.width) * extent.height * 4);
    for (size_t idx = 0; idx < image.rgba.size(); idx += 4)
    {
        image.rgba[idx + 0] = pixels[idx + (bgra ? 2 : 0)];
        image.rgba[idx + 1] = pixels[idx + 1];
        image.rgba[idx + 2] = pixels[idx + (bgra ? 0 : 2)];
        image.rgba[idx + 3] = 255;
    }
    return image;
}

bool writePng(std::filesystem::path const &path, ImageData const &image)
{
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    if (stbi_write_png(
            path.string().c_str(),
            static_cast<int>(image.width),
            static_cast<int>(image.height),
            4,
            image.rgba.data(),
            static_cast<int>(image.width * 4)))
    {
        log::info("Saved screenshot: {}", path.string());
        return true;
    }
    log::error("Failed to write screenshot: {}", path.string());
    return false;
}

} // namespace grphx::gfx
