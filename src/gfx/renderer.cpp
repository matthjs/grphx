#include "gfx/renderer.hpp"

#include "core/log.hpp"
#include "core/paths.hpp"
#include "gfx/cloud_noise.hpp"
#include "gfx/pipelines.hpp"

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

struct MeshPush
{
    VkDeviceAddress scene;
    VkDeviceAddress vertices;
    glm::mat4       model;
    uint32_t        cascade; // shadow pass only
};

struct SkinnedPush
{
    VkDeviceAddress scene;
    VkDeviceAddress vertices;
    VkDeviceAddress joints;
    VkDeviceAddress padding; // model starts at 32
    glm::mat4       model;
    uint32_t        cascade; // shadow pass only
    uint32_t        sampler; // for the model's textures
};

struct GrassPush
{
    VkDeviceAddress scene;
    VkDeviceAddress heights;
    VkDeviceAddress blades;   // this ring's part of the visible blade list
    VkDeviceAddress command;  // this ring's indirect draw command
    glm::vec4       terrain;  // origin x, origin z, sample spacing, samples per side
    glm::vec4       ring;     // inner radius, outer radius, cell size, cells per side
    glm::vec4       blade;    // width, height, segments, wind strength
    glm::vec4       bareArea; // center x, center z, half size x, half size z
    glm::vec4       flowers;  // x: share of blades that flower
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
    uint32_t        hdrTexture; // visibility bitmask only: the light to bounce
    uint32_t        diffuseTexture;
    float           thickness;
    int             bounce;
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
    int      aoEnabled;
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
    uint32_t        padding; // shape starts at 32 bytes, as in the shader
    glm::vec4       shape;   // coverage, base altitude, thickness, density
    glm::vec4       motion;  // x: wind speed
};
static_assert(offsetof(CloudPush, shape) == 32);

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

static_assert(offsetof(MeshPush, model) == 16 and offsetof(SkinnedPush, model) == 32);
static_assert(sizeof(WaterPush) <= Bindless::kPushConstantSize);
static_assert(sizeof(SkinnedPush) <= Bindless::kPushConstantSize);
static_assert(sizeof(GrassPush) <= Bindless::kPushConstantSize);
static_assert(sizeof(PresentPush) <= Bindless::kPushConstantSize);
static_assert(sizeof(ExposurePush) <= Bindless::kPushConstantSize);

// Make compute writes to an image visible to the next compute or fragment shader reads.
void computeBarrier(VkCommandBuffer cmd, VkImage image, VkPipelineStageFlags2 nextStage)
{
    imageBarrier(
        cmd,
        image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        nextStage,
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
    {32.0f, 96.0f, 0.42f, 3.0f},
    {76.0f, 170.0f, 0.85f, 2.0f},
}};

constexpr VkDeviceSize kBladeSize = 16; // float3 root + packed seed/fade, see grass.slang

// Grid layout of one grass ring at the current density.
struct GrassRingLayout
{
    float    cellSize;
    uint32_t cells; // per side
    uint32_t segments;
    float    width;
};

GrassRingLayout grassRingLayout(GrassRing const &ring, float density)
{
    float const densityScale = 1.0f / std::sqrt(std::max(density, 0.05f));
    float const cellSize = ring.cellSize * densityScale;
    float const width = 0.045f * cellSize / kGrassRings[0].cellSize * densityScale;
    return {
        cellSize,
        static_cast<uint32_t>(std::ceil(2.0f * ring.outer / cellSize)) + 1,
        static_cast<uint32_t>(ring.segments),
        std::min(width, 0.25f)};
}

struct Cascades
{
    std::array<glm::mat4, 4> viewProj;
    glm::vec4                splits;
    glm::vec4                texels;
};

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
    glm::vec3 const up = std::abs(sunDirection.y) > 0.99f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
    glm::mat4 const lightRotation = glm::lookAt(glm::vec3(0.0f), -sunDirection, up);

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
// order left, right, bottom, top, near, far.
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
        plane /= glm::length(glm::vec3(plane));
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

// Layout transition of some mip levels of a colour image.
void mipTransition(
    VkCommandBuffer cmd,
    VkImage image,
    uint32_t firstMip,
    uint32_t mipCount,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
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
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, firstMip, mipCount, 0, 1};
    VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

// Fills the mip chain of a just-rendered image (mip 0 in the colour attachment layout) by
// halving it step by step, and leaves all of it ready for fragment shaders to sample.
void generateMips(VkCommandBuffer cmd, Image const &image)
{
    mipTransition(
        cmd,
        image.image,
        0,
        1,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_BLIT_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT);
    auto const size = [&](uint32_t mip)
    {
        return VkOffset3D{
            std::max(1, static_cast<int32_t>(image.extent.width >> mip)),
            std::max(1, static_cast<int32_t>(image.extent.height >> mip)),
            1};
    };
    for (uint32_t mip = 1; mip != image.mipLevels; ++mip)
    {
        mipTransition(
            cmd,
            image.image,
            mip,
            1,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, // last frame's reads
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, 1};
        blit.srcOffsets[1] = size(mip - 1);
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1};
        blit.dstOffsets[1] = size(mip);
        vkCmdBlitImage(
            cmd,
            image.image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            image.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &blit,
            VK_FILTER_LINEAR);
        mipTransition(
            cmd,
            image.image,
            mip,
            1,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    }
    mipTransition(
        cmd,
        image.image,
        0,
        image.mipLevels,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_BLIT_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

VkRenderingAttachmentInfo depthAttachment(VkImageView view, VkAttachmentStoreOp store, float clear)
{
    VkRenderingAttachmentInfo depth{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth.imageView = view;
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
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

    glm::mat4 shadowViewProj[4];
    glm::vec4 cascadeSplits;    // view depth where each cascade ends
    glm::vec4 cascadeTexels;    // world-space size of one shadow texel per cascade
    glm::vec4 shadowParams;     // x: enabled, y: filter radius in texels, z: 1 / resolution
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
};

Renderer::Renderer(Context &context, VkExtent2D windowExtent, bool vsync) :
    d_context(context),
    d_bindless(context),
    d_shaders(paths::shaderDirectory()),
    d_waves(context, d_bindless)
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

        frame.mirrorScene = context.createBuffer(sizeof(SceneData), 0, MemoryUsage::Upload);
        frame.waterScene = context.createBuffer(sizeof(SceneData), 0, MemoryUsage::Upload);
        frame.sceneData = context.createBuffer(sizeof(SceneData), 0, MemoryUsage::Upload);
        frame.joints = context.createBuffer(kMaxJoints * sizeof(glm::mat4), 0, MemoryUsage::Upload);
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
        .queryCount = kTimestampsPerFrame * kFramesInFlight};
    VK_CHECK(vkCreateQueryPool(context.device(), &queryInfo, nullptr, &d_timestampPool));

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
    samplerInfo.maxAnisotropy = 2.0f;
    VK_CHECK(vkCreateSampler(context.device(), &samplerInfo, nullptr, &d_waveSampler));
    d_waveSamplerIndex = d_bindless.addSampler(d_waveSampler);

    createShadowMap();
    createSkyResources();
    createEnvironmentResources();
    createRenderTargets(d_swapchain->extent());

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
    for (VkImageView view : d_shadowLayerViews)
        vkDestroyImageView(d_context.device(), view, nullptr);
    destroyReflectionTargets(d_mirror);
    d_context.destroyBuffer(d_waterIndices);
    d_context.destroyImage(d_shadowMap);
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
        d_context.destroyBuffer(mesh.indices);
    }
    d_context.destroyBuffer(d_grassHeights);
    d_context.destroyBuffer(d_captureBuffer);
    vkDestroySampler(d_context.device(), d_linearSampler, nullptr);
    vkDestroySampler(d_context.device(), d_materialSampler, nullptr);
    vkDestroySampler(d_context.device(), d_waveSampler, nullptr);
    for (Image &texture : d_textures)
        d_context.destroyImage(texture);
    vkDestroySampler(d_context.device(), d_shadowSampler, nullptr);
    vkDestroyQueryPool(d_context.device(), d_timestampPool, nullptr);
    vkDestroySemaphore(d_context.device(), d_frameTimeline, nullptr);
    for (Frame &frame : d_frames)
    {
        vkDestroySemaphore(d_context.device(), frame.imageAvailable, nullptr);
        vkDestroyCommandPool(d_context.device(), frame.commandPool, nullptr);
        d_context.destroyBuffer(frame.mirrorScene);
        d_context.destroyBuffer(frame.waterScene);
        d_context.destroyBuffer(frame.sceneData);
        d_context.destroyBuffer(frame.joints);
        d_context.destroyBuffer(frame.grassBlades);
        d_context.destroyBuffer(frame.grassCommands);
        d_context.destroyBuffer(frame.exposure);
    }
    d_context.destroyBuffer(d_exposure);
    d_swapchain.reset();
}

void Renderer::setMirror(MeshId glass, glm::vec3 center, glm::vec2 halfSize)
{
    d_mirrorMesh = glass;
    d_mirrorCenter = center;
    d_mirrorHalfSize = halfSize;
    if (d_mirrorTexture != kInvalidIndex)
        return;
    d_mirror = createReflectionTargets(kMirrorMaxSize, 1);
    d_mirrorTexture =
        d_bindless.addTexture(d_mirror.color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

Renderer::ReflectionTargets Renderer::createReflectionTargets(VkExtent2D extent, uint32_t mips)
{
    ReflectionTargets targets;
    VkImageUsageFlags const blit =
        mips > 1 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0;
    targets.color = d_context.createImage(
        extent,
        kHdrFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | blit,
        VK_IMAGE_ASPECT_COLOR_BIT,
        1,
        mips);
    targets.colorTarget = d_context.createMipView(targets.color, VK_IMAGE_ASPECT_COLOR_BIT, 0);
    for (Image &image : targets.discard)
        image = d_context.createImage(
            extent, kHdrFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    // The water reads its reflection's depth to find what each distorted ray hits.
    targets.depth = d_context.createImage(
        extent,
        kDepthFormat,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    return targets;
}

void Renderer::destroyReflectionTargets(ReflectionTargets &targets)
{
    if (targets.colorTarget)
        vkDestroyImageView(d_context.device(), targets.colorTarget, nullptr);
    targets.colorTarget = VK_NULL_HANDLE;
    d_context.destroyImage(targets.color);
    for (Image &image : targets.discard)
        d_context.destroyImage(image);
    d_context.destroyImage(targets.depth);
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

void Renderer::createShadowMap()
{
    d_shadowMap = d_context.createImage(
        {kShadowResolution, kShadowResolution},
        kDepthFormat,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        kCascadeCount);
    for (uint32_t cascade = 0; cascade != kCascadeCount; ++cascade)
        d_shadowLayerViews[cascade] =
            d_context.createLayerView(d_shadowMap, VK_IMAGE_ASPECT_DEPTH_BIT, cascade);
    d_shadowMapIndex = d_bindless.addTextureArray(d_shadowMap.view);

    // Hardware depth comparison with bilinear filtering: smooth shadow edges for free.
    VkSamplerCreateInfo samplerInfo{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.compareEnable = VK_TRUE;
    samplerInfo.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VK_CHECK(vkCreateSampler(d_context.device(), &samplerInfo, nullptr, &d_shadowSampler));
    d_shadowSamplerIndex = d_bindless.addComparisonSampler(d_shadowSampler);
}

void Renderer::createSkyResources()
{
    VkImageUsageFlags const usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    d_transmittanceLut =
        d_context.createImage(kTransmittanceSize, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_skyViewLut =
        d_context.createImage(kSkyViewSize, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_transmittanceTexture =
        d_bindless.addTexture(d_transmittanceLut.view, VK_IMAGE_LAYOUT_GENERAL);
    d_transmittanceStorage = d_bindless.addStorageImage(d_transmittanceLut.view);
    d_skyViewTexture = d_bindless.addTexture(d_skyViewLut.view, VK_IMAGE_LAYOUT_GENERAL);
    d_skyViewStorage = d_bindless.addStorageImage(d_skyViewLut.view);
    d_cloudShadow =
        d_context.createImage(kCloudShadowSize, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_cloudShadowTexture = d_bindless.addTexture(d_cloudShadow.view, VK_IMAGE_LAYOUT_GENERAL);
    d_cloudShadowStorage = d_bindless.addStorageImage(d_cloudShadow.view);
    d_cloudEnvironment =
        d_context.createImage(kCloudEnvironmentSize, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_cloudEnvironmentTexture =
        d_bindless.addTexture(d_cloudEnvironment.view, VK_IMAGE_LAYOUT_GENERAL);
    d_cloudEnvironmentStorage = d_bindless.addStorageImage(d_cloudEnvironment.view);

    std::vector<uint8_t> const noise = generateCloudNoise(kCloudNoiseSize);
    d_cloudNoise = d_context.createTextureWithData(
        {kCloudNoiseSize, kCloudNoiseSize},
        VK_FORMAT_R8G8B8A8_UNORM,
        kCloudNoiseSize,
        noise.data(),
        noise.size());
    d_cloudNoiseIndex = d_bindless.addTextureArray(d_cloudNoise.view);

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
    d_environmentTexture = d_bindless.addTexture(d_environment.view, VK_IMAGE_LAYOUT_GENERAL);
    for (uint32_t mip = 0; mip != kEnvironmentMips; ++mip)
    {
        d_environmentViews[mip] =
            d_context.createMipView(d_environment, VK_IMAGE_ASPECT_COLOR_BIT, mip);
        d_environmentStorage[mip] = d_bindless.addStorageImage(d_environmentViews[mip]);
    }
    d_environmentSource = d_bindless.addTexture(d_environmentViews[0], VK_IMAGE_LAYOUT_GENERAL);

    d_skyIrradiance = d_context.createImage({9, 1}, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_skyIrradianceTexture = d_bindless.addTexture(d_skyIrradiance.view, VK_IMAGE_LAYOUT_GENERAL);
    d_skyIrradianceStorage = d_bindless.addStorageImage(d_skyIrradiance.view);

    d_brdfLut = d_context.createImage(
        {kBrdfLutSize, kBrdfLutSize}, kHdrFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    d_brdfLutTexture = d_bindless.addTexture(d_brdfLut.view, VK_IMAGE_LAYOUT_GENERAL);
    d_brdfLutStorage = d_bindless.addStorageImage(d_brdfLut.view);
}

void Renderer::createRenderTargets(VkExtent2D extent)
{
    // The scene renders into an HDR image; a final pass tonemaps it into the swapchain.
    // (Later this is where upscalers like DLSS/FSR slot in: render small, output big.)
    d_hdrTarget = d_context.createImage(
        extent,
        kHdrFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, // copied for the water
        VK_IMAGE_ASPECT_COLOR_BIT);
    d_indirectDiffuse = d_context.createImage(
        extent,
        kHdrFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    d_indirectSpecular = d_context.createImage(
        extent,
        kHdrFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    d_indirectReflectance = d_context.createImage(
        extent,
        kHdrFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    d_depthTarget = d_context.createImage(
        extent,
        kDepthFormat,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    // Ambient occlusion is computed at half resolution and upsampled using the scene depth.
    d_aoTarget = d_context.createImage(
        {std::max(1u, extent.width / 2), std::max(1u, extent.height / 2)},
        kAoFormat,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);

    d_bloom = d_context.createImage(
        {std::max(1u, extent.width / 2), std::max(1u, extent.height / 2)},
        kHdrFormat,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        1,
        kBloomMips);
    for (uint32_t mip = 0; mip != kBloomMips; ++mip)
        d_bloomViews[mip] = d_context.createMipView(d_bloom, VK_IMAGE_ASPECT_COLOR_BIT, mip);

    d_cloudTarget = d_context.createImage(
        {std::max(1u, extent.width / 2), std::max(1u, extent.height / 2)},
        kHdrFormat,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    if (d_cloudTexture == kInvalidIndex)
    {
        d_cloudTexture = d_bindless.addTexture(d_cloudTarget.view, VK_IMAGE_LAYOUT_GENERAL);
        d_cloudStorage = d_bindless.addStorageImage(d_cloudTarget.view);
    }
    else
    {
        d_bindless.updateTexture(d_cloudTexture, d_cloudTarget.view, VK_IMAGE_LAYOUT_GENERAL);
        d_bindless.updateStorageImage(d_cloudStorage, d_cloudTarget.view);
    }

    // Register in the bindless table once; after a resize, point the same slots at the new images.
    bool const firstTime = d_hdrTextureIndex == kInvalidIndex;
    if (firstTime)
    {
        d_hdrTextureIndex = d_bindless.addTexture(d_hdrTarget.view, VK_IMAGE_LAYOUT_GENERAL);
        d_hdrStorageIndex = d_bindless.addStorageImage(d_hdrTarget.view);
        d_indirectDiffuseIndex = d_bindless.addTexture(d_indirectDiffuse.view);
        d_indirectSpecularIndex = d_bindless.addTexture(d_indirectSpecular.view);
        d_indirectReflectanceIndex = d_bindless.addTexture(d_indirectReflectance.view);
        d_depthTextureIndex = d_bindless.addTexture(d_depthTarget.view);
        d_aoTextureIndex = d_bindless.addTexture(d_aoTarget.view);
        d_aoStorageIndex = d_bindless.addStorageImage(d_aoTarget.view);
    }
    else
    {
        d_bindless.updateTexture(d_hdrTextureIndex, d_hdrTarget.view, VK_IMAGE_LAYOUT_GENERAL);
        d_bindless.updateStorageImage(d_hdrStorageIndex, d_hdrTarget.view);
        d_bindless.updateTexture(d_indirectDiffuseIndex, d_indirectDiffuse.view);
        d_bindless.updateTexture(d_indirectSpecularIndex, d_indirectSpecular.view);
        d_bindless.updateTexture(d_indirectReflectanceIndex, d_indirectReflectance.view);
        d_bindless.updateTexture(d_depthTextureIndex, d_depthTarget.view);
        d_bindless.updateTexture(d_aoTextureIndex, d_aoTarget.view);
        d_bindless.updateStorageImage(d_aoStorageIndex, d_aoTarget.view);
    }
    for (uint32_t mip = 0; mip != kBloomMips; ++mip)
    {
        if (firstTime)
        {
            d_bloomTextures[mip] =
                d_bindless.addTexture(d_bloomViews[mip], VK_IMAGE_LAYOUT_GENERAL);
            d_bloomStorage[mip] = d_bindless.addStorageImage(d_bloomViews[mip]);
            continue;
        }
        d_bindless.updateTexture(d_bloomTextures[mip], d_bloomViews[mip], VK_IMAGE_LAYOUT_GENERAL);
        d_bindless.updateStorageImage(d_bloomStorage[mip], d_bloomViews[mip]);
    }
    createWaterTargets(extent);
}

// The water's screen-sized images: its reflection (half resolution), the clouds for that
// reflection (half of that again, like the main clouds) and the copy of the scene it refracts.
void Renderer::createWaterTargets(VkExtent2D extent)
{
    VkExtent2D const half{std::max(1u, extent.width / 2), std::max(1u, extent.height / 2)};
    d_waterReflection = createReflectionTargets(half, kWaterReflectionMips);
    d_reflectionClouds = d_context.createImage(
        {std::max(1u, half.width / 2), std::max(1u, half.height / 2)},
        kHdrFormat,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    d_sceneCopy = d_context.createImage(
        extent,
        kHdrFormat,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    if (d_sceneCopyTexture == kInvalidIndex)
    {
        d_waterReflectionTexture = d_bindless.addTexture(d_waterReflection.color.view);
        d_waterReflectionDepthTexture = d_bindless.addTexture(d_waterReflection.depth.view);
        d_reflectionCloudTexture =
            d_bindless.addTexture(d_reflectionClouds.view, VK_IMAGE_LAYOUT_GENERAL);
        d_reflectionCloudStorage = d_bindless.addStorageImage(d_reflectionClouds.view);
        d_sceneCopyTexture = d_bindless.addTexture(d_sceneCopy.view);
        return;
    }
    d_bindless.updateTexture(d_waterReflectionTexture, d_waterReflection.color.view);
    d_bindless.updateTexture(d_waterReflectionDepthTexture, d_waterReflection.depth.view);
    d_bindless.updateTexture(
        d_reflectionCloudTexture, d_reflectionClouds.view, VK_IMAGE_LAYOUT_GENERAL);
    d_bindless.updateStorageImage(d_reflectionCloudStorage, d_reflectionClouds.view);
    d_bindless.updateTexture(d_sceneCopyTexture, d_sceneCopy.view);
}

void Renderer::destroyRenderTargets()
{
    d_context.destroyImage(d_hdrTarget);
    d_context.destroyImage(d_indirectDiffuse);
    d_context.destroyImage(d_indirectSpecular);
    d_context.destroyImage(d_indirectReflectance);
    d_context.destroyImage(d_depthTarget);
    d_context.destroyImage(d_aoTarget);
    d_context.destroyImage(d_cloudTarget);
    for (VkImageView view : d_bloomViews)
        vkDestroyImageView(d_context.device(), view, nullptr);
    d_bloomViews = {};
    d_context.destroyImage(d_bloom);
    destroyReflectionTargets(d_waterReflection);
    d_context.destroyImage(d_reflectionClouds);
    d_context.destroyImage(d_sceneCopy);
}

MeshId Renderer::uploadMesh(MeshData const &data)
{
    GpuMesh mesh;
    mesh.skinned = data.skinned();

    // Bounding sphere around the vertex positions (centered on their bounding box).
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
    mesh.boundsRadius = glm::length(hi - lo) * 0.5f;

    // GPU-only memory through a staging copy: the fastest to read on every GPU.
    size_t const vertexBytes = mesh.skinned ? data.skinnedVertices.size() * sizeof(SkinnedVertex)
                                            : data.vertices.size() * sizeof(Vertex);
    void const *vertexData = mesh.skinned ? static_cast<void const *>(data.skinnedVertices.data())
                                          : static_cast<void const *>(data.vertices.data());
    mesh.vertices =
        d_context.createBufferWithData(vertexData, vertexBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    mesh.indices = d_context.createBufferWithData(
        data.indices.data(),
        data.indices.size() * sizeof(uint32_t),
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    mesh.indexCount = static_cast<uint32_t>(data.indices.size());

    d_meshes.push_back(mesh);
    return static_cast<MeshId>(d_meshes.size() - 1);
}

uint32_t Renderer::uploadTexture(ImageData const &image)
{
    Image texture = d_context.createMipmappedTexture(
        {image.width, image.height}, VK_FORMAT_R8G8B8A8_SRGB, image.rgba.data());
    uint32_t const index = d_bindless.addTexture(texture.view);
    d_textures.push_back(texture);
    return index;
}

void Renderer::setGrassField(GrassField const &field)
{
    d_context.waitIdle();
    d_context.destroyBuffer(d_grassHeights);
    d_grassHeights = d_context.createBufferWithData(
        field.heights.data(),
        field.heights.size() * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    d_grassTerrain = {
        field.origin.x, field.origin.y, field.spacing, static_cast<float>(field.samples)};
    d_grassBareArea = {
        field.bareCenter.x, field.bareCenter.y, field.bareHalfSize.x, field.bareHalfSize.y};
}

std::expected<Renderer::Pipelines, std::string> Renderer::buildPipelines(VkFormat swapchainFormat)
{
    ZoneScoped;
    static constexpr char const *kStages[] = {"vertexMain", "fragmentMain"};
    static constexpr char const *kStagesWithShadow[] = {
        "vertexMain", "fragmentMain", "shadowVertexMain"};
    static constexpr char const *kCompute[] = {"computeMain"};

    static constexpr char const *kGrassStages[] = {"vertexMain", "fragmentMain", "cullMain"};
    static constexpr char const *kBloomStages[] = {"downsampleMain", "upsampleMain"};
    static constexpr char const *kAoStages[] = {"ssaoMain", "bitmaskMain"};

    // All modules compile in parallel.
    static constexpr char const *kLutStages[] = {"transmittanceMain", "skyViewMain"};
    static constexpr char const *kCloudStages[] = {"computeMain", "shadowMain", "environmentMain"};
    static constexpr char const *kEnvironmentStages[] = {
        "captureMain", "prefilterMain", "irradianceMain", "brdfLutMain"};
    static constexpr char const *kWaterStages[] = {
        "vertexMain", "fragmentMain", "underwaterVertex", "underwaterFragment"};
    static constexpr char const *kWaveStages[] = {
        "initialMain", "spectrumMain", "fftMain", "assembleMain", "rippleMain"};
    std::array<ShaderRequest, 14> const requests{{
        {"sky_luts", kLutStages},
        {"clouds", kCloudStages},
        {"sky", kStages},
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

    Pipelines fresh;
    VkDevice const device = d_context.device();
    VkPipelineLayout const layout = d_bindless.pipelineLayout();

    GraphicsPipelineDesc desc{};
    desc.vertex = &(*sky)[0];
    desc.fragment = &(*sky)[1];
    desc.colorFormat = kHdrFormat;
    desc.colorAttachments = 4; // see SceneOutput in shaders/lighting.slang
    desc.depthFormat = kDepthFormat;
    fresh.sky = createGraphicsPipeline(device, layout, desc);

    desc.depthTest = true;
    desc.depthWrite = true;
    for (auto const &[shaders, solid, wireframe] :
         {std::tuple{&*mesh, &fresh.mesh, &fresh.meshWireframe},
          std::tuple{&*skinned, &fresh.skinned, &fresh.skinnedWireframe}})
    {
        desc.vertex = &(*shaders)[0];
        desc.fragment = &(*shaders)[1];
        desc.polygonMode = VK_POLYGON_MODE_FILL;
        *solid = createGraphicsPipeline(device, layout, desc);
        desc.polygonMode = VK_POLYGON_MODE_LINE;
        *wireframe = createGraphicsPipeline(device, layout, desc);
    }

    desc.vertex = &(*grass)[0];
    desc.fragment = &(*grass)[1];
    desc.polygonMode = VK_POLYGON_MODE_FILL;
    fresh.grass = createGraphicsPipeline(device, layout, desc);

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
    fresh.shadowMesh = createGraphicsPipeline(device, layout, shadowDesc);
    shadowDesc.vertex = &(*skinned)[2];
    fresh.shadowSkinned = createGraphicsPipeline(device, layout, shadowDesc);

    fresh.grassCulling = createComputePipeline(device, layout, (*grass)[2], "cullMain");
    fresh.transmittanceLut = createComputePipeline(device, layout, (*luts)[0], "transmittanceMain");
    fresh.skyViewLut = createComputePipeline(device, layout, (*luts)[1], "skyViewMain");
    fresh.clouds = createComputePipeline(device, layout, (*clouds)[0], "computeMain");
    fresh.cloudShadow = createComputePipeline(device, layout, (*clouds)[1], "shadowMain");
    fresh.cloudEnvironment = createComputePipeline(device, layout, (*clouds)[2], "environmentMain");
    fresh.ambientOcclusion = createComputePipeline(device, layout, (*ao)[0], "ssaoMain");
    fresh.ambientOcclusionBitmask = createComputePipeline(device, layout, (*ao)[1], "bitmaskMain");
    fresh.exposure = createComputePipeline(device, layout, (*exposure)[0], "computeMain");
    fresh.bloomDownsample = createComputePipeline(device, layout, (*bloom)[0], "downsampleMain");
    fresh.bloomUpsample = createComputePipeline(device, layout, (*bloom)[1], "upsampleMain");
    fresh.environmentCapture =
        createComputePipeline(device, layout, (*environment)[0], "captureMain");
    fresh.environmentPrefilter =
        createComputePipeline(device, layout, (*environment)[1], "prefilterMain");
    fresh.skyIrradiance =
        createComputePipeline(device, layout, (*environment)[2], "irradianceMain");
    fresh.brdfLut = createComputePipeline(device, layout, (*environment)[3], "brdfLutMain");
    fresh.indirect = createComputePipeline(device, layout, (*indirect)[0], "computeMain");
    fresh.waves.initial = createComputePipeline(device, layout, (*waves)[0], "initialMain");
    fresh.waves.spectrum = createComputePipeline(device, layout, (*waves)[1], "spectrumMain");
    fresh.waves.fft = createComputePipeline(device, layout, (*waves)[2], "fftMain");
    fresh.waves.assemble = createComputePipeline(device, layout, (*waves)[3], "assembleMain");
    fresh.waves.ripples = createComputePipeline(device, layout, (*waves)[4], "rippleMain");

    // Water: drawn over the finished scene, which it samples (no depth attachment: it tests
    // against the scene's depth itself).
    GraphicsPipelineDesc waterDesc{};
    waterDesc.vertex = &(*water)[0];
    waterDesc.fragment = &(*water)[1];
    waterDesc.colorFormat = kHdrFormat;
    fresh.water = createGraphicsPipeline(device, layout, waterDesc);
    waterDesc.vertex = &(*water)[2];
    waterDesc.fragment = &(*water)[3];
    waterDesc.vertexEntry = "underwaterVertex";
    waterDesc.fragmentEntry = "underwaterFragment";
    fresh.underwater = createGraphicsPipeline(device, layout, waterDesc);

    GraphicsPipelineDesc presentDesc{};
    presentDesc.vertex = &(*present)[0];
    presentDesc.fragment = &(*present)[1];
    presentDesc.colorFormat = swapchainFormat;
    fresh.present = createGraphicsPipeline(device, layout, presentDesc);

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
    for (VkPipeline pipeline :
         {pipelines.sky,
          pipelines.mesh,
          pipelines.meshWireframe,
          pipelines.skinned,
          pipelines.skinnedWireframe,
          pipelines.grass,
          pipelines.grassCulling,
          pipelines.shadowMesh,
          pipelines.shadowSkinned,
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

    auto clock = std::chrono::steady_clock::now();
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

        readPassTimings(slot);
    }
    readExposure(frame, settings);

    d_cpuTimings[0].milliseconds = lap(clock);

    uint32_t imageIndex = 0;
    VkResult const acquire = vkAcquireNextImageKHR(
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

    d_cpuTimings[1].milliseconds = lap(clock);
    updateSceneData(frame, input);

    VK_CHECK(vkResetCommandPool(d_context.device(), frame.commandPool, 0));
    VkCommandBuffer const cmd = frame.commandBuffer;
    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));
    d_timestampBase = slot * kTimestampsPerFrame;
    vkCmdResetQueryPool(cmd, d_timestampPool, d_timestampBase, kTimestampsPerFrame);
    vkCmdWriteTimestamp2(
        cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, d_timestampPool, d_timestampBase);
    d_bindless.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
    d_bindless.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

    recordSky(cmd, frame, settings);
    markPassEnd(cmd, Pass::Sky);
    bool const retro = retroFrame(settings);
    if (settings.shadows and not retro)
        recordShadowPass(cmd, frame, input);
    markPassEnd(cmd, Pass::Shadows);
    bool const drawGrass = settings.grass and d_grassHeights.buffer;
    if (drawGrass)
        recordGrassCulling(cmd, frame, settings);
    markPassEnd(cmd, Pass::GrassCulling);
    if (d_mirrorVisible)
    {
        Frame mirrored = frame;
        mirrored.sceneData = frame.mirrorScene;
        recordReflection(cmd, mirrored, input, d_mirror, d_mirrorExtent, d_mirrorViewProj, false);
    }
    if (d_waterReflectionVisible)
    {
        Frame mirrored = frame;
        mirrored.sceneData = frame.waterScene;
        recordReflection(
            cmd,
            mirrored,
            input,
            d_waterReflection,
            d_waterReflection.color.extent,
            d_waterViewProj,
            drawGrass);
    }
    markPassEnd(cmd, Pass::Reflections);
    recordScenePass(cmd, frame, input); // marks Scene and Grass itself
    if (aoEnabled(settings))
        recordAmbientOcclusion(cmd, frame, settings);
    markPassEnd(cmd, Pass::AmbientOcclusion);
    recordIndirect(cmd, settings);
    markPassEnd(cmd, Pass::IndirectLight);
    if (d_hasLake and settings.water)
        recordWater(cmd, frame);
    markPassEnd(cmd, Pass::Water);
    if (not retro) // retro light is display-ready already
        recordExposure(cmd, frame, input);
    if (settings.bloom and not retro)
        recordBloom(cmd);
    markPassEnd(cmd, Pass::Bloom);
    recordPresentPass(cmd, input, imageIndex);
    if (input.capturePath)
        recordCapture(cmd, imageIndex);
    markPassEnd(cmd, Pass::Present);
    VK_CHECK(vkEndCommandBuffer(cmd));

    d_cpuTimings[2].milliseconds = lap(clock);
    submitAndPresent(cmd, frame, imageIndex, input);
    if (acquire == VK_SUBOPTIMAL_KHR)
        recreateSwapchain(input.windowExtent, settings.vsync);

    if (input.capturePath)
    {
        d_context.waitIdle();
        writePng(*input.capturePath, d_swapchain->extent(), d_swapchain->format());
    }
}

void Renderer::updateSceneData(Frame &frame, FrameInput const &input)
{
    RenderSettings const &settings = *input.settings;
    glm::mat4 const viewProj = input.projection * input.view;

    SceneData scene{};
    scene.viewProj = viewProj;
    scene.invViewProj = glm::inverse(viewProj);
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
    scene.skyLighting = (settings.skyIrradiance ? 1 : 0) | (settings.skyReflections ? 2 : 0) | 4 |
        (settings.eonDiffuse ? 8 : 0) | (bounceEnabled(settings) ? 32 : 0);
    scene.debugView = static_cast<int>(settings.debugView);

    Cascades const cascades = computeCascades(
        input.view,
        input.projection,
        settings.sunDirection(),
        settings.shadowDistance,
        static_cast<float>(kShadowResolution));
    for (size_t idx = 0; idx != kCascadeCount; ++idx)
        scene.shadowViewProj[idx] = cascades.viewProj[idx];
    d_viewProj = viewProj;
    d_cascadeViewProj = cascades.viewProj;
    scene.cascadeSplits = cascades.splits;
    scene.cascadeTexels = cascades.texels;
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
    d_mirrorVisible = d_mirrorMesh != kInvalidIndex and distance > 0.001f and
        sphereVisible(frustumPlanes(viewProj), 4, d_mirrorCenter, glm::length(d_mirrorHalfSize));
    scene.mirrorTexture = d_mirrorVisible ? d_mirrorTexture : kInvalidIndex;
    if (d_mirrorVisible)
        d_mirrorExtent =
            mirrorRenderSize(viewProj, d_swapchain->extent(), d_mirrorCenter, d_mirrorHalfSize);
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

    size_t const jointCount = std::min<size_t>(input.joints.size(), kMaxJoints);
    if (jointCount == 0)
        return;
    std::memcpy(frame.joints.mapped, input.joints.data(), jointCount * sizeof(glm::mat4));
    d_context.flush(frame.joints);
}

// The lake's part of the frame constants, its visibility and its reflection camera.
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

    d_waves.update(settings, input.time, glm::vec3(input.player), input.waterBodies, d_lake.level);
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

    // The debug views other than normals show the scene's own data: no water.
    bool const view = settings.debugView == DebugView::Lit or
        settings.debugView == DebugView::Normals or retroFrame(settings); // retro: no debug views
    glm::vec3 const center{d_lake.center.x, d_lake.level, d_lake.center.y};
    d_waterVisible =
        view and sphereVisible(frustumPlanes(d_viewProj), 4, center, d_lake.halfSize * 1.42f);
    glm::vec2 const fromCenter =
        glm::abs(glm::vec2(input.cameraPosition.x, input.cameraPosition.z) - d_lake.center);
    d_cameraUnderwater = view and input.cameraPosition.y < d_lake.level and
        fromCenter.x < d_lake.halfSize and fromCenter.y < d_lake.halfSize;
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

void Renderer::recordShadowPass(VkCommandBuffer cmd, Frame const &frame, FrameInput const &input)
{
    ZoneScoped;
    d_shadowDraws = 0;
    imageBarrier(
        cmd,
        d_shadowMap.image,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, // previous frame's shadow lookups
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

    for (uint32_t cascade = 0; cascade != kCascadeCount; ++cascade)
    {
        VkRenderingAttachmentInfo const depth =
            depthAttachment(d_shadowLayerViews[cascade], VK_ATTACHMENT_STORE_OP_STORE, 1.0f);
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
            d_pipelines.shadowMesh,
            d_pipelines.shadowSkinned,
            d_cascadeViewProj[cascade],
            cascade);
        vkCmdEndRendering(cmd);
    }

    imageBarrier(
        cmd,
        d_shadowMap.image,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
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
    for (Image const *image :
         {&targets.color, &targets.discard[0], &targets.discard[1], &targets.discard[2]})
        imageBarrier(
            cmd,
            image->image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    constexpr VkPipelineStageFlags2 kDepthStages =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    imageBarrier(
        cmd,
        targets.depth.image,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        kDepthStages | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, // and last frame's water
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        kDepthStages,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = targets.colorTarget;
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    bool const blurred = targets.color.mipLevels > 1; // the water's: its depth is read too
    VkRenderingAttachmentInfo const depth = depthAttachment(
        targets.depth.view,
        blurred ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
        0.0f);
    VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent};
    rendering.layerCount = 1;
    std::array<VkRenderingAttachmentInfo, 4> colors{color, color, color, color};
    for (size_t idx = 1; idx != colors.size(); ++idx)
    {
        colors[idx].imageView = targets.discard[idx - 1].view;
        colors[idx].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }
    rendering.colorAttachmentCount = static_cast<uint32_t>(colors.size());
    rendering.pColorAttachments = colors.data();
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(cmd, &rendering);
    setViewport(cmd, extent);
    SkyPush const sky{frame.sceneData.address};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.sky);
    vkCmdPushConstants(cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(sky), &sky);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    recordDraws(
        cmd, frame, input, d_pipelines.mesh, d_pipelines.skinned, viewProj, kCascadeCount + 1);
    // The blades the main camera kept: the reflection mostly shows the same shore, further away
    // than the nearest, densest ring (half the cost of the reflection).
    if (grass and frame.grassCommands.buffer)
        recordGrass(cmd, frame, *input.settings, 1);
    vkCmdEndRendering(cmd);
    if (blurred)
    {
        generateMips(cmd, targets.color);
        imageBarrier(
            cmd,
            targets.depth.image,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            kDepthStages,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        return;
    }
    imageBarrier(
        cmd,
        targets.color.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void Renderer::recordScenePass(VkCommandBuffer cmd, Frame const &frame, FrameInput const &input)
{
    ZoneScoped;
    RenderSettings const &settings = *input.settings;
    VkExtent2D const extent = d_swapchain->extent();

    for (VkImage image :
         {d_hdrTarget.image,
          d_indirectDiffuse.image,
          d_indirectSpecular.image,
          d_indirectReflectance.image})
        imageBarrier(
            cmd,
            image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    imageBarrier(
        cmd,
        d_depthTarget.image,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

    // The sky covers every pixel, so nothing needs clearing. Reserve the other attachments for
    // indirect light and reflectance (SceneOutput in shaders/lighting.slang).
    std::array<VkRenderingAttachmentInfo, 4> colors{};
    std::array<VkImageView, 4> const views{
        d_hdrTarget.view,
        d_indirectDiffuse.view,
        d_indirectSpecular.view,
        d_indirectReflectance.view};
    for (size_t idx = 0; idx != colors.size(); ++idx)
    {
        colors[idx].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colors[idx].imageView = views[idx];
        colors[idx].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colors[idx].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colors[idx].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    // Reverse-Z: 0 is infinitely far away. Depth is kept for ambient occlusion.
    VkRenderingAttachmentInfo const depth =
        depthAttachment(d_depthTarget.view, VK_ATTACHMENT_STORE_OP_STORE, 0.0f);

    VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = static_cast<uint32_t>(colors.size());
    rendering.pColorAttachments = colors.data();
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(cmd, &rendering);
    setViewport(cmd, extent);

    SkyPush const skyPush{frame.sceneData.address};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.sky);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(skyPush), &skyPush);
    vkCmdDraw(cmd, 3, 1, 0, 0); // fullscreen triangle

    d_sceneDraws = recordDraws(
        cmd,
        frame,
        input,
        settings.wireframe ? d_pipelines.meshWireframe : d_pipelines.mesh,
        settings.wireframe ? d_pipelines.skinnedWireframe : d_pipelines.skinned,
        d_viewProj,
        kCascadeCount);
    markPassEnd(cmd, Pass::Scene);
    if (settings.grass and frame.grassCommands.buffer)
        recordGrass(cmd, frame, settings);
    markPassEnd(cmd, Pass::Grass);

    vkCmdEndRendering(cmd);

    // The HDR scene is read and written by the indirect light pass, then read by bloom and present.
    imageBarrier(
        cmd,
        d_hdrTarget.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    for (VkImage image :
         {d_indirectDiffuse.image, d_indirectSpecular.image, d_indirectReflectance.image})
        imageBarrier(
            cmd,
            image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    imageBarrier(
        cmd,
        d_depthTarget.image,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

uint32_t Renderer::recordDraws(
    VkCommandBuffer cmd,
    Frame const &frame,
    FrameInput const &input,
    VkPipeline staticPipeline,
    VkPipeline skinnedPipeline,
    glm::mat4 const &viewProj,
    uint32_t cascade)
{
    // Skip what can't be seen. Shadow cascades test all six sides (their near plane reaches
    // towards the sun, so casters outside the view still count); the camera has no far plane.
    bool const shadowPass = cascade < kCascadeCount;
    std::array<glm::vec4, 6> const planes = frustumPlanes(viewProj);
    uint32_t drawn = 0;

    // Each draw: pick the pipeline, push the GPU pointers + model matrix, draw indexed.
    VkPipeline bound = VK_NULL_HANDLE;
    for (DrawItem const &draw : input.draws)
    {
        bool const mirrorPass = cascade == kCascadeCount + 1;
        if ((mirrorPass and draw.mesh == d_mirrorMesh) or (draw.reflectionOnly and not mirrorPass))
            continue;
        GpuMesh const &mesh = d_meshes[draw.mesh];
        glm::vec3 const center = glm::vec3(draw.model * glm::vec4(mesh.boundsCenter, 1.0f));
        float const scale = std::max(
            {glm::length(glm::vec3(draw.model[0])),
             glm::length(glm::vec3(draw.model[1])),
             glm::length(glm::vec3(draw.model[2]))});
        // Animated meshes move outside their bind-pose bounds: be generous.
        float const radius = mesh.boundsRadius * scale * (mesh.skinned ? 1.5f : 1.0f);
        if (not sphereVisible(planes, shadowPass ? 6 : 4, center, radius))
            continue;
        ++drawn;
        VkPipeline const pipeline = mesh.skinned ? skinnedPipeline : staticPipeline;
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
                draw.model,
                cascade,
                d_materialSamplerIndex};
            vkCmdPushConstants(
                cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        }
        else
        {
            MeshPush const push{
                frame.sceneData.address, mesh.vertices.address, draw.model, cascade};
            vkCmdPushConstants(
                cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        }
        vkCmdBindIndexBuffer(cmd, mesh.indices.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
    }
    return drawn;
}

void Renderer::recordGrassCulling(VkCommandBuffer cmd, Frame &frame, RenderSettings const &settings)
{
    ZoneScoped;
    std::array<GrassRingLayout, kGrassRings.size()> layouts{};
    uint32_t capacity = 0;
    for (size_t idx = 0; idx != kGrassRings.size(); ++idx)
    {
        layouts[idx] = grassRingLayout(kGrassRings[idx], settings.grassDensity);
        capacity += layouts[idx].cells * layouts[idx].cells;
    }

    // Room for every cell of every ring (only when density grows, e.g. from the dev panel).
    if (capacity > d_grassCapacity)
    {
        d_context.waitIdle();
        for (Frame &each : d_frames)
        {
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

    // Reset the draws: blade shape per ring, no blades yet.
    std::array<VkDrawIndirectCommand, kGrassRings.size()> commands{};
    for (size_t idx = 0; idx != kGrassRings.size(); ++idx)
        commands[idx] = {6 * layouts[idx].segments - 3, 0, 0, 0}; // quads per segment + tip
    vkCmdUpdateBuffer(cmd, frame.grassCommands.buffer, 0, sizeof(commands), commands.data());
    // Culling only updates instance counts; indirect draws read the fields set by the reset too.
    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.grassCulling);
    VkDeviceSize offset = 0;
    for (size_t idx = 0; idx != kGrassRings.size(); ++idx)
    {
        GrassRing const &ring = kGrassRings[idx];
        GrassRingLayout const &layout = layouts[idx];
        uint32_t const cellCount = layout.cells * layout.cells;
        GrassPush const push{
            frame.sceneData.address,
            d_grassHeights.address,
            frame.grassBlades.address + offset * kBladeSize,
            frame.grassCommands.address + idx * sizeof(VkDrawIndirectCommand),
            d_grassTerrain,
            {ring.inner, ring.outer, layout.cellSize, static_cast<float>(layout.cells)},
            {layout.width, settings.grassHeight, ring.segments, settings.windStrength},
            d_grassBareArea,
            {settings.flowerDensity, 0.0f, 0.0f, 0.0f}};
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (cellCount + 63) / 64, 1, 1);
        offset += cellCount;
    }

    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void Renderer::recordGrass(
    VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings, size_t firstRing)
{
    ZoneScoped;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.grass);

    // Only the blades the culling pass kept: the GPU wrote how many into each draw command.
    VkDeviceSize offset = 0;
    for (size_t idx = 0; idx != kGrassRings.size(); ++idx)
    {
        GrassRing const &ring = kGrassRings[idx];
        GrassRingLayout const layout = grassRingLayout(ring, settings.grassDensity);
        VkDeviceSize const ringOffset = offset;
        offset += VkDeviceSize{layout.cells} * layout.cells;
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
            {settings.flowerDensity, 0.0f, 0.0f, 0.0f}};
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
    imageBarrier(
        cmd,
        d_aoTarget.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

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
        bounceEnabled(settings) ? 1 : 0};
    vkCmdBindPipeline(
        cmd,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        bitmask ? d_pipelines.ambientOcclusionBitmask : d_pipelines.ambientOcclusion);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);

    imageBarrier(
        cmd,
        d_aoTarget.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

// Adds the sky light onto the HDR scene, occluded by the AO; see shaders/indirect.slang.
void Renderer::recordIndirect(VkCommandBuffer cmd, RenderSettings const &settings)
{
    ZoneScoped;
    VkExtent2D const extent = d_hdrTarget.extent;
    bool const ao = aoEnabled(settings);
    IndirectPush const push{
        d_hdrStorageIndex,
        d_indirectDiffuseIndex,
        d_indirectSpecularIndex,
        d_indirectReflectanceIndex,
        d_aoTextureIndex,
        d_depthTextureIndex,
        extent.width,
        extent.height,
        ao ? 1 : 0,
        bounceEnabled(settings) ? settings.bounceLight : 0.0f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.indirect);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
    computeBarrier(
        cmd,
        d_hdrTarget.image,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
}

// The lake: this frame's waves, then the water surface over a copy of the finished scene (it
// refracts what lies below, so it can't render into the image it reads).
void Renderer::recordWater(VkCommandBuffer cmd, Frame const &frame)
{
    ZoneScoped;
    d_waves.record(cmd, d_pipelines.waves);
    if (not d_waterVisible and not d_cameraUnderwater)
        return;

    VkExtent2D const extent = d_hdrTarget.extent;
    imageBarrier(
        cmd,
        d_hdrTarget.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT);
    imageBarrier(
        cmd,
        d_sceneCopy.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, // last frame's water
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {extent.width, extent.height, 1};
    vkCmdCopyImage(
        cmd,
        d_hdrTarget.image,
        VK_IMAGE_LAYOUT_GENERAL,
        d_sceneCopy.image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1,
        &region);
    imageBarrier(
        cmd,
        d_sceneCopy.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    imageBarrier(
        cmd,
        d_hdrTarget.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = d_hdrTarget.view;
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;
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
        d_depthTextureIndex};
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

    // Back to how bloom and the present pass read it.
    imageBarrier(
        cmd,
        d_hdrTarget.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void Renderer::markPassEnd(VkCommandBuffer cmd, Pass pass)
{
    vkCmdWriteTimestamp2(
        cmd,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        d_timestampPool,
        d_timestampBase + static_cast<uint32_t>(pass) + 1);
}

void Renderer::readPassTimings(uint32_t slot)
{
    std::array<uint64_t, kTimestampsPerFrame> timestamps{};
    if (vkGetQueryPoolResults(
            d_context.device(),
            d_timestampPool,
            slot * kTimestampsPerFrame,
            kTimestampsPerFrame,
            sizeof(timestamps),
            timestamps.data(),
            sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return;
    float const toMs = d_context.properties().limits.timestampPeriod / 1e6f;
    for (size_t idx = 0; idx != kPassCount; ++idx)
        d_passTimings[idx].milliseconds =
            static_cast<float>(timestamps[idx + 1] - timestamps[idx]) * toMs;
    d_gpuFrameMs = static_cast<float>(timestamps[kPassCount] - timestamps[0]) * toMs;
}

void Renderer::recordSky(VkCommandBuffer cmd, Frame const &frame, RenderSettings const &settings)
{
    ZoneScoped;
    for (VkImage image :
         {d_transmittanceLut.image,
          d_skyViewLut.image,
          d_cloudTarget.image,
          d_cloudShadow.image,
          d_cloudEnvironment.image})
        imageBarrier(
            cmd,
            image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    auto const lut = [&](VkPipeline pipeline, uint32_t target, VkExtent2D size)
    {
        LutPush const push{frame.sceneData.address, target, size.width, size.height};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (size.width + 7) / 8, (size.height + 7) / 8, 1);
    };
    VkPipelineStageFlags2 const readers =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

    // Transmittance first: the sky view, the clouds and the scene's sunlight all read it.
    lut(d_pipelines.transmittanceLut, d_transmittanceStorage, kTransmittanceSize);
    computeBarrier(cmd, d_transmittanceLut.image, readers);
    lut(d_pipelines.skyViewLut, d_skyViewStorage, kSkyViewSize);
    computeBarrier(cmd, d_skyViewLut.image, readers);

    // The clouds themselves, and the shadow they cast on the ground.
    auto const clouds = [&](VkPipeline pipeline, uint32_t target, VkExtent2D size)
    {
        CloudPush const push{
            frame.sceneData.address,
            target,
            d_cloudNoiseIndex,
            d_repeatSamplerIndex,
            size.width,
            size.height,
            0,
            {settings.cloudCoverage,
             settings.cloudAltitude,
             settings.cloudThickness,
             settings.cloudDensity},
            {settings.cloudSpeed, 0.0f, 0.0f, 0.0f}};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (size.width + 7) / 8, (size.height + 7) / 8, 1);
    };
    clouds(d_pipelines.clouds, d_cloudStorage, d_cloudTarget.extent);
    computeBarrier(cmd, d_cloudTarget.image, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
    clouds(d_pipelines.cloudShadow, d_cloudShadowStorage, kCloudShadowSize);
    computeBarrier(cmd, d_cloudShadow.image, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
    clouds(d_pipelines.cloudEnvironment, d_cloudEnvironmentStorage, kCloudEnvironmentSize);
    computeBarrier(cmd, d_cloudEnvironment.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    if (d_waterReflectionVisible) // the clouds once more, as the water reflection's camera sees
                                  // them
    {
        imageBarrier(
            cmd,
            d_reflectionClouds.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        CloudPush push{
            frame.waterScene.address,
            d_reflectionCloudStorage,
            d_cloudNoiseIndex,
            d_repeatSamplerIndex,
            d_reflectionClouds.extent.width,
            d_reflectionClouds.extent.height,
            0,
            {settings.cloudCoverage,
             settings.cloudAltitude,
             settings.cloudThickness,
             settings.cloudDensity},
            {settings.cloudSpeed, 0.0f, 0.0f, 0.0f}};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d_pipelines.clouds);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (push.width + 7) / 8, (push.height + 7) / 8, 1);
        computeBarrier(cmd, d_reflectionClouds.image, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
    }
    recordEnvironment(cmd, frame); // needs the sky view and the clouds
}

// Image-based lighting from this frame's sky; see shaders/environment.slang.
void Renderer::recordEnvironment(VkCommandBuffer cmd, Frame const &frame)
{
    auto const dispatch = [&](VkPipeline pipeline, EnvironmentPush const &push, uint32_t groups)
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(
            cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, groups, groups, 1);
    };
    auto const groupsFor = [](uint32_t size) { return (size + 7) / 8; };
    VkPipelineStageFlags2 const readers =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

    if (d_brdfLutStale)
    {
        imageBarrier(
            cmd,
            d_brdfLut.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        dispatch(
            d_pipelines.brdfLut,
            {0, 0, d_brdfLutStorage, 0, kBrdfLutSize, 0.0f},
            groupsFor(kBrdfLutSize));
        computeBarrier(cmd, d_brdfLut.image, readers);
        d_brdfLutStale = false;
    }

    for (VkImage image : {d_environment.image, d_skyIrradiance.image})
        imageBarrier(
            cmd,
            image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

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
    computeBarrier(cmd, d_environment.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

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
    computeBarrier(cmd, d_environment.image, readers);
    computeBarrier(cmd, d_skyIrradiance.image, readers);
}

// Meters the finished HDR scene and eases the exposure towards it (shaders/exposure.slang), then
// copies the result back for the CPU, which pre-exposes a later frame's lights with it.
void Renderer::recordExposure(VkCommandBuffer cmd, Frame const &frame, FrameInput const &input)
{
    ZoneScoped;
    RenderSettings const &settings = *input.settings;
    float const deltaTime = std::clamp(input.time - d_lastTime, 0.0f, 0.25f);
    d_lastTime = input.time;

    // The previous frame's present pass and copy read the state this pass rewrites.
    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    ExposurePush const push{
        d_exposure.address,
        d_hdrTextureIndex,
        d_depthTextureIndex,
        d_hdrTarget.extent.width,
        d_hdrTarget.extent.height,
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
    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);

    VkBufferCopy const region{.size = sizeof(ExposureState)};
    vkCmdCopyBuffer(cmd, d_exposure.buffer, frame.exposure.buffer, 1, &region);
    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_HOST_READ_BIT);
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

void Renderer::recordBloom(VkCommandBuffer cmd)
{
    ZoneScoped;
    imageBarrier(
        cmd,
        d_bloom.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, // previous frame's present pass
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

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
        computeBarrier(cmd, d_bloom.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    };

    // Down: each mip is a filtered, half-size copy of the one above (the first from the scene).
    for (uint32_t mip = 0; mip != kBloomMips; ++mip)
        dispatch(
            d_pipelines.bloomDownsample,
            mip == 0 ? d_hdrTextureIndex : d_bloomTextures[mip - 1],
            mip,
            mip == 0 ? 0 : 1);
    // Up: add each smaller, blurrier mip onto the next larger one; mip 0 ends up with all of them.
    for (uint32_t mip = kBloomMips - 1; mip-- != 0;)
        dispatch(d_pipelines.bloomUpsample, d_bloomTextures[mip + 1], mip, 2);

    computeBarrier(cmd, d_bloom.image, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
}

void Renderer::recordPresentPass(VkCommandBuffer cmd, FrameInput const &input, uint32_t imageIndex)
{
    ZoneScoped;
    RenderSettings const &settings = *input.settings;
    VkExtent2D const extent = d_swapchain->extent();

    imageBarrier(
        cmd,
        d_swapchain->image(imageIndex),
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = d_swapchain->view(imageIndex);
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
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
    int aoMode = 0;
    if (settings.ambientOcclusion and settings.debugView == DebugView::AmbientOcclusion)
        aoMode = 2;
    if (settings.ambientOcclusion and settings.debugView == DebugView::BounceLight)
        aoMode = 3;
    PresentPush const push{
        d_exposure.address,
        d_hdrTextureIndex,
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
        (retroFrame(settings) ? 1 : 0) | (settings.retroDithering ? 2 : 0)};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipelines.present);
    vkCmdPushConstants(
        cmd, d_bindless.pipelineLayout(), VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);

    if (input.overlay)
        input.overlay(cmd);
    vkCmdEndRendering(cmd);

    if (input.capturePath)
        return; // recordCapture moves the image to the present layout
    imageBarrier(
        cmd,
        d_swapchain->image(imageIndex),
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_NONE,
        VK_ACCESS_2_NONE);
}

void Renderer::recordCapture(VkCommandBuffer cmd, uint32_t imageIndex)
{
    VkExtent2D const extent = d_swapchain->extent();
    VkImage const image = d_swapchain->image(imageIndex);
    VkDeviceSize const size = VkDeviceSize{extent.width} * extent.height * 4;
    if (d_captureBuffer.size != size)
    {
        d_context.destroyBuffer(d_captureBuffer);
        d_captureBuffer =
            d_context.createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Readback);
    }
    imageBarrier(
        cmd,
        image,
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
        cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d_captureBuffer.buffer, 1, &region);
    imageBarrier(
        cmd,
        image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_NONE,
        VK_ACCESS_2_NONE);
}

void Renderer::submitAndPresent(
    VkCommandBuffer cmd, Frame const &frame, uint32_t imageIndex, FrameInput const &input)
{
    // Wait for the swapchain image, signal "render finished" + the frame timeline.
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
    auto clock = std::chrono::steady_clock::now();
    VK_CHECK(vkQueueSubmit2(d_context.graphicsQueue(), 1, &submit, VK_NULL_HANDLE));
    d_cpuTimings[3].milliseconds = lap(clock);

    VkSemaphore const renderFinished = d_swapchain->renderFinished(imageIndex);
    VkSwapchainKHR const swapchainHandle = d_swapchain->handle();
    VkPresentInfoKHR present{.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &renderFinished;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchainHandle;
    present.pImageIndices = &imageIndex;
    VkResult const result = vkQueuePresentKHR(d_context.graphicsQueue(), &present);
    d_cpuTimings[4].milliseconds = lap(clock);
    if (result == VK_ERROR_OUT_OF_DATE_KHR or result == VK_SUBOPTIMAL_KHR)
        recreateSwapchain(input.windowExtent, input.settings->vsync);
    else if (result != VK_SUCCESS)
        VK_CHECK(result);
}

void Renderer::writePng(std::filesystem::path const &path, VkExtent2D extent, VkFormat format)
{
    d_context.invalidate(d_captureBuffer);
    auto const *pixels = static_cast<uint8_t const *>(d_captureBuffer.mapped);
    bool const bgra = format == VK_FORMAT_B8G8R8A8_UNORM or format == VK_FORMAT_B8G8R8A8_SRGB;
    std::vector<uint8_t> rgba(static_cast<size_t>(extent.width) * extent.height * 4);
    for (size_t idx = 0; idx < rgba.size(); idx += 4)
    {
        rgba[idx + 0] = pixels[idx + (bgra ? 2 : 0)];
        rgba[idx + 1] = pixels[idx + 1];
        rgba[idx + 2] = pixels[idx + (bgra ? 0 : 2)];
        rgba[idx + 3] = 255;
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
