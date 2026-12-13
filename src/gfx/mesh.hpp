#pragma once

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace grphx::gfx
{

// A static mesh's vertex, as shaders/common.slang reads it. Everything is vec4-sized to keep the
// GPU layout trivial.
struct Vertex
{
    glm::vec4 position; // w: metallic (PBR shading)
    glm::vec4 normal;   // w: roughness (PBR shading)
    glm::vec4 color;    // a: 0 = meadow ground, 1 = surface, 2 = mirror glass
    // PBR layers: x clearcoat, y clearcoat roughness, z sheen, w sheen roughness.
    glm::vec4 surface{0.0f};
    glm::vec4 emission{0.0f}; // rgb: light the surface gives off (cd/m^2), a: unused
};

// The second stream of a textured static vertex (glTF models), as shaders/common.slang reads it:
// only meshes with materials have one.
struct TexturedVertex
{
    glm::vec4 texcoord{0.0f}; // xy: uv, z: material index (Renderer::addMaterial), w: unused
    glm::vec4 tangent{0.0f};  // xyz: tangent along +u, w: bitangent sign
};

// A glTF metallic-roughness material, as shaders/common.slang reads it. Texture indices are
// bindless slots; kNoTexture leaves the factor alone.
struct TexturedMaterial
{
    static constexpr uint32_t kNoTexture = ~0u;

    // base colour (sRGB), normal, metallic-roughness (g roughness, b metallic), occlusion (r)
    glm::uvec4 textures{kNoTexture};
    glm::uvec4 emissiveTexture{kNoTexture, 0u, 0u, 0u}; // x: emissive (sRGB)
    glm::vec4  baseColor{1.0f};
    glm::vec4  factors{1.0f}; // roughness, metallic, normal scale, occlusion strength
    glm::vec4  emission{0.0f}; // rgb: emissive factor in cd/m^2
    glm::vec4  alpha{0.0f}; // x: cut out below this base colour alpha (0: opaque)
};

// A vertex's offsets (bind space) for one kind of soft tissue's size, per unit of growth from the
// model's own: one for fuller, one for slimmer (separate morphs, as body sliders use).
struct TissueShape
{
    glm::vec3 fuller{0.0f};
    glm::vec3 slimmer{0.0f};
};

// An animated character's vertex as loaded and edited on the CPU; the GPU gets it packed into 48
// bytes (gfx/vertex_packing.hpp).
struct SkinnedVertex
{
    glm::vec4  position;
    glm::vec4  normal;
    glm::vec4  color;
    glm::uvec4 joints; // indices into the model's joint palette
    glm::vec4  weights;
    // xy: uv, z: 1 + texture index (0 = untextured), w: alpha cutoff
    glm::vec4                  texcoord;
    glm::vec4                  blinkPosition{0.0f};
    glm::vec4                  blinkNormal{0.0f};
    glm::vec4                  relaxedPosition{0.0f};
    glm::vec4                  mouthPosition{0.0f}; // xyz: offset with the mouth open ("aa")
    std::array<TissueShape, 2> tissueShapes{};      // upper, lower body (SoftTissue)
};

// An sRGB colour texture (or linear data, see `linear`): RGBA8 texels, or a BC7-compressed mip
// chain.
struct ImageData
{
    uint32_t             width = 0;
    uint32_t             height = 0;
    bool                 linear = false; // data, not colour: normals, roughness, occlusion
    std::vector<uint8_t> rgba;           // mip 0, tightly packed; empty when compressed
    std::vector<uint8_t> bc7;            // 16-byte blocks of 4x4 texels, every level, largest first
    uint32_t             mipLevels = 1;  // of bc7
};

// CPU-side mesh, uploaded once with Renderer::uploadMesh. Either `vertices` or `skinnedVertices` is
// used.
struct MeshData
{
    std::vector<Vertex>         vertices;
    std::vector<TexturedVertex> textured;       // empty, or one per vertex (materials)
    std::vector<SkinnedVertex>  skinnedVertices;
    std::vector<uint32_t>       indices;
    bool                        masked = false; // its materials cut out by alpha (foliage)

    bool skinned() const { return not skinnedVertices.empty(); }
};

using MeshId = uint32_t;

struct DrawItem
{
    MeshId    mesh = 0;
    glm::mat4 model{1.0f};
    uint32_t jointOffset =
        0; // skinned meshes: first matrix of this draw in the frame's joint palette
    bool reflectionOnly = false;
    // Non-zero for things that move: the renderer finds last frame's transform by this key (for
    // motion vectors). Zero: the draw stays where it is.
    uint64_t  motionKey = 0;
    float     blink = 0.0f;
    float     relaxed = 0.0f;
    float     mouth = 0.0f;
    glm::vec2 tissueOffset{0.0f};
    glm::vec2 tissueSize{0.0f}; // upper, lower: soft tissue growth (tissueGrowth)
};

// Motion keys of draws that aren't physics bodies (those use their body's id plus one).
inline constexpr uint64_t kPlayerMotionKey = uint64_t{1} << 40;

} // namespace grphx::gfx
