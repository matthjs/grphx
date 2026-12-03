#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

namespace grphx::gfx
{

// Vertex layouts shared with shaders/common.slang. Everything is vec4-sized to keep the GPU layout
// trivial.
struct Vertex
{
    glm::vec4 position; // w: metallic (PBR shading)
    glm::vec4 normal;   // w: roughness (PBR shading)
    glm::vec4 color;    // a: 0 = meadow ground, 1 = surface, 2 = mirror glass
    // PBR layers: x clearcoat, y clearcoat roughness, z sheen, w sheen roughness.
    glm::vec4 surface{0.0f};
};

struct SkinnedVertex
{
    glm::vec4  position;
    glm::vec4  normal;
    glm::vec4  color;
    glm::uvec4 joints; // indices into the model's joint palette
    glm::vec4  weights;
    glm::vec4  texcoord; // xy: uv, z: 1 + texture index (0 = untextured), w: alpha cutoff
    glm::vec4  blinkPosition{0.0f};
    glm::vec4  blinkNormal{0.0f};
    glm::vec4  relaxedPosition{0.0f};
    glm::vec4  mouthPosition{0.0f}; // xyz: offset with the mouth open ("aa")
};

// Decoded image: tightly packed RGBA8 texels (sRGB colour).
struct ImageData
{
    uint32_t             width = 0;
    uint32_t             height = 0;
    std::vector<uint8_t> rgba;
};

// CPU-side mesh, uploaded once with Renderer::uploadMesh. Either `vertices` or `skinnedVertices` is
// used.
struct MeshData
{
    std::vector<Vertex>        vertices;
    std::vector<SkinnedVertex> skinnedVertices;
    std::vector<uint32_t>      indices;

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
};

// Motion keys of draws that aren't physics bodies (those use their body's id plus one).
inline constexpr uint64_t kPlayerMotionKey = uint64_t{1} << 40;

} // namespace grphx::gfx
