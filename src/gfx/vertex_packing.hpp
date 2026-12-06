#pragma once

#include "gfx/mesh.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace grphx::gfx
{

// A character vertex as the GPU stores it, 48 bytes instead of SkinnedVertex's 160 (matches
// PackedSkinnedVertex in shaders/skinned.slang):
//   a: position xyz (float), normal (octahedral, 2 x unorm16)
//   b: colour (sRGB rgb + alpha, 4 x unorm8), joint weights (4 x unorm8, summing to 255),
//      joints (4 x uint16)
//   c: uv (2 x float), texture (uint16) and alpha cutoff (unorm8 << 16), morph index
struct PackedSkinnedVertex
{
    glm::uvec4 a;
    glm::uvec4 b;
    glm::uvec4 c;
};

// The offsets of one vertex (half floats), stored only for vertices that have any: blink
// position xyz and normal xyz, relaxed position xyz, open mouth xyz, the two tissue weights, then
// the soft tissue size offsets xyz (TissueShape): upper fuller and slimmer, lower fuller and
// slimmer; the last two halves are unused.
struct PackedMorph
{
    glm::uvec4 a;
    glm::uvec4 b;
    glm::uvec4 c;
    glm::uvec4 d;
};

// PackedSkinnedVertex::c.w of a vertex without expression offsets.
inline constexpr uint32_t kNoMorph = 0xffffffff;

struct PackedSkinnedMesh
{
    std::vector<PackedSkinnedVertex> vertices;
    std::vector<PackedMorph>         morphs;
};

// `cloth` holds the joints that move each vertex instead of its bones (empty: skin them all).
PackedSkinnedMesh packSkinnedVertices(
    std::span<SkinnedVertex const> vertices, std::span<ClothInfluence const> cloth = {});

} // namespace grphx::gfx
