#include "gfx/vertex_packing.hpp"

#include "core/log.hpp"

#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <limits>

namespace grphx::gfx
{

namespace
{

// A unit vector as a point in the unit square: the octahedral mapping of
// shaders/environment_map.slang (octahedralDecode), with y up.
glm::vec2 octahedral(glm::vec3 direction)
{
    float const sum = std::abs(direction.x) + std::abs(direction.y) + std::abs(direction.z);
    if (sum == 0.0f)
        return {0.5f, 0.5f}; // no normal: straight up
    glm::vec3 const d = direction / sum;
    glm::vec2 p(d.x, d.z);
    if (d.y < 0.0f)
    {
        glm::vec2 const sign(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = (1.0f - glm::abs(glm::vec2(p.y, p.x))) * sign;
    }
    return p * 0.5f + 0.5f;
}

// The sRGB transfer function (IEC 61966-2-1): 8 bits then lose no visible precision in the darks.
float toSrgb(float linear)
{
    float const c = std::clamp(linear, 0.0f, 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

// Four weights as bytes that still sum to exactly 255 (the rounding error goes to the largest).
uint32_t packWeights(glm::vec4 weights)
{
    float const sum = weights.x + weights.y + weights.z + weights.w;
    if (sum <= 0.0f)
        return 0;
    std::array<int, 4> bytes{};
    int total = 0;
    for (glm::length_t idx = 0; idx != 4; ++idx)
    {
        bytes[static_cast<size_t>(idx)] =
            static_cast<int>(std::lround(weights[idx] / sum * 255.0f));
        total += bytes[static_cast<size_t>(idx)];
    }
    auto const largest = std::ranges::max_element(bytes);
    *largest += 255 - total;
    uint32_t packed = 0;
    for (size_t idx = 0; idx != 4; ++idx)
        packed |= static_cast<uint32_t>(std::clamp(bytes[idx], 0, 255)) << (idx * 8);
    return packed;
}

uint32_t packJoints(uint32_t first, uint32_t second)
{
    if (std::max(first, second) > std::numeric_limits<uint16_t>::max())
        fatal(
            std::format(
                "A skinned mesh uses joint {}: more than 16 bits", std::max(first, second)));
    return first | (second << 16);
}

bool hasMorph(SkinnedVertex const &vertex)
{
    glm::vec4 const zero(0.0f);
    return vertex.blinkPosition != zero or glm::vec3(vertex.blinkNormal) != glm::vec3(0.0f) or
        vertex.relaxedPosition != zero or glm::vec3(vertex.mouthPosition) != glm::vec3(0.0f) or
        std::ranges::any_of(
               vertex.tissueShapes,
               [](TissueShape const &shape)
               { return shape.fuller != glm::vec3(0.0f) or shape.slimmer != glm::vec3(0.0f); });
}

PackedMorph packMorph(SkinnedVertex const &vertex)
{
    glm::vec3 const blink(vertex.blinkPosition);
    glm::vec3 const blinkNormal(vertex.blinkNormal);
    glm::vec3 const relaxed(vertex.relaxedPosition);
    glm::vec3 const mouth(vertex.mouthPosition);
    // The size offsets in PackedMorph's order, two halves to a word.
    std::array<TissueShape, 2> const &tissue = vertex.tissueShapes;
    std::array<glm::vec3, 4> const sizes{
        tissue[0].fuller, tissue[0].slimmer, tissue[1].fuller, tissue[1].slimmer};
    std::array<uint32_t, 6> words{};
    for (size_t half = 0; half < 12; half += 2)
        words[half / 2] = glm::packHalf2x16(
            {sizes[half / 3][static_cast<glm::length_t>(half % 3)],
             sizes[(half + 1) / 3][static_cast<glm::length_t>((half + 1) % 3)]});
    return {
        {glm::packHalf2x16({blink.x, blink.y}),
         glm::packHalf2x16({blink.z, blinkNormal.x}),
         glm::packHalf2x16({blinkNormal.y, blinkNormal.z}),
         glm::packHalf2x16({relaxed.x, relaxed.y})},
        {glm::packHalf2x16({relaxed.z, mouth.x}),
         glm::packHalf2x16({mouth.y, mouth.z}),
         glm::packHalf2x16({vertex.blinkPosition.w, vertex.relaxedPosition.w}),
         words[0]},
        {words[1], words[2], words[3], words[4]},
        {words[5], 0, 0, 0}};
}

} // namespace

PackedSkinnedMesh
packSkinnedVertices(std::span<SkinnedVertex const> vertices, std::span<ClothInfluence const> cloth)
{
    bool const useCloth = cloth.size() == vertices.size();
    PackedSkinnedMesh mesh;
    mesh.vertices.reserve(vertices.size());
    for (size_t vertexIndex = 0; vertexIndex != vertices.size(); ++vertexIndex)
    {
        SkinnedVertex const &vertex = vertices[vertexIndex];
        ClothInfluence const *influence = useCloth and
                cloth[vertexIndex].weights.x + cloth[vertexIndex].weights.y +
                        cloth[vertexIndex].weights.z + cloth[vertexIndex].weights.w >
                    0.0f
            ? &cloth[vertexIndex]
            : nullptr;
        glm::uvec4 const joints = influence ? glm::uvec4(
                                                  influence->joints[0],
                                                  influence->joints[1],
                                                  influence->joints[2],
                                                  influence->joints[3])
                                            : vertex.joints;
        glm::vec4 const weights = influence ? influence->weights : vertex.weights;
        glm::vec4 const color(
            toSrgb(vertex.color.r), toSrgb(vertex.color.g), toSrgb(vertex.color.b), vertex.color.a);
        auto const texture = static_cast<uint32_t>(vertex.texcoord.z);
        if (texture > std::numeric_limits<uint16_t>::max())
            fatal(std::format("Texture index {} doesn't fit a packed vertex", texture));
        uint32_t const cutoff = glm::packUnorm1x8(vertex.texcoord.w);
        uint32_t morph = kNoMorph;
        if (hasMorph(vertex))
        {
            morph = static_cast<uint32_t>(mesh.morphs.size());
            mesh.morphs.push_back(packMorph(vertex));
        }
        mesh.vertices.push_back(
            {{std::bit_cast<uint32_t>(vertex.position.x),
              std::bit_cast<uint32_t>(vertex.position.y),
              std::bit_cast<uint32_t>(vertex.position.z),
              glm::packUnorm2x16(octahedral(glm::vec3(vertex.normal)))},
             {glm::packUnorm4x8(color),
              packWeights(weights),
              packJoints(joints.x, joints.y),
              packJoints(joints.z, joints.w)},
             {std::bit_cast<uint32_t>(vertex.texcoord.x),
              std::bit_cast<uint32_t>(vertex.texcoord.y),
              texture | (cutoff << 16),
              morph}});
    }
    return mesh;
}

} // namespace grphx::gfx
