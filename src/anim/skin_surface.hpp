#pragma once

#include "anim/garment_layers.hpp"

#include <glm/glm.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace grphx
{

struct SkinnedModel;
struct SpringChain;

namespace gfx
{
struct SkinnedVertex;
}

// Which palette entries the spring chains of one kind (isTissue, isHair) move.
std::vector<bool> springJoints(SkinnedModel const &model, bool (*kind)(SpringChain const &));
bool isTissue(SpringChain const &chain);
bool isHair(SpringChain const &chain);
// How much of `vertex` the marked palette entries move.
float jointShare(gfx::SkinnedVertex const &vertex, std::vector<bool> const &joints);
// The blended skinning matrix of a vertex's four influences.
glm::mat4 blendedMatrix(std::span<glm::mat4 const> palette, glm::uvec4 joints, glm::vec4 weights);

// A point on the skin under another vertex: a skin triangle's corners and the point's place in
// it, and how much a garment vertex there follows the skin (one close to it, none far away).
struct SkinSample
{
    std::array<uint32_t, 3> corners{};
    glm::vec3               weights{1.0f, 0.0f, 0.0f}; // barycentric, summing to one
    float                   follow = 0.0f;
    float                   height = 0.0f; // how far out from the skin (negative: inside it)
    glm::vec3               normal{0.0f}; // the skin's there, unit
};

// The skin of a character at rest, in model space (each mesh may have its own bind space): the
// primitive reaching the most humanoid regions (the head, hands and feet), the one carrying the
// most soft tissue among those. Clothing over it finds the skin under each of its vertices here,
// the way outfit tools transfer weights and shapes from a body to its clothes.
// MSVC's unordered_map may throw when moved; surfaces are only copied while a model loads.
// NOLINTNEXTLINE(bugprone-exception-escape)
class SkinSurface
{
    using Grid = std::unordered_map<uint64_t, std::vector<uint32_t>>;

    std::optional<size_t>  d_primitive;
    PrimitiveRange         d_range;
    std::vector<glm::vec3> d_positions; // every vertex
    std::vector<glm::vec3> d_normals;   // unit, or zero
    std::vector<bool>      d_drawn;
    // nearest humanoid ancestor of each skin vertex's main bone
    std::vector<int>                                  d_skinRegions;
    std::vector<std::optional<int>>                   d_targetRegions;
    std::vector<std::vector<std::array<uint32_t, 3>>> d_around; // skin triangles at each vertex
    Grid                                              d_grid; // skin vertices by cell
    float                                             d_metre = 1.0f; // model units
    float                                             d_cell = 1.0f;

    public:
        SkinSurface(
            SkinnedModel const &model,
            std::span<PrimitiveRange const> primitives,
            std::optional<size_t> skinPrimitive);

        bool found() const { return d_primitive.has_value(); }
        std::optional<size_t> primitive() const { return d_primitive; }
        PrimitiveRange const &range() const { return d_range; }
        bool onSkin(uint32_t vertex) const;
        bool drawn(uint32_t vertex) const { return d_drawn[vertex]; }
        float metre() const { return d_metre; }
        glm::vec3 position(uint32_t vertex) const { return d_positions[vertex]; }
        glm::vec3 normal(uint32_t vertex) const { return d_normals[vertex]; }
        // The humanoid node (SkinnedModel::humanBones) a skin vertex belongs to.
        int region(uint32_t skinVertex) const { return d_skinRegions[skinVertex - d_range.first]; }

        // The skin under `vertex` of another primitive, if it is near enough and not inside.
        std::optional<SkinSample> under(uint32_t vertex) const;
        // The nearest point on the skin to `vertex`, inside it or not (no follow).
        std::optional<SkinSample> nearest(uint32_t vertex) const;
        glm::vec3 onSurface(SkinSample const &sample) const;
        // The same surface with every vertex moved by `offsets` (model space), say to a shape or a
        // pose; the skin's normals follow.
        SkinSurface moved(std::span<glm::vec3 const> offsets) const;
        // Calls `visit(skinVertex, distance)` for the skin vertices within `radius` of `point`.
        template <typename Visit>
        void near(glm::vec3 point, float radius, Visit const &visit) const;

    private:
        SkinSurface() = default;
        void findSkin(SkinnedModel const &model, std::span<PrimitiveRange const> primitives);
        void indexSkin(SkinnedModel const &model);
        void indexRegions(SkinnedModel const &model, std::span<PrimitiveRange const> primitives);
        void gridSkin();
        std::optional<uint32_t> nearestSkinVertex(glm::vec3 point, std::optional<int> region) const;
        glm::ivec3 cellOf(glm::vec3 point) const;
        static uint64_t cellKey(glm::ivec3 cell);
};

template <typename Visit>
void SkinSurface::near(glm::vec3 point, float radius, Visit const &visit) const
{
    int const span = static_cast<int>(std::ceil(radius / d_cell));
    glm::ivec3 const cell = cellOf(point);
    for (int dz = -span; dz <= span; ++dz)
        for (int dy = -span; dy <= span; ++dy)
            for (int dx = -span; dx <= span; ++dx)
            {
                auto const found = d_grid.find(cellKey(cell + glm::ivec3(dx, dy, dz)));
                if (found == d_grid.end())
                    continue;
                for (uint32_t const vertex : found->second)
                {
                    float const distance = glm::distance(d_positions[vertex], point);
                    if (distance <= radius)
                        visit(vertex, distance);
                }
            }
}

} // namespace grphx
