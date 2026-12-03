#include "anim/garment_layers.hpp"

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"
#include "core/log.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <utility>
#include <vector>

namespace grphx
{

namespace
{

constexpr float kFollowFully = 0.08f;    // metres behind the outer layer: moves exactly with it
constexpr float kFollowReach = 0.15f;    // metres: further behind, a vertex keeps its own weights
constexpr float kSimulatedShare = 0.05f; // vertices hardly moved by garment bones stay as they are

struct Candidate
{
    uint32_t vertex = 0;
    size_t   primitive = 0;
};

struct Influences
{
    uint32_t   vertex = 0;
    glm::uvec4 joints{0};
    glm::vec4  weights{0.0f};
};

using Grid = std::unordered_map<uint64_t, std::vector<Candidate>>;

uint64_t cellKey(glm::ivec3 cell)
{
    auto const part = [](int value)
    { return static_cast<uint64_t>(static_cast<uint32_t>(value) & 0x1fffffu); };
    return part(cell.x) | part(cell.y) << 21u | part(cell.z) << 42u;
}

glm::ivec3 cellOf(glm::vec3 position, float size)
{
    glm::ivec3 const cell(glm::floor(position / size));
    return cell;
}

// Mixes two vertices' four influences by `t` and keeps the strongest four.
Influences blendInfluences(gfx::SkinnedVertex const &own, gfx::SkinnedVertex const &outer, float t)
{
    std::array<std::pair<uint32_t, float>, 8> merged{};
    size_t count = 0;
    auto const add = [&](uint32_t joint, float weight)
    {
        if (weight <= 0.0f)
            return;
        for (size_t idx = 0; idx < count; ++idx)
            if (merged[idx].first == joint)
            {
                merged[idx].second += weight;
                return;
            }
        merged[count++] = {joint, weight};
    };
    for (glm::length_t component = 0; component < 4; ++component)
    {
        add(own.joints[component], own.weights[component] * (1.0f - t));
        add(outer.joints[component], outer.weights[component] * t);
    }
    std::sort(
        merged.begin(),
        merged.begin() + static_cast<std::ptrdiff_t>(count),
        [](auto const &a, auto const &b) { return a.second > b.second; });
    Influences result;
    float total = 0.0f;
    for (size_t idx = 0; idx < std::min<size_t>(count, 4); ++idx)
        total += merged[idx].second;
    for (glm::length_t component = 0; std::cmp_less(component, std::min<size_t>(count, 4));
         ++component)
    {
        result.joints[component] = merged[static_cast<size_t>(component)].first;
        result.weights[component] = merged[static_cast<size_t>(component)].second / total;
    }
    return result;
}

// The nearest candidate on another layer, or nullptr.
Candidate const *nearestOnOtherLayer(
    Grid const &grid,
    std::vector<gfx::SkinnedVertex> const &vertices,
    Candidate const &from,
    float reach)
{
    glm::vec3 const position(vertices[from.vertex].position);
    glm::ivec3 const cell = cellOf(position, reach);
    Candidate const *nearest = nullptr;
    float best = reach * reach;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                auto const found = grid.find(cellKey(cell + glm::ivec3(dx, dy, dz)));
                if (found == grid.end())
                    continue;
                for (Candidate const &other : found->second)
                {
                    if (other.primitive == from.primitive)
                        continue;
                    glm::vec3 const offset = glm::vec3(vertices[other.vertex].position) - position;
                    float const squared = glm::dot(offset, offset);
                    if (squared < best)
                    {
                        best = squared;
                        nearest = &other;
                    }
                }
            }
    return nearest;
}

} // namespace

void followOuterLayers(SkinnedModel &model, std::span<PrimitiveRange const> primitives)
{
    std::vector<gfx::SkinnedVertex> &vertices = model.mesh.skinnedVertices;
    // Bones the spring simulation moves as garments: not hair, not soft tissue.
    std::vector<bool> garmentBone(model.parents.size(), false);
    for (SpringChain const &chain : model.vrm.springs)
        if (not chain.hair and not chain.upperBody and not chain.tissue)
            for (SpringJoint const &joint : chain.joints)
                garmentBone[static_cast<size_t>(joint.node)] = true;
    std::vector<bool> drawn(vertices.size(), false);
    for (uint32_t const index : model.mesh.indices)
        drawn[index] = true;
    auto const simulated = [&](gfx::SkinnedVertex const &vertex)
    {
        float share = 0.0f;
        for (glm::length_t component = 0; component < 4; ++component)
        {
            uint32_t const joint = vertex.joints[component];
            if (joint < model.palette.size() and
                garmentBone[static_cast<size_t>(model.palette[joint].node)])
                share += vertex.weights[component];
        }
        return share >= kSimulatedShare;
    };

    // Positions are in model units; the distances are in metres once fitted to height.
    float const metre = 1.0f / maxScale(model.rootFix);
    float const reach = kFollowReach * metre;
    float const fully = kFollowFully * metre;
    std::vector<Influences> changes;
    std::vector<bool> grouped(primitives.size(), false);
    for (size_t first = 0; first < primitives.size(); ++first)
    {
        if (grouped[first])
            continue;
        // The layers of one mesh share its space, so their bind positions compare directly.
        Grid grid;
        std::vector<Candidate> candidates;
        size_t layers = 0;
        for (size_t primitive = first; primitive < primitives.size(); ++primitive)
        {
            if (primitives[primitive].node != primitives[first].node)
                continue;
            grouped[primitive] = true;
            ++layers;
            PrimitiveRange const &range = primitives[primitive];
            for (uint32_t vertex = range.first; vertex < range.first + range.count; ++vertex)
                if (drawn[vertex] and simulated(vertices[vertex]))
                    candidates.push_back({vertex, primitive});
        }
        if (layers < 2)
            continue;
        for (Candidate const &candidate : candidates)
            grid[cellKey(cellOf(glm::vec3(vertices[candidate.vertex].position), reach))].push_back(
                candidate);
        for (Candidate const &candidate : candidates)
        {
            Candidate const *outer = nearestOnOtherLayer(grid, vertices, candidate, reach);
            if (outer == nullptr)
                continue;
            gfx::SkinnedVertex const &over = vertices[outer->vertex];
            glm::vec3 const offset =
                glm::vec3(vertices[candidate.vertex].position) - glm::vec3(over.position);
            if (glm::dot(glm::vec3(over.normal), offset) >= 0.0f) // in front of it: the outer one
                continue;
            float const follow = 1.0f - glm::smoothstep(fully, reach, glm::length(offset));
            Influences blended = blendInfluences(vertices[candidate.vertex], over, follow);
            blended.vertex = candidate.vertex;
            changes.push_back(blended);
        }
    }
    // Applied afterwards, so every vertex follows the outer layer's own weights.
    for (Influences const &change : changes)
    {
        vertices[change.vertex].joints = change.joints;
        vertices[change.vertex].weights = change.weights;
    }
    if (not changes.empty())
        log::info(
            "  Garment layers: {} covered vertices follow the layer over them", changes.size());
}

} // namespace grphx
