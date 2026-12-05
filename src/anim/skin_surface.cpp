#include "anim/skin_surface.hpp"

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"
#include "anim/vrm.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <limits>

namespace grphx
{

namespace
{

constexpr float kFully = 0.06f;  // metres from the skin: a garment moves exactly with it
constexpr float kReach = 0.15f;  // metres: further out, a garment keeps its own skinning
constexpr float kInside = 0.01f; // metres: garment vertices this far inside still follow

// Where `point`, projected onto the triangle and kept inside it, lies in it.
glm::vec3 barycentric(glm::vec3 point, glm::vec3 a, glm::vec3 b, glm::vec3 c)
{
    glm::vec3 const ab = b - a;
    glm::vec3 const ac = c - a;
    glm::vec3 const ap = point - a;
    float const abab = glm::dot(ab, ab);
    float const abac = glm::dot(ab, ac);
    float const acac = glm::dot(ac, ac);
    float const denominator = abab * acac - abac * abac;
    if (denominator <= 0.0f)
        return {1.0f, 0.0f, 0.0f};
    float const v = (acac * glm::dot(ap, ab) - abac * glm::dot(ap, ac)) / denominator;
    float const w = (abab * glm::dot(ap, ac) - abac * glm::dot(ap, ab)) / denominator;
    glm::vec3 const inside = glm::max(glm::vec3(1.0f - v - w, v, w), glm::vec3(0.0f));
    return inside / (inside.x + inside.y + inside.z);
}

} // namespace

std::vector<bool> springJoints(SkinnedModel const &model, bool (*kind)(SpringChain const &))
{
    std::vector<bool> nodes(model.parents.size(), false);
    for (SpringChain const &chain : model.vrm.springs)
        if (kind(chain))
            for (SpringJoint const &joint : chain.joints)
                if (joint.node >= 0)
                    nodes[static_cast<size_t>(joint.node)] = true;
    std::vector<bool> joints(model.palette.size(), false);
    for (size_t idx = 0; idx < model.palette.size(); ++idx)
        joints[idx] = nodes[static_cast<size_t>(model.palette[idx].node)];
    return joints;
}

bool isTissue(SpringChain const &chain)
{
    return chain.upperBody or chain.tissue;
}

bool isHair(SpringChain const &chain)
{
    return chain.hair;
}

float jointShare(gfx::SkinnedVertex const &vertex, std::vector<bool> const &joints)
{
    float share = 0.0f;
    for (glm::length_t component = 0; component < 4; ++component)
        if (vertex.joints[component] < joints.size() and joints[vertex.joints[component]])
            share += vertex.weights[component];
    return share;
}

glm::mat4 blendedMatrix(std::span<glm::mat4 const> palette, glm::uvec4 joints, glm::vec4 weights)
{
    glm::mat4 skin(0.0f);
    for (glm::length_t component = 0; component < 4; ++component)
        skin += palette[joints[component]] * weights[component];
    return skin;
}

SkinSurface::SkinSurface(
    SkinnedModel const &model,
    std::span<PrimitiveRange const> primitives,
    std::optional<size_t> skinPrimitive) :
    d_drawn(model.mesh.skinnedVertices.size(), false),
    d_metre(1.0f / maxScale(model.rootFix)),
    d_cell(kReach / maxScale(model.rootFix))
{
    for (uint32_t const index : model.mesh.indices)
        d_drawn[index] = true;
    std::vector<glm::mat4> palette;
    computePalette(model, model.restPose, palette);
    d_positions.reserve(model.mesh.skinnedVertices.size());
    d_normals.reserve(model.mesh.skinnedVertices.size());
    for (gfx::SkinnedVertex const &vertex : model.mesh.skinnedVertices)
    {
        glm::mat4 const skin = blendedMatrix(palette, vertex.joints, vertex.weights);
        d_positions.emplace_back(skin * vertex.position);
        glm::vec3 const normal = glm::mat3(skin) * glm::vec3(vertex.normal);
        d_normals.push_back(glm::length(normal) > 0.0f ? glm::normalize(normal) : glm::vec3(0.0f));
    }
    if (skinPrimitive)
    {
        d_primitive = skinPrimitive;
        d_range = primitives[*skinPrimitive];
    }
    else
        findSkin(model, primitives);
    if (not found())
        return;
    indexSkin(model);
    indexRegions(model, primitives);
}

bool SkinSurface::onSkin(uint32_t vertex) const
{
    return found() and vertex >= d_range.first and vertex < d_range.first + d_range.count;
}

std::optional<SkinSample> SkinSurface::under(uint32_t vertex) const
{
    std::optional<SkinSample> sample = nearest(vertex);
    if (not sample or sample->height < -kInside * d_metre)
        return std::nullopt; // inside the body: not clothing over this skin
    float const distance = glm::distance(d_positions[vertex], onSurface(*sample));
    sample->follow = 1.0f - glm::smoothstep(kFully * d_metre, kReach * d_metre, distance);
    if (sample->follow <= 0.0f)
        return std::nullopt;
    return sample;
}

std::optional<SkinSample> SkinSurface::nearest(uint32_t vertex) const
{
    if (not found() or onSkin(vertex))
        return std::nullopt;
    glm::vec3 const point = d_positions[vertex];
    std::optional<int> const region =
        d_targetRegions.empty() ? std::nullopt : d_targetRegions[vertex];
    if (region and *region < 0)
        return std::nullopt;
    std::optional<uint32_t> const nearest = nearestSkinVertex(point, region);
    if (not nearest)
        return std::nullopt;
    glm::vec3 const offset = point - d_positions[*nearest];
    SkinSample best{.corners = {*nearest, *nearest, *nearest}};
    float closest = glm::length(offset);
    for (std::array<uint32_t, 3> const &triangle : d_around[*nearest - d_range.first])
    {
        if (region and
            not std::ranges::all_of(
                triangle,
                [&](uint32_t corner) { return d_skinRegions[corner - d_range.first] == *region; }))
            continue;
        glm::vec3 const weights = barycentric(
            point, d_positions[triangle[0]], d_positions[triangle[1]], d_positions[triangle[2]]);
        glm::vec3 const on = weights.x * d_positions[triangle[0]] +
            weights.y * d_positions[triangle[1]] + weights.z * d_positions[triangle[2]];
        float const distance = glm::distance(point, on);
        if (distance < closest)
        {
            closest = distance;
            best.corners = triangle;
            best.weights = weights;
        }
    }
    glm::vec3 normal(0.0f);
    for (size_t corner = 0; corner < 3; ++corner)
        normal +=
            best.weights[static_cast<glm::length_t>(corner)] * d_normals[best.corners[corner]];
    best.normal = glm::length(normal) > 0.0f ? glm::normalize(normal) : d_normals[*nearest];
    best.height = glm::dot(best.normal, point - onSurface(best));
    return best;
}

glm::vec3 SkinSurface::onSurface(SkinSample const &sample) const
{
    glm::vec3 point(0.0f);
    for (size_t corner = 0; corner < 3; ++corner)
        point += sample.weights[static_cast<glm::length_t>(corner)] *
            d_positions[sample.corners[corner]];
    return point;
}

SkinSurface SkinSurface::moved(std::span<glm::vec3 const> offsets) const
{
    SkinSurface surface = *this;
    for (size_t vertex = 0; vertex < surface.d_positions.size(); ++vertex)
        surface.d_positions[vertex] += offsets[vertex];
    // The skin's normals turn with it: area-weighted from the triangles around each vertex.
    for (uint32_t vertex = d_range.first; vertex < d_range.first + d_range.count; ++vertex)
    {
        glm::vec3 sum(0.0f);
        glm::vec3 restSum(0.0f); // which way the winding faces: the rest normal's side
        for (std::array<uint32_t, 3> const &triangle : d_around[vertex - d_range.first])
        {
            glm::vec3 const a = surface.d_positions[triangle[0]];
            sum += glm::cross(
                surface.d_positions[triangle[1]] - a, surface.d_positions[triangle[2]] - a);
            glm::vec3 const restA = d_positions[triangle[0]];
            restSum +=
                glm::cross(d_positions[triangle[1]] - restA, d_positions[triangle[2]] - restA);
        }
        if (glm::length(sum) > 0.0f)
            surface.d_normals[vertex] =
                glm::normalize(sum) * (glm::dot(restSum, d_normals[vertex]) < 0.0f ? -1.0f : 1.0f);
    }
    surface.d_grid.clear();
    surface.gridSkin();
    return surface;
}

void SkinSurface::findSkin(SkinnedModel const &model, std::span<PrimitiveRange const> primitives)
{
    // The body reaches the most humanoid regions (it alone has the head, hands and feet); a
    // garment reaches fewer. Among primitives reaching as many, the one carrying the most soft
    // tissue (chest and hips) and nearest to its bones is the skin, not a boned garment. Distance
    // alone would pick a close-fitting garment: it never reaches the arms, legs and head.
    std::vector<int> regions(model.parents.size(), -1);
    for (auto const &bone : model.humanBones)
        regions[static_cast<size_t>(bone.second)] = bone.second;
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        if (regions[idx] < 0 and model.parents[idx] >= 0)
            regions[idx] = regions[static_cast<size_t>(model.parents[idx])];
    }
    // Each tissue chain's own palette entries: the skin carries all the body's tissue (chest and
    // hips), a garment only what it covers.
    std::vector<int> chainOf(model.palette.size(), -1);
    int chains = 0;
    for (SpringChain const &chain : model.vrm.springs)
    {
        if (not isTissue(chain))
            continue;
        for (SpringJoint const &joint : chain.joints)
            for (size_t idx = 0; idx < model.palette.size(); ++idx)
                if (model.palette[idx].node == joint.node)
                    chainOf[idx] = chains;
        ++chains;
    }
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, model.restPose, nodes);
    struct Candidate
    {
            size_t primitive = 0;
            size_t regions = 0;    // how many humanoid regions it reaches
            size_t chains = 0;     // how many tissue chains move it
            float distance = 0.0f; // its mean distance from the tissue bones moving it
    };
    std::optional<Candidate> best;
    for (size_t primitive = 0; primitive < primitives.size(); ++primitive)
    {
        PrimitiveRange const &range = primitives[primitive];
        std::vector<bool> reached(model.parents.size(), false);
        std::vector<bool> moved(static_cast<size_t>(chains), false);
        float total = 0.0f;
        float distance = 0.0f;
        for (uint32_t vertex = range.first; vertex < range.first + range.count; ++vertex)
        {
            gfx::SkinnedVertex const &skinned = model.mesh.skinnedVertices[vertex];
            glm::length_t main = 0;
            for (glm::length_t component = 1; component < 4; ++component)
                if (skinned.weights[component] > skinned.weights[main])
                    main = component;
            int const region =
                regions[static_cast<size_t>(model.palette[skinned.joints[main]].node)];
            if (region >= 0)
                reached[static_cast<size_t>(region)] = true;
            for (glm::length_t component = 0; component < 4; ++component)
            {
                uint32_t const joint = skinned.joints[component];
                if (joint >= chainOf.size() or chainOf[joint] < 0 or
                    skinned.weights[component] <= 0.0f)
                    continue;
                moved[static_cast<size_t>(chainOf[joint])] = true;
                glm::vec3 const bone(nodes[static_cast<size_t>(model.palette[joint].node)][3]);
                total += skinned.weights[component];
                distance += skinned.weights[component] * glm::distance(d_positions[vertex], bone);
            }
        }
        Candidate const candidate{
            .primitive = primitive,
            .regions = static_cast<size_t>(std::ranges::count(reached, true)),
            .chains = static_cast<size_t>(std::ranges::count(moved, true)),
            .distance = total > 0.0f ? distance / total : std::numeric_limits<float>::max()};
        auto const better = [](Candidate const &a, Candidate const &b)
        {
            if (a.regions != b.regions)
                return a.regions > b.regions;
            if (a.chains != b.chains)
                return a.chains > b.chains;
            return a.distance < b.distance;
        };
        if (not best or better(candidate, *best))
            best = candidate;
    }
    if (not best)
        return;
    d_primitive = best->primitive;
    d_range = primitives[best->primitive];
}

void SkinSurface::indexRegions(
    SkinnedModel const &model, std::span<PrimitiveRange const> primitives)
{
    std::vector<int> regions(model.parents.size(), -1);
    for (auto const &bone : model.humanBones)
        regions[static_cast<size_t>(bone.second)] = bone.second;
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        if (regions[idx] < 0 and model.parents[idx] >= 0)
            regions[idx] = regions[static_cast<size_t>(model.parents[idx])];
    }
    d_skinRegions.reserve(d_range.count);
    for (uint32_t vertex = d_range.first; vertex < d_range.first + d_range.count; ++vertex)
    {
        gfx::SkinnedVertex const &skinned = model.mesh.skinnedVertices[vertex];
        glm::length_t main = 0;
        for (glm::length_t component = 1; component < 4; ++component)
            if (skinned.weights[component] > skinned.weights[main])
                main = component;
        int const node = model.palette[skinned.joints[main]].node;
        d_skinRegions.push_back(regions[static_cast<size_t>(node)]);
    }
    d_targetRegions.resize(d_positions.size());
    for (PrimitiveRange const &range : primitives)
        std::fill_n(d_targetRegions.begin() + range.first, range.count, range.skinRegion);
}

void SkinSurface::indexSkin(SkinnedModel const &model)
{
    d_around.resize(d_range.count);
    std::vector<uint32_t> const &indices = model.mesh.indices;
    for (size_t first = 0; first + 2 < indices.size(); first += 3)
    {
        std::array<uint32_t, 3> const triangle{
            indices[first], indices[first + 1], indices[first + 2]};
        if (std::ranges::all_of(triangle, [this](uint32_t vertex) { return onSkin(vertex); }))
            for (uint32_t const corner : triangle)
                d_around[corner - d_range.first].push_back(triangle);
    }
    gridSkin();
}

void SkinSurface::gridSkin()
{
    for (uint32_t vertex = d_range.first; vertex < d_range.first + d_range.count; ++vertex)
        if (d_drawn[vertex])
            d_grid[cellKey(cellOf(d_positions[vertex]))].push_back(vertex);
}

std::optional<uint32_t>
SkinSurface::nearestSkinVertex(glm::vec3 point, std::optional<int> region) const
{
    std::optional<uint32_t> nearest;
    float best = std::numeric_limits<float>::max();
    near(
        point,
        d_cell,
        [&](uint32_t vertex, float distance)
        {
            if (distance < best and
                (not region or d_skinRegions[vertex - d_range.first] == *region))
            {
                best = distance;
                nearest = vertex;
            }
        });
    return nearest;
}

glm::ivec3 SkinSurface::cellOf(glm::vec3 point) const
{
    glm::ivec3 const cell(glm::floor(point / d_cell));
    return cell;
}

uint64_t SkinSurface::cellKey(glm::ivec3 cell)
{
    auto const part = [](int value)
    { return static_cast<uint64_t>(static_cast<uint32_t>(value) & 0x1fffffu); };
    return part(cell.x) | part(cell.y) << 21u | part(cell.z) << 42u;
}

} // namespace grphx
