#include "anim/soft_tissue_shape.hpp"

#include "anim/animation.hpp"
#include "anim/skin_surface.hpp"
#include "anim/vrm.hpp"
#include "core/log.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <vector>

namespace grphx
{

namespace
{

constexpr float kSmoothing = 0.05f;      // metres: the outline and normals are softened over this
constexpr float kDroop = 0.3f;           // how far fuller upper-body tissue sinks, per its swelling
constexpr float kSimulatedShare = 0.05f; // vertices this much moved by hair bones are left alone
constexpr float kRim = 0.25f;            // softened weights below this mark a tissue's outline
constexpr float kTightFit = 0.01f;       // metres: clothing this far into the skin still sits on it

// One tissue spring chain at rest (model space): where it starts and which way it points.
struct TissueChain
{
    glm::vec3         base{0.0f};
    glm::vec3         outward{0.0f}; // unit
    std::vector<bool> joints;        // the palette entries it carries
};

// The chains of one kind of soft tissue, and the palette entries they all carry.
struct TissuePart
{
    std::vector<TissueChain> chains;
    std::vector<bool>        joints;
};

// A kind of soft tissue's offsets per unit of growth, for every vertex (model space).
struct SizeOffsets
{
    std::vector<glm::vec3> fuller;
    std::vector<glm::vec3> slimmer;
};

// The node itself, or its nearest ancestor, that is a humanoid bone; -1 if none.
int humanoidAncestor(SkinnedModel const &model, std::unordered_set<int> const &humanoid, int node)
{
    while (node >= 0 and not humanoid.contains(node))
        node = model.parents[static_cast<size_t>(node)];
    return node;
}

bool carries(SkinnedModel const &model, int ancestor, int node)
{
    while (node >= 0 and node != ancestor)
        node = model.parents[static_cast<size_t>(node)];
    return node == ancestor;
}

// Upper-body tissue chains, or the lower-body ones on the pelvis (not the thighs' or calves').
TissuePart findPart(SkinnedModel const &model, SoftTissue part)
{
    std::unordered_set<int> humanoid;
    for (auto const &bone : model.humanBones)
        humanoid.insert(bone.second);
    auto const hips = model.humanBones.find("hips");
    std::vector<glm::mat4> rest;
    computeNodeTransforms(model, model.restPose, rest);
    TissuePart found{.joints = std::vector<bool>(model.palette.size(), false)};
    for (SpringChain const &chain : model.vrm.springs)
    {
        if (chain.joints.empty() or chain.joints.front().node < 0 or chain.joints.back().node < 0)
            continue;
        int const first = chain.joints.front().node;
        bool const wanted = part == SoftTissue::Upper
            ? chain.upperBody
            : chain.tissue and hips != model.humanBones.end() and
                humanoidAncestor(model, humanoid, first) == hips->second;
        if (not wanted)
            continue;
        SpringJoint const &last = chain.joints.back();
        glm::vec3 const base(rest[static_cast<size_t>(first)][3]);
        glm::vec3 const tip(rest[static_cast<size_t>(last.node)] * glm::vec4(last.tail, 1.0f));
        if (glm::distance(base, tip) <= 0.0f)
            continue;
        TissueChain tissue{
            .base = base,
            .outward = glm::normalize(tip - base),
            .joints = std::vector<bool>(model.palette.size(), false)};
        for (size_t idx = 0; idx != model.palette.size(); ++idx)
            if (carries(model, first, model.palette[idx].node))
            {
                tissue.joints[idx] = true;
                found.joints[idx] = true;
            }
        found.chains.push_back(std::move(tissue));
    }
    return found;
}

// How much of each skin vertex the part's bones carry, softened over a few centimetres (weights
// are painted for motion, not shape), and the skin's normals softened alike so the swelling has
// a smooth outline and no creases.
void smoothSkin(
    SkinnedModel const &model,
    SkinSurface const &skin,
    std::vector<bool> const &joints,
    std::vector<float> &amounts,
    std::vector<glm::vec3> &normals)
{
    std::vector<gfx::SkinnedVertex> const &vertices = model.mesh.skinnedVertices;
    PrimitiveRange const &range = skin.range();
    amounts.assign(vertices.size(), 0.0f);
    normals.assign(vertices.size(), glm::vec3(0.0f));
    float const radius = kSmoothing * skin.metre();
    for (uint32_t vertex = range.first; vertex < range.first + range.count; ++vertex)
    {
        if (not skin.drawn(vertex))
            continue;
        float share = 0.0f;
        float total = 0.0f;
        glm::vec3 normal(0.0f);
        skin.near(
            skin.position(vertex),
            radius,
            [&](uint32_t other, float distance)
            {
                float const falloff = 1.0f - (distance / radius) * (distance / radius);
                float const weight = falloff * falloff;
                share += weight * jointShare(vertices[other], joints);
                normal += weight * skin.normal(other);
                total += weight;
            });
        if (total <= 0.0f)
            continue;
        amounts[vertex] = share / total;
        normals[vertex] = glm::length(normal) > 0.0f ? glm::normalize(normal) : glm::vec3(0.0f);
    }
    float const peak = std::ranges::max(amounts);
    for (float &amount : amounts)
        amount = peak > 0.0f ? glm::smoothstep(0.0f, 1.0f, amount / peak) : 0.0f;
}

// The skin's offsets per unit of growth (tissueGrowth). Fuller: the skin swells along its normals
// by as much as the tissue stands out from its outline, and upper-body tissue sinks a little.
// Slimmer: what stands out flattens towards the outline along the chain, so the surface never
// folds (moving it in along converging normals would).
SizeOffsets skinOffsets(
    SkinnedModel const &model, SkinSurface const &skin, TissuePart const &part, SoftTissue kind)
{
    std::vector<gfx::SkinnedVertex> const &vertices = model.mesh.skinnedVertices;
    SizeOffsets offsets{
        .fuller = std::vector<glm::vec3>(vertices.size(), glm::vec3(0.0f)),
        .slimmer = std::vector<glm::vec3>(vertices.size(), glm::vec3(0.0f))};
    std::vector<float> amounts;
    std::vector<glm::vec3> normals;
    smoothSkin(model, skin, part.joints, amounts, normals);
    // Each vertex belongs to the chain that carries most of it. A chain's tissue stands out from
    // its outline (where the softened weights fade) as far as its fullest point lies beyond it.
    PrimitiveRange const &range = skin.range();
    std::vector<size_t> owner(vertices.size(), 0);
    std::vector<float> heights(vertices.size(), 0.0f);
    std::vector<float> rims(part.chains.size(), 0.0f);
    std::vector<float> rimPoints(part.chains.size(), 0.0f);
    std::vector<float> apexes(part.chains.size(), 0.0f);
    for (uint32_t vertex = range.first; vertex < range.first + range.count; ++vertex)
    {
        if (amounts[vertex] <= 0.0f)
            continue;
        float most = -1.0f;
        for (size_t chain = 0; chain < part.chains.size(); ++chain)
        {
            float const share = jointShare(vertices[vertex], part.chains[chain].joints) -
                1e-3f * glm::distance(skin.position(vertex), part.chains[chain].base);
            if (share > most)
            {
                most = share;
                owner[vertex] = chain;
            }
        }
        TissueChain const &chain = part.chains[owner[vertex]];
        heights[vertex] = glm::dot(skin.position(vertex) - chain.base, chain.outward);
        if (amounts[vertex] < kRim)
        {
            rims[owner[vertex]] += heights[vertex];
            rimPoints[owner[vertex]] += 1.0f;
        }
        apexes[owner[vertex]] = std::max(apexes[owner[vertex]], heights[vertex]);
    }
    for (size_t chain = 0; chain < part.chains.size(); ++chain)
        rims[chain] = rimPoints[chain] > 0.0f ? rims[chain] / rimPoints[chain] : 0.0f;
    for (uint32_t vertex = range.first; vertex < range.first + range.count; ++vertex)
    {
        float const amount = amounts[vertex];
        if (amount <= 0.0f)
            continue;
        TissueChain const &chain = part.chains[owner[vertex]];
        float const rim = rims[owner[vertex]];
        float const depth = std::max(apexes[owner[vertex]] - rim, 0.0f);
        // Out along the skin and the chain together: the skin's normals alone turn towards the
        // other side between paired tissue (the cleavage), and the two would swell into each other.
        glm::vec3 const out = glm::normalize(normals[vertex] + chain.outward);
        offsets.fuller[vertex] = depth * amount * out;
        if (kind == SoftTissue::Upper) // models stand with +y up at rest
            offsets.fuller[vertex].y -= kDroop * depth * amount * amount;
        offsets.slimmer[vertex] = -amount * std::max(heights[vertex] - rim, 0.0f) * chain.outward;
    }
    return offsets;
}

// Garment vertices take the offset of the skin under them.
void conformGarments(
    SkinnedModel const &model, SkinSurface const &skin, std::vector<glm::vec3> &offsets)
{
    std::vector<bool> const hair = springJoints(model, isHair);
    std::vector<gfx::SkinnedVertex> const &vertices = model.mesh.skinnedVertices;
    for (uint32_t vertex = 0; vertex < vertices.size(); ++vertex)
    {
        if (not skin.drawn(vertex) or skin.onSkin(vertex) or
            jointShare(vertices[vertex], hair) >= kSimulatedShare)
            continue;
        std::optional<SkinSample> const under = skin.under(vertex);
        if (not under)
            continue;
        glm::vec3 offset(0.0f);
        for (glm::length_t corner = 0; corner < 3; ++corner)
            offset += under->weights[corner] * offsets[under->corners[static_cast<size_t>(corner)]];
        offsets[vertex] = under->follow * offset;
    }
}

// Per unit of growth, how much further out each garment vertex goes to stay over the skin moved
// `steps` times `offsets`, keeping the gap it had at rest: the swollen skin can pass cloth whose
// nearest skin point lies elsewhere (cloth hanging from the fullest point).
std::vector<glm::vec3> clothingClearance(
    SkinnedModel const &model,
    SkinSurface const &skin,
    std::vector<glm::vec3> const &offsets,
    float steps)
{
    std::vector<gfx::SkinnedVertex> const &vertices = model.mesh.skinnedVertices;
    std::vector<glm::vec3> clearance(vertices.size(), glm::vec3(0.0f));
    std::vector<glm::vec3> moved(offsets.size());
    for (size_t vertex = 0; vertex < offsets.size(); ++vertex)
        moved[vertex] = offsets[vertex] * steps;
    SkinSurface const sized = skin.moved(moved);
    std::vector<bool> const hair = springJoints(model, isHair);
    for (uint32_t vertex = 0; vertex < vertices.size(); ++vertex)
    {
        if (not skin.drawn(vertex) or skin.onSkin(vertex) or
            jointShare(vertices[vertex], hair) >= kSimulatedShare)
            continue;
        // Any clothing outside the body, however far: the fullest skin reaches far.
        std::optional<SkinSample> const before = skin.nearest(vertex);
        if (not before or before->height < -kTightFit * skin.metre())
            continue; // inside the body: not clothing over it
        std::optional<SkinSample> const after = sized.nearest(vertex);
        float const gap = before->height; // as close as at rest, even if it clipped then
        if (after and after->height < gap)
            clearance[vertex] = after->normal * (gap - after->height) / steps;
    }
    return clearance;
}

} // namespace

std::array<bool, 2> buildSoftTissueShapes(SkinnedModel &model, SkinSurface const &skin)
{
    std::array<bool, 2> built{};
    if (not skin.found())
        return built;
    std::vector<glm::mat4> palette;
    computePalette(model, model.restPose, palette);
    std::vector<gfx::SkinnedVertex> &vertices = model.mesh.skinnedVertices;
    for (SoftTissue const kind : {SoftTissue::Upper, SoftTissue::Lower})
    {
        TissuePart const part = findPart(model, kind);
        if (part.chains.empty())
            continue;
        SizeOffsets offsets = skinOffsets(model, skin, part, kind);
        conformGarments(model, skin, offsets.fuller);
        conformGarments(model, skin, offsets.slimmer);
        // Clothing kept over the skin at both ends of the range is over it all the way between:
        // skin and clothing both move linearly with the size.
        std::vector<glm::vec3> const fuller =
            clothingClearance(model, skin, offsets.fuller, tissueGrowth(kFullestTissue));
        std::vector<glm::vec3> const slimmer =
            clothingClearance(model, skin, offsets.slimmer, -tissueGrowth(kSlimmestTissue));
        size_t shaped = 0;
        for (size_t vertex = 0; vertex < vertices.size(); ++vertex)
        {
            gfx::TissueShape const shape{
                .fuller = offsets.fuller[vertex] + fuller[vertex],
                .slimmer = offsets.slimmer[vertex] + slimmer[vertex]};
            if (shape.fuller == glm::vec3(0.0f) and shape.slimmer == glm::vec3(0.0f))
                continue;
            // Into the vertex's own bind space, where the shader adds it before skinning.
            glm::mat3 const toBind = glm::inverse(
                glm::mat3(
                    blendedMatrix(palette, vertices[vertex].joints, vertices[vertex].weights)));
            vertices[vertex].tissueShapes[static_cast<size_t>(kind)] = {
                .fuller = toBind * shape.fuller, .slimmer = toBind * shape.slimmer};
            ++shaped;
        }
        built[static_cast<size_t>(kind)] = shaped > 0;
        log::info(
            "  Soft tissue: {} size shape over {} vertices",
            kind == SoftTissue::Upper ? "upper-body" : "lower-body",
            shaped);
    }
    return built;
}

} // namespace grphx
