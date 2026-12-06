#include "anim/soft_tissue_shape.hpp"

#include "anim/animation.hpp"
#include "anim/skin_surface.hpp"
#include "anim/vrm.hpp"
#include "core/log.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <vector>

namespace grphx
{

namespace
{

constexpr float kSmoothing = 0.05f;      // metres: the outline and normals are softened over this
constexpr float kMaxGrowth = 0.035f;     // metres per slider unit, including clothing-only rigs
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
int humanoidAncestor(SkinnedModel const &model, std::vector<bool> const &humanoid, int node)
{
    while (node >= 0 and not humanoid[static_cast<size_t>(node)])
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
    std::vector<bool> humanoid(model.parents.size(), false);
    for (auto const &bone : model.humanBones)
        humanoid[static_cast<size_t>(bone.second)] = true;
    std::optional<int> const hips = model.humanBone("hips");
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
            : chain.tissue and hips and humanoidAncestor(model, humanoid, first) == *hips;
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

// Some outfits omit covered body geometry. Pick the surface that carries the tissue there,
// so an outfit with authored breast weights still has a size shape.
std::optional<size_t>
tissueSurface(SkinnedModel const &model, SkinSurface const &skin, TissuePart const &part)
{
    std::optional<size_t> best;
    float most = 0.0f;
    for (size_t idx = 0; idx < model.primitives.size(); ++idx)
    {
        PrimitiveRange const &range = model.primitives[idx];
        float share = 0.0f;
        for (uint32_t vertex = range.first; vertex < range.first + range.count; ++vertex)
            if (skin.drawn(vertex))
                share += jointShare(model.mesh.skinnedVertices[vertex], part.joints);
        if (share <= 0.0f)
            continue;
        if (idx == skin.primitive())
            return idx;
        if (share > most)
        {
            most = share;
            best = idx;
        }
    }
    return best;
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
        float const depth =
            std::clamp(apexes[owner[vertex]] - rim, 0.0f, kMaxGrowth * skin.metre());
        // Out along the skin and the chain together: the skin's normals alone turn towards the
        // other side between paired tissue (the cleavage), and the two would swell into each other.
        glm::vec3 const direction = normals[vertex] + chain.outward;
        glm::vec3 const out =
            glm::dot(direction, direction) > 1e-8f ? glm::normalize(direction) : chain.outward;
        offsets.fuller[vertex] = depth * amount * out;
        if (kind == SoftTissue::Upper) // models stand with +y up at rest
            offsets.fuller[vertex].y -= kDroop * depth * amount * amount;
        offsets.slimmer[vertex] = -amount *
            std::clamp(heights[vertex] - rim, 0.0f, 2.0f * kMaxGrowth * skin.metre()) *
            chain.outward;
    }
    return offsets;
}

// A compact bilateral patch on the skin is enough for rigs with humanoid joints but no
// dedicated tissue weights. The skeleton sets the scale and the skin's region, normal and
// depth keep the patch off the arms, abdomen and the other side of the torso.
SizeOffsets unriggedOffsets(SkinnedModel const &model, SkinSurface const &skin, SoftTissue kind)
{
    size_t const count = model.mesh.skinnedVertices.size();
    SizeOffsets offsets{
        .fuller = std::vector<glm::vec3>(count, glm::vec3(0)),
        .slimmer = std::vector<glm::vec3>(count, glm::vec3(0))};
    constexpr std::array<char const *, 5> kLandmarks{
        "hips", "leftUpperLeg", "rightUpperLeg", "leftUpperArm", "rightUpperArm"};
    std::array<glm::vec3, kLandmarks.size()> landmarks{};
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, model.restPose, nodes);
    for (size_t idx = 0; idx < kLandmarks.size(); ++idx)
    {
        std::optional<int> const found = model.humanBone(kLandmarks[idx]);
        if (not found)
            return offsets;
        landmarks[idx] = glm::vec3(nodes[static_cast<size_t>(*found)][3]);
    }
    glm::vec3 const pelvis = 0.5f * (landmarks[1] + landmarks[2]);
    glm::vec3 const shoulders = 0.5f * (landmarks[3] + landmarks[4]);
    glm::vec3 const torso = shoulders - landmarks[0];
    glm::vec3 const hipsAcross = landmarks[1] - landmarks[2];
    float const height = glm::length(torso);
    glm::vec3 const front = glm::cross(hipsAcross, torso);
    if (height < 0.1f * skin.metre() or glm::dot(front, front) <= 1e-12f)
        return offsets;
    glm::vec3 const up = torso / height;
    bool const upper = kind == SoftTissue::Upper;
    glm::vec3 const outward = (upper ? 1.0f : -1.0f) * glm::normalize(front);
    glm::vec3 const side = glm::normalize(glm::cross(up, glm::normalize(front)));
    float const width = 0.5f * glm::length(upper ? landmarks[3] - landmarks[4] : hipsAcross);
    if (width < 0.025f * skin.metre())
        return offsets;

    constexpr std::array<char const *, 3> kChest{"spine", "chest", "upperChest"};
    std::array<int, 3> regions{-1, -1, -1};
    for (size_t idx = 0; idx < regions.size(); ++idx)
        if (std::optional<int> const found = model.humanBone(upper ? kChest[idx] : kLandmarks[idx]))
            regions[idx] = *found;
    glm::vec3 const center = upper ? shoulders - 0.24f * torso : pelvis + 0.065f * torso;
    float const radiusX = (upper ? 0.6f : 1.3f) * width;
    float const radiusY = (upper ? 0.21f : 0.26f) * height;
    float const depth = std::min(kMaxGrowth * skin.metre(), 0.23f * radiusX);
    PrimitiveRange const &range = skin.range();
    // A thin model can leave too few vertices in the patch for a bilateral shape; widen it once
    // before giving up, so a slider that could work does something.
    auto const shape = [&](float widen) -> std::array<size_t, 2>
    {
        std::array<size_t, 2> supported{};
        std::ranges::fill(offsets.fuller, glm::vec3(0));
        std::ranges::fill(offsets.slimmer, glm::vec3(0));
        for (uint32_t vertex = range.first; vertex < range.first + range.count; ++vertex)
        {
            if (not skin.drawn(vertex) or skin.region(vertex) < 0 or
                std::ranges::find(regions, skin.region(vertex)) == regions.end())
                continue;
            glm::vec3 const offset = skin.position(vertex) - center;
            float const across = glm::dot(offset, side);
            float const x = (std::abs(across) - 0.56f * width) / (radiusX * widen);
            float const y = glm::dot(offset, up) / (radiusY * widen);
            float const facing =
                glm::smoothstep(0.1f, 0.75f, glm::dot(skin.normal(vertex), outward));
            float const surface = glm::smoothstep(0.0f, 0.3f * width, glm::dot(offset, outward));
            float const weight =
                (1.0f - glm::smoothstep(0.0f, 1.0f, x * x + y * y)) * facing * surface;
            if (weight <= 0.0f)
                continue;
            offsets.fuller[vertex] = depth * weight * outward;
            offsets.slimmer[vertex] = -offsets.fuller[vertex];
            if (weight > 0.1f)
                ++supported[across > 0.0f ? 1u : 0u];
        }
        return supported;
    };
    if (std::ranges::min(shape(1.0f)) < 3 and std::ranges::min(shape(1.5f)) < 3)
    {
        std::ranges::fill(offsets.fuller, glm::vec3(0));
        std::ranges::fill(offsets.slimmer, glm::vec3(0));
    }
    return offsets;
}

// A garment vertex the size change moves: not the skin itself, hair, or a garment the spring
// bones swing on their own.
bool followsSkin(
    SkinnedModel const &model,
    SkinSurface const &skin,
    std::vector<bool> const &hair,
    uint32_t vertex)
{
    return skin.drawn(vertex) and not skin.onSkin(vertex) and
        jointShare(model.mesh.skinnedVertices[vertex], hair) < kSimulatedShare;
}

// Garment vertices take the offset of the skin under them, near or far: a size change moves the
// whole garment shell, not only the tight parts (a coat's chest follows the bust even loose).
void conformGarments(
    SkinnedModel const &model, SkinSurface const &skin, std::vector<glm::vec3> &offsets)
{
    std::vector<bool> const hair = springJoints(model, isHair);
    for (uint32_t vertex = 0; vertex < model.mesh.skinnedVertices.size(); ++vertex)
    {
        if (not followsSkin(model, skin, hair, vertex))
            continue;
        std::optional<SkinSample> const under = skin.nearest(vertex);
        if (not under or under->height < -kTightFit * skin.metre())
            continue;
        glm::vec3 offset(0.0f);
        for (glm::length_t corner = 0; corner < 3; ++corner)
            offset += under->weights[corner] * offsets[under->corners[static_cast<size_t>(corner)]];
        offsets[vertex] = offset;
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
    for (uint32_t vertex = 0; vertex < model.mesh.skinnedVertices.size(); ++vertex)
    {
        if (not followsSkin(model, skin, hair, vertex))
            continue;
        // Any clothing outside the body, however far: the fullest skin reaches far.
        std::optional<SkinSample> const before = skin.nearest(vertex);
        if (not before or before->height < -kTightFit * skin.metre())
            continue; // inside the body: not clothing over it
        std::optional<SkinSample> const after = sized.nearest(vertex);
        // Preserve the rest gap where the original skin actually moved. The signed distance
        // alone can change next to a cut or a recalculated normal on an unrelated surface.
        glm::vec3 const motion = sized.onSurface(*before) - skin.onSurface(*before);
        float const gap = before->height;
        if (glm::dot(motion, motion) <= 1e-10f and offsets[vertex] == glm::vec3(0.0f))
            continue;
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
        std::optional<size_t> const source =
            part.chains.empty() ? std::nullopt : tissueSurface(model, skin, part);
        std::optional<SkinSurface> garment;
        if (source and source != skin.primitive())
            garment.emplace(model, model.primitives, source);
        SkinSurface const &surface = garment ? *garment : skin;
        SizeOffsets offsets =
            source ? skinOffsets(model, surface, part, kind) : unriggedOffsets(model, skin, kind);
        if (std::ranges::none_of(
                offsets.fuller, [](glm::vec3 const &at) { return at != glm::vec3(0); }))
            continue;
        conformGarments(model, surface, offsets.fuller);
        conformGarments(model, surface, offsets.slimmer);
        // Fit the displaced clothing against the resized surface at the slider endpoints.
        std::vector<glm::vec3> const fuller =
            clothingClearance(model, surface, offsets.fuller, tissueGrowth(kFullestTissue));
        std::vector<glm::vec3> const slimmer =
            clothingClearance(model, surface, offsets.slimmer, -tissueGrowth(kSlimmestTissue));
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
            "  Soft tissue: {} size shape over {} vertices ({} source)",
            kind == SoftTissue::Upper ? "upper" : "lower",
            shaped,
            garment      ? "outfit weights"
                : source ? "skin weights"
                         : "skin geometry");
    }
    return built;
}

} // namespace grphx
