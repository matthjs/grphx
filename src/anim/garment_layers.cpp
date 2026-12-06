#include "anim/garment_layers.hpp"

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"
#include "anim/skin_surface.hpp"
#include "core/log.hpp"

#include <glm/glm.hpp>
#include <glm/gtx/component_wise.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace grphx
{

namespace
{

constexpr int kSeamPasses = 4;           // of smoothing a garment's weights between its strands
constexpr float kFollowFully = 0.08f;    // metres behind the outer layer: moves exactly with it
constexpr float kFollowReach = 0.15f;    // metres: further behind, a vertex keeps its own weights
constexpr float kSimulatedShare = 0.05f; // vertices hardly moved by garment bones stay as they are
constexpr float kSameBind = 1e-4f;       // skinning matrices this close are the same bind
constexpr float kTight = 0.03f;          // metres from the skin: garment this close fits it exactly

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

// Weights of a few joints, added up per joint (at most three vertices' four influences).
struct WeightMix
{
    std::array<std::pair<uint32_t, float>, 12> entries{};
    size_t                                     count = 0;
};

void addWeight(WeightMix &mix, uint32_t joint, float weight)
{
    if (weight <= 0.0f)
        return;
    for (size_t idx = 0; idx < mix.count; ++idx)
        if (mix.entries[idx].first == joint)
        {
            mix.entries[idx].second += weight;
            return;
        }
    mix.entries[mix.count++] = {joint, weight};
}

// The four strongest joints of `mix`, their weights summing to one.
Influences strongestFour(WeightMix mix)
{
    auto const end = mix.entries.begin() + static_cast<std::ptrdiff_t>(mix.count);
    std::sort(
        mix.entries.begin(), end, [](auto const &a, auto const &b) { return a.second > b.second; });
    Influences result;
    size_t const kept = std::min<size_t>(mix.count, 4);
    float total = 0.0f;
    for (size_t idx = 0; idx < kept; ++idx)
        total += mix.entries[idx].second;
    if (total <= 0.0f)
        return result;
    for (glm::length_t component = 0; std::cmp_less(component, kept); ++component)
    {
        result.joints[component] = mix.entries[static_cast<size_t>(component)].first;
        result.weights[component] = mix.entries[static_cast<size_t>(component)].second / total;
    }
    return result;
}

// Mixes two vertices' four influences by `t` and keeps the strongest four.
Influences blendInfluences(gfx::SkinnedVertex const &own, gfx::SkinnedVertex const &outer, float t)
{
    WeightMix mix;
    for (glm::length_t component = 0; component < 4; ++component)
    {
        addWeight(mix, own.joints[component], own.weights[component] * (1.0f - t));
        addWeight(mix, outer.joints[component], outer.weights[component] * t);
    }
    return strongestFour(mix);
}

// The nearest candidate on another layer to `position`, or nullptr.
Candidate const *nearestOnOtherLayer(
    Grid const &grid,
    std::span<glm::vec3 const> positions,
    glm::vec3 position,
    size_t primitive,
    float reach)
{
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
                    if (other.primitive == primitive)
                        continue;
                    glm::vec3 const offset = positions[other.vertex] - position;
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

std::vector<bool> drawnVertices(SkinnedModel const &model)
{
    std::vector<bool> drawn(model.mesh.skinnedVertices.size(), false);
    for (uint32_t const index : model.mesh.indices)
        drawn[index] = true;
    return drawn;
}

void applyInfluences(std::vector<gfx::SkinnedVertex> &vertices, std::span<Influences const> changes)
{
    for (Influences const &change : changes)
    {
        vertices[change.vertex].joints = change.joints;
        vertices[change.vertex].weights = change.weights;
    }
}

bool isGarment(SpringChain const &chain)
{
    return not chain.hair and not chain.upperBody and not chain.tissue;
}

// The weights of the skin triangle under a vertex, blended where it lies in the triangle.
Influences takeSkin(std::span<gfx::SkinnedVertex const> vertices, SkinSample const &skin)
{
    WeightMix mix;
    for (glm::length_t corner = 0; corner < 3; ++corner)
    {
        gfx::SkinnedVertex const &at = vertices[skin.corners[static_cast<size_t>(corner)]];
        for (glm::length_t component = 0; component < 4; ++component)
            addWeight(mix, at.joints[component], at.weights[component] * skin.weights[corner]);
    }
    return strongestFour(mix);
}

// `own` with its share of the tissue joints moved `follow` of the way to the skin's there, and
// the rest of its weights scaled to fill what is left.
Influences takeTissue(
    std::span<gfx::SkinnedVertex const> vertices,
    gfx::SkinnedVertex const &own,
    SkinSample const &skin,
    std::vector<bool> const &tissue)
{
    float const follow = skin.follow;
    float const ownTissue = jointShare(own, tissue);
    float skinTissue = 0.0f;
    for (glm::length_t corner = 0; corner < 3; ++corner)
        skinTissue += skin.weights[corner] *
            jointShare(vertices[skin.corners[static_cast<size_t>(corner)]], tissue);
    float const target = glm::mix(ownTissue, skinTissue, follow);
    // The rest comes from the vertex's own other bones, or the skin's if it has none.
    glm::length_t nearest = 0;
    for (glm::length_t corner = 1; corner < 3; ++corner)
        if (skin.weights[corner] > skin.weights[nearest])
            nearest = corner;
    gfx::SkinnedVertex const &donor =
        ownTissue < 0.999f ? own : vertices[skin.corners[static_cast<size_t>(nearest)]];
    float const donorTissue = jointShare(donor, tissue);
    float const others = donorTissue < 0.999f ? (1.0f - target) / (1.0f - donorTissue) : 0.0f;
    auto const isTissue = [&tissue](uint32_t joint)
    { return joint < tissue.size() and tissue[joint]; };
    WeightMix mix;
    for (glm::length_t component = 0; component < 4; ++component)
    {
        if (isTissue(own.joints[component]))
            addWeight(mix, own.joints[component], own.weights[component] * (1.0f - follow));
        if (not isTissue(donor.joints[component]))
            addWeight(mix, donor.joints[component], donor.weights[component] * others);
        for (glm::length_t corner = 0; corner < 3; ++corner)
        {
            gfx::SkinnedVertex const &at = vertices[skin.corners[static_cast<size_t>(corner)]];
            if (isTissue(at.joints[component]))
                addWeight(
                    mix,
                    at.joints[component],
                    at.weights[component] * skin.weights[corner] * follow);
        }
    }
    return strongestFour(mix);
}

} // namespace

void followOuterLayers(SkinnedModel &model, std::span<PrimitiveRange const> primitives)
{
    std::vector<gfx::SkinnedVertex> &vertices = model.mesh.skinnedVertices;
    // Bones the spring simulation moves as garments: not hair, not soft tissue.
    std::vector<bool> const garmentBone = springJoints(model, isGarment);
    std::vector<bool> const drawn = drawnVertices(model);
    std::vector<glm::vec3> bind;
    bind.reserve(vertices.size());
    for (gfx::SkinnedVertex const &vertex : vertices)
        bind.emplace_back(vertex.position);
    auto const simulated = [&garmentBone](gfx::SkinnedVertex const &vertex)
    { return jointShare(vertex, garmentBone) >= kSimulatedShare; };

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
            if (primitives[candidate.primitive].skinRegion)
                continue; // the authored skin binding owns this layer
            Candidate const *outer =
                nearestOnOtherLayer(grid, bind, bind[candidate.vertex], candidate.primitive, reach);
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
    applyInfluences(vertices, changes);
    if (not changes.empty())
        log::info(
            "  Garment layers: {} covered vertices follow the layer over them", changes.size());
}

namespace
{

// A palette entry for `joint`'s bone that is bound like the vertex: at rest it equals `space`.
// Meshes bound in different spaces need their own entry for a bone they share; one is added if
// the model has none yet.
uint32_t entryInSpace(
    SkinnedModel &model,
    std::vector<glm::mat4> &restPalette,
    std::vector<glm::mat4> const &restNodes,
    uint32_t joint,
    glm::mat4 const &space)
{
    auto const close = [](glm::mat4 const &a, glm::mat4 const &b)
    {
        float most = 0.0f;
        for (glm::length_t column = 0; column < 4; ++column)
            most = std::max(most, glm::compMax(glm::abs(a[column] - b[column])));
        return most < kSameBind;
    };
    if (close(restPalette[joint], space))
        return joint;
    int const node = model.palette[joint].node;
    glm::mat4 const inverseBind = glm::inverse(restNodes[static_cast<size_t>(node)]) * space;
    for (size_t idx = 0; idx < model.palette.size(); ++idx)
        if (model.palette[idx].node == node and close(model.palette[idx].inverseBind, inverseBind))
            return static_cast<uint32_t>(idx);
    model.palette.push_back({.node = node, .inverseBind = inverseBind});
    restPalette.push_back(space);
    return static_cast<uint32_t>(model.palette.size() - 1);
}

} // namespace

void blendGarmentSeams(SkinnedModel &model)
{
    std::vector<gfx::SkinnedVertex> &vertices = model.mesh.skinnedVertices;
    // The strand each palette entry hangs on: its topmost garment bone (one spring group often
    // holds every strand of a skirt), -1 for none.
    std::vector<bool> const garmentNode = [&]
    {
        std::vector<bool> nodes(model.parents.size(), false);
        for (SpringChain const &chain : model.vrm.springs)
            if (isGarment(chain))
                for (SpringJoint const &joint : chain.joints)
                    if (joint.node >= 0)
                        nodes[static_cast<size_t>(joint.node)] = true;
        return nodes;
    }();
    std::vector<int> strandOf(model.palette.size(), -1);
    for (size_t entry = 0; entry != model.palette.size(); ++entry)
    {
        int node = model.palette[entry].node;
        if (node < 0 or not garmentNode[static_cast<size_t>(node)])
            continue;
        for (int parent = model.parents[static_cast<size_t>(node)];
             parent >= 0 and garmentNode[static_cast<size_t>(parent)];
             parent = model.parents[static_cast<size_t>(parent)])
            node = parent;
        strandOf[entry] = node;
    }
    auto const garmentBone = [&](uint32_t joint)
    { return joint < strandOf.size() and strandOf[joint] >= 0; };
    // The strand moving each vertex most, -1 when garment bones hardly move it.
    std::vector<int> strands(vertices.size(), -1);
    for (size_t vertex = 0; vertex != vertices.size(); ++vertex)
    {
        float strongest = kSimulatedShare;
        for (glm::length_t component = 0; component != 4; ++component)
        {
            uint32_t const joint = vertices[vertex].joints[component];
            if (garmentBone(joint) and vertices[vertex].weights[component] > strongest)
            {
                strongest = vertices[vertex].weights[component];
                strands[vertex] = strandOf[joint];
            }
        }
    }
    // Neighbours along the triangles' edges, between swinging vertices.
    std::vector<std::vector<uint32_t>> neighbours(vertices.size());
    std::vector<uint32_t> const &indices = model.mesh.indices;
    for (size_t idx = 0; idx + 2 < indices.size(); idx += 3)
        for (size_t corner = 0; corner != 3; ++corner)
        {
            uint32_t const one = indices[idx + corner];
            uint32_t const other = indices[idx + (corner + 1) % 3];
            if (strands[one] < 0 or strands[other] < 0)
                continue;
            neighbours[one].push_back(other);
            neighbours[other].push_back(one);
        }
    // The band: vertices with a neighbour on another strand, and their neighbours.
    std::vector<bool> band(vertices.size(), false);
    for (size_t vertex = 0; vertex != vertices.size(); ++vertex)
        if (std::ranges::any_of(
                neighbours[vertex],
                [&](uint32_t other) { return strands[other] != strands[vertex]; }))
        {
            band[vertex] = true;
            for (uint32_t const other : neighbours[vertex])
                band[other] = true;
        }
    // Smooth the garment bones' weights over the band (half its own, half its neighbours'),
    // keeping each vertex's share of other bones (the body's) as it is. A neighbour's palette
    // entries are taken over only where both share a bind space (one mesh).
    std::vector<glm::mat4> palette;
    computePalette(model, model.restPose, palette);
    std::vector<glm::mat4> restNodes;
    computeNodeTransforms(model, model.restPose, restNodes);
    size_t blended = 0;
    for (int pass = 0; pass != kSeamPasses; ++pass)
    {
        std::vector<Influences> changes;
        for (uint32_t vertex = 0; vertex != vertices.size(); ++vertex)
        {
            if (not band[vertex] or neighbours[vertex].empty())
                continue;
            gfx::SkinnedVertex const &own = vertices[vertex];
            WeightMix mix;
            float ownGarment = 0.0f;
            for (glm::length_t component = 0; component != 4; ++component)
            {
                float const weight = own.weights[component];
                bool const swings = garmentBone(own.joints[component]);
                ownGarment += swings ? weight : 0.0f;
                addWeight(mix, own.joints[component], swings ? 0.5f * weight : weight);
            }
            float const share = 0.5f * ownGarment / static_cast<float>(neighbours[vertex].size());
            for (uint32_t const other : neighbours[vertex])
            {
                gfx::SkinnedVertex const &near = vertices[other];
                float nearGarment = 0.0f;
                for (glm::length_t component = 0; component != 4; ++component)
                    if (garmentBone(near.joints[component]))
                        nearGarment += near.weights[component];
                for (glm::length_t component = 0; component != 4; ++component)
                    if (garmentBone(near.joints[component]) and near.weights[component] > 0.0f and
                        mix.count < mix.entries.size())
                        addWeight(
                            mix,
                            near.joints[component],
                            share * near.weights[component] / nearGarment);
            }
            Influences change = strongestFour(mix);
            change.vertex = vertex;
            changes.push_back(change);
        }
        for (Influences &change : changes)
        {
            // Each vertex keeps its own place at rest, rebound under its new weights.
            gfx::SkinnedVertex &at = vertices[change.vertex];
            glm::vec3 const rest(blendedMatrix(palette, at.joints, at.weights) * at.position);
            glm::length_t mainComponent = 0;
            for (glm::length_t component = 1; component != 4; ++component)
                if (at.weights[component] > at.weights[mainComponent])
                    mainComponent = component;
            glm::mat4 const space = palette[at.joints[mainComponent]];
            for (glm::length_t component = 0; component != 4; ++component)
                if (change.weights[component] > 0.0f)
                    change.joints[component] =
                        entryInSpace(model, palette, restNodes, change.joints[component], space);
            at.position = glm::inverse(blendedMatrix(palette, change.joints, change.weights)) *
                glm::vec4(rest, 1.0f);
            at.joints = change.joints;
            at.weights = change.weights;
        }
        blended = changes.size();
    }
    if (blended > 0)
        log::info("  Garment seams: weights blended over {} vertices between strands", blended);
}

void followSkinTissue(SkinnedModel &model, SkinSurface const &skin)
{
    std::vector<gfx::SkinnedVertex> &vertices = model.mesh.skinnedVertices;
    std::vector<bool> const tissue = springJoints(model, isTissue);
    if (not skin.found() or std::ranges::none_of(tissue, [](bool marked) { return marked; }))
        return;
    std::vector<bool> const hair = springJoints(model, isHair);
    std::vector<bool> const garment = springJoints(model, isGarment);
    std::vector<Influences> changes;
    for (uint32_t vertex = 0; vertex < vertices.size(); ++vertex)
    {
        if (not skin.drawn(vertex) or jointShare(vertices[vertex], hair) >= kSimulatedShare)
            continue; // hair swings on its own
        std::optional<SkinSample> const under = skin.under(vertex);
        if (not under)
            continue;
        // Tight clothing (a fitted top, gloves, boots) takes the skin's weights whole, so it
        // bends with the thigh or hip under it. Loose garments with their own swing keep theirs
        // and only share the tissue bones.
        float const offset = glm::distance(skin.position(vertex), skin.onSurface(*under));
        if (offset <= kTight * skin.metre() and
            jointShare(vertices[vertex], garment) < kSimulatedShare)
        {
            Influences change = takeSkin(vertices, *under);
            change.vertex = vertex;
            changes.push_back(change);
            continue;
        }
        // A garment that swings on its own (cloth or spring chains) keeps clear of the body by
        // colliding with it; the thigh's jiggle would tug its vertices off its own bones and
        // stretch it as it swings away.
        if (jointShare(vertices[vertex], garment) >= kSimulatedShare)
            continue;
        bool const skinHasTissue = std::ranges::any_of(
            under->corners,
            [&](uint32_t corner) { return jointShare(vertices[corner], tissue) > 0.0f; });
        if (jointShare(vertices[vertex], tissue) == 0.0f and not skinHasTissue)
            continue;
        Influences change = takeTissue(vertices, vertices[vertex], *under, tissue);
        change.vertex = vertex;
        changes.push_back(change);
    }

    // The skin's bones are bound in its own mesh's space: the garment uses entries in its own, and
    // each vertex is rebound where it was at rest under its new weights.
    std::vector<glm::mat4> palette;
    computePalette(model, model.restPose, palette);
    std::vector<glm::mat4> restNodes;
    computeNodeTransforms(model, model.restPose, restNodes);
    for (Influences &change : changes)
    {
        gfx::SkinnedVertex &vertex = vertices[change.vertex];
        glm::length_t strongest = 0;
        for (glm::length_t component = 1; component < 4; ++component)
            if (vertex.weights[component] > vertex.weights[strongest])
                strongest = component;
        glm::mat4 const space = palette[vertex.joints[strongest]];
        for (glm::length_t component = 0; component < 4; ++component)
            if (change.weights[component] > 0.0f)
                change.joints[component] =
                    entryInSpace(model, palette, restNodes, change.joints[component], space);
        glm::mat4 const after = blendedMatrix(palette, change.joints, change.weights);
        glm::vec3 const normal = glm::inverse(glm::mat3(after)) * skin.normal(change.vertex);
        vertex.position = glm::inverse(after) * glm::vec4(skin.position(change.vertex), 1.0f);
        if (glm::length(normal) > 0.0f)
            vertex.normal = glm::vec4(glm::normalize(normal), vertex.normal.w);
        vertex.joints = change.joints;
        vertex.weights = change.weights;
    }
    if (not changes.empty())
        log::info("  Soft tissue: {} garment vertices follow the skin under them", changes.size());
}

namespace
{

constexpr glm::vec3 kUnbound{0.35f}; // no skin binds the vertex
constexpr float kOutOfReach = 0.35f; // brightness of clothing too far from the skin to follow it

// A colour for the `rank`th region: hues a golden angle apart, so consecutive ones differ.
glm::vec3 regionColor(int rank)
{
    float const hue = std::fmod(static_cast<float>(rank) * 0.618034f, 1.0f) * 6.0f;
    glm::vec3 const ramp = glm::clamp(
        glm::abs(glm::mod(hue + glm::vec3(0.0f, 4.0f, 2.0f), 6.0f) - 3.0f) - 1.0f, 0.0f, 1.0f);
    return glm::mix(glm::vec3(1.0f), ramp, 0.8f);
}

uint32_t strongestCorner(SkinSample const &sample)
{
    glm::length_t strongest = 0;
    for (glm::length_t corner = 1; corner < 3; ++corner)
        if (sample.weights[corner] > sample.weights[strongest])
            strongest = corner;
    return sample.corners[static_cast<size_t>(strongest)];
}

} // namespace

void paintGarmentBindings(SkinnedModel &model, SkinSurface const &skin)
{
    std::vector<gfx::SkinnedVertex> &vertices = model.mesh.skinnedVertices;
    std::vector<bool> const hair = springJoints(model, isHair);
    std::vector<std::optional<int>> regions(vertices.size());
    std::vector<float> brightness(vertices.size(), 1.0f);
    std::map<int, size_t> used; // vertices per region, in humanoid order
    for (uint32_t vertex = 0; vertex < vertices.size(); ++vertex)
    {
        if (skin.onSkin(vertex))
            regions[vertex] = skin.region(vertex);
        else if (jointShare(vertices[vertex], hair) >= kSimulatedShare)
            continue; // swings on its own
        else if (std::optional<SkinSample> const nearest = skin.nearest(vertex))
        {
            regions[vertex] = skin.region(strongestCorner(*nearest));
            if (not skin.under(vertex))
                brightness[vertex] = kOutOfReach;
        }
        if (std::optional<int> const region = regions[vertex])
            ++used[*region];
    }

    std::unordered_map<int, int> ranks; // colours by rank, so neighbouring regions differ
    for (auto const &[region, count] : used)
        ranks.emplace(region, static_cast<int>(ranks.size()));
    for (uint32_t vertex = 0; vertex < vertices.size(); ++vertex)
    {
        gfx::SkinnedVertex &out = vertices[vertex];
        std::optional<int> const region = regions[vertex];
        glm::vec3 const color =
            region ? regionColor(ranks.at(*region)) * brightness[vertex] : kUnbound;
        out.color = glm::vec4(color, out.color.a);
        if (out.texcoord.w <= 0.0f)
            out.texcoord.z = 0.0f; // untextured, unless its texture cuts out its outline
    }

    std::unordered_map<int, std::string_view> names;
    for (auto const &[name, node] : model.humanBones)
        names.emplace(node, name);
    size_t const unbound = static_cast<size_t>(std::ranges::count(regions, std::optional<int>()));
    log::info("  Binding colours ({} vertices unbound or swinging freely, grey):", unbound);
    for (auto const &[region, count] : used)
    {
        glm::ivec3 const rgb(regionColor(ranks.at(region)) * 255.0f + 0.5f);
        auto const name = names.find(region);
        log::info(
            "    #{:02x}{:02x}{:02x} {}: {} vertices",
            rgb.r,
            rgb.g,
            rgb.b,
            name == names.end() ? std::format("node {}", region) : std::string(name->second),
            count);
    }
}

} // namespace grphx
