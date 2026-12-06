#include "anim/bone_cloth_rig.hpp"

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"
#include "anim/skin_surface.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace grphx
{

namespace
{

// Notes `other` as a neighbour of `point` on another strand (two at most).
void addSide(BoneClothRig::Point &point, uint32_t other)
{
    for (int &side : point.sides)
        if (side < 0)
        {
            side = static_cast<int>(other);
            return;
        }
}

constexpr float kHemDepth = 0.6f;      // metres down a strand where it swings freely
constexpr float kSharedWeight = 0.1f;  // a vertex this much on two strands' bones sews them
constexpr size_t kMinShared = 4;       // joins two strands' mesh must have to be sewn
constexpr double kWeld = 1e4;          // per bind-space unit: vertices this close are welded
constexpr float kTetherSlack = 1.02f;  // a point may straighten its strand this much
constexpr float kFabricDensity = 0.3f; // kilograms per square metre: a coat's wool
constexpr float kMinMass = 1e-4f;      // kilograms
constexpr float kMinRadius = 0.01f;    // metres: a point's collision radius at least

std::optional<int> humanBone(SkinnedModel const &model, std::string_view name)
{
    auto const found = model.humanBones.find(std::string(name));
    if (found == model.humanBones.end())
        return std::nullopt;
    return found->second;
}

} // namespace

BoneClothRig BoneClothRig::build(SkinnedModel const &model, SkinSurface const &skin)
{
    BoneClothRig rig;
    rig.d_chains.assign(model.vrm.springs.size(), false);
    for (size_t idx = 0; idx != model.vrm.springs.size(); ++idx)
        rig.d_chains[idx] =
            not isHair(model.vrm.springs[idx]) and not isTissue(model.vrm.springs[idx]);
    rig.addStrands(model);
    if (rig.d_strands.empty())
    {
        rig = BoneClothRig();
        return rig;
    }
    rig.linkAcross(model);
    std::vector<glm::mat4> const rest = posedNodes(model, model.restPose);
    for (std::vector<uint32_t> const &strand : rig.d_strands)
    {
        int const parent = model.parents[static_cast<size_t>(rig.d_points[strand.front()].node)];
        glm::vec3 up(0.0f, 1.0f, 0.0f);
        if (parent >= 0)
            up = glm::normalize(
                glm::inverse(glm::mat3(rest[static_cast<size_t>(parent)])) * glm::vec3(0, 1, 0));
        rig.d_hangsFrom.emplace_back(parent, up);
    }
    rig.weigh();
    rig.fitColliders(model, skin);
    log::info(
        "  Cloth: {} strands, {} points, {} links across, {} shear and {} bending links, {} "
        "colliders",
        rig.d_strands.size(),
        rig.d_points.size(),
        rig.d_across.size(),
        rig.d_shear.size(),
        rig.d_bending.size() + rig.d_bendingAcross.size(),
        rig.d_colliders.size());
    return rig;
}

// One strand per root of a garment chain (a joint whose parent is not in it), down its first
// child in the chain, ending at the last joint's tail.
void BoneClothRig::addStrands(SkinnedModel const &model)
{
    std::unordered_map<int, SpringJoint const *> joints;
    for (size_t chain = 0; chain != model.vrm.springs.size(); ++chain)
        if (d_chains[chain])
            for (SpringJoint const &joint : model.vrm.springs[chain].joints)
                joints[joint.node] = &joint;
    std::vector<std::vector<int>> children(model.parents.size());
    for (int const node : model.order)
        if (int const parent = model.parents[static_cast<size_t>(node)]; parent >= 0)
            children[static_cast<size_t>(parent)].push_back(node);
    std::vector<glm::mat4> const rest = posedNodes(model, model.restPose);

    for (int const root : model.order)
    {
        int const parent = model.parents[static_cast<size_t>(root)];
        if (not joints.contains(root) or joints.contains(parent))
            continue;
        std::vector<uint32_t> strand;
        float along = 0.0f;
        auto const add = [&](Point point)
        {
            if (not strand.empty())
                along += glm::distance(d_points[strand.back()].rest, point.rest);
            point.freedom = std::clamp(along / kHemDepth, 0.0f, 1.0f);
            point.hang = along * kTetherSlack;
            point.held = strand.empty();
            point.anchor = strand.empty() ? static_cast<uint32_t>(d_points.size()) : strand.front();
            strand.push_back(static_cast<uint32_t>(d_points.size()));
            d_points.push_back(point);
        };
        for (int node = root;;)
        {
            auto const idx = static_cast<size_t>(node);
            SpringJoint const &joint = *joints.at(node);
            float const radius = std::max(joint.radius * maxScale(rest[idx]), kMinRadius);
            add({.node = node, .rest = glm::vec3(rest[idx][3]), .radius = radius});
            auto const next = std::ranges::find_if(
                children[idx], [&](int child) { return joints.contains(child); });
            if (next == children[idx].end())
            {
                glm::vec3 const end(rest[idx] * glm::vec4(joint.tail, 1.0f));
                add({.node = node, .end = true, .tail = joint.tail, .rest = end, .radius = radius});
                break;
            }
            node = *next;
        }
        if (strand.size() >= 2)
            d_strands.push_back(std::move(strand));
    }
}

// Sews strands together where the artist did: two strands are neighbours where the mesh has
// vertices weighted to both (the panel between them, a seam), at the heights those vertices
// hang, so an opening, a slit or another layer is never sewn shut. Links across resist
// stretching, diagonals shear, and links over a strand (or two points down one) bending. Root
// points are not linked: the body holds them.
void BoneClothRig::linkAcross(SkinnedModel const &model)
{
    auto const link = [this](std::vector<Link> &links, uint32_t first, uint32_t second)
    {
        links.push_back(
            {first, second, glm::distance(d_points[first].rest, d_points[second].rest)});
    };
    for (std::vector<uint32_t> const &strand : d_strands)
        for (size_t level = 0; level + 1 < strand.size(); ++level)
        {
            link(d_structure, strand[level], strand[level + 1]);
            if (level + 2 < strand.size())
                link(d_bending, strand[level], strand[level + 2]);
        }

    // Which strand and level each garment bone is (the bone from point `level` to the next).
    std::unordered_map<int, std::pair<size_t, size_t>> place;
    for (size_t strand = 0; strand != d_strands.size(); ++strand)
        for (size_t level = 0; level + 1 < d_strands[strand].size(); ++level)
            place[d_points[d_strands[strand][level]].node] = {strand, level};
    // Per pair of strands, per bone level: how much of the mesh joins them. A vertex weighted to
    // both joins them, and so do a triangle edge and a welded seam (two vertices in one place)
    // between vertices that hang from one strand each.
    std::map<std::pair<size_t, size_t>, std::vector<size_t>> shared;
    auto const join = [&](std::pair<size_t, size_t> one, std::pair<size_t, size_t> other)
    {
        if (one.first == other.first)
            return;
        if (other < one)
            std::swap(one, other);
        std::vector<size_t> &levels = shared[{one.first, other.first}];
        levels.resize(std::max({levels.size(), one.second + 1, other.second + 1}), 0);
        ++levels[one.second];
        ++levels[other.second];
    };
    std::vector<gfx::SkinnedVertex> const &vertices = model.mesh.skinnedVertices;
    std::vector<std::optional<std::pair<size_t, size_t>>> hangsOn(vertices.size());
    for (size_t idx = 0; idx != vertices.size(); ++idx)
    {
        gfx::SkinnedVertex const &vertex = vertices[idx];
        std::array<std::pair<size_t, size_t>, 4> bones{};
        size_t found = 0;
        float strongest = 0.0f;
        for (glm::length_t component = 0; component != 4; ++component)
        {
            if (vertex.weights[component] < kSharedWeight or
                vertex.joints[component] >= model.palette.size())
                continue;
            auto const at = place.find(model.palette[vertex.joints[component]].node);
            if (at == place.end())
                continue;
            bones[found++] = at->second;
            if (vertex.weights[component] > strongest)
            {
                strongest = vertex.weights[component];
                hangsOn[idx] = at->second;
            }
        }
        for (size_t first = 0; first < found; ++first)
            for (size_t second = first + 1; second < found; ++second)
                join(bones[first], bones[second]);
    }
    std::vector<uint32_t> const &indices = model.mesh.indices;
    for (size_t idx = 0; idx + 2 < indices.size(); idx += 3)
        for (size_t corner = 0; corner != 3; ++corner)
        {
            auto const &one = hangsOn[indices[idx + corner]];
            auto const &other = hangsOn[indices[idx + (corner + 1) % 3]];
            if (one and other)
                join(*one, *other);
        }
    std::map<std::array<int64_t, 3>, std::vector<size_t>> welded;
    for (size_t idx = 0; idx != vertices.size(); ++idx)
        if (hangsOn[idx])
        {
            glm::vec3 const at(vertices[idx].position);
            welded[{std::llround(at.x * kWeld),
                    std::llround(at.y * kWeld),
                    std::llround(at.z * kWeld)}]
                .push_back(idx);
        }
    for (auto const &[cell, group] : welded)
        for (size_t first = 0; first < group.size(); ++first)
            for (size_t second = first + 1; second < group.size(); ++second)
                join(*hangsOn[group[first]], *hangsOn[group[second]]);

    // A point is sewn where the bones above or below it share vertices with the other strand.
    std::map<std::pair<size_t, size_t>, std::vector<bool>> sewn;
    for (auto const &[pair, levels] : shared)
    {
        size_t total = 0;
        for (size_t const count : levels)
            total += count;
        if (total < kMinShared)
            continue;
        std::vector<uint32_t> const &one = d_strands[pair.first];
        std::vector<uint32_t> const &other = d_strands[pair.second];
        size_t const points = std::min(one.size(), other.size());
        auto const shares = [&](size_t level)
        { return level < levels.size() and levels[level] > 0; };
        std::vector<bool> &at = sewn[pair];
        at.assign(points, false);
        for (size_t level = 1; level < points; ++level)
            at[level] = shares(level - 1) or shares(level);
        for (size_t level = 1; level < points; ++level)
        {
            if (not at[level])
                continue;
            link(d_across, one[level], other[level]);
            addSide(d_points[one[level]], other[level]);
            addSide(d_points[other[level]], one[level]);
            if (level + 1 < points and at[level + 1])
            {
                link(d_shear, one[level], other[level + 1]);
                link(d_shear, other[level], one[level + 1]);
                // The panel between them, for the air.
                d_triangles.push_back({one[level], other[level], one[level + 1]});
                d_triangles.push_back({other[level], other[level + 1], one[level + 1]});
            }
        }
    }

    // Bending across: between the two strands on either side of a strand they are both sewn to.
    for (auto const &[first, firstAt] : sewn)
        for (auto const &[second, secondAt] : sewn)
        {
            if (not(first < second))
                continue;
            std::array<size_t, 4> const ends{
                first.first, first.second, second.first, second.second};
            // The pairs share one strand; the other two are the ones to bend across.
            std::optional<std::pair<size_t, size_t>> across;
            for (size_t one = 0; one != 2; ++one)
                for (size_t other = 2; other != 4; ++other)
                    if (ends[one] == ends[other] and ends[1 - one] != ends[5 - other])
                        across = {ends[1 - one], ends[5 - other]};
            if (not across)
                continue;
            std::vector<uint32_t> const &one = d_strands[across->first];
            std::vector<uint32_t> const &over = d_strands[across->second];
            size_t const levels =
                std::min({firstAt.size(), secondAt.size(), one.size(), over.size()});
            for (size_t level = 1; level < levels; ++level)
                if (firstAt[level] and secondAt[level])
                    link(d_bendingAcross, one[level], over[level]);
        }
}

// Each point's mass: a third of its triangles' area times the fabric's weight per area.
void BoneClothRig::weigh()
{
    for (std::array<uint32_t, 3> const &triangle : d_triangles)
    {
        glm::vec3 const a = d_points[triangle[0]].rest;
        float const area = 0.5f *
            glm::length(glm::cross(d_points[triangle[1]].rest - a, d_points[triangle[2]].rest - a));
        for (uint32_t const corner : triangle)
            d_points[corner].mass += kFabricDensity * area / 3.0f;
    }
    for (Point &point : d_points)
        point.mass = std::max(point.mass, kMinMass);
}

// Capsules around the body's parts, fitted to the skin (a skirt resting on a thigh, a coat on the
// torso), plus the model's own VRM colliders on humanoid bones (its hair and garment bones carry
// small colliders the cloth need not avoid). Then how much of each collider every point keeps
// clear at rest.
void BoneClothRig::fitColliders(SkinnedModel const &model, SkinSurface const &skin)
{
    struct Part
    {
        std::string_view from;
        std::string_view to; // empty: a sphere
        float            coverage;
    };
    constexpr std::array<Part, 12> kParts{{
        {"hips", "spine", 0.9f},
        {"spine", "head", 0.9f},
        {"head", "", 0.9f},
        {"leftUpperLeg", "leftLowerLeg", 0.85f},
        {"rightUpperLeg", "rightLowerLeg", 0.85f},
        {"leftLowerLeg", "leftFoot", 0.8f},
        {"rightLowerLeg", "rightFoot", 0.8f},
        {"leftUpperArm", "leftLowerArm", 0.8f},
        {"rightUpperArm", "rightLowerArm", 0.8f},
        {"leftLowerArm", "leftHand", 0.8f},
        {"rightLowerArm", "rightHand", 0.8f},
        {"leftFoot", "", 0.8f},
    }};
    std::vector<glm::mat4> const rest = posedNodes(model, model.restPose);
    if (skin.found())
    {
        std::vector<glm::mat4> restPalette;
        computePalette(model, model.restPose, restPalette);
        std::map<int, std::vector<glm::vec3>> regions;
        PrimitiveRange const &range = skin.range();
        for (uint32_t vertex = range.first; vertex != range.first + range.count; ++vertex)
        {
            int const region = skin.region(vertex);
            if (region < 0)
                continue;
            gfx::SkinnedVertex const &skinned = model.mesh.skinnedVertices[vertex];
            regions[region].emplace_back(
                model.rootFix * blendedMatrix(restPalette, skinned.joints, skinned.weights) *
                skinned.position);
        }
        for (Part const &part : kParts)
        {
            std::optional<int> const from = humanBone(model, part.from);
            if (not from)
                continue;
            std::optional<int> const to =
                part.to.empty() ? std::nullopt : humanBone(model, part.to);
            auto const found = regions.find(*from);
            if (found == regions.end() or found->second.size() < 8)
                continue;
            glm::vec3 const start(rest[static_cast<size_t>(*from)][3]);
            Capsule const axis{
                start, to ? glm::vec3(rest[static_cast<size_t>(*to)][3]) : start, 0.0f};
            float const radius =
                surfaceRadius(found->second, axis, Surface::Outermost, part.coverage);
            if (radius >= 0.01f)
                d_colliders.push_back(
                    {*from, to.value_or(-1), glm::vec3(0.0f), glm::vec3(0.0f), radius});
        }
    }
    std::unordered_set<int> human;
    for (auto const &[name, node] : model.humanBones)
        human.insert(node);
    float const rootScale = maxScale(model.rootFix);
    for (SpringCollider const &collider : model.vrm.colliders)
        if (human.contains(collider.node) and collider.radius * rootScale >= 0.01f)
            d_colliders.push_back(
                {collider.node, -1, collider.offset, collider.tail, collider.radius * rootScale});

    d_clearance.assign(d_points.size() * d_colliders.size(), 1.0f);
    for (size_t idx = 0; idx != d_colliders.size(); ++idx)
    {
        Collider const &collider = d_colliders[idx];
        glm::mat4 const &frame = rest[static_cast<size_t>(collider.node)];
        Capsule capsule{
            glm::vec3(frame * glm::vec4(collider.offset, 1.0f)),
            glm::vec3(frame * glm::vec4(collider.tail, 1.0f)),
            collider.radius};
        if (collider.end >= 0)
            capsule = {
                glm::vec3(frame[3]),
                glm::vec3(rest[static_cast<size_t>(collider.end)][3]),
                collider.radius};
        for (size_t point = 0; point != d_points.size(); ++point)
        {
            float const contact = capsule.radius + d_points[point].radius;
            float const distance =
                glm::distance(d_points[point].rest, closestPoint(capsule, d_points[point].rest));
            d_clearance[point * d_colliders.size() + idx] = std::min(distance / contact, 1.0f);
        }
    }
}

} // namespace grphx
