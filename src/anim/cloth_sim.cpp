#include "anim/cloth_sim.hpp"

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"
#include "anim/skin_surface.hpp"
#include "core/log.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/norm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace grphx
{

namespace
{

// A coarse proxy: 3 cm between points is enough to bend a skirt around a leg, and cheap to relax.
constexpr float kCell = 0.03f;
constexpr float kGarmentShare = 0.05f; // share of a primitive's vertices on cloth springs
constexpr float kHairShare = 0.05f;    // more than this is hair, not cloth
constexpr float kMaxRestError = 0.02f; // metres: a binding that moves a vertex this much is dropped
constexpr size_t kClothPoints = 4;

constexpr float kHemDepth = 0.6f; // metres below the waist where a garment swings freely
constexpr int kIterations = 12;
// Dynamics: the hem's spring back to the skinned shape is soft (it swings), the top's stiff.
constexpr float kHeldRate = 80.0f; // per second, at the garment's top
constexpr float kSwingRate = 7.0f; // per second, at the hem
constexpr float kTether = 0.10f;   // metres the hem may stray from its skinned place
constexpr float kDrag = 1.5f;      // per second: air slows the swing
constexpr float kGravity = 9.81f;
constexpr float kMaxStep = 1.0f / 30.0f; // a long frame is simulated as this long
constexpr float kGround = 0.003f;
constexpr float kColliderMargin = 0.006f;

glm::vec3 restPosition(
    SkinnedModel const &model, std::span<glm::mat4 const> palette, gfx::SkinnedVertex const &vertex)
{
    auto const position = glm::vec3(
        model.rootFix * blendedMatrix(palette, vertex.joints, vertex.weights) * vertex.position);
    return position;
}

glm::mat4 restMatrix(std::span<glm::mat4 const> palette, gfx::SkinnedVertex const &vertex)
{
    return blendedMatrix(palette, vertex.joints, vertex.weights);
}

// The vertices of primitives whose material names an explicit skin region are fitted by the
// override, not by the simulation.
std::vector<bool> explicitRegions(SkinnedModel const &model)
{
    std::vector<bool> explicitVertex(model.mesh.skinnedVertices.size(), false);
    for (PrimitiveRange const &range : model.primitives)
        if (range.skinRegion)
            std::fill_n(explicitVertex.begin() + range.first, range.count, true);
    return explicitVertex;
}

// Joint positions in metres, after the root fix.
std::vector<glm::vec3> posedJoints(SkinnedModel const &model, Pose const &pose)
{
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, pose, nodes);
    std::vector<glm::vec3> joints;
    joints.reserve(nodes.size());
    for (glm::mat4 const &node : nodes)
        joints.emplace_back(model.rootFix * node[3]);
    return joints;
}

std::optional<int> humanBone(SkinnedModel const &model, std::string_view name)
{
    auto const found = model.humanBones.find(std::string(name));
    if (found == model.humanBones.end())
        return std::nullopt;
    return found->second;
}

// Capsules around the body's parts, fitted to the skin: a skirt resting on a thigh or a coat on
// the torso. The model's own VRM colliders are added separately (they cover the head and hands).
std::vector<ClothRig::Collider> buildColliders(SkinnedModel const &model, SkinSurface const &skin)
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

    std::vector<ClothRig::Collider> colliders;
    std::vector<glm::mat4> restPalette;
    computePalette(model, model.restPose, restPalette);
    std::vector<glm::vec3> const joints = posedJoints(model, model.restPose);
    std::map<int, std::vector<glm::vec3>> points;
    PrimitiveRange const &range = skin.range();
    for (uint32_t vertex = range.first; vertex != range.first + range.count; ++vertex)
    {
        int const region = skin.region(vertex);
        if (region < 0)
            continue;
        points[region].push_back(
            restPosition(model, restPalette, model.mesh.skinnedVertices[vertex]));
    }
    for (Part const &part : kParts)
    {
        std::optional<int> const from = humanBone(model, part.from);
        if (not from)
            continue;
        std::optional<int> const to = part.to.empty() ? std::nullopt : humanBone(model, part.to);
        auto const found = points.find(*from);
        if (found == points.end() or found->second.size() < 8)
            continue;
        Capsule const axis{
            joints[static_cast<size_t>(*from)],
            to ? joints[static_cast<size_t>(*to)] : joints[static_cast<size_t>(*from)],
            0.0f};
        float const radius = surfaceRadius(found->second, axis, Surface::Outermost, part.coverage);
        if (radius >= 0.01f)
            colliders.push_back({*from, to.value_or(-1), glm::vec3(0.0f), glm::vec3(0.0f), radius});
    }
    return colliders;
}

std::vector<Capsule> bodyCapsules(ClothRig const &rig, std::span<glm::mat4 const> nodes)
{
    std::vector<Capsule> capsules;
    capsules.reserve(rig.colliders().size());
    for (ClothRig::Collider const &collider : rig.colliders())
    {
        if (collider.node < 0 or std::cmp_greater_equal(collider.node, nodes.size()))
            continue;
        glm::mat4 const &frame = nodes[static_cast<size_t>(collider.node)];
        glm::vec3 end(frame[3]);
        glm::vec3 begin = end;
        if (collider.end >= 0 and std::cmp_less(collider.end, nodes.size()))
            end = glm::vec3(nodes[static_cast<size_t>(collider.end)][3]);
        else if (collider.end < 0)
        {
            begin = glm::vec3(frame * glm::vec4(collider.offset, 1.0f));
            end = glm::vec3(frame * glm::vec4(collider.tail, 1.0f));
        }
        capsules.push_back({begin, end, collider.radius});
    }
    return capsules;
}

} // namespace

ClothRig ClothRig::build(SkinnedModel const &model, SkinSurface const &skin)
{
    ClothRig rig;
    if (not skin.found() or model.mesh.skinnedVertices.empty() or model.vrm.springs.empty())
        return rig;
    std::vector<bool> const clothSprings = springJoints(
        model, [](SpringChain const &chain) { return not isHair(chain) and not isTissue(chain); });
    if (std::ranges::none_of(clothSprings, [](bool moved) { return moved; }))
        return rig;
    std::vector<bool> const hairSprings = springJoints(model, isHair);
    std::vector<bool> const explicitVertex = explicitRegions(model);
    std::vector<gfx::SkinnedVertex> const &vertices = model.mesh.skinnedVertices;

    std::vector<glm::mat4> restPalette;
    computePalette(model, model.restPose, restPalette);
    std::vector<glm::vec3> restPositions(vertices.size());
    for (uint32_t vertex = 0; vertex != vertices.size(); ++vertex)
        restPositions[vertex] = restPosition(model, restPalette, vertices[vertex]);
    std::vector<glm::vec3> const joints = posedJoints(model, model.restPose);
    // Only garments from the waist down: a skirt, a coat's lower half. The bodice keeps its own
    // weights, which follow the shoulders and arms better than a coarse proxy can.
    float waist = std::numeric_limits<float>::max();
    if (std::optional<int> const hips = humanBone(model, "hips"))
        waist = joints[static_cast<size_t>(*hips)].y;

    // A primitive with cloth springs on a noticeable share of its vertices is a loose garment:
    // simulate all of it that stands away from the skin, including the vertices weighted to the
    // body (a long skirt's waist) so the whole surface follows one proxy. A primitive's own
    // tight vertices still follow the body.
    std::vector<bool> clothVertex(vertices.size(), false);
    for (PrimitiveRange const &range : model.primitives)
    {
        size_t moved = 0;
        for (uint32_t vertex = range.first; vertex != range.first + range.count; ++vertex)
            if (jointShare(vertices[vertex], clothSprings) >= kHairShare)
                ++moved;
        if (static_cast<float>(moved) < kGarmentShare * static_cast<float>(range.count))
            continue;
        std::fill_n(clothVertex.begin() + range.first, range.count, true);
    }

    // Loose garment vertices: part of a loose garment, not hair, not tight against the skin, and
    // not covered by an explicit binding.
    std::vector<uint32_t> loose;
    loose.reserve(vertices.size() / 4);
    for (uint32_t vertex = 0; vertex != vertices.size(); ++vertex)
    {
        if (not clothVertex[vertex] or explicitVertex[vertex] or not skin.drawn(vertex) or
            skin.onSkin(vertex) or restPositions[vertex].y > waist + 0.10f)
            continue;
        if (jointShare(vertices[vertex], hairSprings) >= kHairShare)
            continue;
        // Bind the whole lower garment, including its tight waist: an edge between a simulated
        // and a bone-skinned vertex would tear when the skirt falls away from the body.
        loose.push_back(vertex);
    }
    if (loose.size() < 40)
        return rig;
    rig.d_base = static_cast<uint32_t>(model.palette.size());

    // One proxy per cell, the vertex carrying the most cloth spring weight representing it.
    std::map<std::array<int, 3>, std::pair<uint32_t, float>> cells;
    for (uint32_t const vertex : loose)
    {
        glm::vec3 const rest = restPositions[vertex];
        std::array<int, 3> const cell{
            static_cast<int>(std::floor(rest.x / kCell)),
            static_cast<int>(std::floor(rest.y / kCell)),
            static_cast<int>(std::floor(rest.z / kCell))};
        float const share = jointShare(vertices[vertex], clothSprings);
        auto const found = cells.find(cell);
        if (found == cells.end() or share > found->second.second)
            cells[cell] = {vertex, share};
    }
    rig.d_proxies.reserve(cells.size());
    std::map<std::array<int, 3>, uint32_t> cellProxy;
    for (auto const &[cell, representative] : cells)
    {
        Proxy proxy;
        gfx::SkinnedVertex const &vertex = vertices[representative.first];
        proxy.rest = restPositions[representative.first];
        proxy.base = restMatrix(restPalette, vertex);
        proxy.follow = {vertex.joints, vertex.weights, vertex.position};
        proxy.freedom = std::clamp((waist - proxy.rest.y) / kHemDepth, 0.0f, 1.0f);
        cellProxy[cell] = static_cast<uint32_t>(rig.d_proxies.size());
        rig.d_proxies.push_back(proxy);
    }

    // Links follow the garment's own edges: a mesh edge joins the proxies of its corners. Picking
    // links by proximity instead let a coat's rings slide down each other, because the first
    // links found around a point are the ones beside it, not the ones below it.
    std::vector<int> proxyOfVertex(vertices.size(), -1);
    for (uint32_t const vertex : loose)
    {
        glm::vec3 const rest = restPositions[vertex];
        std::array<int, 3> const cell{
            static_cast<int>(std::floor(rest.x / kCell)),
            static_cast<int>(std::floor(rest.y / kCell)),
            static_cast<int>(std::floor(rest.z / kCell))};
        auto const found = cellProxy.find(cell);
        if (found != cellProxy.end())
            proxyOfVertex[vertex] = static_cast<int>(found->second);
    }
    std::unordered_set<uint64_t> linked;
    auto const addLink = [&](size_t first, size_t second)
    {
        if (first == second)
            return;
        if (second < first)
            std::swap(first, second);
        uint64_t const key = static_cast<uint64_t>(first) | (static_cast<uint64_t>(second) << 32);
        if (not linked.insert(key).second)
            return;
        float const length = glm::distance(rig.d_proxies[first].rest, rig.d_proxies[second].rest);
        if (length <= 1e-5f)
            return;
        rig.d_links.push_back(
            {static_cast<uint32_t>(first), static_cast<uint32_t>(second), length});
    };
    for (size_t idx = 0; idx + 2 < model.mesh.indices.size(); idx += 3)
    {
        std::array<uint32_t, 3> proxiesOfCorner{};
        size_t corners = 0;
        for (size_t corner = 0; corner != 3; ++corner)
        {
            uint32_t const vertex = model.mesh.indices[idx + corner];
            if (vertex >= proxyOfVertex.size())
                continue;
            int const proxy = proxyOfVertex[vertex];
            if (proxy >= 0)
                proxiesOfCorner[corners++] = static_cast<uint32_t>(proxy);
        }
        for (size_t first = 0; first != corners; ++first)
            for (size_t second = first + 1; second != corners; ++second)
                addLink(proxiesOfCorner[first], proxiesOfCorner[second]);
    }

    // A proxy no edge reaches (a cell between rows) still has to follow its neighbours.
    std::vector<size_t> degree(rig.d_proxies.size(), 0);
    for (ClothRig::Link const &link : rig.d_links)
    {
        ++degree[link.first];
        ++degree[link.second];
    }
    for (size_t idx = 0; idx != rig.d_proxies.size(); ++idx)
        if (degree[idx] == 0)
        {
            size_t nearest = idx;
            float best = std::numeric_limits<float>::max();
            for (size_t other = 0; other != rig.d_proxies.size(); ++other)
                if (other != idx)
                {
                    float const distance =
                        glm::distance(rig.d_proxies[idx].rest, rig.d_proxies[other].rest);
                    if (distance < best)
                    {
                        best = distance;
                        nearest = other;
                    }
                }
            if (nearest != idx)
                addLink(idx, nearest);
        }

    // Bind each loose vertex to its four nearest proxies.
    rig.d_influences.assign(vertices.size(), {});
    size_t bound = 0;
    float scale = glm::length(glm::vec3(model.rootFix[1]));
    for (uint32_t const vertex : loose)
    {
        std::array<uint32_t, kClothPoints> nearest{};
        std::array<float, kClothPoints> distances{};
        distances.fill(std::numeric_limits<float>::max());
        for (size_t proxy = 0; proxy != rig.d_proxies.size(); ++proxy)
        {
            float const distance = glm::distance2(restPositions[vertex], rig.d_proxies[proxy].rest);
            // Insert into the short list of nearest proxies.
            for (size_t slot = 0; slot != kClothPoints; ++slot)
                if (distance < distances[slot])
                {
                    for (size_t shift = kClothPoints - 1; shift > slot; --shift)
                    {
                        distances[shift] = distances[shift - 1];
                        nearest[shift] = nearest[shift - 1];
                    }
                    distances[slot] = distance;
                    nearest[slot] = static_cast<uint32_t>(proxy);
                    break;
                }
        }
        glm::vec4 weights(0.0f);
        float total = 0.0f;
        for (size_t slot = 0; slot != kClothPoints; ++slot)
        {
            if (distances[slot] == std::numeric_limits<float>::max())
                continue;
            // Strongly favour the closest points: blending across a limb from opposite sides
            // would put the vertex inside it.
            weights[static_cast<glm::length_t>(slot)] =
                1.0f / (distances[slot] * distances[slot] + 1e-6f);
            total += weights[static_cast<glm::length_t>(slot)];
        }
        if (total <= 0.0f)
            continue;
        weights /= total;
        glm::mat4 clothRest(0.0f);
        for (size_t slot = 0; slot != kClothPoints; ++slot)
            clothRest +=
                rig.d_proxies[nearest[slot]].base * weights[static_cast<glm::length_t>(slot)];
        float const error = glm::length(
            glm::vec3(clothRest * vertices[vertex].position) -
            glm::vec3(restMatrix(restPalette, vertices[vertex]) * vertices[vertex].position));
        if (error * scale > kMaxRestError)
            continue; // the proxy cannot reproduce this vertex at rest; leave it skinned
        gfx::ClothInfluence &influence = rig.d_influences[vertex];
        for (size_t slot = 0; slot != kClothPoints; ++slot)
        {
            influence.joints[slot] = rig.d_base + nearest[slot];
            influence.weights[static_cast<glm::length_t>(slot)] =
                weights[static_cast<glm::length_t>(slot)];
        }
        rig.d_restError = std::max(rig.d_restError, error * scale);
        ++bound;
    }

    rig.d_colliders = buildColliders(model, skin);
    // The model's own colliders, on humanoid bones only: its hair and garment bones carry small
    // colliders the cloth does not need to avoid.
    std::vector<bool> humanNode(model.parents.size(), false);
    for (auto const &[name, node] : model.humanBones)
        humanNode[static_cast<size_t>(node)] = true;
    float const rootScale = maxScale(model.rootFix);
    for (SpringCollider const &collider : model.vrm.colliders)
        if (collider.node >= 0 and std::cmp_less(collider.node, humanNode.size()) and
            humanNode[static_cast<size_t>(collider.node)] and collider.radius * rootScale >= 0.01f)
            rig.d_colliders.push_back(
                {collider.node, -1, collider.offset, collider.tail, collider.radius * rootScale});
    {
        std::vector<glm::mat4> const restNodes = posedNodes(model, model.restPose);
        std::vector<Capsule> const capsules = bodyCapsules(rig, restNodes);
        rig.d_clearance.assign(static_cast<size_t>(rig.d_proxies.size()) * capsules.size(), 1.0f);
        for (size_t proxy = 0; proxy != rig.d_proxies.size(); ++proxy)
            for (size_t idx = 0; idx != capsules.size(); ++idx)
            {
                float const contact = capsules[idx].radius;
                if (contact <= 1e-6f)
                    continue;
                float const distance = glm::distance(
                    rig.d_proxies[proxy].rest,
                    closestPoint(capsules[idx], rig.d_proxies[proxy].rest));
                rig.d_clearance[proxy * capsules.size() + idx] = std::min(distance / contact, 1.0f);
            }
    }
    log::info(
        "  Cloth: {} proxies from {} loose vertices, {} bound, {} links, {} colliders"
        " (rest error {:.1f} cm)",
        rig.d_proxies.size(),
        loose.size(),
        bound,
        rig.d_links.size(),
        rig.d_colliders.size(),
        100.0f * rig.d_restError);
    return rig;
}

gfx::ClothInfluence const *ClothRig::influence(uint32_t vertex) const
{
    if (vertex >= d_influences.size())
        return nullptr;
    gfx::ClothInfluence const &influence = d_influences[vertex];
    if (influence.weights.x + influence.weights.y + influence.weights.z + influence.weights.w ==
        0.0f)
        return nullptr;
    return &influence;
}

size_t ClothRig::boundVertices() const
{
    return static_cast<size_t>(std::ranges::count_if(
        d_influences,
        [](gfx::ClothInfluence const &influence)
        {
            return influence.weights.x + influence.weights.y + influence.weights.z +
                influence.weights.w >
                0.0f;
        }));
}

void ClothRig::writeRestJoints(SkinnedModel const &, std::vector<glm::mat4> &palette) const
{
    if (empty())
        return;
    palette.resize(std::max(palette.size(), static_cast<size_t>(d_base) + d_proxies.size()));
    for (size_t idx = 0; idx != d_proxies.size(); ++idx)
        palette[d_base + idx] = d_proxies[idx].base;
}

void ClothRig::writeJoints(
    SkinnedModel const &model,
    std::span<glm::mat4 const> posePalette,
    std::span<glm::vec3 const> positions,
    std::vector<glm::mat4> &palette) const
{
    if (empty())
        return;
    // `palette` and `posePalette` may be the same vector; compute before it grows.
    std::vector<glm::mat4> matrices;
    matrices.reserve(d_proxies.size());
    glm::mat3 const inverseRoot(glm::inverse(model.rootFix));
    for (size_t idx = 0; idx != d_proxies.size(); ++idx)
    {
        Proxy const &proxy = d_proxies[idx];
        glm::mat4 const skin =
            blendedMatrix(posePalette, proxy.follow.joints, proxy.follow.weights);
        glm::vec3 const target = glm::vec3(model.rootFix * skin * proxy.follow.bindPosition);
        glm::vec3 const delta =
            positions.size() == d_proxies.size() ? positions[idx] - target : glm::vec3(0.0f);
        matrices.push_back(glm::translate(glm::mat4(1.0f), inverseRoot * delta) * skin);
    }
    palette.resize(std::max(palette.size(), static_cast<size_t>(d_base) + d_proxies.size()));
    for (size_t idx = 0; idx != d_proxies.size(); ++idx)
        palette[d_base + idx] = matrices[idx];
}

ClothSim::ClothSim(ClothRig const &rig)
{
    reset(rig);
}

void ClothSim::reset(ClothRig const &rig)
{
    d_world.clear();
    d_previous.clear();
    d_positions.clear();
    for (ClothRig::Proxy const &proxy : rig.proxies())
        d_positions.push_back(proxy.rest);
}

void ClothSim::update(
    ClothRig const &rig,
    SkinnedModel const &model,
    std::span<glm::mat4 const> palette,
    std::span<glm::mat4 const> nodes,
    glm::mat4 const &placement,
    float dt)
{
    if (rig.empty())
        return;
    if (d_positions.size() != rig.size())
        reset(rig);

    std::vector<ClothRig::Proxy> const &proxies = rig.proxies();
    d_positions.resize(proxies.size());
    for (size_t idx = 0; idx != proxies.size(); ++idx)
    {
        ClothRig::Proxy const &proxy = proxies[idx];
        glm::mat4 const skin = blendedMatrix(palette, proxy.follow.joints, proxy.follow.weights);
        d_positions[idx] = glm::vec3(model.rootFix * skin * proxy.follow.bindPosition);
    }
    if (dt > 0.0f)
        swing(rig, placement, std::min(dt, kMaxStep));

    // Collisions and links are solved as position projections from the skinned shape: the
    // garment already hangs the way it was authored, and only a leg or the ground moves it.
    std::vector<Capsule> const capsules = bodyCapsules(rig, nodes);
    bool const calibrated = rig.clearance().size() == proxies.size() * capsules.size();
    for (int iteration = 0; iteration != kIterations; ++iteration)
    {
        for (ClothRig::Link const &link : rig.d_links)
        {
            glm::vec3 const delta = d_positions[link.second] - d_positions[link.first];
            float const length = glm::length(delta);
            if (length < 1e-5f)
                continue;
            glm::vec3 const correction = delta * ((length - link.length) / length);
            d_positions[link.first] += correction * 0.5f;
            d_positions[link.second] -= correction * 0.5f;
        }
        for (size_t idx = 0; idx != proxies.size(); ++idx)
        {
            for (size_t idx2 = 0; idx2 != capsules.size(); ++idx2)
            {
                Capsule const &capsule = capsules[idx2];
                glm::vec3 const centre = closestPoint(capsule, d_positions[idx]);
                glm::vec3 const offset = d_positions[idx] - centre;
                float const distance = glm::length(offset);
                float const allowance =
                    calibrated ? rig.clearance()[idx * capsules.size() + idx2] : 1.0f;
                float const separation = (capsule.radius + kColliderMargin) * allowance;
                if (distance >= separation)
                    continue;
                glm::vec3 const outward =
                    distance > 1e-5f ? offset / distance : glm::vec3(0.0f, 1.0f, 0.0f);
                d_positions[idx] += outward * (separation - distance);
            }
            d_positions[idx].y = std::max(d_positions[idx].y, kGround);
        }
    }
    if (dt <= 0.0f)
        return;
    d_world.resize(d_positions.size());
    for (size_t idx = 0; idx != d_positions.size(); ++idx)
        d_world[idx] = glm::vec3(placement * glm::vec4(d_positions[idx], 1.0f));
}

void ClothSim::swing(ClothRig const &rig, glm::mat4 const &placement, float dt)
{
    std::vector<ClothRig::Proxy> const &proxies = rig.proxies();
    if (d_world.size() != proxies.size()) // the first step: start at rest, on the goal
    {
        d_world.resize(proxies.size());
        for (size_t idx = 0; idx != proxies.size(); ++idx)
            d_world[idx] = glm::vec3(placement * glm::vec4(d_positions[idx], 1.0f));
        d_previous = d_world;
        return;
    }
    glm::mat4 const toModel = glm::inverse(placement);
    float const keep = std::exp(-kDrag * dt);
    glm::vec3 const fall(0.0f, -kGravity * dt * dt, 0.0f);
    for (size_t idx = 0; idx != proxies.size(); ++idx)
    {
        float const freedom = proxies[idx].freedom;
        glm::vec3 const goal(placement * glm::vec4(d_positions[idx], 1.0f));
        glm::vec3 const current = d_world[idx];
        // Verlet: the last step's motion carries on, and the point falls.
        glm::vec3 next = current + (current - d_previous[idx]) * keep + fall * freedom;
        float const rate = glm::mix(kHeldRate, kSwingRate, freedom);
        next = glm::mix(next, goal, 1.0f - std::exp(-rate * dt));
        glm::vec3 const away = next - goal;
        float const reach = kTether * freedom;
        if (float const distance = glm::length(away); distance > reach)
            next = goal + (distance > 1e-6f ? away * (reach / distance) : glm::vec3(0.0f));
        d_previous[idx] = current;
        d_positions[idx] = glm::vec3(toModel * glm::vec4(next, 1.0f));
    }
}

void ClothSim::writeJoints(
    ClothRig const &rig,
    SkinnedModel const &model,
    std::span<glm::mat4 const> posePalette,
    std::vector<glm::mat4> &palette) const
{
    if (rig.empty())
        return;
    rig.writeJoints(model, posePalette, d_positions, palette);
}

ClothPenetration clothPenetration(
    ClothRig const &rig,
    SkinnedModel const &,
    std::span<glm::mat4 const> nodes,
    std::span<glm::vec3 const> positions)
{
    std::vector<Capsule> const capsules = bodyCapsules(rig, nodes);
    std::span<float const> const clearance = rig.clearance();
    bool const calibrated = clearance.size() == positions.size() * capsules.size();
    ClothPenetration result;
    for (size_t point = 0; point != positions.size(); ++point)
        for (size_t idx = 0; idx != capsules.size(); ++idx)
        {
            Capsule const &capsule = capsules[idx];
            float const allowance = calibrated ? clearance[point * capsules.size() + idx] : 1.0f;
            float const depth = capsule.radius * allowance -
                glm::distance(positions[point], closestPoint(capsule, positions[point]));
            if (depth <= 0.005f)
                continue;
            ++result.points;
            result.deepest = std::max(result.deepest, depth);
            break;
        }
    return result;
}

} // namespace grphx
