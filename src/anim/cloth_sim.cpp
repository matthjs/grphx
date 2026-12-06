#include "anim/cloth_sim.hpp"

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"
#include "anim/skin_surface.hpp"
#include "core/log.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/norm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <set>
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
constexpr int kIterations = 12;   // the static fit's relaxation passes

// The garment's build.
constexpr float kBendOpposite = -0.5f; // cosine: neighbours at least 120 degrees apart
constexpr float kFabricDensity = 0.3f; // kilograms per square metre: a coat's wool
constexpr float kMinMass = 1e-5f;      // kilograms
constexpr float kHeldFreedom = 0.08f;  // points this close to the top are held by the body
constexpr float kTetherSlack = 1.03f;  // a hanging point may straighten its path this much
constexpr float kBlendRadius = 0.12f;  // metres: a point's skin moves as the cloth this close
constexpr size_t kBindHops = 3;        // a vertex binds to points this many links from its own
constexpr size_t kLayerHops = 4;       // closer along the garment than this is the same layer
constexpr float kLayerGap = 0.05f;     // metres: layers closer than this move together

// The simulation. The constraints treat every free point as of unit mass, so the cloth's
// response doesn't depend on its cell size; compliances are in metres per newton per kilogram.
constexpr float kSubstep = 1.0f / 600.0f; // seconds: small steps make a stiff cloth stable
constexpr int kMaxSubsteps = 24;
constexpr float kMaxStep = 1.0f / 20.0f;   // a longer frame is simulated as this long
constexpr float kStretchCompliance = 0.0f; // the edges don't stretch
constexpr float kBendCompliance = 5e-7f;
constexpr float kLayerCompliance = 1e-4f;
// The drive back to the animated shape: stiff near the held top, loose at the hem. Its
// stiffness is an acceleration per metre of distance (1 / compliance).
constexpr float kHeldDrive = 900.0f;
constexpr float kHemDrive = 40.0f;
constexpr float kDriveDamping = 0.35f; // of critical: the hem swings and settles
constexpr float kMaxStray = 0.25f;     // metres the hem may stray from its animated place
constexpr float kDamping = 0.6f;       // per second, on each point's own velocity
constexpr float kAirDrag = 0.15f;      // N s^2 / m^4: half the air density times the drag
constexpr float kBodyFriction = 0.25f;
constexpr float kGroundFriction = 0.6f;
constexpr float kGravity = 9.81f;
constexpr int kTurnIterations = 4;        // per frame, from the last frame's turn
constexpr int kTurnSettleIterations = 30; // from the bone's, after a reset
constexpr float kTeleport = 0.6f; // metres a point may jump in a frame before the cloth resets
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

// Every point's neighbourhood along the garment: the points at most `hops` links away (itself
// included).
std::vector<std::vector<uint32_t>> ClothRig::neighbourhoods(size_t hops) const
{
    std::vector<std::vector<uint32_t>> linked(d_proxies.size());
    for (Link const &link : d_links)
    {
        linked[link.first].push_back(link.second);
        linked[link.second].push_back(link.first);
    }
    std::vector<std::vector<uint32_t>> result(d_proxies.size());
    std::vector<size_t> seen(d_proxies.size(), std::numeric_limits<size_t>::max());
    for (uint32_t start = 0; start != d_proxies.size(); ++start)
    {
        std::vector<uint32_t> &found = result[start];
        found.push_back(start);
        seen[start] = start;
        size_t ring = 0;
        for (size_t hop = 0; hop != hops; ++hop)
        {
            size_t const end = found.size();
            for (size_t idx = ring; idx != end; ++idx)
                for (uint32_t const next : linked[found[idx]])
                    if (seen[next] != start)
                    {
                        seen[next] = start;
                        found.push_back(next);
                    }
            ring = end;
        }
    }
    return result;
}

// Layers: a point near another that is far from it along the garment (a lining under a coat, two
// overlapping panels) is held at its distance, softly, so the layers move together instead of
// one showing through the other.
void ClothRig::addLayers(ClothRig &rig)
{
    std::vector<std::vector<uint32_t>> const near = rig.neighbourhoods(kLayerHops);
    std::map<std::array<int, 3>, std::vector<uint32_t>> grid;
    auto const cellOf = [](glm::vec3 const &point)
    {
        return std::array<int, 3>{
            static_cast<int>(std::floor(point.x / kLayerGap)),
            static_cast<int>(std::floor(point.y / kLayerGap)),
            static_cast<int>(std::floor(point.z / kLayerGap))};
    };
    for (uint32_t idx = 0; idx != rig.d_proxies.size(); ++idx)
        grid[cellOf(rig.d_proxies[idx].rest)].push_back(idx);
    for (uint32_t idx = 0; idx != rig.d_proxies.size(); ++idx)
    {
        glm::vec3 const rest = rig.d_proxies[idx].rest;
        std::array<int, 3> const cell = cellOf(rest);
        uint32_t closest = idx;
        float best = kLayerGap;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz)
                {
                    auto const found = grid.find({cell[0] + dx, cell[1] + dy, cell[2] + dz});
                    if (found == grid.end())
                        continue;
                    for (uint32_t const other : found->second)
                    {
                        float const distance = glm::distance(rest, rig.d_proxies[other].rest);
                        if (other <= idx or distance >= best or
                            std::ranges::find(near[idx], other) != near[idx].end())
                            continue;
                        best = distance;
                        closest = other;
                    }
                }
        if (closest != idx) // the nearest point of another layer
            rig.d_layers.push_back({idx, closest, std::max(best, 1e-4f)});
    }
}

// The points whose motion each point's skin follows: all within kBlendRadius at rest, on any
// layer, weighted by a falloff. Layers lying close together then move as one where they are
// skinned, even when their points part by more than the gap between them.
void ClothRig::blendAround(ClothRig &rig)
{
    std::map<std::array<int, 3>, std::vector<uint32_t>> grid;
    auto const cellOf = [](glm::vec3 const &point)
    {
        return std::array<int, 3>{
            static_cast<int>(std::floor(point.x / kBlendRadius)),
            static_cast<int>(std::floor(point.y / kBlendRadius)),
            static_cast<int>(std::floor(point.z / kBlendRadius))};
    };
    for (uint32_t idx = 0; idx != rig.d_proxies.size(); ++idx)
        grid[cellOf(rig.d_proxies[idx].rest)].push_back(idx);
    rig.d_blend.assign(rig.d_proxies.size(), {});
    for (uint32_t idx = 0; idx != rig.d_proxies.size(); ++idx)
    {
        glm::vec3 const rest = rig.d_proxies[idx].rest;
        std::array<int, 3> const cell = cellOf(rest);
        std::vector<std::pair<uint32_t, float>> &around = rig.d_blend[idx];
        float total = 0.0f;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz)
                {
                    auto const found = grid.find({cell[0] + dx, cell[1] + dy, cell[2] + dz});
                    if (found == grid.end())
                        continue;
                    for (uint32_t const other : found->second)
                    {
                        float const distance =
                            glm::distance(rest, rig.d_proxies[other].rest) / kBlendRadius;
                        if (distance >= 1.0f)
                            continue;
                        float const fall = (1.0f - distance * distance);
                        around.emplace_back(other, fall * fall);
                        total += fall * fall;
                    }
                }
        for (auto &[other, weight] : around)
            weight /= total;
    }
}

// Bending: a link across each point, between two of its neighbours on roughly opposite sides, so
// the garment resists folding along that line without being stiff against stretching twice.
void ClothRig::addBends(ClothRig &rig)
{
    std::vector<std::vector<uint32_t>> neighbours(rig.d_proxies.size());
    std::unordered_set<uint64_t> taken;
    auto const key = [](uint32_t first, uint32_t second)
    {
        if (second < first)
            std::swap(first, second);
        return static_cast<uint64_t>(first) | (static_cast<uint64_t>(second) << 32);
    };
    for (Link const &link : rig.d_links)
    {
        neighbours[link.first].push_back(link.second);
        neighbours[link.second].push_back(link.first);
        taken.insert(key(link.first, link.second));
    }
    for (size_t centre = 0; centre != neighbours.size(); ++centre)
    {
        glm::vec3 const middle = rig.d_proxies[centre].rest;
        std::vector<uint32_t> const &around = neighbours[centre];
        for (size_t first = 0; first != around.size(); ++first)
            for (size_t second = first + 1; second != around.size(); ++second)
            {
                glm::vec3 const one = rig.d_proxies[around[first]].rest - middle;
                glm::vec3 const other = rig.d_proxies[around[second]].rest - middle;
                float const lengths = glm::length(one) * glm::length(other);
                if (lengths <= 1e-10f or glm::dot(one, other) > kBendOpposite * lengths)
                    continue;
                if (not taken.insert(key(around[first], around[second])).second)
                    continue;
                rig.d_bends.push_back({around[first], around[second], glm::length(one - other)});
            }
    }
}

// Each point's mass: a third of its triangles' area, times the fabric's weight per area.
void ClothRig::weigh(ClothRig &rig)
{
    for (std::array<uint32_t, 3> const &triangle : rig.d_triangles)
    {
        glm::vec3 const a = rig.d_proxies[triangle[0]].rest;
        float const area = 0.5f *
            glm::length(glm::cross(
                rig.d_proxies[triangle[1]].rest - a, rig.d_proxies[triangle[2]].rest - a));
        for (uint32_t const corner : triangle)
            rig.d_proxies[corner].mass += kFabricDensity * area / 3.0f;
    }
    for (Proxy &proxy : rig.d_proxies)
        proxy.mass = std::max(proxy.mass, kMinMass);
}

// The garment's top is held by the body; every other point hangs from its nearest held point,
// measured along the links (a long-range attachment).
void ClothRig::hang(ClothRig &rig)
{
    size_t const count = rig.d_proxies.size();
    float const top = std::ranges::min(rig.d_proxies, {}, &Proxy::freedom).freedom;
    std::vector<std::vector<std::pair<uint32_t, float>>> neighbours(count);
    for (Link const &link : rig.d_links)
    {
        neighbours[link.first].emplace_back(link.second, link.length);
        neighbours[link.second].emplace_back(link.first, link.length);
    }
    using Entry = std::pair<float, uint32_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
    std::vector<float> distance(count, std::numeric_limits<float>::max());
    for (uint32_t idx = 0; idx != count; ++idx)
    {
        Proxy &proxy = rig.d_proxies[idx];
        proxy.held = proxy.freedom <= top + kHeldFreedom;
        proxy.anchor = idx;
        if (not proxy.held)
            continue;
        distance[idx] = 0.0f;
        open.emplace(0.0f, idx);
    }
    while (not open.empty())
    {
        auto const [reached, idx] = open.top();
        open.pop();
        if (reached > distance[idx])
            continue;
        for (auto const &[next, length] : neighbours[idx])
            if (reached + length < distance[next])
            {
                distance[next] = reached + length;
                rig.d_proxies[next].anchor = rig.d_proxies[idx].anchor;
                open.emplace(distance[next], next);
            }
    }
    for (uint32_t idx = 0; idx != count; ++idx)
    {
        Proxy &proxy = rig.d_proxies[idx];
        if (distance[idx] == std::numeric_limits<float>::max()) // not connected to the top
            proxy.anchor = idx;
        proxy.hang = proxy.anchor == idx ? 0.0f : distance[idx] * kTetherSlack;
    }
}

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
    std::set<std::array<uint32_t, 3>> triangles;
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
        if (corners == 3)
        {
            std::array<uint32_t, 3> triangle = proxiesOfCorner;
            std::ranges::sort(triangle);
            if (triangle[0] != triangle[1] and triangle[1] != triangle[2])
                triangles.insert(triangle);
        }
    }
    rig.d_triangles.assign(triangles.begin(), triangles.end());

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

    addBends(rig);
    addLayers(rig);
    blendAround(rig);
    weigh(rig);
    hang(rig);

    // Bind each loose vertex to the four nearest proxies along its own sheet (around its cell's
    // proxy: the nearest in space may be on a flap across a slit, which follows other bones),
    // with weights that fade to nothing at the fifth, so the binding changes smoothly over the
    // garment and nearby vertices move alike.
    std::vector<std::vector<uint32_t>> const sheet = rig.neighbourhoods(kBindHops);
    rig.d_influences.assign(vertices.size(), {});
    size_t bound = 0;
    float scale = glm::length(glm::vec3(model.rootFix[1]));
    constexpr size_t kCandidates = kClothPoints + 1;
    for (uint32_t const vertex : loose)
    {
        if (proxyOfVertex[vertex] < 0)
            continue;
        std::array<uint32_t, kCandidates> nearest{};
        std::array<float, kCandidates> distances{};
        distances.fill(std::numeric_limits<float>::max());
        for (uint32_t const proxy : sheet[static_cast<size_t>(proxyOfVertex[vertex])])
        {
            float const distance = glm::distance2(restPositions[vertex], rig.d_proxies[proxy].rest);
            // Insert into the short list of nearest proxies.
            for (size_t slot = 0; slot != kCandidates; ++slot)
                if (distance < distances[slot])
                {
                    for (size_t shift = kCandidates - 1; shift > slot; --shift)
                    {
                        distances[shift] = distances[shift - 1];
                        nearest[shift] = nearest[shift - 1];
                    }
                    distances[slot] = distance;
                    nearest[slot] = proxy;
                    break;
                }
        }
        float const reach = distances[kClothPoints] == std::numeric_limits<float>::max()
            ? 4.0f * distances[0] + 1e-4f
            : distances[kClothPoints] + 1e-8f;
        glm::vec4 weights(0.0f);
        float total = 0.0f;
        for (size_t slot = 0; slot != kClothPoints; ++slot)
        {
            if (distances[slot] == std::numeric_limits<float>::max())
                continue;
            float const fade = 1.0f - distances[slot] / reach; // squared distances
            weights[static_cast<glm::length_t>(slot)] = fade * fade + 1e-6f;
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
        "  Cloth: {} proxies from {} loose vertices, {} bound, {} links ({} bends, {} between"
        " layers), {} colliders (rest error {:.1f} cm)",
        rig.d_proxies.size(),
        loose.size(),
        bound,
        rig.d_links.size(),
        rig.d_bends.size(),
        rig.d_layers.size(),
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
    std::span<glm::vec3 const> positions,
    std::span<glm::quat const> turns,
    std::vector<glm::mat4> &palette) const
{
    if (empty())
        return;
    palette.resize(std::max(palette.size(), static_cast<size_t>(d_base) + d_proxies.size()));
    glm::mat4 const inverseRoot = glm::inverse(model.rootFix);
    bool const moved = positions.size() == d_proxies.size() and turns.size() == d_proxies.size();
    for (size_t idx = 0; idx != d_proxies.size(); ++idx)
    {
        Proxy const &proxy = d_proxies[idx];
        if (not moved)
        {
            palette[d_base + idx] = proxy.base;
            continue;
        }
        // From the rest shape: turn about the point's rest place, then move it to its place.
        glm::mat4 const change = glm::translate(glm::mat4(1.0f), positions[idx]) *
            glm::mat4_cast(turns[idx]) * glm::translate(glm::mat4(1.0f), -proxy.rest);
        palette[d_base + idx] = inverseRoot * change * model.rootFix * proxy.base;
    }
}

ClothSim::ClothSim(ClothRig const &rig)
{
    reset(rig);
}

void ClothSim::reset(ClothRig const &rig)
{
    d_world.clear();
    d_velocity.clear();
    d_goal.clear();
    d_capsules.clear();
    d_turns.clear();
    d_shown.clear();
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

    // The animated shape: each point at its representative's skinned place.
    std::vector<ClothRig::Proxy> const &proxies = rig.proxies();
    std::vector<glm::vec3> goal(proxies.size());
    for (size_t idx = 0; idx != proxies.size(); ++idx)
    {
        ClothRig::Proxy const &proxy = proxies[idx];
        glm::mat4 const skin = blendedMatrix(palette, proxy.follow.joints, proxy.follow.weights);
        goal[idx] = glm::vec3(model.rootFix * skin * proxy.follow.bindPosition);
    }
    std::vector<Capsule> capsules = bodyCapsules(rig, nodes);
    // Each point's bone rotation from rest, in the model: where its turn starts after a reset.
    std::vector<glm::quat> bones;
    if (d_turns.size() != proxies.size())
    {
        glm::mat4 const inverseRoot = glm::inverse(model.rootFix);
        bones.reserve(proxies.size());
        for (ClothRig::Proxy const &proxy : proxies)
        {
            glm::mat3 const turn(
                model.rootFix * blendedMatrix(palette, proxy.follow.joints, proxy.follow.weights) *
                glm::inverse(proxy.base) * inverseRoot);
            bones.push_back(
                glm::normalize(
                    glm::quat_cast(
                        glm::mat3(
                            glm::normalize(turn[0]),
                            glm::normalize(turn[1]),
                            glm::normalize(turn[2])))));
        }
    }

    // A jump no motion makes (a cut, a respawn, a turned view) starts over from the static fit.
    bool live =
        dt > 0.0f and d_world.size() == proxies.size() and d_capsules.size() == capsules.size();
    for (size_t idx = 0; live and idx != proxies.size(); ++idx)
        live = glm::distance(d_goal[idx], glm::vec3(placement * glm::vec4(goal[idx], 1.0f))) <
            kTeleport;
    if (not live) // the static fit, which the simulation then starts from
    {
        d_positions = goal;
        fit(rig, capsules);
        show(rig, bones);
        if (dt <= 0.0f)
            return;
        d_world.resize(proxies.size());
        for (size_t idx = 0; idx != proxies.size(); ++idx)
            d_world[idx] = glm::vec3(placement * glm::vec4(d_positions[idx], 1.0f));
        d_velocity.assign(proxies.size(), glm::vec3(0.0f));
    }

    // Into the world, where momentum and the air are.
    for (glm::vec3 &point : goal)
        point = glm::vec3(placement * glm::vec4(point, 1.0f));
    for (Capsule &capsule : capsules)
    {
        capsule.start = glm::vec3(placement * glm::vec4(capsule.start, 1.0f));
        capsule.end = glm::vec3(placement * glm::vec4(capsule.end, 1.0f));
        capsule.radius *= maxScale(placement);
    }
    if (not live)
    {
        d_goal = std::move(goal);
        d_capsules = std::move(capsules);
        return;
    }
    glm::vec3 const up = glm::normalize(glm::vec3(placement[1]));
    float const ground = glm::dot(up, glm::vec3(placement * glm::vec4(0.0f, kGround, 0.0f, 1.0f)));
    simulate(rig, goal, capsules, up, ground, std::min(dt, kMaxStep));
    d_goal = std::move(goal);
    d_capsules = std::move(capsules);
    glm::mat4 const toModel = glm::inverse(placement);
    for (size_t idx = 0; idx != proxies.size(); ++idx)
        d_positions[idx] = glm::vec3(toModel * glm::vec4(d_world[idx], 1.0f));
    show(rig, bones);
}

void ClothSim::fit(ClothRig const &rig, std::span<Capsule const> capsules)
{
    // Collisions and links are solved as position projections from the skinned shape: the
    // garment already hangs the way it was authored, and only a leg or the ground moves it.
    std::vector<ClothRig::Proxy> const &proxies = rig.proxies();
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
}

namespace
{

// One XPBD distance constraint between two points, with inverse masses `w1` and `w2`.
void solveDistance(glm::vec3 &first, glm::vec3 &second, float w1, float w2, float rest, float tilde)
{
    float const weights = w1 + w2 + tilde;
    if (weights <= 0.0f)
        return;
    glm::vec3 const delta = second - first;
    float const length = glm::length(delta);
    if (length < 1e-7f)
        return;
    glm::vec3 const correction = delta * ((length - rest) / (length * weights));
    first += w1 * correction;
    second -= w2 * correction;
}

// Slides `point` less along a surface it was pushed out of: `moved` is its motion this substep
// relative to the surface, `depth` how far it was pushed.
void rub(glm::vec3 &point, glm::vec3 const &normal, glm::vec3 const &moved, float depth, float mu)
{
    glm::vec3 const slide = moved - normal * glm::dot(moved, normal);
    float const length = glm::length(slide);
    if (length < 1e-7f)
        return;
    point -= slide * std::min(mu * depth / length, 1.0f);
}

} // namespace

void ClothSim::simulate(
    ClothRig const &rig,
    std::span<glm::vec3 const> goal,
    std::span<Capsule const> capsules,
    glm::vec3 const &up,
    float ground,
    float dt)
{
    std::vector<ClothRig::Proxy> const &proxies = rig.proxies();
    size_t const count = proxies.size();
    int const steps = std::clamp(static_cast<int>(std::ceil(dt / kSubstep)), 1, kMaxSubsteps);
    float const h = dt / static_cast<float>(steps);
    float const h2 = h * h;
    bool const calibrated = rig.clearance().size() == count * capsules.size();
    float const keep = std::exp(-kDamping * h);
    glm::vec3 const gravity = -kGravity * up;

    // Per point: the drive's stiffness and damping, and how far it may hang from its held point.
    std::vector<float> drive(count);
    std::vector<float> settle(count);
    std::vector<float> hang(count);
    for (size_t idx = 0; idx != count; ++idx)
    {
        ClothRig::Proxy const &proxy = proxies[idx];
        drive[idx] = std::exp(glm::mix(std::log(kHeldDrive), std::log(kHemDrive), proxy.freedom));
        settle[idx] = 2.0f * kDriveDamping * std::sqrt(drive[idx]);
        hang[idx] = proxy.anchor == idx ? std::numeric_limits<float>::max() : proxy.hang;
    }
    std::vector<glm::vec3> before(count);
    std::vector<glm::vec3> target(count);
    std::vector<glm::vec3> push(count);
    std::vector<Capsule> bodies(d_capsules.begin(), d_capsules.end());
    std::vector<Capsule> previousBodies;
    for (int step = 1; step <= steps; ++step)
    {
        previousBodies = bodies;
        float const along = static_cast<float>(step) / static_cast<float>(steps);
        for (size_t idx = 0; idx != count; ++idx)
            target[idx] = glm::mix(d_goal[idx], goal[idx], along);
        for (size_t idx = 0; idx != capsules.size(); ++idx)
            bodies[idx] = {
                glm::mix(d_capsules[idx].start, capsules[idx].start, along),
                glm::mix(d_capsules[idx].end, capsules[idx].end, along),
                capsules[idx].radius};

        // Air: pressure drag on each triangle against its motion through still air.
        std::ranges::fill(push, glm::vec3(0.0f));
        for (std::array<uint32_t, 3> const &triangle : rig.d_triangles)
        {
            glm::vec3 const a = d_world[triangle[0]];
            glm::vec3 const cross = glm::cross(d_world[triangle[1]] - a, d_world[triangle[2]] - a);
            float const twice = glm::length(cross);
            if (twice < 1e-9f)
                continue;
            glm::vec3 const normal = cross / twice;
            glm::vec3 const velocity =
                (d_velocity[triangle[0]] + d_velocity[triangle[1]] + d_velocity[triangle[2]]) /
                3.0f;
            float const across = glm::dot(velocity, normal);
            glm::vec3 const force =
                -kAirDrag * 0.5f * twice * across * std::abs(across) * normal / 3.0f;
            for (uint32_t const corner : triangle)
                push[corner] += force;
        }

        // Predict: momentum, gravity and air move the free points; the held ones follow the body.
        for (size_t idx = 0; idx != count; ++idx)
        {
            before[idx] = d_world[idx];
            if (proxies[idx].held)
            {
                d_world[idx] = target[idx];
                continue;
            }
            glm::vec3 const air = push[idx] / proxies[idx].mass;
            // The drive's damping settles the motion relative to the animation's own.
            glm::vec3 const carried = (goal[idx] - d_goal[idx]) / dt; // the animation's velocity
            glm::vec3 velocity = carried + (d_velocity[idx] - carried) * std::exp(-settle[idx] * h);
            // Drag slows a point's motion across the air at most to rest, never reverses it.
            glm::vec3 const dragged = velocity + air * h;
            velocity = glm::dot(dragged, velocity) < 0.0f ? glm::vec3(0.0f) : dragged;
            d_velocity[idx] = velocity * keep + gravity * h;
            d_world[idx] += d_velocity[idx] * h;
        }

        // Constraints, once per substep (small steps beat many iterations).
        for (size_t idx = 0; idx != count; ++idx)
        {
            ClothRig::Proxy const &proxy = proxies[idx];
            if (proxy.held)
                continue;
            // The drive pulls to the animated place, raised by how far gravity would sag it
            // there, so the garment rests in its authored shape and only motion moves it.
            glm::vec3 const rest = target[idx] - gravity / drive[idx];
            d_world[idx] += (rest - d_world[idx]) / (1.0f + 1.0f / (drive[idx] * h2));
            // Never farther from the animated place than the hem may stray.
            glm::vec3 const away = d_world[idx] - target[idx];
            float const reach = kMaxStray * proxy.freedom + kColliderMargin;
            if (float const distance = glm::length(away); distance > reach)
                d_world[idx] = target[idx] + away * (reach / distance);
            // And no farther from the held top than the garment between them.
            glm::vec3 const hanging = d_world[idx] - d_world[proxy.anchor];
            if (float const distance = glm::length(hanging); distance > hang[idx])
                d_world[idx] = d_world[proxy.anchor] + hanging * (hang[idx] / distance);
        }
        // The garment keeps its own lengths, even where the animation stretches it.
        auto const inverse = [&](uint32_t idx) { return proxies[idx].held ? 0.0f : 1.0f; };
        auto const solve = [&](std::span<ClothRig::Link const> links, float compliance)
        {
            for (ClothRig::Link const &link : links)
                solveDistance(
                    d_world[link.first],
                    d_world[link.second],
                    inverse(link.first),
                    inverse(link.second),
                    link.length,
                    compliance / h2);
        };
        solve(rig.d_links, kStretchCompliance);
        solve(rig.d_layers, kLayerCompliance);
        solve(rig.d_bends, kBendCompliance);

        // Collisions last, so nothing ends a substep inside the body or the ground.
        for (size_t idx = 0; idx != count; ++idx)
        {
            if (proxies[idx].held)
                continue;
            glm::vec3 &point = d_world[idx];
            for (size_t idx2 = 0; idx2 != bodies.size(); ++idx2)
            {
                Capsule const &body = bodies[idx2];
                glm::vec3 const centre = closestPoint(body, point);
                glm::vec3 const offset = point - centre;
                float const distance = glm::length(offset);
                float const allowance =
                    calibrated ? rig.clearance()[idx * bodies.size() + idx2] : 1.0f;
                float const separation = (body.radius + kColliderMargin) * allowance;
                if (distance >= separation)
                    continue;
                glm::vec3 const outward = distance > 1e-5f ? offset / distance : up;
                point += outward * (separation - distance);
                // Relative to the body, which moved since the last substep.
                glm::vec3 const carried = closestPoint(body, before[idx]) -
                    closestPoint(previousBodies[idx2], before[idx]);
                rub(point,
                    outward,
                    point - before[idx] - carried,
                    separation - distance,
                    kBodyFriction);
            }
            float const height = glm::dot(point, up) - ground;
            if (height < 0.0f)
            {
                point -= up * height;
                rub(point, up, point - before[idx], -height, kGroundFriction);
            }
        }

        for (size_t idx = 0; idx != count; ++idx)
            d_velocity[idx] = (d_world[idx] - before[idx]) / h;
    }
}

// What the skin follows: each point's neighbourhood (on any layer) as a shape matched to its
// rest shape. The point sits at the neighbourhood's centre plus its own rest offset from the
// centre, turned by the rotation that best takes the neighbourhood from rest to now (Müller et
// al.'s robust extraction, warm-started from the last frame, or from the point's bone at a
// reset). Only the simulated points and the rest shape count, so the skin cannot tear where
// the animated goals of neighbouring points disagree (spring chains splaying apart), and layers
// lying together move as one.
void ClothSim::show(ClothRig const &rig, std::span<glm::quat const> bones)
{
    size_t const count = rig.size();
    std::vector<ClothRig::Proxy> const &proxies = rig.proxies();
    int iterations = kTurnIterations;
    if (d_turns.size() != count)
    {
        d_turns.assign(bones.begin(), bones.end());
        iterations = kTurnSettleIterations;
    }
    d_shown.resize(count);
    for (size_t idx = 0; idx != count; ++idx)
    {
        glm::vec3 centre(0.0f);
        glm::vec3 restCentre(0.0f);
        for (auto const &[other, weight] : rig.d_blend[idx])
        {
            centre += weight * d_positions[other];
            restCentre += weight * proxies[other].rest;
        }
        glm::mat3 spread(0.0f);
        for (auto const &[other, weight] : rig.d_blend[idx])
            spread += weight *
                glm::outerProduct(d_positions[other] - centre, proxies[other].rest - restCentre);
        glm::quat &rotation = d_turns[idx];
        for (int iteration = 0; iteration != iterations; ++iteration)
        {
            glm::mat3 const current = glm::mat3_cast(rotation);
            glm::vec3 axis(0.0f);
            float along = 0.0f;
            for (glm::length_t column = 0; column != 3; ++column)
            {
                axis += glm::cross(current[column], spread[column]);
                along += glm::dot(current[column], spread[column]);
            }
            glm::vec3 const omega = axis / (std::abs(along) + 1e-9f);
            float const angle = glm::length(omega);
            if (angle < 1e-6f)
                break;
            rotation = glm::normalize(glm::angleAxis(angle, omega / angle) * rotation);
        }
        d_shown[idx] = centre + rotation * (proxies[idx].rest - restCentre);
    }
}

void ClothSim::writeJoints(
    ClothRig const &rig, SkinnedModel const &model, std::vector<glm::mat4> &palette) const
{
    if (rig.empty())
        return;
    rig.writeJoints(model, d_shown, d_turns, palette);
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
