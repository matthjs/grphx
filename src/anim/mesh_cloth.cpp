#include "anim/mesh_cloth.hpp"

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"
#include "anim/skin_surface.hpp"
#include "core/log.hpp"
#include "gfx/vertex_packing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>

namespace grphx
{

namespace
{

// How many strands of a skirt the chain holds, or nothing when it is not one: a skirt hangs
// from the pelvis. A single group can hold every strand, or (once a VRM 0.x group is split) one
// chain can hold a single strand; the caller adds them up.
std::optional<size_t> skirtStrands(
    SkinnedModel const &model, SpringChain const &chain, std::vector<int> const &anchors, int hips)
{
    if (isHair(chain) or isTissue(chain))
        return std::nullopt;
    size_t strands = 0;
    for (SpringJoint const &joint : chain.joints)
    {
        int const parent = model.parents[static_cast<size_t>(joint.node)];
        if (std::ranges::any_of(
                chain.joints, [parent](SpringJoint const &other) { return parent == other.node; }))
            continue;
        if (parent < 0 or anchors[static_cast<size_t>(parent)] != hips)
            return std::nullopt;
        ++strands;
    }
    return strands > 0 ? std::optional<size_t>(strands) : std::nullopt;
}

// Welds vertices that share a position (UV seams, hard edges) into one particle each.
uint64_t weldKey(glm::vec3 position)
{
    constexpr float kCell = 1e-4f;
    auto const cell = [](float value)
    { return static_cast<uint64_t>(static_cast<int64_t>(std::lround(value / kCell)) & 0x1fffff); };
    return cell(position.x) | (cell(position.y) << 21) | (cell(position.z) << 42);
}

// A triangle's face normal in `positions` (not normalized).
glm::vec3 faceNormal(std::vector<glm::vec3> const &positions, glm::uvec3 const &triangle)
{
    return glm::cross(
        positions[triangle.y] - positions[triangle.x],
        positions[triangle.z] - positions[triangle.x]);
}

// `normal`, turned to face the same way as `reference`.
glm::vec3 facing(glm::vec3 normal, glm::vec3 const &reference)
{
    return glm::dot(normal, reference) < 0.0f ? -normal : normal;
}

// Area-weighted vertex normals. A garment may mix windings (a double-sided shell, a lining), so
// each face counts with the sign that agrees with the particle's reference direction.
void addFaceNormals(
    std::vector<glm::vec3> &normals,
    std::vector<glm::vec3> const &positions,
    std::vector<glm::uvec3> const &triangles,
    std::vector<glm::vec3> const &reference)
{
    normals.assign(positions.size(), glm::vec3(0.0f));
    for (glm::uvec3 const &triangle : triangles)
    {
        glm::vec3 const face = faceNormal(positions, triangle);
        for (glm::length_t corner = 0; corner < 3; ++corner)
        {
            uint32_t const particle = triangle[corner];
            normals[particle] += facing(face, reference[particle]);
        }
    }
    for (size_t idx = 0; idx < normals.size(); ++idx)
    {
        float const length = glm::length(normals[idx]);
        normals[idx] = length > 1e-12f ? normals[idx] / length : reference[idx];
    }
}

// Barycentric coordinates of the point on triangle abc closest to p (Ericson, "Real-Time Collision
// Detection", 5.1.5).
glm::vec3 closestOnTriangle(glm::vec3 p, glm::vec3 a, glm::vec3 b, glm::vec3 c)
{
    glm::vec3 const ab = b - a;
    glm::vec3 const ac = c - a;
    glm::vec3 const ap = p - a;
    float const d1 = glm::dot(ab, ap);
    float const d2 = glm::dot(ac, ap);
    if (d1 <= 0.0f and d2 <= 0.0f)
        return {1, 0, 0};
    glm::vec3 const bp = p - b;
    float const d3 = glm::dot(ab, bp);
    float const d4 = glm::dot(ac, bp);
    if (d3 >= 0.0f and d4 <= d3)
        return {0, 1, 0};
    float const vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f and d1 >= 0.0f and d3 <= 0.0f)
    {
        float const v = d1 / std::max(d1 - d3, 1e-20f);
        return {1.0f - v, v, 0};
    }
    glm::vec3 const cp = p - c;
    float const d5 = glm::dot(ab, cp);
    float const d6 = glm::dot(ac, cp);
    if (d6 >= 0.0f and d5 <= d6)
        return {0, 0, 1};
    float const vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f and d2 >= 0.0f and d6 <= 0.0f)
    {
        float const w = d2 / std::max(d2 - d6, 1e-20f);
        return {1.0f - w, 0, w};
    }
    float const va = d3 * d6 - d5 * d4;
    if (va <= 0.0f and (d4 - d3) >= 0.0f and (d5 - d6) >= 0.0f)
    {
        float const w = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-20f);
        return {0, 1.0f - w, w};
    }
    float const denominator = 1.0f / std::max(va + vb + vc, 1e-20f);
    float const v = vb * denominator;
    float const w = vc * denominator;
    return {1.0f - v - w, v, w};
}

// The point of `triangles` nearest to p: which triangle, its barycentric coordinates, and the
// squared distance.
struct SurfacePoint
{
    size_t    triangle = 0;
    glm::vec3 barycentric{1, 0, 0};
    float     squared = std::numeric_limits<float>::max();
};

SurfacePoint nearestOnSurface(
    glm::vec3 p, std::vector<glm::uvec3> const &triangles, std::vector<glm::vec3> const &positions)
{
    SurfacePoint best;
    for (size_t idx = 0; idx < triangles.size(); ++idx)
    {
        glm::vec3 const a = positions[triangles[idx].x];
        glm::vec3 const b = positions[triangles[idx].y];
        glm::vec3 const c = positions[triangles[idx].z];
        glm::vec3 const weights = closestOnTriangle(p, a, b, c);
        glm::vec3 const offset = p - (a * weights.x + b * weights.y + c * weights.z);
        float const squared = glm::dot(offset, offset);
        if (squared < best.squared)
            best = {idx, weights, squared};
    }
    return best;
}

// Garments come in layers: a dress under a robe, a lining, a petticoat. Simulated on their own,
// the layers pass through one another. As in production cloth pipelines (APEX, Chaos), simulate
// the outer surfaces and carry the layers under them along (proxy binding). A connected surface is
// an under-layer when most of its points lie inside a larger surface (behind its outward normal,
// within the reach of a flared skirt) or on it. Panels that merely hang beside one another stay
// simulated. Returns, per render vertex, whether it lies on an under-layer.
std::vector<bool> findLayers(
    std::vector<int> const &particleOf,
    std::vector<uint32_t> const &indices,
    std::vector<glm::vec3> const &positions,
    std::vector<gfx::SkinnedVertex> const &vertices,
    float metre)
{
    size_t const count = particleOf.size();
    std::vector<uint32_t> parent(count);
    for (size_t idx = 0; idx < count; ++idx)
        parent[idx] = static_cast<uint32_t>(idx);
    auto const root = [&](uint32_t node)
    {
        while (parent[node] != node)
            node = parent[node] = parent[parent[node]];
        return node;
    };
    auto const garment = [&](size_t first)
    {
        return particleOf[indices[first]] >= 0 and particleOf[indices[first + 1]] >= 0 and
            particleOf[indices[first + 2]] >= 0;
    };
    for (size_t first = 0; first + 2 < indices.size(); first += 3)
        if (garment(first))
            for (size_t corner = 1; corner < 3; ++corner)
                parent[root(indices[first + corner])] = root(indices[first]);

    struct Surface
    {
        std::vector<uint32_t>   particles;
        std::vector<glm::uvec3> triangles;
        std::vector<glm::vec3>  outward;
        bool                    covered = false;
    };
    std::map<uint32_t, Surface> surfaces;
    for (size_t first = 0; first + 2 < indices.size(); first += 3)
    {
        if (not garment(first))
            continue;
        Surface &surface = surfaces[root(indices[first])];
        glm::uvec3 triangle(0);
        for (glm::length_t corner = 0; corner < 3; ++corner)
        {
            triangle[corner] = static_cast<uint32_t>(particleOf[indices[first + corner]]);
            surface.particles.push_back(triangle[corner]);
        }
        surface.triangles.push_back(triangle);
        surface.outward.push_back(
            glm::vec3(vertices[indices[first]].normal) +
            glm::vec3(vertices[indices[first + 1]].normal) +
            glm::vec3(vertices[indices[first + 2]].normal));
    }
    std::vector<Surface *> bySize;
    bySize.reserve(surfaces.size());
    for (auto &entry : surfaces)
        bySize.push_back(&entry.second);
    std::ranges::stable_sort(
        bySize, std::greater{}, [](Surface const *surface) { return surface->triangles.size(); });

    constexpr float kOnSurface = 0.01f;  // metres: a coincident layer, on either side
    constexpr float kLayerReach = 0.15f; // metres: how far inside a flared skirt a layer may hang
    constexpr float kUnderLayerShare = 0.8f; // of a surface's points
    std::vector<glm::uvec3> outer;           // triangles of the surfaces simulated so far
    std::vector<glm::vec3> outward;
    for (Surface *entry : bySize)
    {
        Surface &surface = *entry;
        std::ranges::sort(surface.particles);
        auto const [last, end] = std::ranges::unique(surface.particles);
        surface.particles.erase(last, end);
        size_t covered = 0;
        if (not outer.empty())
            for (uint32_t const particle : surface.particles)
            {
                SurfacePoint const nearest =
                    nearestOnSurface(positions[particle], outer, positions);
                glm::uvec3 const &triangle = outer[nearest.triangle];
                glm::vec3 const point = positions[triangle.x] * nearest.barycentric.x +
                    positions[triangle.y] * nearest.barycentric.y +
                    positions[triangle.z] * nearest.barycentric.z;
                glm::vec3 const normal =
                    facing(faceNormal(positions, triangle), outward[nearest.triangle]);
                float const distance = std::sqrt(nearest.squared);
                bool const inside = glm::dot(positions[particle] - point, normal) <= 0.0f;
                covered +=
                    distance < kOnSurface * metre or (inside and distance < kLayerReach * metre)
                    ? 1
                    : 0;
            }
        surface.covered = not outer.empty() and
            static_cast<float>(covered) >=
                kUnderLayerShare * static_cast<float>(surface.particles.size());

        if (not surface.covered)
        {
            outer.insert(outer.end(), surface.triangles.begin(), surface.triangles.end());
            outward.insert(outward.end(), surface.outward.begin(), surface.outward.end());
        }
    }
    std::vector<bool> layer(count, false);
    for (size_t idx = 0; idx < count; ++idx)
        if (particleOf[idx] >= 0)
        {
            auto const found = surfaces.find(root(static_cast<uint32_t>(idx)));
            layer[idx] = found != surfaces.end() and found->second.covered;
        }
    return layer;
}

// Links every free particle to its nearest pinned one, so the hem can swing but not sag away.
void addTethers(ClothMesh &cloth, std::vector<bool> const &simulated)
{
    std::vector<uint32_t> pinned;
    for (size_t idx = 0; idx < cloth.maxDistance.size(); ++idx)
        if (simulated[idx] and cloth.maxDistance[idx] <= 0.0f)
            pinned.push_back(static_cast<uint32_t>(idx));
    if (pinned.empty())
        return;
    for (size_t idx = 0; idx < cloth.maxDistance.size(); ++idx)
    {
        if (cloth.maxDistance[idx] <= 0.0f)
            continue;
        glm::vec3 const position = cloth.bindPositions[idx];
        auto const nearest = std::ranges::min(
            pinned,
            {},
            [&](uint32_t anchor)
            {
                glm::vec3 const offset = cloth.bindPositions[anchor] - position;
                return glm::dot(offset, offset);
            });
        cloth.tethers.push_back(
            {nearest,
             static_cast<uint32_t>(idx),
             glm::length(cloth.bindPositions[nearest] - position)});
    }
}

// A VRM's colliders are placed by hand and often leave much of the body outside: on one model 40%
// of the hip and leg surface stuck out by over a centimetre, and that body then pokes through
// the cloth. Like a physics asset generated from the mesh, fit a capsule to the skinned surface
// of each leg bone and one across the pelvis, and collide the cloth with those too.
void fitBodyColliders(
    SkinnedModel const &model,
    ClothMesh &cloth,
    std::vector<bool> const &garment,
    std::vector<bool> const &drawn)
{
    std::vector<int> segment(model.parents.size(), -1); // the humanoid leg bone a node belongs to
    std::array<char const *, 7> constexpr kBones{
        "hips",
        "leftUpperLeg",
        "rightUpperLeg",
        "leftLowerLeg",
        "rightLowerLeg",
        "leftFoot",
        "rightFoot"};
    std::array<int, kBones.size()> nodes{};
    for (size_t bone = 0; bone < kBones.size(); ++bone)
    {
        std::optional<int> const found = model.humanBone(kBones[bone]);
        if (not found)
            return;
        nodes[bone] = *found;
    }
    constexpr int kOutsideLegs = -2;
    for (size_t idx = 0; idx < segment.size(); ++idx)
        if (garment[idx])
            segment[idx] = kOutsideLegs;
    if (std::optional<int> const spine = model.humanBone("spine"))
        segment[static_cast<size_t>(*spine)] = kOutsideLegs;
    for (size_t bone = 0; bone < nodes.size(); ++bone)
        segment[static_cast<size_t>(nodes[bone])] = static_cast<int>(bone);
    inheritNodeLabels(segment, model);

    std::vector<glm::mat4> rest;
    std::vector<glm::mat4> palette;
    computeNodeTransforms(model, model.restPose, rest);
    paletteFromNodes(palette, model, rest);
    std::array<std::vector<glm::vec3>, kBones.size()> points;
    for (size_t idx = 0; idx < drawn.size(); ++idx)
    {
        if (not drawn[idx])
            continue;
        gfx::SkinnedVertex const &vertex = model.mesh.skinnedVertices[idx];
        int const owner = segment[static_cast<size_t>(mainBone(model, vertex))];
        if (owner < 0)
            continue;
        if (owner < 3 and model.skinPrimitive)
        {
            PrimitiveRange const &skin = model.primitives[*model.skinPrimitive];
            if (idx < skin.first or idx >= skin.first + skin.count)
                continue;
        }
        glm::mat4 const skin = blendedMatrix(palette, vertex.joints, vertex.weights);
        points[static_cast<size_t>(owner)].emplace_back(skin * vertex.position);
    }

    auto const position = [&](size_t bone)
    { return glm::vec3(rest[static_cast<size_t>(nodes[bone])][3]); };
    // A foot runs from the ankle along the foot: through the middle of its surface and as far
    // again (to the toe).
    auto const along = [&](size_t bone)
    {
        glm::vec3 middle(0.0f);
        for (glm::vec3 const &point : points[bone])
            middle += point;
        middle /= static_cast<float>(std::max<size_t>(points[bone].size(), 1));
        return 2.0f * middle - position(bone);
    };
    // Each leg bone runs to the next joint; the pelvis spans the hip joints.
    std::array<std::pair<glm::vec3, glm::vec3>, kBones.size()> axes{{
        {position(1), position(2)},
        {position(1), position(3)},
        {position(2), position(4)},
        {position(3), position(5)},
        {position(4), position(6)},
        {position(5), along(5)},
        {position(6), along(6)},
    }};
    // Fit the thighs and pelvis against skin. The lower leg and toe can include the boots.
    constexpr float kPelvisCoverage = 0.9f;
    constexpr float kLegCoverage = 0.98f;
    for (size_t bone = 0; bone < kBones.size(); ++bone)
    {
        std::vector<glm::vec3> const &cloud = points[bone];
        if (cloud.size() < 8)
            continue;
        Capsule axis{axes[bone].first, axes[bone].second, 0.0f};
        float const radius = surfaceRadius(
            cloud, axis, Surface::Innermost, bone == 0 ? kPelvisCoverage : kLegCoverage);
        glm::mat4 const toNode = glm::inverse(rest[static_cast<size_t>(nodes[bone])]);
        cloth.colliders.push_back(
            {nodes[bone],
             glm::vec3(toNode * glm::vec4(axis.start, 1.0f)),
             glm::vec3(toNode * glm::vec4(axis.end, 1.0f)),
             radius});
    }
}

// Records how close each particle sits to each collider in the rest pose, legs straight, and
// turns each particle's normal to face away from the body.
void measureRestGaps(ClothMesh &cloth, SkinnedModel const &model)
{
    constexpr float kAnchoredReach = 0.03f; // metres of freedom: still part of the waistband
    std::vector<glm::mat4> palette;
    std::vector<glm::mat4> nodes;
    computeNodeTransforms(model, model.restPose, nodes);
    paletteFromNodes(palette, model, nodes);
    std::vector<Capsule> colliders;
    for (SpringCollider const &collider : cloth.colliders)
    {
        glm::mat4 const &matrix = nodes[static_cast<size_t>(collider.node)];
        colliders.push_back(
            {glm::vec3(matrix * glm::vec4(collider.offset, 1.0f)),
             glm::vec3(matrix * glm::vec4(collider.tail, 1.0f)),
             collider.radius * maxScale(matrix)});
    }
    float const scale = maxScale(model.rootFix);
    cloth.restGaps.reserve(cloth.bindPositions.size() * colliders.size());
    for (size_t idx = 0; idx < cloth.bindPositions.size(); ++idx)
    {
        glm::mat4 const skin = blendedMatrix(palette, cloth.joints[idx], cloth.weights[idx]);
        glm::vec3 const position(skin * glm::vec4(cloth.bindPositions[idx], 1.0f));
        // Only fabric near its attachment (a waistband inside the hip collider) may keep its
        // rest overlap. Free fabric is pushed fully clear: an allowance measured from a
        // collider's axis would let a leg come through wherever the leg is wider than that.
        bool const anchored = cloth.maxDistance[idx] * scale <= kAnchoredReach;
        // Body contacts need the side away from the body: turn the normal away from the axis of
        // the nearest body collider. (A garment's winding and normals don't say which side is
        // outside: shells are often double-sided.)
        glm::vec3 away(0.0f);
        float closest = std::numeric_limits<float>::max();
        for (Capsule const &capsule : colliders)
        {
            glm::vec3 const offset = position - closestPoint(capsule, position);
            float const distance = glm::length(offset);
            cloth.restGaps.push_back(anchored ? distance : std::numeric_limits<float>::max());
            float const gap = distance - capsule.radius;
            if (gap < closest)
            {
                closest = gap;
                away = offset;
            }
        }
        if (glm::dot(glm::mat3(skin) * cloth.bindNormals[idx], away) < 0.0f)
            cloth.bindNormals[idx] = -cloth.bindNormals[idx];
    }
}

// Moves two particles (inverse masses wa, wb) toward `rest` apart. With compliance, the link
// yields like a spring (XPBD); with none it is a hard constraint.
void project(glm::vec3 &a, glm::vec3 &b, float wa, float wb, float rest, float compliance)
{
    glm::vec3 const delta = b - a;
    float const distance = glm::length(delta);
    float const weight = wa + wb + compliance;
    if (distance <= 1e-9f or weight <= 0.0f)
        return;
    glm::vec3 const correction = delta * ((distance - rest) / (distance * weight));
    a += correction * wa;
    b -= correction * wb;
}

// A contact can leave through the near side of a capsule if it agrees with the fabric's
// outward direction. Use the same rule for particles and contacts inside a triangle.
glm::vec3
capsuleCorrection(Capsule const &capsule, glm::vec3 position, glm::vec3 surface, float separation)
{
    glm::vec3 const nearest = closestPoint(capsule, position);
    glm::vec3 const delta = position - nearest;
    float const distance2 = glm::dot(delta, delta);
    if (distance2 >= separation * separation)
        return glm::vec3(0);
    float const distance = std::sqrt(distance2);
    glm::vec3 const axis = capsule.end - capsule.start;
    float const axis2 = glm::dot(axis, axis);
    // Preserve the axial normal on the end caps.
    if (axis2 > 1e-10f and nearest != capsule.start and nearest != capsule.end)
        surface -= axis * (glm::dot(surface, axis) / axis2);
    float const surfaceLength = glm::length(surface);
    if (distance > 1e-6f and (surfaceLength <= 1e-6f or glm::dot(surface, delta) >= 0.0f))
        return delta * ((separation - distance) / distance);
    if (surfaceLength <= 1e-6f)
        return glm::vec3(0);
    glm::vec3 const outward = surface / surfaceLength;
    return outward * (separation - glm::dot(delta, outward));
}

// Pushes every cloth triangle a limb has entered out to the garment's outer side, moving its
// corners by their barycentric weights (a position-based triangle contact). Testing the corners
// alone is not enough: on a coarse garment a shin passes between them, through a flat triangle.
void collideTriangles(
    std::vector<glm::vec3> &positions,
    ClothMesh const &cloth,
    std::vector<Capsule> const &colliders,
    std::vector<glm::vec4> const &bounds,
    std::vector<float> const &inverseMass,
    std::vector<glm::vec3> const &lastNormals,
    std::vector<glm::vec3> const &normals,
    float t,
    float thickness)
{
    constexpr int kProjections = 3; // alternating projections between the axis and triangle
    for (glm::uvec3 const &triangle : cloth.triangles)
    {
        float const freedom =
            inverseMass[triangle.x] + inverseMass[triangle.y] + inverseMass[triangle.z];
        if (freedom <= 0.0f)
            continue;
        glm::vec3 const a = positions[triangle.x];
        glm::vec3 const b = positions[triangle.y];
        glm::vec3 const c = positions[triangle.z];
        glm::vec3 const centre = (a + b + c) / 3.0f;
        float const extent = std::sqrt(
            std::max(
                {glm::dot(a - centre, a - centre),
                 glm::dot(b - centre, b - centre),
                 glm::dot(c - centre, c - centre)}));
        for (size_t collider = 0; collider < colliders.size(); ++collider)
        {
            glm::vec3 const toCentre = centre - glm::vec3(bounds[collider]);
            float const reach = bounds[collider].w + extent;
            if (glm::dot(toCentre, toCentre) >= reach * reach)
                continue;
            Capsule const &capsule = colliders[collider];
            float const separation = capsule.radius + thickness;
            // No part of the triangle comes within reach of the axis.
            glm::vec3 onAxis = closestPoint(capsule, centre);
            float const near = separation + extent;
            if (glm::dot(centre - onAxis, centre - onAxis) >= near * near)
                continue;
            // The closest pair of points between the axis and the triangle: both are convex, so
            // projecting back and forth converges on it.
            glm::vec3 weights(1, 0, 0);
            glm::vec3 onTriangle = centre;
            for (int projection = 0; projection < kProjections; ++projection)
            {
                weights = closestOnTriangle(onAxis, a, b, c);
                onTriangle = a * weights.x + b * weights.y + c * weights.z;
                onAxis = closestPoint(capsule, onTriangle);
            }
            // The garment's outer side there, square to the limb.
            glm::vec3 surface(0.0f);
            for (glm::length_t corner = 0; corner < 3; ++corner)
                surface += weights[corner] *
                    glm::mix(lastNormals[triangle[corner]], normals[triangle[corner]], t);
            glm::vec3 const correction =
                capsuleCorrection(capsule, onTriangle, surface, separation);
            float const travel = glm::length(correction);
            if (travel <= 1e-6f)
                continue;
            float total = 0.0f;
            for (glm::length_t corner = 0; corner < 3; ++corner)
                total += inverseMass[triangle[corner]] * weights[corner] * weights[corner];
            if (total <= 1e-9f)
                continue;
            for (glm::length_t corner = 0; corner < 3; ++corner)
                positions[triangle[corner]] += correction *
                    std::min(inverseMass[triangle[corner]] * weights[corner] / total,
                             3.0f * thickness / travel);
        }
    }
}

// Discrete proximity contacts between particles and non-adjacent triangles.
void collideSelf(
    std::vector<glm::vec3> &positions,
    ClothMesh const &cloth,
    std::vector<float> const &inverseMass,
    float thickness,
    float cellSize)
{
    if (cloth.triangles.empty() or thickness <= 0.0f)
        return;
    auto const cell = [cellSize](float value)
    { return static_cast<std::int64_t>(std::floor(value / cellSize)); };
    auto const key = [&](std::int64_t x, std::int64_t y, std::int64_t z)
    { return (x & 0x1fffff) | ((y & 0x1fffff) << 21) | ((z & 0x1fffff) << 42); };
    std::unordered_map<std::int64_t, std::vector<uint32_t>> cells;
    cells.reserve(cloth.triangles.size() * 2);
    for (uint32_t idx = 0; idx != cloth.triangles.size(); ++idx)
    {
        glm::uvec3 const &triangle = cloth.triangles[idx];
        glm::vec3 const a = positions[triangle.x];
        glm::vec3 const b = positions[triangle.y];
        glm::vec3 const c = positions[triangle.z];
        glm::vec3 const low = glm::min(glm::min(a, b), c) - glm::vec3(thickness);
        glm::vec3 const high = glm::max(glm::max(a, b), c) + glm::vec3(thickness);
        std::int64_t const x0 = cell(low.x);
        std::int64_t const y0 = cell(low.y);
        std::int64_t const z0 = cell(low.z);
        std::int64_t const x1 = cell(high.x);
        std::int64_t const y1 = cell(high.y);
        std::int64_t const z1 = cell(high.z);
        if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 64)
        {
            cells[key((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)].push_back(idx);
            continue;
        }
        for (std::int64_t x = x0; x <= x1; ++x)
            for (std::int64_t y = y0; y <= y1; ++y)
                for (std::int64_t z = z0; z <= z1; ++z)
                    cells[key(x, y, z)].push_back(idx);
    }
    for (uint32_t particle = 0; particle != positions.size(); ++particle)
    {
        if (inverseMass[particle] <= 0.0f)
            continue;
        auto const found = cells.find(key(
            cell(positions[particle].x), cell(positions[particle].y), cell(positions[particle].z)));
        if (found == cells.end())
            continue;
        auto const &neighbours = cloth.neighbours[particle];
        for (uint32_t const triangleIndex : found->second)
        {
            glm::uvec3 const &triangle = cloth.triangles[triangleIndex];
            if (triangle.x == particle or triangle.y == particle or triangle.z == particle)
                continue;
            if (std::ranges::find(neighbours, triangle.x) != neighbours.end() or
                std::ranges::find(neighbours, triangle.y) != neighbours.end() or
                std::ranges::find(neighbours, triangle.z) != neighbours.end())
                continue;
            glm::vec3 const a = positions[triangle.x];
            glm::vec3 const b = positions[triangle.y];
            glm::vec3 const c = positions[triangle.z];
            glm::vec3 const weights = closestOnTriangle(positions[particle], a, b, c);
            glm::vec3 const closest = a * weights.x + b * weights.y + c * weights.z;
            glm::vec3 const offset = positions[particle] - closest;
            float const squared = glm::dot(offset, offset);
            if (squared >= thickness * thickness)
                continue;
            glm::vec3 const face = glm::cross(b - a, c - a);
            float const faceLength = glm::length(face);
            if (faceLength < 1e-9f)
                continue;
            glm::vec3 const normal = face / faceLength;
            float const side = glm::dot(offset, normal) >= 0.0f ? 1.0f : -1.0f;
            float const distance = std::sqrt(squared);
            glm::vec3 const direction = distance > 1e-6f ? offset / distance : side * normal;
            glm::vec3 const move = direction * (thickness - distance);
            float total = inverseMass[particle];
            for (glm::length_t corner = 0; corner < 3; ++corner)
                total += inverseMass[triangle[corner]] * weights[corner] * weights[corner];
            if (total <= 1e-9f)
                continue;
            positions[particle] += move * (inverseMass[particle] / total);
            for (glm::length_t corner = 0; corner < 3; ++corner)
                positions[triangle[corner]] -=
                    move * (inverseMass[triangle[corner]] * weights[corner] / total);
        }
    }
}

} // namespace

void buildMeshCloth(SkinnedModel &model)
{
    // The cloth collides with capsules fitted to the body (below), not the VRM's own colliders:
    // those are placed for its spring bones and stand well off the body (a hip sphere wider than
    // the hips), which would shove the garment out of its authored shape.
    std::optional<int> const hips = model.humanBone("hips");
    if (not hips)
        return;
    std::vector<int> anchors(model.parents.size(), -1);
    for (auto const &[name, node] : model.humanBones)
        anchors[static_cast<size_t>(node)] =
            name == "leftUpperLeg" or name == "rightUpperLeg" ? *hips : node;
    inheritNodeLabels(anchors, model);
    std::vector<bool> garment(model.parents.size(), false);
    ClothMesh cloth;
    size_t strands = 0;
    for (size_t idx = 0; idx < model.vrm.springs.size(); ++idx)
    {
        SpringChain const &chain = model.vrm.springs[idx];
        std::optional<size_t> const hanging = skirtStrands(model, chain, anchors, *hips);
        if (not hanging)
            continue;
        strands += *hanging;
        for (SpringJoint const &joint : chain.joints)
            garment[static_cast<size_t>(joint.node)] = true;
    }
    // A hem needs several strands to be a skirt, not a strap or a waist tie.
    if (strands < 4)
        return;

    // Garment vertices, welded into particles. A vertex partly skinned to the body (the
    // waistband) pins its particle to the animation.
    std::vector<int> particleOf(model.mesh.skinnedVertices.size(), -1);
    std::unordered_map<uint64_t, uint32_t> welded;
    std::vector<float> garmentShare;
    std::vector<glm::vec3> vertexNormals;
    std::vector<bool> const drawn = drawnVertices(model);
    for (size_t idx = 0; idx < model.mesh.skinnedVertices.size(); ++idx)
    {
        gfx::SkinnedVertex const &vertex = model.mesh.skinnedVertices[idx];
        if (not drawn[idx])
            continue;
        float share = 0.0f;
        for (glm::length_t slot = 0; slot < 4; ++slot)
            if (garment[static_cast<size_t>(model.palette[vertex.joints[slot]].node)])
                share += vertex.weights[slot];
        if (share < 0.01f)
            continue;
        glm::vec3 const position(vertex.position);
        auto const [entry, added] = welded.try_emplace(
            weldKey(position), static_cast<uint32_t>(cloth.bindPositions.size()));
        if (added)
        {
            cloth.bindPositions.push_back(position);
            vertexNormals.emplace_back(vertex.normal);
            cloth.joints.push_back(vertex.joints);
            cloth.weights.push_back(gfx::quantizedSkinWeights(vertex.weights));
            garmentShare.push_back(share);
        }
        particleOf[idx] = static_cast<int>(entry->second);
        garmentShare[entry->second] = std::min(garmentShare[entry->second], share);
    }
    if (cloth.bindPositions.empty())
        return;
    fitBodyColliders(model, cloth, garment, drawn);
    if (cloth.colliders.empty())
        return;
    constexpr size_t kMaxColliders = 256; // the solver's collider shortlist stores 8-bit indices
    if (cloth.colliders.size() > kMaxColliders)
        cloth.colliders.resize(kMaxColliders);

    std::vector<uint32_t> const &indices = model.mesh.indices;
    float const metre = 1.0f / maxScale(model.rootFix);
    std::vector<bool> const layer =
        findLayers(particleOf, indices, cloth.bindPositions, model.mesh.skinnedVertices, metre);
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> opposite;
    std::set<std::array<int, 3>> seen;
    std::vector<glm::uvec3> layerTriangles; // the surfaces the simulated one hangs outside
    std::set<std::array<int, 3>> layerSeen;
    for (size_t first = 0; first + 2 < indices.size(); first += 3)
    {
        int const a = particleOf[indices[first]];
        int const b = particleOf[indices[first + 1]];
        int const c = particleOf[indices[first + 2]];
        if (a < 0 or b < 0 or c < 0 or a == b or b == c or a == c)
            continue;
        // A garment may repeat a face with the opposite winding (two-sided); take it once.
        std::array<int, 3> corners{a, b, c};
        std::ranges::sort(corners);
        if (layer[indices[first]] and layer[indices[first + 1]] and layer[indices[first + 2]])
        {
            if (layerSeen.insert(corners).second)
                layerTriangles.emplace_back(a, b, c);
            continue;
        }
        if (not seen.insert(corners).second)
            continue;
        glm::uvec3 const triangle(a, b, c);
        cloth.triangles.push_back(triangle);
        for (glm::length_t corner = 0; corner < 3; ++corner)
        {
            uint32_t const from = triangle[corner];
            uint32_t const to = triangle[(corner + 1) % 3];
            opposite[std::minmax(from, to)].push_back(triangle[(corner + 2) % 3]);
        }
    }
    auto const link = [&](uint32_t a, uint32_t b) -> ClothLink
    { return {a, b, glm::length(cloth.bindPositions[a] - cloth.bindPositions[b])}; };
    for (auto const &[edge, across] : opposite)
    {
        cloth.edges.push_back(link(edge.first, edge.second));
        if (across.size() == 2 and across[0] != across[1])
            cloth.bends.push_back(link(across[0], across[1]));
    }
    cloth.neighbours.assign(cloth.bindPositions.size(), {});
    for (ClothLink const &edge : cloth.edges)
    {
        cloth.neighbours[edge.a].push_back(edge.b);
        cloth.neighbours[edge.b].push_back(edge.a);
    }
    addFaceNormals(cloth.bindNormals, cloth.bindPositions, cloth.triangles, vertexNormals);

    // Free to move further from the animation toward the hem; the waistband stays put.
    float waist = -1e9f;
    for (glm::vec3 const &position : cloth.bindPositions)
        waist = std::max(waist, position.y);
    std::vector<bool> simulated(cloth.bindPositions.size(), false);
    for (glm::uvec3 const &triangle : cloth.triangles)
        for (glm::length_t corner = 0; corner < 3; ++corner)
            simulated[triangle[corner]] = true;
    cloth.maxDistance.resize(cloth.bindPositions.size());
    for (size_t idx = 0; idx < cloth.bindPositions.size(); ++idx)
    {
        float const drop = waist - cloth.bindPositions[idx].y;
        cloth.maxDistance[idx] = not simulated[idx] or drop < 0.03f * metre
            ? 0.0f
            : glm::smoothstep(0.35f, 0.95f, garmentShare[idx]) *
                std::min(0.95f * drop, 0.55f * metre);
    }
    addTethers(cloth, simulated);
    measureRestGaps(cloth, model);

    // The coat hangs outside the dress: an outer particle close to it keeps its rest offset from
    // one dress triangle, so the simulated coat cannot cut through the animated dress.
    constexpr float kContactReach = 0.03f;   // metres
    constexpr float kContactMargin = 0.004f; // metres kept clear of the under-layer
    if (not layerTriangles.empty())
        for (size_t idx = 0; idx < cloth.bindPositions.size(); ++idx)
        {
            if (cloth.maxDistance[idx] <= 0.0f)
                continue;
            SurfacePoint const nearest =
                nearestOnSurface(cloth.bindPositions[idx], layerTriangles, cloth.bindPositions);
            glm::uvec3 const &triangle = layerTriangles[nearest.triangle];
            glm::vec3 const point = cloth.bindPositions[triangle.x] * nearest.barycentric.x +
                cloth.bindPositions[triangle.y] * nearest.barycentric.y +
                cloth.bindPositions[triangle.z] * nearest.barycentric.z;
            glm::vec3 const normal = facing(
                faceNormal(cloth.bindPositions, triangle),
                cloth.bindNormals[triangle.x] + cloth.bindNormals[triangle.y] +
                    cloth.bindNormals[triangle.z]);
            float const length = glm::length(normal);
            if (length <= 1e-9f)
                continue;
            float const offset = glm::dot(cloth.bindPositions[idx] - point, normal / length);
            float const gap = std::sqrt(nearest.squared) * metre;
            if (offset < 0.0f or gap >= kContactReach)
                continue;
            cloth.layerContacts.push_back(
                {static_cast<uint32_t>(idx),
                 triangle,
                 nearest.barycentric,
                 offset + kContactMargin / metre});
        }

    if (cloth.triangles.empty() or cloth.tethers.empty())
        return;

    // Keep the original skin for Simple and for fades. Each bound render vertex has a palette
    // entry whose translation follows its particle; the under-layer keeps its animation.
    cloth.paletteBase = static_cast<uint32_t>(model.palette.size());
    std::vector<size_t> boundVertices;
    for (size_t idx = 0; idx < model.mesh.skinnedVertices.size(); ++idx)
    {
        int const particle = particleOf[idx];
        if (particle < 0 or cloth.maxDistance[particle] <= 0.0f)
            continue;
        gfx::SkinnedVertex const &vertex = model.mesh.skinnedVertices[idx];
        cloth.bindings.push_back(
            {vertex.joints,
             gfx::quantizedSkinWeights(vertex.weights),
             static_cast<uint32_t>(particle)});
        boundVertices.push_back(idx);
    }
    constexpr size_t kPaletteCapacity = size_t{1} << 16;
    if (model.palette.size() + cloth.bindings.size() > kPaletteCapacity)
    {
        log::warn("  Mesh cloth needs more than {} skinning entries", kPaletteCapacity);
        return;
    }
    for (size_t idx = 0; idx < boundVertices.size(); ++idx)
    {
        gfx::SkinnedVertex &vertex = model.mesh.skinnedVertices[boundVertices[idx]];
        model.palette.push_back(model.palette[dominantJoint(vertex)]);
        vertex.joints = glm::uvec4(cloth.paletteBase + static_cast<uint32_t>(idx), 0, 0, 0);
        vertex.weights = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    }
    log::info(
        "  Cloth: {} particles, {} simulated triangles, {} render bindings, "
        "{} free, {} colliders",
        cloth.bindPositions.size(),
        cloth.triangles.size(),
        cloth.bindings.size(),
        cloth.tethers.size(),
        cloth.colliders.size());
    model.meshCloth = std::move(cloth);
}

void ClothSimulation::reset()
{
    d_positions.clear();
    d_previousColliders.clear();
    d_contacts.clear();
}

void ClothSimulation::update(
    std::vector<glm::mat4> &palette,
    SkinnedModel const &model,
    std::span<glm::mat4 const> nodes,
    glm::mat4 const &toWorld,
    float dt,
    float blend,
    float settleSeconds)
{
    ClothMesh const &cloth = model.meshCloth;
    if (cloth.empty())
        return;
    size_t steps = 1;
    if (settleSeconds > 0.0f)
    {
        reset();
        dt = 1.0f / 60.0f;
        steps = static_cast<size_t>(std::ceil(settleSeconds / dt));
    }
    size_t const count = cloth.bindPositions.size();
    d_targets.resize(count);
    d_targetNormals.resize(count);
    d_skins.resize(count);
    for (size_t idx = 0; idx < count; ++idx)
    {
        d_skins[idx] = blendedMatrix(palette, cloth.joints[idx], cloth.weights[idx]);
        glm::mat4 const worldSkin = toWorld * d_skins[idx];
        d_targets[idx] = glm::vec3(worldSkin * glm::vec4(cloth.bindPositions[idx], 1.0f));
        d_targetNormals[idx] = glm::mat3(worldSkin) * cloth.bindNormals[idx];
    }
    if (dt > 0.1f)
    {
        reset();
        dt = 1.0f / 60.0f;
    }
    if (d_positions.size() != count)
    {
        d_positions = d_targets;
        d_lastTargets = d_targets;
        d_lastTargetNormals = d_targetNormals;
        d_velocities.assign(count, glm::vec3(0.0f));
    }
    if (dt > 0.0f)
        for (size_t step = 0; step < steps; ++step)
            solve(model, nodes, toWorld, dt);
    d_lastTargets = d_targets;
    d_lastTargetNormals = d_targetNormals;

    glm::mat4 const fromWorld = glm::inverse(toWorld);
    for (size_t idx = 0; idx < cloth.bindings.size(); ++idx)
    {
        ClothBinding const &binding = cloth.bindings[idx];
        glm::mat4 &skin = palette[cloth.paletteBase + idx];
        // The vertex was re-pointed at this entry, so its old value is one bone's skinning.
        // Rebuild its own blend instead of using that one bone.
        glm::mat4 const animated = blendedMatrix(palette, binding.joints, binding.weights);
        uint32_t const particle = binding.particle;
        glm::mat4 simulated = d_skins[particle];
        simulated[3] += fromWorld * glm::vec4(d_positions[particle] - d_targets[particle], 0.0f);
        skin = animated + blend * (simulated - animated);
    }
}

void ClothSimulation::solve(
    SkinnedModel const &model, std::span<glm::mat4 const> nodes, glm::mat4 const &toWorld, float dt)
{
    ClothMesh const &cloth = model.meshCloth;
    float const scale = maxScale(toWorld);
    float const worldScale = scale / maxScale(model.rootFix);
    std::vector<Capsule> &colliders = d_colliders;
    colliders.clear();
    for (SpringCollider const &collider : cloth.colliders)
    {
        glm::mat4 const matrix = toWorld * nodes[static_cast<size_t>(collider.node)];
        colliders.push_back(
            {glm::vec3(matrix * glm::vec4(collider.offset, 1.0f)),
             glm::vec3(matrix * glm::vec4(collider.tail, 1.0f)),
             collider.radius * maxScale(matrix)});
    }
    // Colliders sweep from last step's pose to this one across the substeps. A fast leg would
    // otherwise jump past the fabric in a single step.
    if (d_previousColliders.size() != colliders.size())
        d_previousColliders = colliders;
    std::vector<Capsule> &now = d_swept;
    now.resize(colliders.size());

    constexpr float kSubstepRate = 120.0f;
    constexpr float kGround = 0.003f;    // metres above the soles
    constexpr float kThickness = 0.008f; // metres of fabric kept off a collider
    constexpr float kBendCompliance =
        1e-4f;                      // soft bending: stiff links fold the coat into flat plates
    constexpr float kFollow = 3.0f; // 1/s: how quickly motion relative to the body decays
    constexpr float kDriveFrequency = 6.0f; // rad/s: the cloth's sway about the animation
    constexpr float kBodyFriction = 0.25f;  // of the push into the body: how strongly it rubs
    float const ground = (toWorld * glm::inverse(model.rootFix))[3].y + kGround * worldScale;
    auto const substeps = static_cast<size_t>(std::clamp(std::ceil(dt * kSubstepRate), 2.0f, 8.0f));
    float const h = dt / static_cast<float>(substeps);
    float const bendCompliance = kBendCompliance / (h * h);
    size_t const count = cloth.bindPositions.size();
    // A bounding sphere per collider rejects most particle tests with one distance check.
    std::vector<glm::vec4> &bounds = d_bounds;
    bounds.clear();
    for (size_t idx = 0; idx < colliders.size(); ++idx)
    {
        Capsule const &capsule = colliders[idx];
        float const swept = std::max(
            glm::length(capsule.start - d_previousColliders[idx].start),
            glm::length(capsule.end - d_previousColliders[idx].end));
        bounds.emplace_back(
            0.5f * (capsule.start + capsule.end),
            0.5f * glm::length(capsule.end - capsule.start) + capsule.radius +
                kThickness * worldScale + swept);
    }
    float const follow = 1.0f - std::exp(-kFollow * h);
    float const omega2h2 = kDriveFrequency * kDriveFrequency * h * h;
    float const drive = omega2h2 / (1.0f + omega2h2);
    std::vector<float> &inverseMass = d_inverseMass;
    inverseMass.resize(count);
    for (size_t idx = 0; idx < count; ++idx)
        inverseMass[idx] = cloth.maxDistance[idx] > 0.0f ? 1.0f : 0.0f;
    std::vector<glm::vec3> &start = d_start;
    start.resize(count);
    std::vector<glm::vec3> &contact = d_contacts;
    contact.resize(count);

    for (size_t substep = 0; substep < substeps; ++substep)
    {
        float const t = static_cast<float>(substep + 1) / static_cast<float>(substeps);
        std::ranges::fill(contact, glm::vec3(0.0f));
        for (size_t idx = 0; idx < now.size(); ++idx)
            now[idx] = {
                glm::mix(d_previousColliders[idx].start, colliders[idx].start, t),
                glm::mix(d_previousColliders[idx].end, colliders[idx].end, t),
                colliders[idx].radius};
        for (size_t idx = 0; idx < count; ++idx)
        {
            glm::vec3 const target = glm::mix(d_lastTargets[idx], d_targets[idx], t);
            start[idx] = d_positions[idx];
            if (inverseMass[idx] == 0.0f)
            {
                d_positions[idx] = target;
                continue;
            }
            // Air drag acts on motion relative to the body, not on the run itself.
            glm::vec3 const carried = (d_targets[idx] - d_lastTargets[idx]) / dt;
            glm::vec3 &velocity = d_velocities[idx];
            velocity += (carried - velocity) * follow;
            // No world gravity: the animation is the drape (garments are styled on the body), and
            // a 1 Hz drive cannot hold a flare against it; gravity would pull a coat into a
            // narrower, stiffer column than the artist made. The cloth still lags and swings
            // through its inertia, and the drive only has to correct what drag leaves.
            d_positions[idx] += velocity * h;
            // A compliant animation drive keeps the moving fabric near its authored silhouette.
            d_positions[idx] += (target - d_positions[idx]) * drive;
        }
        for (ClothLink const &edge : cloth.edges)
            project(
                d_positions[edge.a],
                d_positions[edge.b],
                inverseMass[edge.a],
                inverseMass[edge.b],
                edge.rest * scale,
                0.0f);
        for (ClothLink const &bend : cloth.bends)
            project(
                d_positions[bend.a],
                d_positions[bend.b],
                inverseMass[bend.a],
                inverseMass[bend.b],
                bend.rest * scale,
                bendCompliance);
        for (ClothLink const &tether : cloth.tethers)
        {
            glm::vec3 const offset = d_positions[tether.b] - d_positions[tether.a];
            float const distance = glm::length(offset);
            float const reach = 1.02f * tether.rest * scale;
            if (distance > reach)
                d_positions[tether.b] = d_positions[tether.a] + offset * (reach / distance);
        }
        // The coat stays outside the dress the animation carries (a one-way contact against the
        // animated under-layer's fixed triangle).
        for (LayerContact const &contact : cloth.layerContacts)
        {
            if (inverseMass[contact.particle] == 0.0f)
                continue;
            glm::uvec3 const &triangle = contact.triangle;
            glm::vec3 const point = d_positions[triangle.x] * contact.barycentric.x +
                d_positions[triangle.y] * contact.barycentric.y +
                d_positions[triangle.z] * contact.barycentric.z;
            glm::vec3 const normal =
                facing(faceNormal(d_positions, triangle), faceNormal(d_targets, triangle));
            float const length = glm::length(normal);
            if (length <= 1e-9f)
                continue;
            glm::vec3 const outward = normal / length;
            float const clearance = glm::dot(d_positions[contact.particle] - point, outward);
            float const offset = contact.offset * scale;
            if (clearance < offset)
                d_positions[contact.particle] +=
                    outward * std::min(offset - clearance, 3.0f * kThickness * worldScale);
        }
        for (size_t idx = 0; idx < count; ++idx)
        {
            if (inverseMass[idx] == 0.0f)
                continue;
            glm::vec3 &position = d_positions[idx];
            glm::vec3 const target = glm::mix(d_lastTargets[idx], d_targets[idx], t);
            glm::vec3 const offset = position - target;
            float const distance = glm::length(offset);
            float const reach = cloth.maxDistance[idx] * scale;
            if (distance > reach)
                position = target + offset * (reach / std::max(distance, 1e-9f));
            for (size_t collider = 0; collider < now.size(); ++collider)
            {
                glm::vec3 const toCentre = position - glm::vec3(bounds[collider]);
                if (glm::dot(toCentre, toCentre) >= bounds[collider].w * bounds[collider].w)
                    continue;
                Capsule const &capsule = now[collider];
                float const separation = std::min(
                    capsule.radius + kThickness * worldScale,
                    cloth.restGaps[idx * colliders.size() + collider] * scale);
                // Push straight out from the bone. The cloth normal cannot say how far out the
                // fabric belongs: on a waistband's top ring it lies along the surface, and a
                // surface-relative push there would be a hand's width.
                glm::vec3 const radial = position - closestPoint(capsule, position);
                float const radialLength = glm::length(radial);
                if (radialLength <= 1e-6f or radialLength >= separation)
                    continue;
                glm::vec3 const normal = radial / radialLength;
                glm::vec3 const applied =
                    normal * std::min(separation - radialLength, 3.0f * kThickness * worldScale);
                position += applied;
                // The fabric rubs the skin instead of sliding over it for free, as it does on a
                // body that turns; its own motion with the body is not friction.
                float const depth = glm::length(applied);
                if (depth <= 1e-9f)
                    continue;
                glm::vec3 const carried = (d_targets[idx] - d_lastTargets[idx]) * (h / dt);
                glm::vec3 const moved = position - start[idx] - carried;
                glm::vec3 const across = moved - normal * glm::dot(moved, normal);
                float const length = glm::length(across);
                if (length > 1e-7f)
                    position -= across * std::min(kBodyFriction * depth / length, 1.0f);
                contact[idx] = normal;
            }
        }
        collideTriangles(
            d_positions,
            cloth,
            now,
            bounds,
            inverseMass,
            d_lastTargetNormals,
            d_targetNormals,
            t,
            kThickness * worldScale);
        collideSelf(
            d_positions, cloth, inverseMass, 0.5f * kThickness * worldScale, 0.06f * worldScale);
        constexpr float kMaxRelativeSpeed = 3.0f; // metres/s: faster than a hem can swing
        float const limit = kMaxRelativeSpeed * worldScale;
        for (size_t idx = 0; idx < count; ++idx)
        {
            if (inverseMass[idx] == 0.0f)
                continue;
            d_positions[idx].y = std::max(d_positions[idx].y, ground);
            glm::vec3 &velocity = d_velocities[idx];
            velocity = (d_positions[idx] - start[idx]) / h;
            glm::vec3 const carried = (d_targets[idx] - d_lastTargets[idx]) / dt;
            // The constraints' corrections are not momentum. A deep depenetration would otherwise
            // become the particle's whole speed and throw the hem back and forth, whether the body
            // moved or not.
            glm::vec3 relative = velocity - carried;
            float const speed = glm::length(relative);
            if (speed > limit)
                relative *= limit / speed;
            // The contact already moved the particle out of the body; keeping that push as speed
            // only makes it buzz against the skin a step later. Sliding along the surface stays.
            glm::vec3 const push = contact[idx];
            if (float const squared = glm::dot(push, push); squared > 1e-12f)
            {
                glm::vec3 const normal = push / std::sqrt(squared);
                relative -= normal * glm::dot(relative, normal);
            }
            velocity = carried + relative;
        }
    }
    d_previousColliders.swap(d_colliders);
}

} // namespace grphx
