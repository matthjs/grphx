#include "anim/mesh_cloth.hpp"

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"
#include "core/log.hpp"

#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>

namespace grphx
{

namespace
{

// Welds vertices that share a position (UV seams, hard edges) into one particle each.
uint64_t weldKey(glm::vec3 position)
{
    constexpr float kCell = 1e-4f;
    auto const cell = [](float value)
    { return static_cast<uint64_t>(static_cast<int64_t>(std::lround(value / kCell)) & 0x1fffff); };
    return cell(position.x) | (cell(position.y) << 21) | (cell(position.z) << 42);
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
        glm::vec3 const face = glm::cross(
            positions[triangle.y] - positions[triangle.x],
            positions[triangle.z] - positions[triangle.x]);
        for (glm::length_t corner = 0; corner < 3; ++corner)
        {
            uint32_t const particle = triangle[corner];
            normals[particle] += glm::dot(face, reference[particle]) < 0.0f ? -face : face;
        }
    }
    for (size_t idx = 0; idx < normals.size(); ++idx)
    {
        float const length = glm::length(normals[idx]);
        normals[idx] = length > 1e-12f ? normals[idx] / length : reference[idx];
    }
}

// An orthonormal frame from a normal and a direction along the surface (columns: tangent,
// bitangent, normal).
glm::mat3 surfaceFrame(glm::vec3 normal, glm::vec3 along)
{
    glm::vec3 tangent = along - normal * glm::dot(along, normal);
    float const length = glm::length(tangent);
    if (length < 1e-9f)
        tangent = std::abs(normal.x) < 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
    tangent = glm::normalize(tangent - normal * glm::dot(tangent, normal));
    return {tangent, glm::cross(normal, tangent), normal};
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
        float const v = d1 / (d1 - d3);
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
        float const w = d2 / (d2 - d6);
        return {1.0f - w, 0, w};
    }
    float const va = d3 * d6 - d5 * d4;
    if (va <= 0.0f and (d4 - d3) >= 0.0f and (d5 - d6) >= 0.0f)
    {
        float const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return {0, 1.0f - w, w};
    }
    float const denominator = 1.0f / (va + vb + vc);
    float const v = vb * denominator;
    float const w = vc * denominator;
    return {1.0f - v - w, v, w};
}

// The point of `triangles` nearest to p: which triangle, its barycentric coordinates, and the
// squared distance.
struct SurfacePoint
{
        size_t triangle = 0;
        glm::vec3 barycentric{1, 0, 0};
        float squared = std::numeric_limits<float>::max();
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
    std::vector<gfx::SkinnedVertex> const &vertices)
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
            std::vector<uint32_t> particles;
            std::vector<glm::uvec3> triangles;
            std::vector<glm::vec3> outward; // per triangle: the render normals' side
    };
    std::unordered_map<uint32_t, Surface> surfaces;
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
    std::vector<std::pair<uint32_t, Surface>> bySize(surfaces.begin(), surfaces.end());
    std::ranges::sort(
        bySize, std::greater{}, [](auto const &entry) { return entry.second.triangles.size(); });

    constexpr float kOnSurface = 0.01f;  // metres: a coincident layer, on either side
    constexpr float kLayerReach = 0.15f; // metres: how far inside a flared skirt a layer may hang
    constexpr float kUnderLayerShare = 0.8f; // of a surface's points
    std::vector<glm::uvec3> outer;           // triangles of the surfaces simulated so far
    std::vector<glm::vec3> outward;
    std::unordered_map<uint32_t, bool> underLayer;
    for (auto &[id, surface] : bySize)
    {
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
                glm::vec3 const face = glm::cross(
                    positions[triangle.y] - positions[triangle.x],
                    positions[triangle.z] - positions[triangle.x]);
                glm::vec3 const normal =
                    glm::dot(face, outward[nearest.triangle]) < 0.0f ? -face : face;
                float const distance = std::sqrt(nearest.squared);
                bool const inside = glm::dot(positions[particle] - point, normal) <= 0.0f;
                covered += distance < kOnSurface or (inside and distance < kLayerReach) ? 1 : 0;
            }
        underLayer[id] = not outer.empty() and
            static_cast<float>(covered) >=
                kUnderLayerShare * static_cast<float>(surface.particles.size());
        if (not underLayer[id])
        {
            outer.insert(outer.end(), surface.triangles.begin(), surface.triangles.end());
            outward.insert(outward.end(), surface.outward.begin(), surface.outward.end());
        }
    }
    std::vector<bool> layer(count, false);
    for (size_t idx = 0; idx < count; ++idx)
        if (particleOf[idx] >= 0)
        {
            auto const found = underLayer.find(root(static_cast<uint32_t>(idx)));
            layer[idx] = found != underLayer.end() and found->second;
        }
    return layer;
}

// Skins an under-layer vertex to the nearest point of the simulated garment over it: barycentric
// weights on that triangle's corners. Each corner's matrix carries the vertex at its rest offset
// along the turning surface normal, so the layer stays under the outer fabric however it bends.
void bindUnderLayer(gfx::SkinnedVertex &vertex, ClothMesh const &cloth)
{
    SurfacePoint const nearest =
        nearestOnSurface(glm::vec3(vertex.position), cloth.triangles, cloth.bindPositions);
    glm::uvec3 const &triangle = cloth.triangles[nearest.triangle];
    uint32_t const base = cloth.layerPaletteBase();
    vertex.joints = glm::uvec4(base + triangle, base + triangle.x);
    vertex.weights = glm::vec4(nearest.barycentric, 0.0f);
}

// Panels of a garment are often separate pieces of mesh: edges that meet (a side seam) or lie on
// another panel (the overlap of a back slit, a wrap). Rigidly skinned they stay put; simulated,
// a stride pushes them apart. Attach each open edge that rests on other fabric to the point it
// rests on, as garment tools sew seams and tack overlaps.
void attachOpenEdges(
    ClothMesh &cloth,
    std::vector<bool> const &boundary,
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> const &edges)
{
    constexpr float kRestGap = 0.03f; // metres: an open edge this close to other fabric rests on it
    std::vector<std::vector<uint32_t>> neighbours(cloth.bindPositions.size());
    for (auto const &[edge, across] : edges)
    {
        neighbours[edge.first].push_back(edge.second);
        neighbours[edge.second].push_back(edge.first);
    }
    std::vector<uint8_t> local(cloth.bindPositions.size(), 0);
    for (size_t idx = 0; idx < cloth.bindPositions.size(); ++idx)
    {
        if (not boundary[idx])
            continue;
        // Its own surroundings don't count: only fabric beyond its neighbours.
        local[idx] = 1;
        for (uint32_t const neighbour : neighbours[idx])
            local[neighbour] = 1;
        glm::vec3 const position = cloth.bindPositions[idx];
        SurfacePoint best;
        best.squared = kRestGap * kRestGap;
        bool found = false;
        for (size_t triangle = 0; triangle < cloth.triangles.size(); ++triangle)
        {
            glm::uvec3 const &corners = cloth.triangles[triangle];
            if (local[corners.x] or local[corners.y] or local[corners.z])
                continue;
            glm::vec3 const a = cloth.bindPositions[corners.x];
            glm::vec3 const b = cloth.bindPositions[corners.y];
            glm::vec3 const c = cloth.bindPositions[corners.z];
            glm::vec3 const weights = closestOnTriangle(position, a, b, c);
            glm::vec3 const offset = position - (a * weights.x + b * weights.y + c * weights.z);
            float const squared = glm::dot(offset, offset);
            if (squared < best.squared)
            {
                best = {triangle, weights, squared};
                found = true;
            }
        }
        local[idx] = 0;
        for (uint32_t const neighbour : neighbours[idx])
            local[neighbour] = 0;
        if (found)
            cloth.attachments.push_back(
                {static_cast<uint32_t>(idx),
                 cloth.triangles[best.triangle],
                 best.barycentric,
                 std::sqrt(best.squared)});
    }
}

// Links every free particle to its nearest pinned one, so the hem can swing but not sag away.
void addTethers(ClothMesh &cloth)
{
    std::vector<uint32_t> pinned;
    for (size_t idx = 0; idx < cloth.maxDistance.size(); ++idx)
        if (cloth.maxDistance[idx] <= 0.0f)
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
void fitBodyColliders(SkinnedModel &model, ClothMesh &cloth, std::vector<bool> const &garment)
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
        auto const found = model.humanBones.find(kBones[bone]);
        if (found == model.humanBones.end())
            return;
        nodes[bone] = found->second;
    }
    auto const spine = model.humanBones.find("spine");
    for (int const node : model.order)
    {
        auto const idx = static_cast<size_t>(node);
        auto const bone = std::ranges::find(nodes, node);
        int const parent = model.parents[idx];
        if (bone != nodes.end())
            segment[idx] = static_cast<int>(bone - nodes.begin());
        else if (
            parent >= 0 and not garment[idx] and
            (spine == model.humanBones.end() or node != spine->second))
            segment[idx] = segment[static_cast<size_t>(parent)];
    }

    std::vector<glm::mat4> rest;
    std::vector<glm::mat4> palette;
    computeNodeTransforms(model, model.restPose, rest);
    computePalette(model, model.restPose, palette);
    std::array<std::vector<glm::vec3>, kBones.size()> points;
    for (gfx::SkinnedVertex const &vertex : model.mesh.skinnedVertices)
    {
        glm::length_t strongest = 0;
        for (glm::length_t slot = 1; slot < 4; ++slot)
            if (vertex.weights[slot] > vertex.weights[strongest])
                strongest = slot;
        int const owner =
            segment[static_cast<size_t>(model.palette[vertex.joints[strongest]].node)];
        if (owner < 0)
            continue;
        glm::mat4 skin(0.0f);
        for (glm::length_t slot = 0; slot < 4; ++slot)
            skin += palette[vertex.joints[slot]] * vertex.weights[slot];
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
    // Fit each capsule to the share of its surface points it should enclose. A leg is round, so
    // its capsule can follow the skin closely. The pelvis is wide and flat: a capsule around it
    // would stand far off the body in front and behind, and shove a garment that hangs close to
    // the seat out into its shape, so that one stays inside the body (as physics assets for
    // cloth should), and the animated garment over it keeps the cloth off the body.
    constexpr float kPelvisCoverage = 0.5f;
    constexpr float kLegCoverage = 0.5f;
    for (size_t bone = 0; bone < kBones.size(); ++bone)
    {
        std::vector<glm::vec3> const &cloud = points[bone];
        if (cloud.size() < 8)
            continue;
        Capsule axis{axes[bone].first, axes[bone].second, 0.0f};
        float const radius = surfaceRadius(
            cloud, axis, Surface::Innermost, bone == 0 ? kPelvisCoverage : kLegCoverage);
        glm::mat4 const toNode = glm::inverse(rest[static_cast<size_t>(nodes[bone])]);
        cloth.colliders.push_back(model.vrm.colliders.size());
        model.vrm.colliders.push_back(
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
    computePalette(model, model.restPose, palette);
    computeNodeTransforms(model, model.restPose, nodes);
    std::vector<Capsule> colliders;
    for (size_t const index : cloth.colliders)
    {
        SpringCollider const &collider = model.vrm.colliders[index];
        glm::mat4 const &matrix = nodes[static_cast<size_t>(collider.node)];
        colliders.push_back(
            {glm::vec3(matrix * glm::vec4(collider.offset, 1.0f)),
             glm::vec3(matrix * glm::vec4(collider.tail, 1.0f)),
             collider.radius * maxScale(matrix)});
    }
    cloth.restGaps.clear();
    for (size_t idx = 0; idx < cloth.bindPositions.size(); ++idx)
    {
        glm::mat4 skin(0.0f);
        for (glm::length_t slot = 0; slot < 4; ++slot)
            skin += palette[cloth.joints[idx][slot]] * cloth.weights[idx][slot];
        glm::vec3 const position(skin * glm::vec4(cloth.bindPositions[idx], 1.0f));
        // Only fabric near its attachment (a waistband inside the hip collider) may keep its
        // rest overlap. Free fabric is pushed fully clear: an allowance measured from a
        // collider's axis would let a leg come through wherever the leg is wider than that.
        bool const anchored = cloth.maxDistance[idx] <= kAnchoredReach;
        // The backstop needs the side away from the body: turn the normal away from the axis of
        // the nearest body collider. (A garment's winding and normals don't say which side is
        // outside: shells are often double-sided.)
        glm::vec3 away(0.0f);
        float closest = std::numeric_limits<float>::max();
        for (Capsule const &capsule : colliders)
        {
            glm::vec3 const offset = position - closestPoint(capsule, position);
            float const gap = glm::length(offset) - capsule.radius;
            if (gap < closest)
            {
                closest = gap;
                away = offset;
            }
        }
        if (glm::dot(glm::mat3(skin) * cloth.bindNormals[idx], away) < 0.0f)
            cloth.bindNormals[idx] = -cloth.bindNormals[idx];
        for (Capsule const &capsule : colliders)
            cloth.restGaps.push_back(
                anchored ? glm::length(position - closestPoint(capsule, position))
                         : std::numeric_limits<float>::max());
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
            glm::vec3 const axis = capsule.end - capsule.start;
            float const axis2 = glm::dot(axis, axis);
            if (axis2 > 1e-10f)
                surface -= axis * (glm::dot(surface, axis) / axis2);
            float const surfaceLength = glm::length(surface);
            if (surfaceLength < 1e-6f)
                continue;
            surface /= surfaceLength;
            glm::vec3 const delta = onTriangle - onAxis;
            float const distance = glm::length(delta);
            if (distance >= separation)
                continue;
            // In contact. On the outer side the triangle leaves the nearest way; on the inner
            // side the limb has come through, and the triangle goes back over it.
            float const height = glm::dot(delta, surface);
            glm::vec3 direction = surface;
            float move = separation - height;
            if (height > 0.0f and distance > 1e-6f)
            {
                direction = delta / distance;
                move = separation - distance;
            }
            float total = 0.0f;
            for (glm::length_t corner = 0; corner < 3; ++corner)
                total += inverseMass[triangle[corner]] * weights[corner] * weights[corner];
            if (total <= 1e-9f)
                continue;
            for (glm::length_t corner = 0; corner < 3; ++corner)
                positions[triangle[corner]] +=
                    direction * (move * inverseMass[triangle[corner]] * weights[corner] / total);
        }
    }
}

} // namespace

void buildMeshCloth(SkinnedModel &model)
{
    // The cloth collides with capsules fitted to the body (below), not the VRM's own colliders:
    // those are placed for its spring bones and stand well off the body (a hip sphere wider than
    // the hips), which would shove the garment out of its authored shape.
    std::vector<bool> garment(model.parents.size(), false);
    ClothMesh cloth;
    for (SpringChain const &chain : model.vrm.springs)
        if (chain.meshCloth)
            for (SpringJoint const &joint : chain.joints)
                garment[static_cast<size_t>(joint.node)] = true;

    // Garment vertices, welded into particles. A vertex partly skinned to the body (the
    // waistband) pins its particle to the animation.
    std::vector<int> particleOf(model.mesh.skinnedVertices.size(), -1);
    std::unordered_map<uint64_t, uint32_t> welded;
    std::vector<bool> pinned;
    std::vector<int> dominant; // the garment bone with the largest weight, per particle
    for (size_t idx = 0; idx < model.mesh.skinnedVertices.size(); ++idx)
    {
        gfx::SkinnedVertex const &vertex = model.mesh.skinnedVertices[idx];
        float share = 0.0f;
        float strongest = 0.0f;
        int bone = -1;
        for (glm::length_t slot = 0; slot < 4; ++slot)
        {
            uint32_t const joint = vertex.joints[slot];
            if (not garment[static_cast<size_t>(model.palette[joint].node)])
                continue;
            share += vertex.weights[slot];
            if (vertex.weights[slot] > strongest)
            {
                strongest = vertex.weights[slot];
                bone = static_cast<int>(joint);
            }
        }
        if (share < 0.01f)
            continue;
        glm::vec3 const position(vertex.position);
        auto const [entry, added] = welded.try_emplace(
            weldKey(position), static_cast<uint32_t>(cloth.bindPositions.size()));
        if (added)
        {
            cloth.bindPositions.push_back(position);
            cloth.vertexNormals.push_back(glm::normalize(glm::vec3(vertex.normal)));
            cloth.joints.push_back(vertex.joints);
            cloth.weights.push_back(vertex.weights);
            pinned.push_back(false);
            dominant.push_back(bone);
        }
        particleOf[idx] = static_cast<int>(entry->second);
        if (share < 0.99f)
            pinned[entry->second] = true;
    }
    if (cloth.bindPositions.empty())
        return;
    fitBodyColliders(model, cloth, garment);
    constexpr size_t kMaxColliders = 256; // the solver's collider shortlist stores 8-bit indices
    if (cloth.colliders.size() > kMaxColliders)
        cloth.colliders.resize(kMaxColliders);

    std::vector<uint32_t> const &indices = model.mesh.indices;
    std::vector<bool> const layer =
        findLayers(particleOf, indices, cloth.bindPositions, model.mesh.skinnedVertices);
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> opposite;
    std::set<std::array<int, 3>> seen;
    for (size_t first = 0; first + 2 < indices.size(); first += 3)
    {
        int const a = particleOf[indices[first]];
        int const b = particleOf[indices[first + 1]];
        int const c = particleOf[indices[first + 2]];
        if (a < 0 or b < 0 or c < 0 or a == b or b == c or a == c or layer[indices[first]])
            continue;
        // A garment may repeat a face with the opposite winding (two-sided); simulate it once.
        std::array<int, 3> corners{a, b, c};
        std::ranges::sort(corners);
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
    std::vector<bool> boundary(cloth.bindPositions.size(), false);
    for (auto const &[edge, across] : opposite)
    {
        cloth.edges.push_back(link(edge.first, edge.second));
        if (across.size() == 2 and across[0] != across[1])
            cloth.bends.push_back(link(across[0], across[1]));
        if (across.size() == 1)
            boundary[edge.first] = boundary[edge.second] = true;
    }
    attachOpenEdges(cloth, boundary, opposite);
    cloth.frameNeighbour.resize(cloth.bindPositions.size());
    for (size_t idx = 0; idx < cloth.frameNeighbour.size(); ++idx)
        cloth.frameNeighbour[idx] = static_cast<uint32_t>(idx);
    for (ClothLink const &edge : cloth.edges)
    {
        cloth.frameNeighbour[edge.a] = edge.b;
        cloth.frameNeighbour[edge.b] = edge.a;
    }
    addFaceNormals(cloth.bindNormals, cloth.bindPositions, cloth.triangles, cloth.vertexNormals);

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
        // Points only an under-layer uses follow the animation; nothing renders from them.
        cloth.maxDistance[idx] =
            pinned[idx] or not simulated[idx] or drop < 0.03f ? 0.0f : std::min(0.6f * drop, 0.35f);
    }
    addTethers(cloth);
    measureRestGaps(cloth, model);

    // Two palette entries per particle: one for the garment's own vertices and one for the
    // layers under it. Until the simulation runs, they follow the garment bone.
    cloth.paletteBase = static_cast<uint32_t>(model.palette.size());
    size_t bound = 0;
    for (size_t copy = 0; copy < 2; ++copy)
        for (int const joint : dominant)
            model.palette.push_back(model.palette[static_cast<size_t>(joint)]);
    for (size_t idx = 0; idx < model.mesh.skinnedVertices.size(); ++idx)
    {
        int const particle = particleOf[idx];
        if (particle >= 0 and layer[idx])
        {
            bindUnderLayer(model.mesh.skinnedVertices[idx], cloth);
            ++bound;
            continue;
        }
        if (particle < 0 or cloth.maxDistance[static_cast<size_t>(particle)] <= 0.0f)
            continue;
        gfx::SkinnedVertex &vertex = model.mesh.skinnedVertices[idx];
        vertex.joints = glm::uvec4(cloth.paletteBase + static_cast<uint32_t>(particle), 0, 0, 0);
        vertex.weights = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    }
    log::info(
        "  Cloth: {} particles, {} simulated triangles, {} edge attachments, {} under-layer "
        "vertices, "
        "{} free, {} colliders",
        cloth.bindPositions.size(),
        cloth.triangles.size(),
        cloth.attachments.size(),
        bound,
        cloth.tethers.size(),
        cloth.colliders.size());
    model.cloth = std::move(cloth);
}

void ClothSimulation::reset()
{
    d_positions.clear();
    d_colliderEnds.clear();
}

void ClothSimulation::update(
    std::vector<glm::mat4> &palette,
    SkinnedModel const &model,
    std::vector<NodePose> const &pose,
    glm::mat4 const &toWorld,
    float dt,
    float freedom)
{
    ClothMesh const &cloth = model.cloth;
    if (cloth.empty())
        return;
    size_t const count = cloth.bindPositions.size();
    d_targets.resize(count);
    d_targetNormals.resize(count);
    d_skins.resize(count);
    for (size_t idx = 0; idx < count; ++idx)
    {
        glm::mat4 skin(0.0f);
        for (glm::length_t slot = 0; slot < 4; ++slot)
            skin += palette[cloth.joints[idx][slot]] * cloth.weights[idx][slot];
        d_skins[idx] = toWorld * skin;
        d_targets[idx] = glm::vec3(d_skins[idx] * glm::vec4(cloth.bindPositions[idx], 1.0f));
        d_targetNormals[idx] = glm::normalize(glm::mat3(d_skins[idx]) * cloth.bindNormals[idx]);
    }
    if (d_positions.size() != count or dt > 0.1f)
    {
        d_positions = d_targets;
        d_lastTargets = d_targets;
        d_lastTargetNormals = d_targetNormals;
        d_velocities.assign(count, glm::vec3(0.0f));
    }
    if (dt > 0.0f)
        solve(model, pose, toWorld, dt, freedom);
    d_lastTargets = d_targets;
    d_lastTargetNormals = d_targetNormals;

    // Each particle's matrix applies the garment's own skinning, then the simulation's deviation
    // from it: the move from the animated to the simulated position, turned by the change of the
    // particle's frame (its normal and the direction to a linked particle). Where the cloth
    // follows the animation the matrix is exactly the skinning, so a layer bound to it keeps its
    // authored place; it only shares the outer fabric's deviation. The draw applies `toWorld`.
    addFaceNormals(d_normals, d_positions, cloth.triangles, d_targetNormals);
    addFaceNormals(d_animatedNormals, d_targets, cloth.triangles, d_targetNormals);
    glm::mat4 const fromWorld = glm::inverse(toWorld);
    for (size_t idx = 0; idx < count; ++idx)
    {
        uint32_t const neighbour = cloth.frameNeighbour[idx];
        glm::mat3 const animated =
            surfaceFrame(d_animatedNormals[idx], d_targets[neighbour] - d_targets[idx]);
        glm::mat3 const now =
            surfaceFrame(d_normals[idx], d_positions[neighbour] - d_positions[idx]);
        palette[cloth.paletteBase + idx] = fromWorld *
            glm::translate(glm::mat4(1.0f), d_positions[idx]) *
            glm::mat4(now * glm::transpose(animated)) *
            glm::translate(glm::mat4(1.0f), -d_targets[idx]) * d_skins[idx];
        // A layer under the garment shares only its displacement. Turned with the fabric as
        // well, a point a few centimetres under it would swing out through it wherever the
        // fabric tilts (over a knee); displaced alike, it keeps its authored gap.
        palette[cloth.layerPaletteBase() + idx] = fromWorld *
            glm::translate(glm::mat4(1.0f), d_positions[idx] - d_targets[idx]) * d_skins[idx];
    }
}

void ClothSimulation::solve(
    SkinnedModel const &model,
    std::vector<NodePose> const &pose,
    glm::mat4 const &toWorld,
    float dt,
    float freedom)
{
    ClothMesh const &cloth = model.cloth;
    float const scale = maxScale(toWorld);
    // Scratch buffers live in the simulation: allocating them every step is slow in debug builds.
    std::vector<glm::mat4> &nodes = d_nodes;
    computeNodeTransforms(model, pose, nodes);
    std::vector<Capsule> &colliders = d_colliders;
    colliders.clear();
    for (size_t const index : cloth.colliders)
    {
        SpringCollider const &collider = model.vrm.colliders[index];
        glm::mat4 const matrix = toWorld * nodes[static_cast<size_t>(collider.node)];
        colliders.push_back(
            {glm::vec3(matrix * glm::vec4(collider.offset, 1.0f)),
             glm::vec3(matrix * glm::vec4(collider.tail, 1.0f)),
             collider.radius * maxScale(matrix)});
    }
    // Colliders sweep from last step's pose to this one across the substeps. A fast leg would
    // otherwise jump past the fabric in a single step.
    if (d_colliderEnds.size() != 2 * colliders.size())
        for (Capsule const &capsule : colliders)
        {
            d_colliderEnds.push_back(capsule.start);
            d_colliderEnds.push_back(capsule.end);
        }
    std::vector<Capsule> &now = d_swept;
    auto const sweep = [&](float t)
    {
        now = colliders;
        for (size_t idx = 0; idx < now.size(); ++idx)
        {
            now[idx].start = glm::mix(d_colliderEnds[2 * idx], colliders[idx].start, t);
            now[idx].end = glm::mix(d_colliderEnds[2 * idx + 1], colliders[idx].end, t);
        }
    };

    constexpr float kSubstepRate = 240.0f;
    constexpr float kThickness = 0.008f; // metres of fabric kept off a collider
    constexpr float kBendCompliance = 1e-7f;
    constexpr float kAttachmentSlack = 0.01f; // metres an attached edge may lift
    constexpr float kFollow = 3.0f;           // 1/s: how quickly motion relative to the body decays
    constexpr float kDriveFrequency = 9.0f;   // rad/s: the cloth's sway about the animation
    constexpr float kBackstop = 0.01f; // metres the fabric may sink behind its animated place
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
            glm::length(capsule.start - d_colliderEnds[2 * idx]),
            glm::length(capsule.end - d_colliderEnds[2 * idx + 1]));
        bounds.emplace_back(
            0.5f * (capsule.start + capsule.end),
            0.5f * glm::length(capsule.end - capsule.start) + capsule.radius + kThickness * scale +
                swept);
    }
    // A particle stays within its maximum distance of the animated garment, so only colliders
    // whose bounds come that close this frame can touch it. Shortlist those once per frame.
    std::vector<uint8_t> &nearby = d_nearby;
    std::vector<uint32_t> &firstNearby = d_firstNearby;
    nearby.clear();
    firstNearby.assign(count + 1, 0);
    for (size_t idx = 0; idx < count; ++idx)
    {
        firstNearby[idx] = static_cast<uint32_t>(nearby.size());
        if (cloth.maxDistance[idx] <= 0.0f)
            continue;
        float const reach = cloth.maxDistance[idx] * scale * freedom +
            glm::length(d_targets[idx] - d_lastTargets[idx]);
        for (size_t collider = 0; collider < colliders.size(); ++collider)
        {
            glm::vec3 const offset = d_targets[idx] - glm::vec3(bounds[collider]);
            float const limit = bounds[collider].w + reach;
            if (glm::dot(offset, offset) < limit * limit)
                nearby.push_back(static_cast<uint8_t>(collider));
        }
    }
    firstNearby[count] = static_cast<uint32_t>(nearby.size());
    float const follow = 1.0f - std::exp(-kFollow * h);
    float const omega2h2 = kDriveFrequency * kDriveFrequency * h * h;
    float const drive = omega2h2 / (1.0f + omega2h2);
    std::vector<float> &inverseMass = d_inverseMass;
    inverseMass.resize(count);
    for (size_t idx = 0; idx < count; ++idx)
        inverseMass[idx] = cloth.maxDistance[idx] > 0.0f ? 1.0f : 0.0f;
    std::vector<glm::vec3> &start = d_start;
    start.resize(count);

    for (size_t substep = 0; substep < substeps; ++substep)
    {
        float const t = static_cast<float>(substep + 1) / static_cast<float>(substeps);
        sweep(t);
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
            d_positions[idx] += velocity * h;
            // Animation drive (XPBD, compliance 1/omega^2): a soft spring toward the animated
            // garment. The authored garment already hangs under gravity, so gravity is balanced
            // at that shape (as gravity falloff does in game cloth): applied again, it would sag
            // the fabric g/omega^2 lower, and a flared skirt that sinks must narrow onto the legs.
            // The cloth then swings about its authored shape: inertia, drag and the body moving.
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
        // Attached edges may lift a little under strain, not gape.
        for (ClothAttachment const &attachment : cloth.attachments)
        {
            glm::uvec3 const &corners = attachment.triangle;
            glm::vec3 const &weights = attachment.barycentric;
            glm::vec3 &position = d_positions[attachment.particle];
            glm::vec3 const anchor = d_positions[corners.x] * weights.x +
                d_positions[corners.y] * weights.y + d_positions[corners.z] * weights.z;
            glm::vec3 const offset = position - anchor;
            float const distance = glm::length(offset);
            float const reach = (attachment.rest + kAttachmentSlack) * scale;
            float const total = inverseMass[attachment.particle] +
                inverseMass[corners.x] * weights.x * weights.x +
                inverseMass[corners.y] * weights.y * weights.y +
                inverseMass[corners.z] * weights.z * weights.z;
            if (distance <= reach or total <= 0.0f)
                continue;
            glm::vec3 const correction = offset * ((distance - reach) / (distance * total));
            position -= correction * inverseMass[attachment.particle];
            for (glm::length_t corner = 0; corner < 3; ++corner)
                d_positions[corners[corner]] +=
                    correction * (inverseMass[corners[corner]] * weights[corner]);
        }
        for (ClothLink const &tether : cloth.tethers)
        {
            glm::vec3 const offset = d_positions[tether.b] - d_positions[tether.a];
            float const distance = glm::length(offset);
            float const reach = 1.02f * tether.rest * scale;
            if (distance > reach)
                d_positions[tether.b] = d_positions[tether.a] + offset * (reach / distance);
        }
        for (size_t idx = 0; idx < count; ++idx)
        {
            if (inverseMass[idx] == 0.0f)
                continue;
            glm::vec3 &position = d_positions[idx];
            glm::vec3 const target = glm::mix(d_lastTargets[idx], d_targets[idx], t);
            glm::vec3 const offset = position - target;
            float const distance = glm::length(offset);
            float const reach = cloth.maxDistance[idx] * scale * freedom;
            if (distance > reach)
                position = target + offset * (reach / std::max(distance, 1e-9f));
            // Backstop: the fabric may not sink more than a little behind its animated surface,
            // which the body and the layers under it stay clear of.
            glm::vec3 const surface =
                glm::normalize(glm::mix(d_lastTargetNormals[idx], d_targetNormals[idx], t));
            float const depth = glm::dot(position - target, surface);
            if (depth < -kBackstop * scale)
                position -= surface * (depth + kBackstop * scale);
            for (uint32_t slot = firstNearby[idx]; slot < firstNearby[idx + 1]; ++slot)
            {
                size_t const collider = nearby[slot];
                glm::vec3 const toCentre = position - glm::vec3(bounds[collider]);
                if (glm::dot(toCentre, toCentre) >= bounds[collider].w * bounds[collider].w)
                    continue;
                Capsule const &capsule = now[collider];
                glm::vec3 const nearest = closestPoint(capsule, position);
                glm::vec3 const delta = position - nearest;
                float const separation = std::min(
                    capsule.radius + kThickness * scale,
                    cloth.restGaps[idx * colliders.size() + collider] * scale);
                float const length2 = glm::dot(delta, delta);
                if (length2 >= separation * separation)
                    continue;
                // The body lies behind the garment's outward side, so a limb inside the fabric
                // pushes it out that way: across the limb if need be, never to the inside. (The
                // nearest exit would leave a leg that has swung through the animated garment, or
                // past the fabric in one step, on the outside of the cloth.)
                glm::vec3 const axis = capsule.end - capsule.start;
                float const axis2 = glm::dot(axis, axis);
                glm::vec3 radial =
                    axis2 > 1e-10f ? surface - axis * (glm::dot(surface, axis) / axis2) : surface;
                float const radialLength = glm::length(radial);
                radial = radialLength > 1e-4f ? radial / radialLength : surface;
                float const length = std::sqrt(length2);
                glm::vec3 outward = length > 1e-6f ? delta / length : radial;
                if (glm::dot(outward, radial) < 0.0f)
                    outward = radial;
                position = nearest + outward * separation;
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
            kThickness * scale);
        for (size_t idx = 0; idx < count; ++idx)
            if (inverseMass[idx] > 0.0f)
                d_velocities[idx] = (d_positions[idx] - start[idx]) / h;
    }
    for (size_t idx = 0; idx < colliders.size(); ++idx)
    {
        d_colliderEnds[2 * idx] = colliders[idx].start;
        d_colliderEnds[2 * idx + 1] = colliders[idx].end;
    }
}

} // namespace grphx
