#include "world/mesh_builder.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numbers>

namespace grphx
{

void MeshBuilder::triangle(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 color, glm::vec3 inside)
{
    glm::vec3 normal = glm::cross(b - a, c - a);
    float const length = glm::length(normal);
    if (length < 1e-8f)
        return;
    normal /= length;
    if (glm::dot(normal, (a + b + c) / 3.0f - inside) < 0.0f)
    {
        std::swap(b, c);
        normal = -normal;
    }
    auto const base = static_cast<uint32_t>(d_data.vertices.size());
    for (glm::vec3 p : {a, b, c})
        d_data.vertices.push_back(vertex(p, normal, color));
    d_data.indices.insert(d_data.indices.end(), {base, base + 1, base + 2});
}

void MeshBuilder::box(glm::vec3 center, glm::vec3 h, glm::vec3 color)
{
    std::array<glm::vec3, 8> const c{{
        center + glm::vec3(-h.x, -h.y, -h.z),
        center + glm::vec3(h.x, -h.y, -h.z),
        center + glm::vec3(h.x, h.y, -h.z),
        center + glm::vec3(-h.x, h.y, -h.z),
        center + glm::vec3(-h.x, -h.y, h.z),
        center + glm::vec3(h.x, -h.y, h.z),
        center + glm::vec3(h.x, h.y, h.z),
        center + glm::vec3(-h.x, h.y, h.z),
    }};
    int const faces[6][4] = {
        {0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 5, 4}, {3, 2, 6, 7}, {0, 3, 7, 4}, {1, 2, 6, 5}};
    for (auto const &f : faces)
    {
        triangle(c[f[0]], c[f[1]], c[f[2]], color, center);
        triangle(c[f[0]], c[f[2]], c[f[3]], color, center);
    }
}

void MeshBuilder::cylinder(
    glm::vec3 base,
    float radius,
    float height,
    size_t segments,
    glm::vec3 color,
    float topRadiusScale)
{
    glm::vec3 const inside = base + glm::vec3(0, height * 0.5f, 0);
    glm::vec3 const top = base + glm::vec3(0, height, 0);
    for (size_t idx = 0; idx < segments; ++idx)
    {
        float const a0 =
            glm::two_pi<float>() * static_cast<float>(idx) / static_cast<float>(segments);
        float const a1 =
            glm::two_pi<float>() * static_cast<float>(idx + 1) / static_cast<float>(segments);
        glm::vec3 const d0(std::cos(a0), 0, std::sin(a0));
        glm::vec3 const d1(std::cos(a1), 0, std::sin(a1));
        glm::vec3 const b0 = base + d0 * radius;
        glm::vec3 const b1 = base + d1 * radius;
        glm::vec3 const t0 = top + d0 * radius * topRadiusScale;
        glm::vec3 const t1 = top + d1 * radius * topRadiusScale;
        triangle(b0, b1, t1, color, inside);
        triangle(b0, t1, t0, color, inside);
        triangle(base, b0, b1, color, inside);
        triangle(top, t0, t1, color, inside);
    }
}

void MeshBuilder::cone(glm::vec3 base, float radius, float height, size_t segments, glm::vec3 color)
{
    glm::vec3 const inside = base + glm::vec3(0, height * 0.25f, 0);
    glm::vec3 const tip = base + glm::vec3(0, height, 0);
    for (size_t idx = 0; idx < segments; ++idx)
    {
        float const a0 =
            glm::two_pi<float>() * static_cast<float>(idx) / static_cast<float>(segments);
        float const a1 =
            glm::two_pi<float>() * static_cast<float>(idx + 1) / static_cast<float>(segments);
        glm::vec3 const b0 = base + glm::vec3(std::cos(a0), 0, std::sin(a0)) * radius;
        glm::vec3 const b1 = base + glm::vec3(std::cos(a1), 0, std::sin(a1)) * radius;
        triangle(b0, b1, tip, color, inside);
        triangle(base, b0, b1, color, inside);
    }
}

void MeshBuilder::blob(
    glm::vec3 center,
    float radius,
    size_t subdivisions,
    glm::vec3 color,
    std::function<float(glm::vec3)> const &radiusScale,
    glm::vec3 axisScale)
{
    // Icosahedron, then split each triangle into 4 per subdivision, projecting new points onto the
    // sphere.
    float const t = std::numbers::phi_v<float>; // icosahedron vertex coordinate
    std::vector<glm::vec3> verts{
        {-1, t, 0},
        {1, t, 0},
        {-1, -t, 0},
        {1, -t, 0},
        {0, -1, t},
        {0, 1, t},
        {0, -1, -t},
        {0, 1, -t},
        {t, 0, -1},
        {t, 0, 1},
        {-t, 0, -1},
        {-t, 0, 1}};
    for (auto &v : verts)
        v = glm::normalize(v);
    std::vector<glm::uvec3> tris{{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
                                 {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
                                 {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
                                 {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1}};
    for (size_t s = 0; s < subdivisions; ++s)
    {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midpoints;
        auto midpoint = [&](uint32_t a, uint32_t b) -> uint32_t
        {
            auto const key = std::minmax(a, b);
            if (auto it = midpoints.find(key); it != midpoints.end())
                return it->second;
            verts.push_back(glm::normalize(verts[a] + verts[b]));
            auto const index = static_cast<uint32_t>(verts.size() - 1);
            midpoints[key] = index;
            return index;
        };
        std::vector<glm::uvec3> next;
        for (auto const &tri : tris)
        {
            uint32_t const ab = midpoint(tri.x, tri.y);
            uint32_t const bc = midpoint(tri.y, tri.z);
            uint32_t const ca = midpoint(tri.z, tri.x);
            next.insert(
                next.end(), {{tri.x, ab, ca}, {tri.y, bc, ab}, {tri.z, ca, bc}, {ab, bc, ca}});
        }
        tris = std::move(next);
    }
    for (auto &v : verts)
    {
        float const scale = radiusScale ? radiusScale(v) : 1.0f;
        v = center + v * radius * scale * axisScale;
    }
    for (auto const &tri : tris)
        triangle(verts[tri.x], verts[tri.y], verts[tri.z], color, center);
}

void MeshBuilder::smoothSphere(glm::vec3 center, float radius, size_t segments, glm::vec3 color)
{
    size_t const rings = std::max<size_t>(segments / 2, 2);
    auto const base = static_cast<uint32_t>(d_data.vertices.size());
    for (size_t ring = 0; ring <= rings; ++ring)
    {
        float const theta = glm::pi<float>() * static_cast<float>(ring) / static_cast<float>(rings);
        for (size_t segment = 0; segment <= segments; ++segment)
        {
            float const phi =
                glm::two_pi<float>() * static_cast<float>(segment) / static_cast<float>(segments);
            glm::vec3 const normal{
                std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi)};
            d_data.vertices.push_back(vertex(center + normal * radius, normal, color));
        }
    }
    auto const stride = static_cast<uint32_t>(segments + 1);
    for (uint32_t ring = 0; ring != rings; ++ring)
    {
        for (uint32_t segment = 0; segment != segments; ++segment)
        {
            uint32_t const a = base + ring * stride + segment;
            uint32_t const b = a + stride;
            d_data.indices.insert(d_data.indices.end(), {a, a + 1, b, a + 1, b + 1, b});
        }
    }
}

gfx::Vertex MeshBuilder::vertex(glm::vec3 position, glm::vec3 normal, glm::vec3 color) const
{
    return {
        glm::vec4(position, d_material.metallic),
        glm::vec4(normal, d_material.roughness),
        glm::vec4(color, 1.0f),
        glm::vec4(
            d_material.clearcoat,
            d_material.clearcoatRoughness,
            d_material.sheen,
            d_material.sheenRoughness),
        glm::vec4(color * d_material.emission, 0.0f)};
}

void MeshBuilder::place(size_t firstVertex, glm::mat4 const &model)
{
    for (size_t idx = firstVertex; idx != d_data.vertices.size(); ++idx)
    {
        gfx::Vertex &vertex = d_data.vertices[idx];
        glm::vec3 const position = model * glm::vec4(glm::vec3(vertex.position), 1.0f);
        glm::vec3 const normal = model * glm::vec4(glm::vec3(vertex.normal), 0.0f);
        vertex.position = glm::vec4(position, vertex.position.w);           // w: metallic
        vertex.normal = glm::vec4(glm::normalize(normal), vertex.normal.w); // w: roughness
    }
}

std::vector<glm::vec3> MeshBuilder::positions() const
{
    std::vector<glm::vec3> result;
    result.reserve(d_data.vertices.size());
    for (auto const &v : d_data.vertices)
        result.emplace_back(v.position);
    return result;
}

} // namespace grphx
