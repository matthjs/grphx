#include "world/mesh_builder.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <array>
#include <map>

namespace grphx {

void MeshBuilder::triangle(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 color, glm::vec3 inside) {
    glm::vec3 normal = glm::cross(b - a, c - a);
    const float length = glm::length(normal);
    if (length < 1e-8f)
        return;
    normal /= length;
    if (glm::dot(normal, (a + b + c) / 3.0f - inside) < 0.0f) {
        std::swap(b, c);
        normal = -normal;
    }
    const auto base = static_cast<uint32_t>(data.vertices.size());
    for (glm::vec3 p : {a, b, c})
        data.vertices.push_back({glm::vec4(p, 1.0f), glm::vec4(normal, 0.0f), glm::vec4(color, 1.0f)});
    data.indices.insert(data.indices.end(), {base, base + 1, base + 2});
}

void MeshBuilder::box(glm::vec3 center, glm::vec3 h, glm::vec3 color) {
    const std::array<glm::vec3, 8> c{{
        center + glm::vec3(-h.x, -h.y, -h.z), center + glm::vec3(h.x, -h.y, -h.z),
        center + glm::vec3(h.x, h.y, -h.z),   center + glm::vec3(-h.x, h.y, -h.z),
        center + glm::vec3(-h.x, -h.y, h.z),  center + glm::vec3(h.x, -h.y, h.z),
        center + glm::vec3(h.x, h.y, h.z),    center + glm::vec3(-h.x, h.y, h.z),
    }};
    const int faces[6][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 5, 4}, {3, 2, 6, 7}, {0, 3, 7, 4}, {1, 2, 6, 5}};
    for (const auto& f : faces) {
        triangle(c[f[0]], c[f[1]], c[f[2]], color, center);
        triangle(c[f[0]], c[f[2]], c[f[3]], color, center);
    }
}

void MeshBuilder::cylinder(glm::vec3 base, float radius, float height, int segments, glm::vec3 color,
                           float topRadiusScale) {
    const glm::vec3 inside = base + glm::vec3(0, height * 0.5f, 0);
    const glm::vec3 top = base + glm::vec3(0, height, 0);
    for (int i = 0; i < segments; ++i) {
        const float a0 = glm::two_pi<float>() * static_cast<float>(i) / static_cast<float>(segments);
        const float a1 = glm::two_pi<float>() * static_cast<float>(i + 1) / static_cast<float>(segments);
        const glm::vec3 d0(std::cos(a0), 0, std::sin(a0)), d1(std::cos(a1), 0, std::sin(a1));
        const glm::vec3 b0 = base + d0 * radius, b1 = base + d1 * radius;
        const glm::vec3 t0 = top + d0 * radius * topRadiusScale, t1 = top + d1 * radius * topRadiusScale;
        triangle(b0, b1, t1, color, inside);
        triangle(b0, t1, t0, color, inside);
        triangle(base, b0, b1, color, inside);
        triangle(top, t0, t1, color, inside);
    }
}

void MeshBuilder::cone(glm::vec3 base, float radius, float height, int segments, glm::vec3 color) {
    const glm::vec3 inside = base + glm::vec3(0, height * 0.25f, 0);
    const glm::vec3 tip = base + glm::vec3(0, height, 0);
    for (int i = 0; i < segments; ++i) {
        const float a0 = glm::two_pi<float>() * static_cast<float>(i) / static_cast<float>(segments);
        const float a1 = glm::two_pi<float>() * static_cast<float>(i + 1) / static_cast<float>(segments);
        const glm::vec3 b0 = base + glm::vec3(std::cos(a0), 0, std::sin(a0)) * radius;
        const glm::vec3 b1 = base + glm::vec3(std::cos(a1), 0, std::sin(a1)) * radius;
        triangle(b0, b1, tip, color, inside);
        triangle(base, b0, b1, color, inside);
    }
}

void MeshBuilder::blob(glm::vec3 center, float radius, int subdivisions, glm::vec3 color,
                       const std::function<float(glm::vec3)>& radiusScale, glm::vec3 axisScale) {
    // Icosahedron, then split each triangle into 4 per subdivision, projecting new points onto the sphere.
    const float t = (1.0f + std::sqrt(5.0f)) / 2.0f;
    std::vector<glm::vec3> verts{{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
                                 {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    for (auto& v : verts)
        v = glm::normalize(v);
    std::vector<glm::uvec3> tris{{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                                 {11, 10, 2}, {10, 7, 6}, {7, 1, 8},   {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
                                 {3, 8, 9},  {4, 9, 5},  {2, 4, 11},  {6, 2, 10}, {8, 6, 7},   {9, 8, 1}};
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midpoints;
        auto midpoint = [&](uint32_t a, uint32_t b) -> uint32_t {
            const auto key = std::minmax(a, b);
            if (auto it = midpoints.find(key); it != midpoints.end())
                return it->second;
            verts.push_back(glm::normalize(verts[a] + verts[b]));
            const auto index = static_cast<uint32_t>(verts.size() - 1);
            midpoints[key] = index;
            return index;
        };
        std::vector<glm::uvec3> next;
        for (const auto& tri : tris) {
            const uint32_t ab = midpoint(tri.x, tri.y), bc = midpoint(tri.y, tri.z), ca = midpoint(tri.z, tri.x);
            next.insert(next.end(), {{tri.x, ab, ca}, {tri.y, bc, ab}, {tri.z, ca, bc}, {ab, bc, ca}});
        }
        tris = std::move(next);
    }
    for (auto& v : verts) {
        const float scale = radiusScale ? radiusScale(v) : 1.0f;
        v = center + v * radius * scale * axisScale;
    }
    for (const auto& tri : tris)
        triangle(verts[tri.x], verts[tri.y], verts[tri.z], color, center);
}

std::vector<glm::vec3> MeshBuilder::positions() const {
    std::vector<glm::vec3> result;
    result.reserve(data.vertices.size());
    for (const auto& v : data.vertices)
        result.emplace_back(v.position);
    return result;
}

} // namespace grphx
