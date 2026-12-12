#pragma once

#include "gfx/mesh.hpp"

#include <functional>

namespace grphx
{

// How a surface reflects light under PBR shading, beyond its colour.
struct Material
{
    float roughness = 0.6f; // 0 = mirror-smooth, 1 = fully rough
    float metallic = 0.0f;  // 0 = dielectric, 1 = metal
    float clearcoat = 0.0f; // strength of a smooth varnish layer (glaze, car paint)
    float clearcoatRoughness = 0.05f;
    float sheen = 0.0f;     // velvet-like rim light from fibres (0 = none)
    float sheenRoughness = 0.5f;
    // Light given off in the surface's colour (cd/m^2 for white). Sunlit white is about 30000;
    // well above that glows and blooms in daylight, far less is enough at night.
    float emission = 0.0f;
};

// Builds simple procedural meshes, mostly with flat (faceted) shading: a stylized low-poly look.
class MeshBuilder
{
    gfx::MeshData d_data;
    Material      d_material;

    public:
        gfx::MeshData const &data() const { return d_data; }

        // Applies to every shape added after this call.
        void setMaterial(Material material) { d_material = material; }

        // `inside` is a point inside the shape; used to make every face normal point outwards.
        void triangle(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 color, glm::vec3 inside);

        void box(glm::vec3 center, glm::vec3 halfExtents, glm::vec3 color);
        void cylinder(
            glm::vec3 base,
            float radius,
            float height,
            size_t segments,
            glm::vec3 color,
            float topRadiusScale = 1.0f);
        void cone(glm::vec3 base, float radius, float height, size_t segments, glm::vec3 color);
        // Icosphere whose radius can be displaced per direction (for rocks and tree canopies).
        void blob(
            glm::vec3 center,
            float radius,
            size_t subdivisions,
            glm::vec3 color,
            std::function<float(glm::vec3)> const &radiusScale = {},
            glm::vec3 axisScale = glm::vec3(1.0f));

        // A UV sphere with smooth normals, for judging materials without facets.
        void smoothSphere(glm::vec3 center, float radius, size_t segments, glm::vec3 color);

        std::vector<glm::vec3> positions() const; // for building collision shapes
        size_t vertexCount() const { return d_data.vertices.size(); }
        // Moves the vertices from `firstVertex` on by `model` (a rotation and translation): shapes
        // built around the origin, then placed.
        void place(size_t firstVertex, glm::mat4 const &model);

    private:
        gfx::Vertex vertex(glm::vec3 position, glm::vec3 normal, glm::vec3 color) const;
};

} // namespace grphx
