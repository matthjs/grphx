#pragma once

#include "gfx/mesh.hpp"

#include <functional>

namespace grphx {

// Builds simple procedural meshes with flat (faceted) shading: a stylized low-poly look.
class MeshBuilder {
public:
    gfx::MeshData data;

    // `inside` is a point inside the shape; used to make every face normal point outwards.
    void triangle(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 color, glm::vec3 inside);

    void box(glm::vec3 center, glm::vec3 halfExtents, glm::vec3 color);
    void cylinder(glm::vec3 base, float radius, float height, int segments, glm::vec3 color,
                  float topRadiusScale = 1.0f);
    void cone(glm::vec3 base, float radius, float height, int segments, glm::vec3 color);
    // Icosphere whose radius can be displaced per direction (for rocks and tree canopies).
    void blob(glm::vec3 center, float radius, int subdivisions, glm::vec3 color,
              const std::function<float(glm::vec3)>& radiusScale = {}, glm::vec3 axisScale = glm::vec3(1.0f));

    std::vector<glm::vec3> positions() const; // for building collision shapes
};

} // namespace grphx
