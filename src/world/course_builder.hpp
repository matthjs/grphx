#pragma once

#include "world/course_layout.hpp"
#include "world/mesh_builder.hpp"
#include "world/terrain.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cstddef>

namespace grphx
{

// A surface glowing at `luminance` (cd/m^2) in its colour.
constexpr Material glow(float luminance)
{
    return {.roughness = 0.5f, .emission = luminance};
}

inline constexpr float kPadGlow = 1500.0f; // a checkpoint pad by day
inline glm::quat const kUpright{1.0f, 0.0f, 0.0f, 0.0f};
inline glm::vec3 const kPadColor{1.00f, 0.77f, 0.34f};

// Collects the pieces of a course. Works in coordinates around the terrain's middle (x, z);
// heights are world heights.
class CourseBuilder
{
    Terrain const &d_terrain;
    glm::vec2      d_center;
    CourseLayout   d_layout;
    size_t         d_zone = 0;
    PieceTexture   d_texture;
    float          d_chamfer = 0.0f;

    public:
        explicit CourseBuilder(Terrain const &terrain);

        void setZone(size_t zone) { d_zone = zone; }
        // The texture and chamfer of the pieces added after this call.
        void setTexture(PieceTexture texture) { d_texture = texture; }
        void setChamfer(float chamfer) { d_chamfer = chamfer; }
        CourseLayout &layout() { return d_layout; }
        glm::vec3 world(glm::vec3 local) const;
        float ground(float x, float z) const;
        // Over a rectangle, sampled every few metres.
        float lowestGround(glm::vec2 x, glm::vec2 z) const;
        float highestGround(glm::vec2 x, glm::vec2 z) const;

        // A box spanning x[0]..x[1], y[0]..y[1] and z[0]..z[1].
        void
        box(glm::vec2 x,
            glm::vec2 y,
            glm::vec2 z,
            glm::vec3 color,
            Material material,
            bool solid = true);
        // A box from below the ground up to `top`.
        void column(glm::vec2 x, glm::vec2 z, float top, glm::vec3 color, Material material);
        void rotatedBox(
            glm::vec3 center,
            glm::vec3 halfSize,
            glm::quat rotation,
            glm::vec3 color,
            Material material,
            bool solid = true);
        void cylinder(
            glm::vec3 center,
            float radius,
            float halfHeight,
            glm::vec3 color,
            Material material,
            bool solid = true,
            glm::quat rotation = kUpright);
        // An upright cylinder from `bottom` up to `top`.
        void post(glm::vec2 xz, float radius, glm::vec2 y, glm::vec3 color, Material material);
        // The same from below the ground.
        void pillar(glm::vec2 xz, float radius, float top, glm::vec3 color, Material material);
        // A fluted column shaft standing on `base`, `height` tall (tilted by `rotation` about
        // its base: a fallen drum).
        void flutedColumn(
            glm::vec3 base,
            float radius,
            float topRadius,
            float height,
            glm::vec3 color,
            Material material,
            glm::quat rotation = kUpright);
        // A downloaded model with its origin at `position` (see ModelPlacement).
        void model(char const *name, glm::vec3 position, float yaw, float scale, bool solid = true);
        // One piece of a modular kit (a node of the model), its origin at `position`.
        void modelPart(
            char const *name,
            char const *part,
            glm::vec3 position,
            float yaw,
            float scale = 1.0f,
            bool solid = true);
        // A checkpoint without a pad: the space from `top` up, over a rectangle.
        void checkpointArea(
            glm::vec2 center, glm::vec2 halfSize, float top, char const *name, float yaw = 180.0f);
        // A glowing pad flush with the floor at `top`; the space above it is a checkpoint.
        void checkpoint(
            glm::vec2 center,
            glm::vec2 halfSize,
            float top,
            char const *name,
            float luminance = kPadGlow,
            float yaw = 180.0f);
        // Glowing strips along a wall's faces that look along x (`faces`: -1, 1 or 0 for both).
        void stripsAlongZ(
            glm::vec2 x, glm::vec2 z, float y, int faces, glm::vec3 color, float luminance);
        void stripsAlongX(
            glm::vec2 x, glm::vec2 z, float y, int faces, glm::vec3 color, float luminance);

    private:
        void add(CoursePiece piece);
};

} // namespace grphx
