#include "world/course_builder.hpp"

#include <algorithm>
#include <limits>

namespace grphx
{

CourseBuilder::CourseBuilder(Terrain const &terrain) :
    d_terrain(terrain),
    d_center(terrain.origin().x + terrain.halfSize(), terrain.origin().z + terrain.halfSize())
{
}

glm::vec3 CourseBuilder::world(glm::vec3 local) const
{
    return {local.x + d_center.x, local.y, local.z + d_center.y};
}

float CourseBuilder::ground(float x, float z) const
{
    return d_terrain.heightAt(x + d_center.x, z + d_center.y);
}

float CourseBuilder::lowestGround(glm::vec2 x, glm::vec2 z) const
{
    float lowest = std::numeric_limits<float>::max();
    constexpr size_t kSteps = 6;
    for (size_t ix = 0; ix <= kSteps; ++ix)
        for (size_t iz = 0; iz <= kSteps; ++iz)
            lowest = std::min(
                lowest,
                ground(
                    glm::mix(x[0], x[1], static_cast<float>(ix) / kSteps),
                    glm::mix(z[0], z[1], static_cast<float>(iz) / kSteps)));
    return lowest;
}

float CourseBuilder::highestGround(glm::vec2 x, glm::vec2 z) const
{
    float highest = std::numeric_limits<float>::lowest();
    constexpr size_t kSteps = 12;
    for (size_t ix = 0; ix <= kSteps; ++ix)
        for (size_t iz = 0; iz <= kSteps; ++iz)
            highest = std::max(
                highest,
                ground(
                    glm::mix(x[0], x[1], static_cast<float>(ix) / kSteps),
                    glm::mix(z[0], z[1], static_cast<float>(iz) / kSteps)));
    return highest;
}

void CourseBuilder::box(
    glm::vec2 x, glm::vec2 y, glm::vec2 z, glm::vec3 color, Material material, bool solid)
{
    glm::vec3 const low{x[0], y[0], z[0]};
    glm::vec3 const high{x[1], y[1], z[1]};
    rotatedBox(0.5f * (low + high), 0.5f * (high - low), kUpright, color, material, solid);
}

void CourseBuilder::column(glm::vec2 x, glm::vec2 z, float top, glm::vec3 color, Material material)
{
    box(x, {lowestGround(x, z) - 1.0f, top}, z, color, material);
}

void CourseBuilder::rotatedBox(
    glm::vec3 center,
    glm::vec3 halfSize,
    glm::quat rotation,
    glm::vec3 color,
    Material material,
    bool solid)
{
    add({PieceShape::Box, world(center), halfSize, rotation, color, material, d_zone, solid});
}

void CourseBuilder::cylinder(
    glm::vec3 center,
    float radius,
    float halfHeight,
    glm::vec3 color,
    Material material,
    bool solid,
    glm::quat rotation)
{
    add(
        {PieceShape::Cylinder,
         world(center),
         {radius, halfHeight, radius},
         rotation,
         color,
         material,
         d_zone,
         solid});
}

void CourseBuilder::post(
    glm::vec2 xz, float radius, glm::vec2 y, glm::vec3 color, Material material)
{
    cylinder({xz.x, 0.5f * (y[0] + y[1]), xz.y}, radius, 0.5f * (y[1] - y[0]), color, material);
}

void CourseBuilder::pillar(
    glm::vec2 xz, float radius, float top, glm::vec3 color, Material material)
{
    float const bottom =
        lowestGround({xz.x - radius, xz.x + radius}, {xz.y - radius, xz.y + radius}) - 1.0f;
    post(xz, radius, {bottom, top}, color, material);
}

void CourseBuilder::flutedColumn(
    glm::vec3 base,
    float radius,
    float topRadius,
    float height,
    glm::vec3 color,
    Material material,
    glm::quat rotation)
{
    glm::vec3 const center = base + rotation * glm::vec3(0.0f, 0.5f * height, 0.0f);
    add(
        {PieceShape::Column,
         world(center),
         {radius, 0.5f * height, topRadius},
         rotation,
         color,
         material,
         d_zone,
         true});
}

void CourseBuilder::add(CoursePiece piece)
{
    piece.texture = d_texture;
    piece.chamfer = d_chamfer;
    d_layout.pieces.push_back(piece);
}

void CourseBuilder::model(char const *name, glm::vec3 position, float yaw, float scale, bool solid)
{
    d_layout.models.push_back({name, "", world(position), yaw, scale, solid});
}

void CourseBuilder::modelPart(
    char const *name, char const *part, glm::vec3 position, float yaw, float scale, bool solid)
{
    d_layout.models.push_back({name, part, world(position), yaw, scale, solid});
}

void CourseBuilder::checkpointArea(
    glm::vec2 center, glm::vec2 halfSize, float top, char const *name, float yaw)
{
    glm::vec2 const low = center - halfSize;
    glm::vec2 const high = center + halfSize;
    d_layout.checkpoints.push_back(
        {world({low.x, top - 0.5f, low.y}), world({high.x, top + 3.0f, high.y}), name, yaw});
}

void CourseBuilder::checkpoint(
    glm::vec2 center, glm::vec2 halfSize, float top, char const *name, float luminance, float yaw)
{
    glm::vec2 const low = center - halfSize;
    glm::vec2 const high = center + halfSize;
    box({low.x, high.x},
        {top - 0.03f, top + 0.02f},
        {low.y, high.y},
        kPadColor,
        glow(luminance),
        false);
    d_layout.checkpoints.push_back(
        {world({low.x, top - 0.5f, low.y}), world({high.x, top + 3.0f, high.y}), name, yaw});
}

void CourseBuilder::stripsAlongZ(
    glm::vec2 x, glm::vec2 z, float y, int faces, glm::vec3 color, float luminance)
{
    for (int const side : {-1, 1})
    {
        if (faces != 0 and faces != side)
            continue;
        float const face = side < 0 ? x[0] : x[1];
        float const out = static_cast<float>(side) * 0.04f;
        box({face + std::min(0.0f, out), face + std::max(0.0f, out)},
            {y - 0.07f, y + 0.07f},
            {z[0] + 0.3f, z[1] - 0.3f},
            color,
            glow(luminance),
            false);
    }
}

void CourseBuilder::stripsAlongX(
    glm::vec2 x, glm::vec2 z, float y, int faces, glm::vec3 color, float luminance)
{
    for (int const side : {-1, 1})
    {
        if (faces != 0 and faces != side)
            continue;
        float const face = side < 0 ? z[0] : z[1];
        float const out = static_cast<float>(side) * 0.04f;
        box({x[0] + 0.3f, x[1] - 0.3f},
            {y - 0.07f, y + 0.07f},
            {face + std::min(0.0f, out), face + std::max(0.0f, out)},
            color,
            glow(luminance),
            false);
    }
}

} // namespace grphx
