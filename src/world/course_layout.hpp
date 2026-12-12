#pragma once

#include "world/mesh_builder.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <vector>

namespace grphx
{

enum class PieceShape
{
    Box,
    Cylinder, // upright before rotation
};

// One part of a course, in world space.
struct CoursePiece
{
    PieceShape shape = PieceShape::Box;
    glm::vec3  center{0.0f};
    glm::vec3  halfSize{0.5f}; // box: half extents; cylinder: radius, half height, (unused)
    glm::quat  rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3  color{1.0f};
    Material   material;
    size_t     zone = 0;       // the pieces of a zone share one mesh
    bool       solid = true;   // false: only drawn (glowing strips, decoration)
};

// A pad on the course: standing in the space above it makes it the restart point.
struct CourseCheckpoint
{
    glm::vec3   min{0.0f};
    glm::vec3   max{0.0f};
    char const *name = "";
    float       yaw = 180.0f; // camera heading along the route, in degrees
};

// Where the sun stands, in degrees (see RenderSettings).
struct SunPosition
{
    float azimuth = 0.0f;
    float elevation = 0.0f;
};

// A level's own cloud layer (see RenderSettings): low enough to climb through and stand above.
struct CloudLayer
{
    float altitude = 0.0f;  // the base (m)
    float thickness = 0.0f; // m
    float scale = 1.0f;     // the size of its shapes, as a share of the full-size sky's
    float coverage = 0.5f;
    float density = 1.0f;
};

// A mirror's glass: facing -z, like the meadow's (Renderer::setMirror).
struct CourseMirror
{
    glm::vec3 center{0.0f};
    glm::vec2 halfSize{0.0f};
};

// A course built from pieces: what World turns into meshes and physics bodies.
struct CourseLayout
{
    std::vector<CoursePiece>      pieces;
    std::vector<CourseCheckpoint> checkpoints; // in course order
    // The sun at the start and after each checkpoint (one more than checkpoints).
    std::vector<float> sunElevations;
    float              sunAzimuth = 0.0f;
    glm::vec3          spawn{0.0f};
    CourseMirror       mirror;
    CloudLayer         clouds; // thickness 0: the sky's own clouds
    size_t             zones = 0;
    // Once this many checkpoints are reached, landing on the terrain counts as falling off.
    size_t groundIsOutFrom = 0;
};

} // namespace grphx
