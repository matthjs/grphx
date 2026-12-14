#pragma once

#include "world/mesh_builder.hpp"
#include "world/terrain.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace grphx
{

// The kinds of object a level holds (see docs/plans/levels-as-data.md).
enum class ObjectType
{
    Box,        // halfSize: half extents
    Cylinder,   // upright before rotation; halfSize: radius, half height, (unused)
    Column,     // a fluted shaft; halfSize: radius, half height, top radius
    Wedge,      // a surf ramp along the ridge from -> to
    Model,      // a glTF model from the asset library (asset, part)
    Builtin,    // a prop made in C++ (asset names it, see builtin_props.hpp)
    Checkpoint, // the box min..max; standing in it makes it the restart point
    Mirror,     // glass facing -z, halfSize.x by halfSize.y
    Ball,       // a ball to kick around
    Marker,     // a named point (dev teleports)
};

// What an object collides as.
enum class Collision
{
    None,  // only drawn
    Shape, // its primitive (box, cylinder, wedge) or a builtin's own shape
    Mesh,  // a model's triangles
    Hull,  // the convex hull of its vertices (builtin rocks)
};

// One object of a level. Which fields mean something depends on the type.
struct LevelObject
{
    uint32_t    id = 0;             // unique in its level, never reused
    ObjectType  type = ObjectType::Box;
    glm::vec3   position{0.0f};     // the centre of primitives, mirrors; the origin of the rest
    glm::quat   rotation{1.0f, 0.0f, 0.0f, 0.0f};
    float       scale = 1.0f;       // models and builtins
    glm::vec3   halfSize{0.5f};     // primitives and mirrors
    glm::vec3   color{1.0f};        // primitives, builtins that take one, balls
    Material    finish;             // primitives, builtins that take one
    std::string texture;            // a texture set of the library; empty: colour only
    float       textureTile = 2.0f; // metres per repeat
    float       chamfer = 0.0f;     // boxes: edges cut off this far (m)
    Collision   collision = Collision::Shape;
    std::string asset;              // models and builtins
    std::string part;               // models: one node of a modular kit; empty: all
    float       height = 0.0f;      // builtins that take one (a test sphere's pedestal)
    std::string name;               // checkpoints and markers
    float       yaw = 180.0f;       // checkpoints: the camera heading along the route (degrees)
    glm::vec3   min{0.0f};          // checkpoints
    glm::vec3   max{0.0f};
    glm::vec3   from{0.0f};         // wedges: the ridge
    glm::vec3   to{0.0f};
    float       steepness = 60.0f;  // wedges: of the faces, degrees
};

// A level's terrain: procedural hills around the origin with a lake.
struct LevelTerrain
{
    TerrainSettings settings;
    std::string     ground; // a texture set of the library; empty: the meadow's colours
    float           groundTile = 4.0f;
    bool            grass = true;
};

// A level's own cloud layer: low enough to climb through and stand above.
struct LevelClouds
{
    float altitude = 0.0f; // the base (m)
    float thickness = 0.0f;
    float scale = 1.0f;    // the size of its shapes, as a share of the full-size sky's
    float coverage = 0.5f;
    float density = 1.0f;
};

// Where the sun stands, in degrees (see RenderSettings).
struct SunPosition
{
    float azimuth = 0.0f;
    float elevation = 0.0f;
};

// The sun's position: fixed azimuth, an elevation at the start and after each checkpoint.
struct LevelSun
{
    float              azimuth = 0.0f;
    std::vector<float> elevations;
};

struct LevelEnvironment
{
    std::optional<LevelTerrain> terrain; // none: no ground, grass or lake
    std::optional<LevelSun>     sun;     // none: the render settings' sun
    std::optional<LevelClouds>  clouds;  // none: the sky's own clouds
    std::optional<float>        fog;     // none: the render settings' haze
};

// An axis-aligned box: entering it means falling off.
struct KillVolume
{
    glm::vec3 min{0.0f};
    glm::vec3 max{0.0f};
};

struct LevelRules
{
    float                   killHeight = -60.0f; // below this the player has fallen off
    std::vector<KillVolume> killVolumes;
    // Once this many checkpoints are reached, landing on the terrain counts as falling off.
    std::optional<size_t> groundIsOutFrom;
};

// A level as its file describes it: no GPU or physics resources.
struct LevelDesc
{
    LevelEnvironment         environment;
    glm::vec3                spawn{0.0f};
    float                    spawnYaw = 180.0f; // degrees
    LevelRules               rules;
    std::vector<LevelObject> objects;           // checkpoints among them in course order
};

// One entry of the level index: what the menu shows.
struct LevelEntry
{
    std::string id; // its folder in assets/levels
    std::string name;
    std::string description;
};

struct LevelIndex
{
    std::string             start; // the level the game starts in
    std::vector<LevelEntry> levels;
};

} // namespace grphx
