#pragma once

#include "gfx/mesh.hpp"
#include "gfx/renderer.hpp"
#include "physics/physics.hpp"
#include "world/level.hpp"
#include "world/mesh_builder.hpp"
#include "world/terrain.hpp"

#include <glm/glm.hpp>

#include <optional>
#include <random>
#include <vector>

namespace grphx::gfx
{
class Renderer;
}

namespace grphx
{

// The levels: the meadow (rolling hills, a few rocks, a tea table on a hilltop and balls to kick
// around) and the parkour arena far beside it. Builds both the render meshes and the physics
// bodies.
class World
{
    struct StaticInstance
    {
        gfx::MeshId mesh;
        glm::mat4   model;
        Level       level = Level::Meadow;
    };

    // A pad on the course: standing on it makes falling off start over from there.
    struct Checkpoint
    {
        glm::vec3   min{0.0f}; // the space above the pad
        glm::vec3   max{0.0f};
        char const *name = "";
    };

    struct DynamicInstance
    {
        gfx::MeshId mesh;
        JPH::BodyID body;
        glm::vec3   spawnPosition;
        glm::quat   spawnRotation;
    };

    Physics                      &d_physics;
    Terrain                       d_terrain;
    glm::vec3                     d_spawn{0.0f};
    glm::vec3                     d_landmark{0.0f};
    glm::vec3                     d_testBed{0.0f};
    glm::vec3                     d_parkour{0.0f};  // where the wall-running course starts
    glm::vec3                     d_arenaSpawn{0.0f};
    std::vector<Checkpoint>       d_checkpoints;    // in course order
    size_t                        d_checkpoint = 0; // 1 + the last one reached, 0 for none
    Level                         d_level = Level::Meadow;
    std::vector<gfx::MeshId>      d_terrainChunks;
    std::vector<StaticInstance>   d_statics;
    std::vector<DynamicInstance>  d_dynamics;
    // The ball gun's balls: the same balls, created when fired and reused oldest first.
    static constexpr size_t  kMaxShots = 24;
    JPH::ShapeRefC           d_ballShape;
    std::vector<gfx::MeshId> d_ballMeshes; // one per colour
    std::vector<JPH::BodyID> d_shots;
    size_t                   d_oldestShot = 0;
    std::vector<glm::mat4>   d_previousBodies;

    public:
        World(gfx::Renderer &renderer, Physics &physics, uint32_t seed);

        void rememberBodyTransforms();
        // Only the meadow's ground: a clear stage for contact sheets.
        void collectTerrain(std::vector<gfx::DrawItem> &out) const;
        void collectDraws(std::vector<gfx::DrawItem> &out, float fraction) const;
        // Puts the balls back where they started and removes the ones the ball gun fired.
        void resetDynamicObjects();
        // Fires a ball from `position` at `velocity` (m/s).
        void shootBall(glm::vec3 position, glm::vec3 velocity);

        Terrain const &terrain() const { return d_terrain; }
        // Where the player starts in the current level, and starts over after a fall.
        glm::vec3 spawnPoint() const;
        // Where respawning on request (R) goes: the last checkpoint reached, else the spawn point.
        glm::vec3 restartPoint() const;
        // Reaching a checkpoint further along the course makes it the restart point. Returns its
        // name when one is reached.
        std::optional<char const *> reachCheckpoint(glm::vec3 position);
        // Back to the start of the course.
        void clearCheckpoint() { d_checkpoint = 0; }
        Level level() const { return d_level; }
        // Below this height the player has fallen out of the current level.
        float fallLimit() const;
        // Only the current level is drawn; the others stay in the physics world, far away.
        void setLevel(Level level);
        glm::vec3 landmark() const { return d_landmark; }
        // Where the material test bed stands (spheres for judging the shading).
        glm::vec3 testBed() const { return d_testBed; }
        // The start of the wall-running course, facing along it (+z).
        glm::vec3 parkour() const { return d_parkour; }
        // Where grass grows.
        gfx::GrassField grassField() const;
        gfx::Lake lake() const;
        // The dynamic objects, as shapes that make ripples (appended, in a fixed order).
        void collectWaterBodies(std::vector<gfx::WaterBody> &out) const;
        // Lets the dynamic objects in the lake float: buoyancy and water drag for the next step.
        void applyWaterForces(float deltaSeconds);

    private:
        void buildRocks(gfx::Renderer &renderer, uint32_t seed);
        void buildMirror(gfx::Renderer &renderer);
        void buildTeaParty(gfx::Renderer &renderer);
        void buildDynamicObjects(gfx::Renderer &renderer);
        void buildTestBed(gfx::Renderer &renderer);
        void buildParkour(gfx::Renderer &renderer);
        void buildArena(gfx::Renderer &renderer);
        // The course beyond the first slide: vaults, pillars, a climbing wall, a wall-run chain
        // and a long slide to the finish.
        void buildArenaFinale(gfx::Renderer &renderer);
        // A very hard course off the right of the start platform: beams, small pillars, a jump
        // that needs the double jump, a wall-run chain into a ledge, a narrow shaft and a drop to
        // its finish.
        void buildHardCourse(gfx::Renderer &renderer);
        // A block from below the course's base level up to `top`, spanning x[0]..x[1] and
        // z[0]..z[1] (arena coordinates).
        void
        addColumn(gfx::Renderer &renderer, glm::vec2 x, glm::vec2 z, float top, glm::vec3 color);
        // A pad flush with a platform's top whose space above is a checkpoint.
        void addCheckpoint(
            gfx::Renderer &renderer,
            glm::vec2 center,
            glm::vec2 halfSize,
            float top,
            char const *name);
        // A box in the arena, `center` and `halfSize` relative to its origin, tilted `pitch`
        // radians about the x axis (a ramp).
        void addBlock(
            gfx::Renderer &renderer,
            glm::vec3 center,
            glm::vec3 halfSize,
            glm::vec3 color,
            float pitch = 0.0f);
        void addWall(
            gfx::Renderer &renderer,
            glm::vec2 center,
            glm::vec2 halfSize,
            float height,
            glm::vec3 color);
        void addTestSphere(
            gfx::Renderer &renderer,
            glm::vec2 position,
            size_t row,
            glm::vec3 color,
            Material material);
        void addColorChecker(gfx::Renderer &renderer, glm::vec2 position);
        bool findSpot(
            std::mt19937 &rng, float minDistanceFromSpawn, float maxSlope, glm::vec3 &out) const;
};

} // namespace grphx
