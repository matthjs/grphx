#pragma once

#include "gfx/mesh.hpp"
#include "gfx/renderer.hpp"
#include "physics/physics.hpp"
#include "world/mesh_builder.hpp"
#include "world/terrain.hpp"

#include <glm/glm.hpp>

#include <random>
#include <vector>

namespace grphx::gfx
{
class Renderer;
}

namespace grphx
{

// The meadow: rolling hills, a few rocks, a tea table on a hilltop and balls to kick around.
// Builds both the render meshes and the physics bodies.
class World
{
    struct StaticInstance
    {
        gfx::MeshId mesh;
        glm::mat4   model;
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
    glm::vec3                     d_parkour{0.0f}; // where the wall-running course starts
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
        void collectDraws(std::vector<gfx::DrawItem> &out, float fraction) const;
        // Puts the balls back where they started and removes the ones the ball gun fired.
        void resetDynamicObjects();
        // Fires a ball from `position` at `velocity` (m/s).
        void shootBall(glm::vec3 position, glm::vec3 velocity);

        Terrain const &terrain() const { return d_terrain; }
        glm::vec3 spawnPoint() const { return d_spawn; }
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
