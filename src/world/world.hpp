#pragma once

#include "gfx/mesh.hpp"
#include "gfx/renderer.hpp"
#include "physics/physics.hpp"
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

// The meadow: terrain plus scattered rocks, hilltop ruins, and pushable crates and balls.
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
    glm::vec3                     d_ruinsCenter{0.0f};
    gfx::MeshId                   d_terrainMesh = 0;
    std::vector<StaticInstance>   d_statics;
    std::vector<DynamicInstance>  d_dynamics;

    public:
        World(gfx::Renderer &renderer, Physics &physics, uint32_t seed);

        void collectDraws(std::vector<gfx::DrawItem> &out) const;
        void resetDynamicObjects();

        Terrain const &terrain() const { return d_terrain; }
        glm::vec3 spawnPoint() const { return d_spawn; }
        glm::vec3 ruinsCenter() const { return d_ruinsCenter; }
        // Where grass grows: the terrain, minus the ruins' stone floor.
        gfx::GrassField grassField() const;

    private:
        void buildRocks(gfx::Renderer &renderer, uint32_t seed);
        void buildRuins(gfx::Renderer &renderer);
        void buildDynamicObjects(gfx::Renderer &renderer);
        bool findSpot(
            std::mt19937 &rng, float minDistanceFromSpawn, float maxSlope, glm::vec3 &out) const;
};

} // namespace grphx
