#pragma once

#include "gfx/mesh.hpp"
#include "physics/physics.hpp"
#include "world/terrain.hpp"

#include <glm/glm.hpp>

#include <random>
#include <vector>

namespace grphx::gfx {
class Renderer;
}

namespace grphx {

// The meadow: terrain plus scattered trees, rocks, hilltop ruins, and pushable crates and balls.
// Builds both the render meshes and the physics bodies.
class World {
public:
    World(gfx::Renderer& renderer, Physics& physics, uint32_t seed);

    void collectDraws(std::vector<gfx::DrawItem>& out) const;
    void resetDynamicObjects();

    const Terrain& terrain() const { return terrain_; }
    glm::vec3 spawnPoint() const { return spawn_; }
    glm::vec3 ruinsCenter() const { return ruinsCenter_; }

private:
    struct StaticInstance {
        gfx::MeshId mesh;
        glm::mat4 model;
    };
    struct DynamicInstance {
        gfx::MeshId mesh;
        JPH::BodyID body;
        glm::vec3 spawnPosition;
        glm::quat spawnRotation;
    };

    void buildTrees(gfx::Renderer& renderer, uint32_t seed);
    void buildRocks(gfx::Renderer& renderer, uint32_t seed);
    void buildRuins(gfx::Renderer& renderer);
    void buildDynamicObjects(gfx::Renderer& renderer);
    bool findSpot(std::mt19937& rng, float minDistanceFromSpawn, float maxSlope, glm::vec3& out) const;

    Physics& physics_;
    Terrain terrain_;
    glm::vec3 spawn_{0.0f};
    glm::vec3 ruinsCenter_{0.0f};
    gfx::MeshId terrainMesh_ = 0;
    std::vector<StaticInstance> statics_;
    std::vector<DynamicInstance> dynamics_;
};

} // namespace grphx
