#pragma once

#include "gfx/mesh.hpp"
#include "gfx/renderer.hpp"
#include "level/asset_library.hpp"
#include "level/level_desc.hpp"
#include "physics/physics.hpp"
#include "world/static_model.hpp"
#include "world/terrain.hpp"

#include <glm/glm.hpp>

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace grphx
{

// A loaded level: the meshes and physics bodies built from its description, and its rules.
// Everything it creates is freed when it is destroyed. Code outside src/level sees levels only
// through this interface.
class LevelRuntime
{
    struct StaticInstance
    {
        gfx::MeshId mesh;
        glm::mat4   model;
    };

    struct Ball
    {
        gfx::MeshId mesh;
        JPH::BodyID body;
        glm::vec3   spawnPosition;
    };

    struct Mirror
    {
        gfx::MeshId glass;
        glm::vec3   center{0.0f};
        glm::vec2   halfSize{0.0f};
    };

    // A glTF model, loaded once however often it is placed.
    struct LoadedModel
    {
        StaticModel    model;
        JPH::ShapeRefC shape; // its triangles, for collision
    };

    gfx::Renderer               &d_renderer;
    Physics                     &d_physics;
    LevelDesc                    d_desc;
    std::optional<Terrain>       d_terrain;
    std::vector<gfx::MeshId>     d_terrainChunks;
    std::vector<StaticInstance>  d_statics;
    std::vector<Ball>            d_balls;
    std::optional<Mirror>        d_mirror;
    std::vector<LevelObject const *> d_checkpoints; // in course order
    std::map<std::string, LoadedModel> d_models;         // by "<asset>/<part>"
    std::vector<JPH::BodyID>           d_bodies;         // every body the level made
    gfx::ResourceScope                 d_resources;
    size_t                             d_checkpoint = 0; // 1 + the last reached; 0: none

    public:
        LevelRuntime(
            LevelDesc desc, AssetLibrary const &library, gfx::Renderer &renderer, Physics &physics);
        ~LevelRuntime();
        LevelRuntime(LevelRuntime const &) = delete;
        LevelRuntime &operator=(LevelRuntime const &) = delete;

        LevelDesc const &desc() const { return d_desc; }
        Terrain const *terrain() const { return d_terrain ? &*d_terrain : nullptr; }

        // Where the player starts, and starts over after a fall with no checkpoint reached.
        glm::vec3 spawnPoint() const { return d_desc.spawn; }
        // The last checkpoint reached, else the spawn point.
        glm::vec3 restartPoint() const;
        float restartYaw() const;
        // Reaching a checkpoint further along the course makes it the restart point. Returns its
        // name when one is reached.
        std::optional<std::string> reachCheckpoint(glm::vec3 position);
        // As if the first `count` checkpoints were reached (for testing).
        void reachCheckpoints(size_t count);
        void clearCheckpoint() { d_checkpoint = 0; }
        size_t reachedCheckpoints() const { return d_checkpoint; }
        bool hasCheckpoints() const { return not d_checkpoints.empty(); }
        bool fellOff(glm::vec3 position) const;

        std::optional<SunPosition> sun() const;
        std::optional<LevelClouds> const &clouds() const { return d_desc.environment.clouds; }
        std::optional<float> fog() const { return d_desc.environment.fog; }
        // The level's lake; none without terrain.
        std::optional<gfx::Lake> lake() const;
        // A named marker's position.
        std::optional<glm::vec3> marker(std::string const &name) const;

        // Gives the renderer the level's grass field, lake and mirror.
        void applyScenery(gfx::Renderer &renderer) const;
        void collectTerrain(std::vector<gfx::DrawItem> &out) const;
        // The static draws: terrain, primitives, models and props.
        void collectStatics(std::vector<gfx::DrawItem> &out) const;

        // The balls, for the world to draw, float and put back.
        size_t ballCount() const { return d_balls.size(); }
        JPH::BodyID ballBody(size_t idx) const { return d_balls[idx].body; }
        gfx::MeshId ballMesh(size_t idx) const { return d_balls[idx].mesh; }
        void resetBalls();

    private:
        void buildTerrain(LevelTerrain const &settings, AssetLibrary const &library);
        // Merges the primitives into one mesh per region and texture, and adds their bodies.
        void buildPrimitives(AssetLibrary const &library);
        void loadModels(AssetLibrary const &library);
        void addModel(LevelObject const &object);
        void addBuiltins();
        void addMirror(LevelObject const &object);
        void addBalls();
        JPH::BodyID addStaticBody(
            JPH::Shape const *shape,
            glm::vec3 position,
            glm::quat rotation = glm::quat(1, 0, 0, 0));
};

} // namespace grphx
