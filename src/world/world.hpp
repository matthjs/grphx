#pragma once

#include "gfx/mesh.hpp"
#include "gfx/renderer.hpp"
#include "level/asset_library.hpp"
#include "level/level_desc.hpp"
#include "level/level_runtime.hpp"
#include "physics/physics.hpp"

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace grphx
{

// The world the player is in: the current level, loaded from its file in assets/levels, and what
// lives across levels (the ball gun's balls).
class World
{
    // The ball gun's balls: the same balls, created when fired and reused oldest first.
    static constexpr size_t kMaxShots = 24;

    gfx::Renderer                   &d_renderer;
    Physics                         &d_physics;
    LevelIndex                       d_index;
    AssetLibrary                     d_library;
    std::unique_ptr<LevelRuntime>    d_level;
    std::string                      d_levelId;
    std::filesystem::file_time_type  d_levelFileTime;  // when its file was last changed
    uint32_t                         d_generation = 0; // counts level loads (reloads too)
    JPH::ShapeRefC                   d_ballShape;
    std::vector<gfx::MeshId>         d_ballMeshes;     // one per colour
    std::vector<JPH::BodyID>         d_shots;
    size_t                           d_oldestShot = 0;
    std::vector<glm::mat4>           d_previousBodies;

    public:
        // Loads the level index, the asset library and `level` (empty: the index's start level).
        World(gfx::Renderer &renderer, Physics &physics, std::string const &level);
        ~World();
        World(World const &) = delete;
        World &operator=(World const &) = delete;

        LevelIndex const &index() const { return d_index; }
        std::string const &levelId() const { return d_levelId; }
        LevelEntry const &levelEntry() const;
        LevelRuntime &level() { return *d_level; }
        LevelRuntime const &level() const { return *d_level; }
        // Changes whenever a level is loaded, so others can follow (the renderer's scenery).
        uint32_t generation() const { return d_generation; }

        // Loads a level in place of the current one. False (logged) when it is unknown or its
        // file can't be read; the current level stays.
        bool setLevel(std::string const &id);
        // Loads the current level again if its file changed since; keeps the checkpoint reached.
        // True when it reloaded.
        bool reloadIfChanged();

        void rememberBodyTransforms();
        // Only the level's ground: a clear stage for contact sheets.
        void collectTerrain(std::vector<gfx::DrawItem> &out) const;
        void collectDraws(std::vector<gfx::DrawItem> &out, float fraction) const;
        // Puts the level's balls back where they started and removes the ones the ball gun fired.
        void resetDynamicObjects();
        // Fires a ball from `position` at `velocity` (m/s).
        void shootBall(glm::vec3 position, glm::vec3 velocity);
        // The balls, as shapes that make ripples (appended, in a fixed order).
        void collectWaterBodies(std::vector<gfx::WaterBody> &out) const;
        // Lets the balls in the lake float: buoyancy and water drag for the next step.
        void applyWaterForces(float deltaSeconds);

    private:
        std::filesystem::path levelFile(std::string const &id) const;
        // Every ball's body: the level's first, then the shots (the order of d_previousBodies).
        std::vector<JPH::BodyID> balls() const;
};

} // namespace grphx
