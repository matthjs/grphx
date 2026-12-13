#pragma once

#include "gfx/mesh.hpp"
#include "gfx/renderer.hpp"
#include "physics/physics.hpp"
#include "world/course_layout.hpp"
#include "world/level.hpp"
#include "world/mesh_builder.hpp"
#include "world/static_model.hpp"
#include "world/terrain.hpp"

#include <glm/glm.hpp>

#include <array>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace grphx::gfx
{
class Renderer;
}

namespace grphx
{

// The levels: the meadow (rolling hills, a few rocks, a tea table on a hilltop and balls to kick
// around), the parkour arena far beside it and the Cloudbreak course in a valley of its own.
// Builds the render meshes and the physics bodies.
class World
{
    struct StaticInstance
    {
        gfx::MeshId mesh;
        glm::mat4   model;
        Level       level = Level::Meadow;
    };

    // A mirror's glass (Renderer::setMirror), in the level it stands in.
    struct Mirror
    {
        gfx::MeshId glass;
        glm::vec3   center{0.0f};
        glm::vec2   halfSize{0.0f};
        Level       level = Level::Meadow;
    };

    // A level built as a course in a valley of its own (Cloudbreak, Golden Hour).
    struct CourseLevel
    {
        Terrain                  terrain;
        CourseLayout             layout; // without its pieces, once built
        std::vector<gfx::MeshId> chunks;
    };

    // A downloaded model, loaded once however often it is placed.
    struct LoadedModel
    {
        StaticModel    model;
        JPH::ShapeRefC shape; // its triangles, for collision
    };

    struct DynamicInstance
    {
        gfx::MeshId mesh;
        JPH::BodyID body;
        glm::vec3   spawnPosition;
        glm::quat   spawnRotation;
    };

    Physics     &d_physics;
    Terrain      d_terrain;
    CourseLevel  d_cloudbreak;
    CourseLevel  d_goldenHour;
    glm::vec3    d_spawn{0.0f};
    glm::vec3    d_landmark{0.0f};
    glm::vec3    d_testBed{0.0f};
    glm::vec3    d_parkour{0.0f}; // where the wall-running course starts
    glm::vec3    d_arenaSpawn{0.0f};
    // Per level, in course order: standing on one makes falling off start over from there.
    std::array<std::vector<CourseCheckpoint>, kLevels.size()> d_checkpoints;
    // in the current level: 1 + the last reached
    size_t                             d_checkpoint = 0;
    Level                              d_level = Level::Meadow;
    std::vector<gfx::MeshId>           d_terrainChunks;
    std::vector<Mirror>                d_mirrors;
    std::map<std::string, LoadedModel> d_models; // by "<name>/<part>", once loaded
    // Golden Hour's resources while it is loaded, and the bodies made for it.
    gfx::ResourceScope            d_streamedResources;
    std::vector<JPH::BodyID>      d_streamedBodies;
    std::vector<JPH::BodyID>     *d_recordBodies = nullptr; // where new static bodies are noted
    bool                          d_goldenHourLoaded = false;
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
        float restartYaw() const;
        // Reaching a checkpoint further along the course makes it the restart point. Returns its
        // name when one is reached.
        std::optional<char const *> reachCheckpoint(glm::vec3 position);
        // Back to the start of the course.
        void clearCheckpoint() { d_checkpoint = 0; }
        // As if the first `count` checkpoints of the current level were reached (for testing).
        void reachCheckpoints(size_t count);
        Level level() const { return d_level; }
        // Whether the current level is a course with its own checkpoints' headings and sun.
        bool onCourse() const { return currentCourse() != nullptr; }
        // Whether the player at `position` has fallen off the current level (or its course).
        bool fellOff(glm::vec3 position) const;
        // Only the current level is drawn; the others stay in the physics world, far away.
        // Golden Hour's downloaded models and textures are loaded on entering it and freed on
        // leaving, so other levels don't carry them.
        void setLevel(Level level, gfx::Renderer &renderer);
        // Gives the renderer the current level's grass, lake and mirror.
        void applyScenery(gfx::Renderer &renderer) const;
        // Whether the current level has terrain (and with it grass and a lake).
        bool hasTerrain() const { return levelTerrain() != nullptr; }
        // Where the current level puts the sun, if it decides that.
        std::optional<SunPosition> sun() const;
        // The current level's own cloud layer, if it has one.
        std::optional<CloudLayer> clouds() const;
        std::optional<float> fogDensity() const; // the level's own, if it has one
        glm::vec3 landmark() const { return d_landmark; }
        // Where the material test bed stands (spheres for judging the shading).
        glm::vec3 testBed() const { return d_testBed; }
        // The start of the wall-running course, facing along it (+z).
        glm::vec3 parkour() const { return d_parkour; }
        // The current level's lake (the meadow's in levels without one).
        gfx::Lake lake() const;
        // The dynamic objects, as shapes that make ripples (appended, in a fixed order).
        void collectWaterBodies(std::vector<gfx::WaterBody> &out) const;
        // Lets the dynamic objects in the lake float: buoyancy and water drag for the next step.
        void applyWaterForces(float deltaSeconds);

    private:
        // The current level's course, or none.
        CourseLevel const *currentCourse() const;
        // The current level's terrain, if it has one.
        Terrain const *levelTerrain() const;
        std::vector<CourseCheckpoint> const &checkpoints() const;
        // Uploads a terrain's mesh in chunks and adds its heightfield to the physics world.
        // The terrain's chunks and its collision; `material` (a texture set) tiles across it
        // every `tile` metres.
        std::vector<gfx::MeshId> addTerrain(
            gfx::Renderer &renderer,
            Terrain const &terrain,
            std::optional<uint32_t> material = std::nullopt,
            float tile = 4.0f);
        // Turns a course's pieces into one mesh per zone and their physics bodies.
        void addCourse(gfx::Renderer &renderer, CourseLayout const &layout, Level level);
        void loadGoldenHour(gfx::Renderer &renderer);
        void unloadGoldenHour(gfx::Renderer &renderer);
        // A static body, noted in d_recordBodies while a level loads.
        JPH::BodyID addStaticBody(
            JPH::Shape const *shape,
            glm::vec3 position,
            glm::quat rotation = glm::quat(1, 0, 0, 0));
        // Loads the downloaded models a layout places, each file once (see ModelPlacement).
        void loadModels(gfx::Renderer &renderer, CourseLayout const &layout);
        // Places a loaded model; does nothing when it could not be loaded.
        void addModel(ModelPlacement const &placement, Level level);
        // A mirror's glass, facing -z, centred on `center`.
        void addMirror(gfx::Renderer &renderer, glm::vec3 center, glm::vec2 halfSize, Level level);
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
        // A surf course (as on CS surf maps) off the left of the start platform: wedge ramps to
        // ride along, across gaps, from side to side and round a bend, down to its finish.
        void buildSurfCourse(gfx::Renderer &renderer);
        // A wedge along the ridge `from` -> `to` (arena coordinates): two faces at kRampSteepness
        // fall `halfWidth` out to each side.
        void addRamp(
            gfx::Renderer &renderer,
            glm::vec3 from,
            glm::vec3 to,
            float halfWidth,
            glm::vec3 color);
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
