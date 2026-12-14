#include "world/world.hpp"

#include "core/log.hpp"
#include "core/paths.hpp"
#include "level/level_io.hpp"
#include "world/mesh_builder.hpp"

#include <Jolt/Physics/Collision/Shape/SphereShape.h>

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <expected>
#include <format>
#include <optional>
#include <system_error>
#include <utility>

namespace grphx
{

namespace
{

constexpr float kBallRadius = 0.7f; // the ball gun's balls
constexpr float kBallMass = 8.0f;   // kg
constexpr Material kPlastic{.roughness = 0.35f};

std::filesystem::file_time_type lastChange(std::filesystem::path const &file)
{
    std::error_code error;
    std::filesystem::file_time_type const time = std::filesystem::last_write_time(file, error);
    return error ? std::filesystem::file_time_type{} : time;
}

} // namespace

World::World(gfx::Renderer &renderer, Physics &physics, std::string const &level) :
    d_renderer(renderer),
    d_physics(physics)
{
    std::filesystem::path const assets = paths::assetDirectory();
    std::expected<LevelIndex, std::string> index = readLevelIndex(assets / "levels" / "index.json");
    if (not index)
        fatal(index.error());
    d_index = std::move(*index);
    std::expected<AssetLibrary, std::string> library = AssetLibrary::read(assets / "library.json");
    if (not library)
        fatal(library.error());
    d_library = std::move(*library);

    glm::vec3 const ballColors[] = {
        {0.85f, 0.35f, 0.3f}, {0.3f, 0.5f, 0.85f}, {0.95f, 0.8f, 0.3f}, {0.9f, 0.9f, 0.92f}};
    for (glm::vec3 const &color : ballColors)
    {
        MeshBuilder b;
        b.setMaterial(kPlastic);
        b.blob({0, 0, 0}, kBallRadius, 2, color);
        d_ballMeshes.push_back(renderer.uploadMesh(b.data()));
    }
    auto shape = JPH::SphereShapeSettings(kBallRadius).Create();
    if (shape.HasError())
        fatal(std::format("Failed to create physics shape: {}", shape.GetError()));
    d_ballShape = shape.Get();

    std::string const start = level.empty() ? d_index.start : level;
    if (not setLevel(start))
        fatal(std::format("Could not load the level \"{}\"", start));
}

World::~World()
{
    d_renderer.clearMirror();
}

LevelEntry const &World::levelEntry() const
{
    auto const found = std::ranges::find(d_index.levels, d_levelId, &LevelEntry::id);
    return found != d_index.levels.end() ? *found : d_index.levels.front();
}

std::filesystem::path World::levelFile(std::string const &id) const
{
    return paths::assetDirectory() / "levels" / id / "level.json";
}

bool World::setLevel(std::string const &id)
{
    if (std::ranges::find(d_index.levels, id, &LevelEntry::id) == d_index.levels.end())
    {
        std::string known;
        for (LevelEntry const &entry : d_index.levels)
            known += (known.empty() ? "" : ", ") + entry.id;
        log::error("Unknown level \"{}\" (levels: {})", id, known);
        return false;
    }
    std::filesystem::path const file = levelFile(id);
    std::expected<LevelDesc, std::string> desc = readLevel(file);
    if (not desc)
    {
        log::error("{}", desc.error());
        return false;
    }
    // The old level's resources go first: their mesh ids may be reused for the new level's.
    d_renderer.clearMirror();
    d_previousBodies.clear();
    d_level.reset();
    d_level = std::make_unique<LevelRuntime>(std::move(*desc), d_library, d_renderer, d_physics);
    d_levelId = id;
    d_levelFileTime = lastChange(file);
    ++d_generation;
    log::info("Level {}: {} objects", id, d_level->desc().objects.size());
    return true;
}

bool World::reloadIfChanged()
{
    std::filesystem::file_time_type const time = lastChange(levelFile(d_levelId));
    if (time == d_levelFileTime)
        return false;
    d_levelFileTime = time; // a broken file is reported once, not on every poll
    size_t const reached = d_level->reachedCheckpoints();
    if (not setLevel(d_levelId))
        return false;
    d_level->reachCheckpoints(reached);
    return true;
}

std::vector<JPH::BodyID> World::balls() const
{
    std::vector<JPH::BodyID> bodies;
    for (size_t idx = 0; idx != d_level->ballCount(); ++idx)
        bodies.push_back(d_level->ballBody(idx));
    bodies.insert(bodies.end(), d_shots.begin(), d_shots.end());
    return bodies;
}

void World::rememberBodyTransforms()
{
    d_previousBodies.clear();
    for (JPH::BodyID const body : balls())
        d_previousBodies.push_back(d_physics.bodyTransform(body));
}

void World::collectTerrain(std::vector<gfx::DrawItem> &out) const
{
    d_level->collectTerrain(out);
}

void World::collectDraws(std::vector<gfx::DrawItem> &out, float fraction) const
{
    d_level->collectStatics(out);
    size_t bodyIndex = 0;
    auto transform = [&](JPH::BodyID body)
    {
        glm::mat4 const current = d_physics.bodyTransform(body);
        size_t const idx = bodyIndex++;
        if (idx >= d_previousBodies.size())
            return current;
        glm::mat4 const &previous = d_previousBodies[idx];
        glm::mat4 blended =
            glm::mat4_cast(glm::slerp(glm::quat_cast(previous), glm::quat_cast(current), fraction));
        blended[3] = glm::mix(previous[3], current[3], fraction);
        return blended;
    };
    // Bodies are matched to last frame's transform by their id.
    auto const key = [](JPH::BodyID body)
    { return uint64_t{body.GetIndexAndSequenceNumber()} + 1; };
    for (size_t idx = 0; idx != d_level->ballCount(); ++idx)
    {
        JPH::BodyID const body = d_level->ballBody(idx);
        out.push_back({d_level->ballMesh(idx), transform(body), 0, false, key(body)});
    }
    for (size_t idx = 0; idx != d_shots.size(); ++idx)
        out.push_back(
            {d_ballMeshes[idx % d_ballMeshes.size()],
             transform(d_shots[idx]),
             0,
             false,
             key(d_shots[idx])});
}

void World::resetDynamicObjects()
{
    d_level->resetBalls();
    JPH::BodyInterface &bodies = d_physics.bodies();
    for (JPH::BodyID const shot : d_shots)
    {
        bodies.RemoveBody(shot);
        bodies.DestroyBody(shot);
    }
    d_previousBodies.clear();
    d_shots.clear();
    d_oldestShot = 0;
}

void World::shootBall(glm::vec3 position, glm::vec3 velocity)
{
    JPH::BodyInterface &bodies = d_physics.bodies();
    if (d_shots.size() < kMaxShots)
    {
        d_shots.push_back(
            d_physics.addDynamic(d_ballShape, position, glm::quat(1, 0, 0, 0), kBallMass, 0.8f));
        bodies.SetLinearVelocity(d_shots.back(), toJolt(velocity));
        return;
    }
    JPH::BodyID const reused = d_shots[d_oldestShot];
    d_oldestShot = (d_oldestShot + 1) % kMaxShots;
    bodies.SetPositionRotationAndVelocity(
        reused,
        JPH::RVec3(toJolt(position)),
        JPH::Quat::sIdentity(),
        toJolt(velocity),
        JPH::Vec3::sZero());
    bodies.ActivateBody(reused);
}

void World::collectWaterBodies(std::vector<gfx::WaterBody> &out) const
{
    for (JPH::BodyID const body : balls())
    {
        glm::vec3 const center(d_physics.bodyTransform(body)[3]);
        out.push_back(
            {center - glm::vec3(0.0f, kBallRadius, 0.0f), 2.0f * kBallRadius, kBallRadius});
    }
}

void World::applyWaterForces(float deltaSeconds)
{
    std::optional<gfx::Lake> const water = d_level->lake();
    if (not water)
        return;
    constexpr float kBuoyancy = 2.5f;     // Jolt's factor: 1 hovers, more floats higher (a ball
                                          // full of air rides with 1 / 2.5 of it under water)
    constexpr float kLinearDrag = 0.6f;   // water slows what moves through it...
    constexpr float kAngularDrag = 0.05f; // ...and what spins in it
    JPH::BodyInterface &bodies = d_physics.bodies();
    JPH::Vec3 const gravity = d_physics.system().GetGravity();
    for (JPH::BodyID const body : balls())
    {
        JPH::RVec3 const position = bodies.GetCenterOfMassPosition(body);
        glm::vec2 const offset =
            glm::abs(glm::vec2(position.GetX(), position.GetZ()) - water->center);
        if (offset.x > water->halfSize or offset.y > water->halfSize)
            continue;
        JPH::RVec3 const surface(position.GetX(), water->level, position.GetZ());
        bodies.ApplyBuoyancyImpulse(
            body,
            surface,
            JPH::Vec3::sAxisY(),
            kBuoyancy,
            kLinearDrag,
            kAngularDrag,
            JPH::Vec3::sZero(),
            gravity,
            deltaSeconds);
    }
}

} // namespace grphx
