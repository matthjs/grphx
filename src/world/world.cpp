#include "world/world.hpp"

#include "core/log.hpp"
#include "gfx/renderer.hpp"
#include "world/mesh_builder.hpp"
#include "world/perlin_noise.hpp"

#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace grphx
{

namespace
{

glm::vec3 const kPorcelain(0.93f, 0.93f, 0.91f);
glm::vec3 const kTeaBlue(0.55f, 0.66f, 0.86f);
glm::vec3 const kRock(0.52f, 0.51f, 0.48f);

float uniform(std::mt19937 &rng, float lo, float hi)
{
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

glm::mat4 placement(glm::vec3 position, float yaw, float scale)
{
    return glm::translate(glm::mat4(1.0f), position) *
        glm::rotate(glm::mat4(1.0f), yaw, {0, 1, 0}) *
        glm::scale(glm::mat4(1.0f), glm::vec3(scale));
}

JPH::ShapeRefC createShape(JPH::ShapeSettings const &settings)
{
    auto result = settings.Create();
    if (result.HasError())
        fatal(std::format("Failed to create physics shape: {}", result.GetError()));
    return result.Get();
}

} // namespace

World::World(gfx::Renderer &renderer, Physics &physics, uint32_t seed) :
    d_physics(physics),
    d_terrain(TerrainSettings{.seed = seed})
{
    d_terrainMesh = renderer.uploadMesh(d_terrain.buildMesh());

    JPH::HeightFieldShapeSettings heightfield(
        d_terrain.heights().data(),
        toJolt(d_terrain.origin()),
        JPH::Vec3(d_terrain.spacing(), 1.0f, d_terrain.spacing()),
        d_terrain.samples());
    physics.addStatic(createShape(heightfield), glm::vec3(0.0f));

    d_spawn = {0.0f, d_terrain.heightAt(0.0f, 0.0f) + 0.2f, 0.0f};

    buildTeaParty(renderer);
    buildRocks(renderer, seed);
    buildDynamicObjects(renderer);
    physics.system().OptimizeBroadPhase();

    log::info("World: {} static objects, {} dynamic objects", d_statics.size(), d_dynamics.size());
}

bool World::findSpot(
    std::mt19937 &rng, float minDistanceFromSpawn, float maxSlope, glm::vec3 &out) const
{
    float const range = d_terrain.halfSize() * 0.78f;
    for (size_t attempt = 0; attempt < 30; ++attempt)
    {
        float const x = uniform(rng, -range, range);
        float const z = uniform(rng, -range, range);
        if (glm::length(glm::vec2(x, z)) < minDistanceFromSpawn)
            continue;
        if (glm::length(glm::vec2(x - d_landmark.x, z - d_landmark.z)) < 12.0f)
            continue;
        if (1.0f - d_terrain.normalAt(x, z).y > maxSlope)
            continue;
        out = {x, d_terrain.heightAt(x, z), z};
        return true;
    }
    return false;
}

void World::buildRocks(gfx::Renderer &renderer, uint32_t seed)
{
    std::mt19937 rng(seed + 21);
    PerlinNoise const noise(seed + 22);

    struct Variant
    {
        gfx::MeshId            mesh;
        std::vector<glm::vec3> points;
    };
    std::vector<Variant> variants;
    for (size_t v = 0; v < 6; ++v)
    {
        MeshBuilder b;
        auto shape = [&](glm::vec3 d)
        {
            return 0.8f +
                0.35f *
                noise.noise(d.x * 1.7f + 10.0f * static_cast<float>(v), d.y * 1.7f, d.z * 1.7f);
        };
        glm::vec3 const color = kRock * uniform(rng, 0.85f, 1.1f);
        b.blob(
            {0, 0, 0},
            1.0f,
            1,
            color,
            shape,
            {uniform(rng, 1.0f, 1.5f), uniform(rng, 0.55f, 0.9f), 1.0f});
        variants.push_back({renderer.uploadMesh(b.data()), b.positions()});
    }

    auto place = [&](glm::vec3 p, float scale)
    {
        Variant const &variant = variants[static_cast<size_t>(rng() % variants.size())];
        float const yaw = uniform(rng, 0.0f, glm::two_pi<float>());
        p.y -= 0.25f * scale; // sink into the ground a bit
        d_statics.push_back({variant.mesh, placement(p, yaw, scale)});

        JPH::Array<JPH::Vec3> points;
        for (glm::vec3 q : variant.points)
            points.push_back(toJolt(q * scale));
        d_physics.addStatic(
            createShape(JPH::ConvexHullShapeSettings(points, 0.02f)),
            p,
            glm::angleAxis(yaw, glm::vec3(0, 1, 0)));
    };

    for (size_t idx = 0; idx < 14; ++idx)
    {
        glm::vec3 p;
        if (findSpot(rng, 12.0f, 0.45f, p))
            place(p, uniform(rng, 0.4f, 1.0f) * uniform(rng, 0.6f, 2.8f));
    }
    // A few big boulders to climb on, near the spawn.
    for (size_t idx = 0; idx < 2; ++idx)
    {
        float const angle = uniform(rng, 0.0f, glm::two_pi<float>());
        float const distance = uniform(rng, 16.0f, 30.0f);
        float const x = std::cos(angle) * distance;
        float const z = std::sin(angle) * distance;
        place({x, d_terrain.heightAt(x, z), z}, uniform(rng, 1.8f, 2.6f));
    }
}

void World::buildTeaParty(gfx::Renderer &renderer)
{
    // A white tea table with two chairs on the highest point found in a ring around the spawn:
    // a landmark to run towards.
    // NOLINTNEXTLINE(bugprone-random-generator-seed): the world must be identical every run
    std::mt19937 rng(42);
    float bestHeight = -1e9f;
    for (size_t idx = 0; idx < 400; ++idx)
    {
        float const angle = uniform(rng, 0.0f, glm::two_pi<float>());
        float const distance = uniform(rng, 50.0f, 110.0f);
        float const x = std::cos(angle) * distance;
        float const z = std::sin(angle) * distance;
        float const height = d_terrain.heightAt(x, z);
        if (height > bestHeight)
        {
            bestHeight = height;
            d_landmark = {x, height, z};
        }
    }

    // Table: round top on a single pedestal, with a tea set.
    {
        MeshBuilder b;
        b.cylinder({0, 0, 0}, 0.28f, 0.03f, 20, kPorcelain);
        b.cylinder({0, 0.03f, 0}, 0.05f, 0.67f, 10, kPorcelain);
        b.cylinder({0, 0.70f, 0}, 0.60f, 0.04f, 28, kPorcelain);
        b.blob({0.08f, 0.82f, -0.05f}, 0.09f, 2, kPorcelain, {}, {1.2f, 0.9f, 1.2f}); // teapot
        b.cylinder({0.08f, 0.89f, -0.05f}, 0.035f, 0.03f, 10, kTeaBlue);              // its lid
        b.cone({0.19f, 0.80f, -0.05f}, 0.025f, 0.08f, 8, kPorcelain);                 // spout
        for (float const side : {-1.0f, 1.0f})
        {
            b.cylinder({side * 0.32f, 0.74f, 0.1f}, 0.07f, 0.01f, 16, kTeaBlue); // saucer
            b.cylinder({side * 0.32f, 0.75f, 0.1f}, 0.035f, 0.05f, 12, kPorcelain, 1.2f);
        }
        float const ground = d_terrain.heightAt(d_landmark.x, d_landmark.z);
        glm::vec3 const position{d_landmark.x, ground, d_landmark.z};
        d_statics.push_back({renderer.uploadMesh(b.data()), placement(position, 0.3f, 1.0f)});
        d_physics.addStatic(
            createShape(JPH::CylinderShapeSettings(0.37f, 0.6f)),
            position + glm::vec3(0, 0.37f, 0));
    }

    // Two chairs facing the table from either side.
    MeshBuilder chair;
    chair.box({0, 0.45f, 0}, {0.22f, 0.025f, 0.22f}, kPorcelain);
    for (float const x : {-0.18f, 0.18f})
    {
        for (float const z : {-0.18f, 0.18f})
            chair.cylinder({x, 0, z}, 0.02f, 0.45f, 8, kPorcelain);
        chair.cylinder({x, 0.45f, -0.2f}, 0.02f, 0.5f, 8, kPorcelain); // backrest posts
    }
    chair.box({0, 0.85f, -0.2f}, {0.2f, 0.06f, 0.015f}, kPorcelain);
    gfx::MeshId const chairMesh = renderer.uploadMesh(chair.data());
    JPH::ShapeRefC const chairShape = createShape(JPH::BoxShapeSettings({0.24f, 0.47f, 0.24f}));

    for (float const side : {-1.0f, 1.0f})
    {
        float const yaw = 0.3f + side * glm::half_pi<float>();
        glm::vec3 const offset{std::cos(0.3f) * side * 1.0f, 0.0f, -std::sin(0.3f) * side * 1.0f};
        float const x = d_landmark.x + offset.x;
        float const z = d_landmark.z + offset.z;
        glm::vec3 const position{x, d_terrain.heightAt(x, z), z};
        d_statics.push_back({chairMesh, placement(position, yaw, 1.0f)});
        d_physics.addStatic(
            chairShape, position + glm::vec3(0, 0.47f, 0), glm::angleAxis(yaw, glm::vec3(0, 1, 0)));
    }
}

void World::buildDynamicObjects(gfx::Renderer &renderer)
{
    // A few big balls to kick around near the spawn.
    glm::vec3 const ballColors[] = {
        {0.85f, 0.35f, 0.3f}, {0.3f, 0.5f, 0.85f}, {0.95f, 0.8f, 0.3f}, {0.9f, 0.9f, 0.92f}};
    JPH::ShapeRefC const ballShape = createShape(JPH::SphereShapeSettings(0.7f));
    for (size_t idx = 0; idx < 4; ++idx)
    {
        MeshBuilder b;
        b.blob({0, 0, 0}, 0.7f, 2, ballColors[idx]);
        float const x = -6.0f + static_cast<float>(idx) * 2.0f;
        float const z = 8.0f;
        glm::vec3 const position = {x, d_terrain.heightAt(x, z) + 1.0f, z};
        d_dynamics.push_back(
            {renderer.uploadMesh(b.data()),
             d_physics.addDynamic(ballShape, position, glm::quat(1, 0, 0, 0), 8.0f, 0.8f),
             position,
             glm::quat(1, 0, 0, 0)});
    }
}

gfx::GrassField World::grassField() const
{
    glm::vec3 const origin = d_terrain.origin();
    return {
        d_terrain.heights(),
        d_terrain.samples(),
        d_terrain.spacing(),
        {origin.x, origin.z},
        {0.0f, 0.0f},
        {0.0f, 0.0f}};
}

void World::collectDraws(std::vector<gfx::DrawItem> &out) const
{
    out.push_back({d_terrainMesh, glm::mat4(1.0f), 0});
    for (auto const &s : d_statics)
        out.push_back({s.mesh, s.model, 0});
    for (auto const &d : d_dynamics)
        out.push_back({d.mesh, d_physics.bodyTransform(d.body), 0});
}

void World::resetDynamicObjects()
{
    auto &bodies = d_physics.bodies();
    for (auto const &d : d_dynamics)
    {
        bodies.SetPositionRotationAndVelocity(
            d.body,
            JPH::RVec3(toJolt(d.spawnPosition)),
            toJolt(d.spawnRotation),
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero());
        bodies.ActivateBody(d.body);
    }
}

} // namespace grphx
