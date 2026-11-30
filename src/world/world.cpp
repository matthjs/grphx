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

glm::vec3 const kStone(0.86f, 0.84f, 0.79f);
glm::vec3 const kRock(0.52f, 0.51f, 0.48f);
glm::vec3 const kBark(0.36f, 0.25f, 0.16f);
glm::vec3 const kWood(0.66f, 0.47f, 0.27f);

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

    buildRuins(renderer);
    buildTrees(renderer, seed);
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
        if (glm::length(glm::vec2(x - d_ruinsCenter.x, z - d_ruinsCenter.z)) < 20.0f)
            continue;
        if (1.0f - d_terrain.normalAt(x, z).y > maxSlope)
            continue;
        out = {x, d_terrain.heightAt(x, z), z};
        return true;
    }
    return false;
}

void World::buildTrees(gfx::Renderer &renderer, uint32_t seed)
{
    std::mt19937 rng(seed + 11);
    PerlinNoise const noise(seed + 12);

    // A few tree variants, reused with random rotation and scale.
    struct Variant
    {
        gfx::MeshId mesh;
        float       trunkHeight;
    };
    std::vector<Variant> variants;
    for (size_t v = 0; v < 6; ++v)
    {
        MeshBuilder b;
        float const trunkHeight = uniform(rng, 2.6f, 3.6f);
        b.cylinder({0, 0, 0}, 0.3f, trunkHeight + 0.6f, 7, kBark, 0.65f);
        glm::vec3 const leaves = glm::mix(
            glm::vec3(0.16f, 0.42f, 0.12f),
            glm::vec3(0.36f, 0.58f, 0.16f),
            uniform(rng, 0.0f, 1.0f));
        if (v < 4)
        {
            // Broadleaf: a few lumpy blobs.
            auto lumpy = [&](glm::vec3 d)
            {
                return 0.85f +
                    0.3f * noise.noise(d.x * 2.1f + static_cast<float>(v), d.y * 2.1f, d.z * 2.1f);
            };
            b.blob({0, trunkHeight + 1.2f, 0}, 1.9f, 1, leaves, lumpy, {1.0f, 0.85f, 1.0f});
            b.blob({0.9f, trunkHeight + 0.6f, 0.3f}, 1.2f, 1, leaves * 0.92f, lumpy);
            b.blob({-0.7f, trunkHeight + 0.8f, -0.6f}, 1.3f, 1, leaves * 1.06f, lumpy);
        }
        else
        {
            // Conifer: stacked cones.
            for (size_t idx = 0; idx < 3; ++idx)
                b.cone(
                    {0, trunkHeight * 0.5f + static_cast<float>(idx) * 1.3f, 0},
                    2.0f - static_cast<float>(idx) * 0.5f,
                    2.4f,
                    8,
                    leaves * (0.85f + 0.08f * static_cast<float>(idx)));
        }
        variants.push_back({renderer.uploadMesh(b.data()), trunkHeight});
    }

    for (size_t idx = 0; idx < 160; ++idx)
    {
        glm::vec3 p;
        if (not findSpot(rng, 16.0f, 0.25f, p))
            continue;
        Variant const &variant = variants[static_cast<size_t>(rng() % variants.size())];
        float const scale = uniform(rng, 0.8f, 1.5f);
        p.y -= 0.2f;
        d_statics.push_back(
            {variant.mesh, placement(p, uniform(rng, 0.0f, glm::two_pi<float>()), scale)});

        // Collision: just the trunk.
        float const radius = 0.3f * scale;
        float const halfHeight = 0.5f * variant.trunkHeight * scale;
        d_physics.addStatic(
            createShape(JPH::CapsuleShapeSettings(halfHeight, radius)),
            p + glm::vec3(0, halfHeight, 0));
    }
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

    for (size_t idx = 0; idx < 110; ++idx)
    {
        glm::vec3 p;
        if (findSpot(rng, 12.0f, 0.45f, p))
            place(p, uniform(rng, 0.4f, 1.0f) * uniform(rng, 0.6f, 2.8f));
    }
    // A few big boulders to climb on, near the spawn.
    for (size_t idx = 0; idx < 4; ++idx)
    {
        float const angle = uniform(rng, 0.0f, glm::two_pi<float>());
        float const distance = uniform(rng, 16.0f, 30.0f);
        float const x = std::cos(angle) * distance;
        float const z = std::sin(angle) * distance;
        place({x, d_terrain.heightAt(x, z), z}, uniform(rng, 2.5f, 4.0f));
    }
}

void World::buildRuins(gfx::Renderer &renderer)
{
    // Put the ruins on the highest point found in a ring around the spawn: a landmark to run
    // towards.
    // NOLINTNEXTLINE(bugprone-random-generator-seed): the world must be identical every run
    std::mt19937 rng(42);
    float bestHeight = -1e9f;
    for (size_t idx = 0; idx < 400; ++idx)
    {
        float const angle = uniform(rng, 0.0f, glm::two_pi<float>());
        float const distance = uniform(rng, 60.0f, 120.0f);
        float const x = std::cos(angle) * distance;
        float const z = std::sin(angle) * distance;
        float const h = d_terrain.heightAt(x, z);
        if (h > bestHeight)
        {
            bestHeight = h;
            d_ruinsCenter = {x, h, z};
        }
    }

    // Platform: a flat stone floor whose sides are buried in the hill.
    float const floorTop = d_ruinsCenter.y + 0.4f;
    {
        MeshBuilder b;
        b.box({0, -2.0f, 0}, {11.0f, 2.0f, 11.0f}, kStone * 0.92f);
        glm::vec3 const center = {d_ruinsCenter.x, floorTop, d_ruinsCenter.z};
        d_statics.push_back(
            {renderer.uploadMesh(b.data()), glm::translate(glm::mat4(1.0f), center)});
        d_physics.addStatic(
            createShape(JPH::BoxShapeSettings({11.0f, 2.0f, 11.0f})),
            center + glm::vec3(0, -2.0f, 0));
    }

    // Pillar meshes: a full one and a broken one.
    auto pillarMesh = [&](float height)
    {
        MeshBuilder b;
        b.box({0, 0.2f, 0}, {0.85f, 0.2f, 0.85f}, kStone * 0.95f);
        b.cylinder({0, 0.4f, 0}, 0.55f, height, 10, kStone, 0.92f);
        if (height > 4.0f)
            b.box({0, height + 0.6f, 0}, {0.8f, 0.2f, 0.8f}, kStone * 0.95f);
        return renderer.uploadMesh(b.data());
    };
    gfx::MeshId const fullPillar = pillarMesh(5.0f);
    gfx::MeshId const brokenPillar = pillarMesh(2.6f);

    // A ring of pillars, some broken.
    for (size_t idx = 0; idx < 12; ++idx)
    {
        float const angle = glm::two_pi<float>() * static_cast<float>(idx) / 12.0f;
        glm::vec3 const p = {
            d_ruinsCenter.x + std::cos(angle) * 8.5f,
            floorTop,
            d_ruinsCenter.z + std::sin(angle) * 8.5f};
        bool const broken = idx % 3 == 1;
        if (idx == 4)
            continue; // a gap: this one has fallen over (below)
        d_statics.push_back(
            {broken ? brokenPillar : fullPillar, glm::translate(glm::mat4(1.0f), p)});
        float const height = broken ? 3.0f : 5.8f;
        d_physics.addStatic(
            createShape(JPH::CylinderShapeSettings(height * 0.5f, 0.7f)),
            p + glm::vec3(0, height * 0.5f, 0));
    }

    // The fallen pillar, lying across the floor.
    {
        float const angle = glm::two_pi<float>() * 4.0f / 12.0f;
        glm::vec3 const p = {
            d_ruinsCenter.x + std::cos(angle) * 5.0f,
            floorTop + 0.55f,
            d_ruinsCenter.z + std::sin(angle) * 5.0f};
        glm::quat const rotation = glm::angleAxis(angle + 0.4f, glm::vec3(0, 1, 0)) *
            glm::angleAxis(glm::half_pi<float>(), glm::vec3(0, 0, 1));
        glm::mat4 model = glm::translate(glm::mat4(1.0f), p) * glm::mat4_cast(rotation) *
            glm::translate(glm::mat4(1.0f), {0, -2.9f, 0});
        d_statics.push_back({fullPillar, model});
        d_physics.addStatic(createShape(JPH::CylinderShapeSettings(2.9f, 0.6f)), p, rotation);
    }

    // An archway in the middle.
    {
        MeshBuilder b;
        b.box({-2.2f, 2.5f, 0}, {0.6f, 2.5f, 0.6f}, kStone);
        b.box({2.2f, 2.5f, 0}, {0.6f, 2.5f, 0.6f}, kStone);
        b.box({0, 5.4f, 0}, {3.2f, 0.45f, 0.75f}, kStone * 0.96f);
        glm::vec3 const base = {d_ruinsCenter.x, floorTop, d_ruinsCenter.z};
        d_statics.push_back({renderer.uploadMesh(b.data()), glm::translate(glm::mat4(1.0f), base)});
        d_physics.addStatic(
            createShape(JPH::BoxShapeSettings({0.6f, 2.5f, 0.6f})),
            base + glm::vec3(-2.2f, 2.5f, 0));
        d_physics.addStatic(
            createShape(JPH::BoxShapeSettings({0.6f, 2.5f, 0.6f})),
            base + glm::vec3(2.2f, 2.5f, 0));
        d_physics.addStatic(
            createShape(JPH::BoxShapeSettings({3.2f, 0.45f, 0.75f})), base + glm::vec3(0, 5.4f, 0));
    }
}

void World::buildDynamicObjects(gfx::Renderer &renderer)
{
    // Crates: a small pyramid in front of the spawn, to push and knock over.
    MeshBuilder crateBuilder;
    crateBuilder.box({0, 0, 0}, {0.5f, 0.5f, 0.5f}, kWood);
    crateBuilder.box({0, 0, 0.5f}, {0.42f, 0.42f, 0.02f}, kWood * 0.8f); // darker panels
    crateBuilder.box({0, 0, -0.5f}, {0.42f, 0.42f, 0.02f}, kWood * 0.8f);
    gfx::MeshId const crateMesh = renderer.uploadMesh(crateBuilder.data());
    JPH::ShapeRefC const crateShape = createShape(JPH::BoxShapeSettings({0.5f, 0.5f, 0.5f}));

    glm::vec2 const pyramid = {3.0f, 12.0f};
    float const ground = d_terrain.heightAt(pyramid.x, pyramid.y);
    for (size_t row = 0; row < 4; ++row)
    {
        for (size_t idx = 0; idx < 4 - row; ++idx)
        {
            glm::vec3 const p = {
                pyramid.x +
                    (static_cast<float>(idx) - (3.0f - static_cast<float>(row)) * 0.5f) * 1.05f,
                ground + 0.55f + static_cast<float>(row) * 1.02f,
                pyramid.y};
            d_dynamics.push_back(
                {crateMesh,
                 d_physics.addDynamic(crateShape, p, glm::quat(1, 0, 0, 0), 15.0f),
                 p,
                 glm::quat(1, 0, 0, 0)});
        }
    }

    // Big balls to kick around.
    glm::vec3 const ballColors[] = {
        {0.85f, 0.35f, 0.3f}, {0.3f, 0.5f, 0.85f}, {0.95f, 0.8f, 0.3f}, {0.9f, 0.9f, 0.92f}};
    JPH::ShapeRefC const ballShape = createShape(JPH::SphereShapeSettings(0.7f));
    for (size_t idx = 0; idx < 4; ++idx)
    {
        MeshBuilder b;
        b.blob({0, 0, 0}, 0.7f, 2, ballColors[idx]);
        float const x = -6.0f + static_cast<float>(idx) * 2.0f;
        float const z = 8.0f;
        glm::vec3 const p = {x, d_terrain.heightAt(x, z) + 1.0f, z};
        d_dynamics.push_back(
            {renderer.uploadMesh(b.data()),
             d_physics.addDynamic(ballShape, p, glm::quat(1, 0, 0, 0), 8.0f, 0.8f),
             p,
             glm::quat(1, 0, 0, 0)});
    }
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
