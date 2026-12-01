#include "world/world.hpp"

#include "core/log.hpp"
#include "core/parallel.hpp"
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

// PBR surface finishes (see MeshBuilder::setMaterial).
constexpr Material kGlazed{.roughness = 0.25f}; // porcelain
constexpr Material kStone{.roughness = 0.8f};
constexpr Material kPainted{.roughness = 0.5f};
constexpr Material kPlastic{.roughness = 0.35f};
constexpr Material kBrass{.roughness = 0.35f, .metallic = 1.0f};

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
    // The terrain in 8 x 8 chunks, so the renderer can skip those out of view.
    constexpr uint32_t kChunkQuads = 32;
    uint32_t const chunks = (d_terrain.samples() - 1 + kChunkQuads - 1) / kChunkQuads;
    // Build the chunk meshes on all cores, then upload them (GPU uploads stay on this thread).
    std::vector<gfx::MeshData> chunkMeshes(static_cast<size_t>(chunks) * chunks);
    parallelFor(
        chunkMeshes.size(),
        [&](size_t begin, size_t end)
        {
            for (size_t idx = begin; idx != end; ++idx)
                chunkMeshes[idx] = d_terrain.buildChunk(
                    static_cast<uint32_t>(idx % chunks),
                    static_cast<uint32_t>(idx / chunks),
                    kChunkQuads);
        });
    for (gfx::MeshData const &mesh : chunkMeshes)
        d_terrainChunks.push_back(renderer.uploadMesh(mesh));

    JPH::HeightFieldShapeSettings heightfield(
        d_terrain.heights().data(),
        toJolt(d_terrain.origin()),
        JPH::Vec3(d_terrain.spacing(), 1.0f, d_terrain.spacing()),
        d_terrain.samples());
    physics.addStatic(createShape(heightfield), glm::vec3(0.0f));

    // Start on the tea hill, a few steps from the table, looking out over the meadow.
    d_spawn = {0.0f, d_terrain.heightAt(0.0f, -3.5f) + 0.2f, -3.5f};

    buildTeaParty(renderer);
    buildMirror(renderer);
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
        if (glm::length(glm::vec2(x, z)) < std::max(minDistanceFromSpawn, 30.0f))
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
        b.setMaterial(kStone);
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
        float const distance = uniform(rng, 40.0f, 60.0f);
        float const x = std::cos(angle) * distance;
        float const z = std::sin(angle) * distance;
        place({x, d_terrain.heightAt(x, z), z}, uniform(rng, 1.8f, 2.6f));
    }
}

void World::buildTeaParty(gfx::Renderer &renderer)
{
    // A white tea table with two chairs on top of the hill in the middle of the meadow.
    d_landmark = {0.0f, d_terrain.heightAt(0.0f, 0.0f), 0.0f};

    // Table: round top on a single pedestal, with a tea set.
    {
        MeshBuilder b;
        b.setMaterial(kGlazed);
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
    chair.setMaterial(kGlazed);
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

void World::buildMirror(gfx::Renderer &renderer)
{
    glm::vec2 constexpr kHalfSize{0.84f, 1.19f};
    glm::vec3 const center{-3.0f, d_terrain.heightAt(-3.0f, 1.5f) + 1.32f, 1.5f};
    glm::vec3 const brass{0.73f, 0.48f, 0.21f};
    MeshBuilder frame;
    frame.setMaterial(kPainted);
    frame.box({0, 0, 0.05f}, {kHalfSize.x, kHalfSize.y, 0.04f}, kTeaBlue);
    for (float const side : {-1.0f, 1.0f})
    {
        float const x = side * (kHalfSize.x + 0.035f);
        frame.setMaterial(kBrass);
        frame.box({x, -0.08f, 0}, {0.035f, kHalfSize.y + 0.13f, 0.06f}, brass);
        frame.box({0, side * (kHalfSize.y + 0.025f), 0}, {kHalfSize.x, 0.025f, 0.05f}, brass);
        frame.setMaterial(kGlazed);
        frame.box({x, -1.30f, 0}, {0.095f, 0.06f, 0.21f}, kPorcelain);
    }
    glm::mat4 const model = placement(center, 0.0f, 1.0f);
    d_statics.push_back({renderer.uploadMesh(frame.data()), model});
    gfx::MeshData pane;
    for (glm::vec2 const uv : {glm::vec2{0, 0}, glm::vec2{1, 0}, glm::vec2{0, 1}, glm::vec2{1, 1}})
        pane.vertices.push_back(
            {{(2.0f * uv.x - 1.0f) * kHalfSize.x, (1.0f - 2.0f * uv.y) * kHalfSize.y, 0, 0},
             {0, 0, -1, 0},
             {uv, 0, 2}});
    pane.indices = {0, 1, 2, 2, 1, 3};
    gfx::MeshId const glass = renderer.uploadMesh(pane);
    d_statics.push_back({glass, model});
    renderer.setMirror(glass, center, kHalfSize);
    d_physics.addStatic(
        createShape(JPH::BoxShapeSettings({kHalfSize.x + 0.07f, kHalfSize.y + 0.05f, 0.055f})),
        center);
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
        b.setMaterial(kPlastic);
        b.blob({0, 0, 0}, 0.7f, 2, ballColors[idx]);
        float const x = 3.0f + static_cast<float>(idx) * 1.6f;
        float const z = -1.5f;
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
    for (gfx::MeshId const chunk : d_terrainChunks)
        out.push_back({chunk, glm::mat4(1.0f), 0});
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
