#include "world/world.hpp"

#include "core/log.hpp"
#include "gfx/renderer.hpp"
#include "world/mesh_builder.hpp"
#include "world/noise.hpp"

#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace grphx {

namespace {

const glm::vec3 kStone(0.86f, 0.84f, 0.79f);
const glm::vec3 kRock(0.52f, 0.51f, 0.48f);
const glm::vec3 kBark(0.36f, 0.25f, 0.16f);
const glm::vec3 kWood(0.66f, 0.47f, 0.27f);

float uniform(std::mt19937& rng, float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }

glm::mat4 placement(glm::vec3 position, float yaw, float scale) {
    return glm::translate(glm::mat4(1.0f), position) * glm::rotate(glm::mat4(1.0f), yaw, {0, 1, 0}) *
           glm::scale(glm::mat4(1.0f), glm::vec3(scale));
}

JPH::ShapeRefC createShape(const JPH::ShapeSettings& settings) {
    auto result = settings.Create();
    if (result.HasError())
        fatal(std::format("Failed to create physics shape: {}", result.GetError().c_str()));
    return result.Get();
}

} // namespace

World::World(gfx::Renderer& renderer, Physics& physics, uint32_t seed)
    : physics_(physics), terrain_(TerrainSettings{.seed = seed}) {
    terrainMesh_ = renderer.uploadMesh(terrain_.buildMesh());

    JPH::HeightFieldShapeSettings heightfield(terrain_.heights().data(), toJolt(terrain_.origin()),
                                              JPH::Vec3(terrain_.spacing(), 1.0f, terrain_.spacing()),
                                              terrain_.samples());
    physics.addStatic(createShape(heightfield), glm::vec3(0.0f));

    spawn_ = {0.0f, terrain_.heightAt(0.0f, 0.0f) + 0.2f, 0.0f};

    buildRuins(renderer);
    buildTrees(renderer, seed);
    buildRocks(renderer, seed);
    buildDynamicObjects(renderer);
    physics.system().OptimizeBroadPhase();

    log::info("World: {} static objects, {} dynamic objects", statics_.size(), dynamics_.size());
}

bool World::findSpot(std::mt19937& rng, float minDistanceFromSpawn, float maxSlope, glm::vec3& out) const {
    const float range = terrain_.halfSize() * 0.78f;
    for (int attempt = 0; attempt < 30; ++attempt) {
        const float x = uniform(rng, -range, range), z = uniform(rng, -range, range);
        if (glm::length(glm::vec2(x, z)) < minDistanceFromSpawn)
            continue;
        if (glm::length(glm::vec2(x - ruinsCenter_.x, z - ruinsCenter_.z)) < 20.0f)
            continue;
        if (1.0f - terrain_.normalAt(x, z).y > maxSlope)
            continue;
        out = {x, terrain_.heightAt(x, z), z};
        return true;
    }
    return false;
}

void World::buildTrees(gfx::Renderer& renderer, uint32_t seed) {
    std::mt19937 rng(seed + 11);
    const PerlinNoise noise(seed + 12);

    // A few tree variants, reused with random rotation and scale.
    struct Variant {
        gfx::MeshId mesh;
        float trunkHeight;
    };
    std::vector<Variant> variants;
    for (int v = 0; v < 6; ++v) {
        MeshBuilder b;
        const float trunkHeight = uniform(rng, 2.6f, 3.6f);
        b.cylinder({0, 0, 0}, 0.3f, trunkHeight + 0.6f, 7, kBark, 0.65f);
        const glm::vec3 leaves = glm::mix(glm::vec3(0.16f, 0.42f, 0.12f), glm::vec3(0.36f, 0.58f, 0.16f),
                                          uniform(rng, 0.0f, 1.0f));
        if (v < 4) {
            // Broadleaf: a few lumpy blobs.
            auto lumpy = [&](glm::vec3 d) { return 0.85f + 0.3f * noise.noise(d.x * 2.1f + v, d.y * 2.1f, d.z * 2.1f); };
            b.blob({0, trunkHeight + 1.2f, 0}, 1.9f, 1, leaves, lumpy, {1.0f, 0.85f, 1.0f});
            b.blob({0.9f, trunkHeight + 0.6f, 0.3f}, 1.2f, 1, leaves * 0.92f, lumpy);
            b.blob({-0.7f, trunkHeight + 0.8f, -0.6f}, 1.3f, 1, leaves * 1.06f, lumpy);
        } else {
            // Conifer: stacked cones.
            for (int i = 0; i < 3; ++i)
                b.cone({0, trunkHeight * 0.5f + static_cast<float>(i) * 1.3f, 0}, 2.0f - static_cast<float>(i) * 0.5f,
                       2.4f, 8, leaves * (0.85f + 0.08f * static_cast<float>(i)));
        }
        variants.push_back({renderer.uploadMesh(b.data), trunkHeight});
    }

    for (int i = 0; i < 160; ++i) {
        glm::vec3 p;
        if (!findSpot(rng, 16.0f, 0.25f, p))
            continue;
        const Variant& variant = variants[static_cast<size_t>(rng() % variants.size())];
        const float scale = uniform(rng, 0.8f, 1.5f);
        p.y -= 0.2f;
        statics_.push_back({variant.mesh, placement(p, uniform(rng, 0.0f, glm::two_pi<float>()), scale)});

        // Collision: just the trunk.
        const float radius = 0.3f * scale;
        const float halfHeight = 0.5f * variant.trunkHeight * scale;
        physics_.addStatic(createShape(JPH::CapsuleShapeSettings(halfHeight, radius)), p + glm::vec3(0, halfHeight, 0));
    }
}

void World::buildRocks(gfx::Renderer& renderer, uint32_t seed) {
    std::mt19937 rng(seed + 21);
    const PerlinNoise noise(seed + 22);

    struct Variant {
        gfx::MeshId mesh;
        std::vector<glm::vec3> points;
    };
    std::vector<Variant> variants;
    for (int v = 0; v < 6; ++v) {
        MeshBuilder b;
        auto shape = [&](glm::vec3 d) {
            return 0.8f + 0.35f * noise.noise(d.x * 1.7f + 10.0f * v, d.y * 1.7f, d.z * 1.7f);
        };
        const glm::vec3 color = kRock * uniform(rng, 0.85f, 1.1f);
        b.blob({0, 0, 0}, 1.0f, 1, color, shape, {uniform(rng, 1.0f, 1.5f), uniform(rng, 0.55f, 0.9f), 1.0f});
        variants.push_back({renderer.uploadMesh(b.data), b.positions()});
    }

    auto place = [&](glm::vec3 p, float scale) {
        const Variant& variant = variants[static_cast<size_t>(rng() % variants.size())];
        const float yaw = uniform(rng, 0.0f, glm::two_pi<float>());
        p.y -= 0.25f * scale; // sink into the ground a bit
        statics_.push_back({variant.mesh, placement(p, yaw, scale)});

        JPH::Array<JPH::Vec3> points;
        for (glm::vec3 q : variant.points)
            points.push_back(toJolt(q * scale));
        physics_.addStatic(createShape(JPH::ConvexHullShapeSettings(points, 0.02f)), p,
                           glm::angleAxis(yaw, glm::vec3(0, 1, 0)));
    };

    for (int i = 0; i < 110; ++i) {
        glm::vec3 p;
        if (findSpot(rng, 12.0f, 0.45f, p))
            place(p, uniform(rng, 0.4f, 1.0f) * uniform(rng, 0.6f, 2.8f));
    }
    // A few big boulders to climb on, near the spawn.
    for (int i = 0; i < 4; ++i) {
        const float angle = uniform(rng, 0.0f, glm::two_pi<float>());
        const float distance = uniform(rng, 16.0f, 30.0f);
        const float x = std::cos(angle) * distance, z = std::sin(angle) * distance;
        place({x, terrain_.heightAt(x, z), z}, uniform(rng, 2.5f, 4.0f));
    }
}

void World::buildRuins(gfx::Renderer& renderer) {
    // Put the ruins on the highest point found in a ring around the spawn: a landmark to run towards.
    std::mt19937 rng(42);
    float bestHeight = -1e9f;
    for (int i = 0; i < 400; ++i) {
        const float angle = uniform(rng, 0.0f, glm::two_pi<float>());
        const float distance = uniform(rng, 60.0f, 120.0f);
        const float x = std::cos(angle) * distance, z = std::sin(angle) * distance;
        const float h = terrain_.heightAt(x, z);
        if (h > bestHeight) {
            bestHeight = h;
            ruinsCenter_ = {x, h, z};
        }
    }

    // Platform: a flat stone floor whose sides are buried in the hill.
    const float floorTop = ruinsCenter_.y + 0.4f;
    {
        MeshBuilder b;
        b.box({0, -2.0f, 0}, {11.0f, 2.0f, 11.0f}, kStone * 0.92f);
        const glm::vec3 center = {ruinsCenter_.x, floorTop, ruinsCenter_.z};
        statics_.push_back({renderer.uploadMesh(b.data), glm::translate(glm::mat4(1.0f), center)});
        physics_.addStatic(createShape(JPH::BoxShapeSettings({11.0f, 2.0f, 11.0f})), center + glm::vec3(0, -2.0f, 0));
    }

    // Pillar meshes: a full one and a broken one.
    auto pillarMesh = [&](float height) {
        MeshBuilder b;
        b.box({0, 0.2f, 0}, {0.85f, 0.2f, 0.85f}, kStone * 0.95f);
        b.cylinder({0, 0.4f, 0}, 0.55f, height, 10, kStone, 0.92f);
        if (height > 4.0f)
            b.box({0, height + 0.6f, 0}, {0.8f, 0.2f, 0.8f}, kStone * 0.95f);
        return renderer.uploadMesh(b.data);
    };
    const gfx::MeshId fullPillar = pillarMesh(5.0f);
    const gfx::MeshId brokenPillar = pillarMesh(2.6f);

    // A ring of pillars, some broken.
    for (int i = 0; i < 12; ++i) {
        const float angle = glm::two_pi<float>() * static_cast<float>(i) / 12.0f;
        const glm::vec3 p = {ruinsCenter_.x + std::cos(angle) * 8.5f, floorTop, ruinsCenter_.z + std::sin(angle) * 8.5f};
        const bool broken = i % 3 == 1;
        if (i == 4)
            continue; // a gap: this one has fallen over (below)
        statics_.push_back({broken ? brokenPillar : fullPillar, glm::translate(glm::mat4(1.0f), p)});
        const float height = broken ? 3.0f : 5.8f;
        physics_.addStatic(createShape(JPH::CylinderShapeSettings(height * 0.5f, 0.7f)), p + glm::vec3(0, height * 0.5f, 0));
    }

    // The fallen pillar, lying across the floor.
    {
        const float angle = glm::two_pi<float>() * 4.0f / 12.0f;
        const glm::vec3 p = {ruinsCenter_.x + std::cos(angle) * 5.0f, floorTop + 0.55f,
                             ruinsCenter_.z + std::sin(angle) * 5.0f};
        const glm::quat rotation = glm::angleAxis(angle + 0.4f, glm::vec3(0, 1, 0)) *
                                   glm::angleAxis(glm::half_pi<float>(), glm::vec3(0, 0, 1));
        glm::mat4 model = glm::translate(glm::mat4(1.0f), p) * glm::mat4_cast(rotation) *
                          glm::translate(glm::mat4(1.0f), {0, -2.9f, 0});
        statics_.push_back({fullPillar, model});
        physics_.addStatic(createShape(JPH::CylinderShapeSettings(2.9f, 0.6f)), p, rotation);
    }

    // An archway in the middle.
    {
        MeshBuilder b;
        b.box({-2.2f, 2.5f, 0}, {0.6f, 2.5f, 0.6f}, kStone);
        b.box({2.2f, 2.5f, 0}, {0.6f, 2.5f, 0.6f}, kStone);
        b.box({0, 5.4f, 0}, {3.2f, 0.45f, 0.75f}, kStone * 0.96f);
        const glm::vec3 base = {ruinsCenter_.x, floorTop, ruinsCenter_.z};
        statics_.push_back({renderer.uploadMesh(b.data), glm::translate(glm::mat4(1.0f), base)});
        physics_.addStatic(createShape(JPH::BoxShapeSettings({0.6f, 2.5f, 0.6f})), base + glm::vec3(-2.2f, 2.5f, 0));
        physics_.addStatic(createShape(JPH::BoxShapeSettings({0.6f, 2.5f, 0.6f})), base + glm::vec3(2.2f, 2.5f, 0));
        physics_.addStatic(createShape(JPH::BoxShapeSettings({3.2f, 0.45f, 0.75f})), base + glm::vec3(0, 5.4f, 0));
    }
}

void World::buildDynamicObjects(gfx::Renderer& renderer) {
    // Crates: a small pyramid in front of the spawn, to push and knock over.
    MeshBuilder crateBuilder;
    crateBuilder.box({0, 0, 0}, {0.5f, 0.5f, 0.5f}, kWood);
    crateBuilder.box({0, 0, 0.5f}, {0.42f, 0.42f, 0.02f}, kWood * 0.8f); // darker panels
    crateBuilder.box({0, 0, -0.5f}, {0.42f, 0.42f, 0.02f}, kWood * 0.8f);
    const gfx::MeshId crateMesh = renderer.uploadMesh(crateBuilder.data);
    const JPH::ShapeRefC crateShape = createShape(JPH::BoxShapeSettings({0.5f, 0.5f, 0.5f}));

    const glm::vec2 pyramid = {3.0f, 12.0f};
    const float ground = terrain_.heightAt(pyramid.x, pyramid.y);
    for (int row = 0; row < 4; ++row) {
        for (int i = 0; i < 4 - row; ++i) {
            const glm::vec3 p = {pyramid.x + (static_cast<float>(i) - (3.0f - static_cast<float>(row)) * 0.5f) * 1.05f,
                                 ground + 0.55f + static_cast<float>(row) * 1.02f, pyramid.y};
            dynamics_.push_back({crateMesh, physics_.addDynamic(crateShape, p, glm::quat(1, 0, 0, 0), 15.0f), p,
                                 glm::quat(1, 0, 0, 0)});
        }
    }

    // Big balls to kick around.
    const glm::vec3 ballColors[] = {{0.85f, 0.35f, 0.3f}, {0.3f, 0.5f, 0.85f}, {0.95f, 0.8f, 0.3f}, {0.9f, 0.9f, 0.92f}};
    const JPH::ShapeRefC ballShape = createShape(JPH::SphereShapeSettings(0.7f));
    for (int i = 0; i < 4; ++i) {
        MeshBuilder b;
        b.blob({0, 0, 0}, 0.7f, 2, ballColors[i]);
        const float x = -6.0f + static_cast<float>(i) * 2.0f, z = 8.0f;
        const glm::vec3 p = {x, terrain_.heightAt(x, z) + 1.0f, z};
        dynamics_.push_back({renderer.uploadMesh(b.data), physics_.addDynamic(ballShape, p, glm::quat(1, 0, 0, 0), 8.0f, 0.8f),
                             p, glm::quat(1, 0, 0, 0)});
    }
}

void World::collectDraws(std::vector<gfx::DrawItem>& out) const {
    out.push_back({terrainMesh_, glm::mat4(1.0f), 0});
    for (const auto& s : statics_)
        out.push_back({s.mesh, s.model, 0});
    for (const auto& d : dynamics_)
        out.push_back({d.mesh, physics_.bodyTransform(d.body), 0});
}

void World::resetDynamicObjects() {
    auto& bodies = physics_.bodies();
    for (const auto& d : dynamics_) {
        bodies.SetPositionRotationAndVelocity(d.body, JPH::RVec3(toJolt(d.spawnPosition)), toJolt(d.spawnRotation),
                                              JPH::Vec3::sZero(), JPH::Vec3::sZero());
        bodies.ActivateBody(d.body);
    }
}

} // namespace grphx
