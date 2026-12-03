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

#include <array>
#include <cmath>
#include <limits>

namespace grphx
{

namespace
{

glm::vec3 const kPorcelain(0.93f, 0.93f, 0.91f);
glm::vec3 const kTeaBlue(0.55f, 0.66f, 0.86f);
glm::vec3 const kRock(0.52f, 0.51f, 0.48f);

// PBR surface finishes (see MeshBuilder::setMaterial).
// Porcelain: a satin body under a smooth, clear glaze.
constexpr Material kGlazed{.roughness = 0.4f, .clearcoat = 1.0f, .clearcoatRoughness = 0.04f};
constexpr Material kStone{.roughness = 0.8f};
constexpr Material kPainted{.roughness = 0.5f};
constexpr Material kPlastic{.roughness = 0.35f};
constexpr Material kBrass{.roughness = 0.35f, .metallic = 1.0f};
constexpr glm::vec3 kAluminium{0.913f, 0.922f, 0.924f}; // linear reflectance at normal incidence

constexpr float kBallRadius = 0.7f; // the balls to kick around (and to shoot)
constexpr float kBallMass = 8.0f;   // kg

// The wall-running course, on flat meadow south-east of the tea hill.
constexpr glm::vec2 kParkourCenter{70.0f, -45.0f};

// Material test bed: rows of spheres this far apart, starting behind the tea hill.
constexpr float kTestBedZ = 9.0f;
constexpr float kTestBedSpacing = 1.4f; // between spheres in a row
constexpr float kTestBedRowStep = 2.0f; // between rows, each standing higher (like stadium seats)

float srgbToLinear(float value)
{
    return value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
}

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
    buildTestBed(renderer);
    buildParkour(renderer);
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
        if (d_terrain.heightAt(x, z) < d_terrain.waterLevel() + 0.5f)
            continue; // not in the lake
        if (glm::length(glm::vec2(x, z) - kParkourCenter) < 35.0f)
            continue; // nor in the parkour course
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

// A material test bed behind the tea hill, facing it. Front row: a red dielectric, back row: a
// metal, both from roughness 0 (left, seen from the tea hill) to 1 (right). Behind them measured
// metals, a mirror ball, velvet and a clear-coated sphere, then a colour checker. The white furnace
// debug view shows where any of these gains or loses energy.
void World::buildTestBed(gfx::Renderer &renderer)
{
    d_testBed = {0.0f, d_terrain.heightAt(0.0f, kTestBedZ), kTestBedZ};
    constexpr size_t kSteps = 7;
    for (size_t idx = 0; idx != kSteps; ++idx)
    {
        float const roughness = static_cast<float>(idx) / static_cast<float>(kSteps - 1);
        float const x = (3.0f - static_cast<float>(idx)) * kTestBedSpacing;
        addTestSphere(renderer, {x, kTestBedZ}, 0, {0.75f, 0.08f, 0.06f}, {.roughness = roughness});
        addTestSphere(
            renderer,
            {x, kTestBedZ + kTestBedRowStep},
            1,
            kAluminium,
            {.roughness = roughness, .metallic = 1.0f});
    }

    // Measured reflectance of metals at normal incidence (linear sRGB; Hoffman, "Physics and Math
    // of Shading"): their colour comes entirely from Fresnel.
    struct Sample
    {
        glm::vec3 color;
        Material  material;
    };
    std::array<Sample, 7> const samples{{
        {{1.000f, 0.766f, 0.336f}, {.roughness = 0.3f, .metallic = 1.0f}}, // gold
        {{0.955f, 0.638f, 0.538f}, {.roughness = 0.3f, .metallic = 1.0f}}, // copper
        {{0.972f, 0.960f, 0.915f}, {.roughness = 0.3f, .metallic = 1.0f}}, // silver
        // NOLINTNEXTLINE(modernize-use-std-numbers): measured values, not 1/sqrt(pi)
        {{0.562f, 0.565f, 0.578f}, {.roughness = 0.45f, .metallic = 1.0f}}, // iron
        {{0.972f, 0.960f, 0.915f}, {.roughness = 0.0f, .metallic = 1.0f}},  // mirror ball
        {{0.25f, 0.02f, 0.06f}, {.roughness = 0.9f, .sheen = 1.0f}},        // velvet
        {{0.05f, 0.15f, 0.60f}, {.roughness = 0.5f, .clearcoat = 1.0f}},    // car paint
    }};
    for (size_t idx = 0; idx != samples.size(); ++idx)
        addTestSphere(
            renderer,
            {(3.0f - static_cast<float>(idx)) * kTestBedSpacing,
             kTestBedZ + 2.0f * kTestBedRowStep},
            2,
            samples[idx].color,
            samples[idx].material);

    addColorChecker(
        renderer, {-6.5f, kTestBedZ + kTestBedRowStep}); // to the right, seen from the front
}

// A smooth sphere on a stone pedestal that lifts it above the grass, and above the rows in front
// of it (row 0 is the front).
void World::addTestSphere(
    gfx::Renderer &renderer, glm::vec2 position, size_t row, glm::vec3 color, Material material)
{
    float const pedestal = 0.55f + 0.6f * static_cast<float>(row);
    constexpr float kRadius = 0.45f;
    MeshBuilder b;
    b.setMaterial(kStone);
    b.cylinder({0, -0.3f, 0}, 0.22f, pedestal + 0.3f, 12, kRock);
    b.setMaterial(material);
    b.smoothSphere({0, pedestal + kRadius, 0}, kRadius, 48, color);
    glm::vec3 const ground{position.x, d_terrain.heightAt(position.x, position.y), position.y};
    d_statics.push_back({renderer.uploadMesh(b.data()), placement(ground, 0.0f, 1.0f)});
    float const halfHeight = 0.5f * (pedestal + 2.0f * kRadius);
    d_physics.addStatic(
        createShape(JPH::CylinderShapeSettings(halfHeight, kRadius)),
        ground + glm::vec3(0.0f, halfHeight, 0.0f));
}

// The 24 patches of the ColorChecker chart (BabelColor's sRGB values) on a board facing the test
// bed, for judging colour and tonemapping.
void World::addColorChecker(gfx::Renderer &renderer, glm::vec2 position)
{
    constexpr std::array<std::array<uint8_t, 3>, 24> kPatches{{
        {115, 82, 68},   {194, 150, 130}, {98, 122, 157}, {87, 108, 67},   {133, 128, 177},
        {103, 189, 170}, {214, 126, 44},  {80, 91, 166},  {193, 90, 99},   {94, 60, 108},
        {157, 188, 64},  {224, 163, 46},  {56, 61, 150},  {70, 148, 73},   {175, 54, 60},
        {231, 199, 31},  {187, 86, 149},  {8, 133, 161},  {243, 243, 242}, {200, 200, 200},
        {160, 160, 160}, {122, 122, 121}, {85, 85, 85},   {52, 52, 52},
    }};
    constexpr float kPatch = 0.2f;
    constexpr float kGap = 0.03f;
    constexpr float kBottom = 0.7f; // board edge above the ground, clear of the grass
    float const width = 6.0f * kPatch + 7.0f * kGap;
    float const height = 4.0f * kPatch + 5.0f * kGap;

    MeshBuilder b;
    b.setMaterial(kStone);
    b.box(
        {0, kBottom + 0.5f * height, 0.03f},
        {0.5f * width, 0.5f * height, 0.02f},
        {0.04f, 0.04f, 0.04f});
    for (float const x : {-0.4f * width, 0.4f * width})
        b.box({x, 0.5f * kBottom - 0.15f, 0.06f}, {0.03f, 0.5f * kBottom + 0.15f, 0.03f}, kRock);
    b.setMaterial({.roughness = 0.9f});
    for (size_t idx = 0; idx != kPatches.size(); ++idx)
    {
        size_t const rowIndex = idx / 6; // 6 patches per row
        auto const column = static_cast<float>(idx % 6);
        auto const row = static_cast<float>(rowIndex);
        glm::vec3 const center{
            -0.5f * width + kGap + (column + 0.5f) * (kPatch + kGap),
            kBottom + height - kGap - (row + 0.5f) * (kPatch + kGap),
            0.0f};
        glm::vec3 color;
        for (glm::length_t channel = 0; channel != 3; ++channel)
            color[channel] = srgbToLinear(static_cast<float>(kPatches[idx][channel]) / 255.0f);
        b.box(center, {0.5f * kPatch, 0.5f * kPatch, 0.012f}, color);
    }
    glm::vec3 const ground{position.x, d_terrain.heightAt(position.x, position.y), position.y};
    d_statics.push_back({renderer.uploadMesh(b.data()), placement(ground, 0.0f, 1.0f)});
    d_physics.addStatic(
        createShape(JPH::BoxShapeSettings({0.5f * width, 0.5f * (kBottom + height), 0.08f})),
        ground + glm::vec3(0.0f, 0.5f * (kBottom + height), 0.05f));
}

// Walls to run along and jump between (the course runs along +z):
//   a corridor of two tall walls, 4.5 m apart: zig-zag up it with wall jumps
//   a long wall with a gap in it: run along it and across the gap
//   a tall wall next to a block: slide down it, kick off it onto the block
void World::buildParkour(gfx::Renderer &renderer)
{
    glm::vec2 const c = kParkourCenter;
    glm::vec3 const teal{0.45f, 0.72f, 0.76f};
    glm::vec3 const cream{0.90f, 0.86f, 0.78f};
    glm::vec3 const coral{0.88f, 0.55f, 0.47f};
    for (float const side : {-1.0f, 1.0f})
        addWall(renderer, c + glm::vec2(side * 2.55f, 0.0f), {0.3f, 9.0f}, 8.0f, teal);
    addWall(renderer, c + glm::vec2(12.0f, -3.0f), {0.3f, 6.0f}, 5.0f, cream);
    addWall(renderer, c + glm::vec2(12.0f, 13.0f), {0.3f, 6.0f}, 5.0f, cream);
    addWall(renderer, c + glm::vec2(-13.0f, 0.0f), {3.0f, 0.3f}, 10.0f, coral);
    addWall(renderer, c + glm::vec2(-13.0f, 6.0f), {2.0f, 2.0f}, 3.0f, cream);
    glm::vec2 const start = c + glm::vec2(0.0f, -20.0f);
    d_parkour = {start.x, d_terrain.heightAt(start.x, start.y) + 0.5f, start.y};
}

// A box standing on the terrain, `height` above its highest ground and sunk into its lowest.
void World::addWall(
    gfx::Renderer &renderer, glm::vec2 center, glm::vec2 halfSize, float height, glm::vec3 color)
{
    float lowest = std::numeric_limits<float>::max();
    float highest = std::numeric_limits<float>::lowest();
    for (float const x : {-1.0f, 0.0f, 1.0f})
    {
        for (float const z : {-1.0f, 0.0f, 1.0f})
        {
            float const ground =
                d_terrain.heightAt(center.x + x * halfSize.x, center.y + z * halfSize.y);
            lowest = std::min(lowest, ground);
            highest = std::max(highest, ground);
        }
    }
    float const bottom = lowest - 0.8f;
    float const top = highest + height;
    glm::vec3 const half{halfSize.x, 0.5f * (top - bottom), halfSize.y};
    glm::vec3 const position{center.x, 0.5f * (top + bottom), center.y};
    MeshBuilder b;
    b.setMaterial(kPainted);
    b.box({0.0f, 0.0f, 0.0f}, half, color);
    d_statics.push_back({renderer.uploadMesh(b.data()), placement(position, 0.0f, 1.0f)});
    d_physics.addStatic(createShape(JPH::BoxShapeSettings(toJolt(half))), position);
}

void World::buildDynamicObjects(gfx::Renderer &renderer)
{
    // A few big balls to kick around near the spawn.
    glm::vec3 const ballColors[] = {
        {0.85f, 0.35f, 0.3f}, {0.3f, 0.5f, 0.85f}, {0.95f, 0.8f, 0.3f}, {0.9f, 0.9f, 0.92f}};
    d_ballShape = createShape(JPH::SphereShapeSettings(kBallRadius));
    for (size_t idx = 0; idx < 4; ++idx)
    {
        MeshBuilder b;
        b.setMaterial(kPlastic);
        b.blob({0, 0, 0}, kBallRadius, 2, ballColors[idx]);
        d_ballMeshes.push_back(renderer.uploadMesh(b.data()));
        float const x = 3.0f + static_cast<float>(idx) * 1.6f;
        float const z = -1.5f;
        glm::vec3 const position = {x, d_terrain.heightAt(x, z) + 1.0f, z};
        d_dynamics.push_back(
            {d_ballMeshes.back(),
             d_physics.addDynamic(d_ballShape, position, glm::quat(1, 0, 0, 0), kBallMass, 0.8f),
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

gfx::Lake World::lake() const
{
    return {d_terrain.lakeCenter(), d_terrain.lakeHalfSize(), d_terrain.waterLevel()};
}

void World::collectWaterBodies(std::vector<gfx::WaterBody> &out) const
{
    auto const add = [&](JPH::BodyID body)
    {
        glm::vec3 const center(d_physics.bodyTransform(body)[3]);
        out.push_back(
            {center - glm::vec3(0.0f, kBallRadius, 0.0f), 2.0f * kBallRadius, kBallRadius});
    };
    for (auto const &d : d_dynamics)
        add(d.body);
    for (JPH::BodyID const shot : d_shots)
        add(shot);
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

void World::applyWaterForces(float deltaSeconds)
{
    constexpr float kBuoyancy = 2.5f;     // Jolt's factor: 1 hovers, more floats higher (a ball
                                          // full of air rides with 1 / 2.5 of it under water)
    constexpr float kLinearDrag = 0.6f;   // water slows what moves through it...
    constexpr float kAngularDrag = 0.05f; // ...and what spins in it
    glm::vec2 const center = d_terrain.lakeCenter();
    float const reach = d_terrain.lakeHalfSize();
    JPH::BodyInterface &bodies = d_physics.bodies();
    JPH::Vec3 const gravity = d_physics.system().GetGravity();
    std::vector<JPH::BodyID> floating = d_shots;
    for (auto const &d : d_dynamics)
        floating.push_back(d.body);
    for (JPH::BodyID const body : floating)
    {
        JPH::RVec3 const position = bodies.GetCenterOfMassPosition(body);
        glm::vec2 const offset = glm::abs(glm::vec2(position.GetX(), position.GetZ()) - center);
        if (offset.x > reach or offset.y > reach)
            continue;
        JPH::RVec3 const surface(position.GetX(), d_terrain.waterLevel(), position.GetZ());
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

void World::rememberBodyTransforms()
{
    d_previousBodies.clear();
    for (DynamicInstance const &instance : d_dynamics)
        d_previousBodies.push_back(d_physics.bodyTransform(instance.body));
    for (JPH::BodyID const body : d_shots)
        d_previousBodies.push_back(d_physics.bodyTransform(body));
}

void World::collectDraws(std::vector<gfx::DrawItem> &out, float fraction) const
{
    for (gfx::MeshId const chunk : d_terrainChunks)
        out.push_back({chunk, glm::mat4(1.0f), 0});
    for (auto const &s : d_statics)
        out.push_back({s.mesh, s.model, 0});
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
    for (auto const &d : d_dynamics)
        out.push_back({d.mesh, transform(d.body), 0, false, key(d.body)});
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
    for (JPH::BodyID const shot : d_shots)
    {
        bodies.RemoveBody(shot);
        bodies.DestroyBody(shot);
    }
    d_previousBodies.clear();
    d_shots.clear();
    d_oldestShot = 0;
}

} // namespace grphx
