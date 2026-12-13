#include "world/world.hpp"

#include "core/log.hpp"
#include "core/parallel.hpp"
#include "core/paths.hpp"
#include "gfx/renderer.hpp"
#include "world/cloudbreak_course.hpp"
#include "world/golden_hour_course.hpp"
#include "world/mesh_builder.hpp"
#include "world/perlin_noise.hpp"

#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>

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

// The parkour arena: a course of blocks along +z, floating high in the sky far east of the meadow
// (beyond its terrain). Its own coordinates start at this origin, at the start platform's top.
constexpr glm::vec3 kArenaOrigin{600.0f, 150.0f, 0.0f};
constexpr glm::vec3 kGold{0.95f, 0.85f, 0.45f}; // checkpoints and the finish
constexpr float kArenaBase = 2.0f;      // how far the blocks reach below the start platform's top
constexpr float kRampSteepness = 60.0f; // degrees: too steep to stand on, so it is surfed
constexpr float kSurfStart = 18.0f;     // arena x beyond which the surf course lies
constexpr float kSurfDepth = 110.0f;    // how far below the start platform it may fall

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

// The Cloudbreak valley, far north of the meadow: a bowl like it with a higher rim, no hill in the
// middle and its lake south of the middle.
TerrainSettings cloudbreakTerrain(uint32_t seed)
{
    return {
        .hillHeight = 10.0f,
        .hillScale = 200.0f,
        .rimHeight = 45.0f,
        .teaHillHeight = 0.0f,
        .center = {0.0f, 0.0f, 1600.0f},
        .lakeCenter = {0.0f, -90.0f},
        .lakeRadius = 28.0f,
        .seed = seed + 101};
}

// The Golden Hour valley, far west of the meadow: a flat-topped hill in the middle for the fort,
// a lake below it to the south and a high rim to hide the horizon behind.
TerrainSettings goldenHourTerrain(uint32_t seed)
{
    return {
        .hillHeight = 7.0f,
        .hillScale = 180.0f,
        .rimHeight = 70.0f,
        .rimRidges = 1.0f,
        .teaHillHeight = 9.0f,
        .teaHillRadius = 50.0f,
        .teaHillPlateau = 24.0f,
        .center = {-1600.0f, 0.0f, 0.0f},
        .lakeCenter = {0.0f, -85.0f},
        .lakeRadius = 30.0f,
        .seed = seed + 202};
}

// World-space texture coordinates on terrain vertices: u along +x, v along +z. The bitangent
// points up the image (-v, see computeTangents in static_model.cpp).
void addGroundTexture(gfx::MeshData &mesh, uint32_t material, float tile)
{
    mesh.textured.resize(mesh.vertices.size());
    for (size_t idx = 0; idx != mesh.vertices.size(); ++idx)
    {
        glm::vec3 const p(mesh.vertices[idx].position);
        glm::vec3 const n(mesh.vertices[idx].normal);
        glm::vec3 const t = glm::normalize(glm::vec3(1.0f, 0.0f, 0.0f) - n * n.x);
        float const sign =
            glm::dot(glm::cross(n, t), glm::vec3(0.0f, 0.0f, -1.0f)) < 0.0f ? -1.0f : 1.0f;
        mesh.textured[idx] = {
            glm::vec4(p.x / tile, p.z / tile, static_cast<float>(material), 0.0f),
            glm::vec4(t, sign)};
    }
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
    d_terrain(TerrainSettings{.seed = seed}),
    d_cloudbreak{Terrain(cloudbreakTerrain(seed)), {}, {}},
    d_goldenHour{Terrain(goldenHourTerrain(seed)), {}, {}}
{
    d_terrainChunks = addTerrain(renderer, d_terrain);
    d_cloudbreak.chunks = addTerrain(renderer, d_cloudbreak.terrain);
    // Golden Hour is only planned here; its models and textures load when it is entered.
    d_goldenHour.layout = goldenHourCourse(d_goldenHour.terrain);

    // Start on the tea hill, a few steps from the table, looking out over the meadow.
    d_spawn = {0.0f, d_terrain.heightAt(0.0f, -3.5f) + 0.2f, -3.5f};

    buildTeaParty(renderer);
    buildMirror(renderer);
    buildRocks(renderer, seed);
    buildDynamicObjects(renderer);
    buildTestBed(renderer);
    buildParkour(renderer);
    buildArena(renderer);
    d_cloudbreak.layout = cloudbreakCourse(d_cloudbreak.terrain);
    addCourse(renderer, d_cloudbreak.layout, Level::Cloudbreak);
    d_cloudbreak.layout.pieces.clear();
    physics.system().OptimizeBroadPhase();

    log::info("World: {} static objects, {} dynamic objects", d_statics.size(), d_dynamics.size());
}

std::vector<gfx::MeshId> World::addTerrain(
    gfx::Renderer &renderer, Terrain const &terrain, std::optional<uint32_t> material, float tile)
{
    // The terrain in 8 x 8 chunks, so the renderer can skip those out of view.
    constexpr uint32_t kChunkQuads = 32;
    uint32_t const chunks = (terrain.samples() - 1 + kChunkQuads - 1) / kChunkQuads;
    // Build the chunk meshes on all cores, then upload them (GPU uploads stay on this thread).
    std::vector<gfx::MeshData> chunkMeshes(static_cast<size_t>(chunks) * chunks);
    parallelFor(
        chunkMeshes.size(),
        [&](size_t begin, size_t end)
        {
            for (size_t idx = begin; idx != end; ++idx)
            {
                chunkMeshes[idx] = terrain.buildChunk(
                    static_cast<uint32_t>(idx % chunks),
                    static_cast<uint32_t>(idx / chunks),
                    kChunkQuads);
                if (material)
                    addGroundTexture(chunkMeshes[idx], *material, tile);
            }
        });
    std::vector<gfx::MeshId> meshes;
    meshes.reserve(chunkMeshes.size());
    for (gfx::MeshData const &mesh : chunkMeshes)
        meshes.push_back(renderer.uploadMesh(mesh));

    JPH::HeightFieldShapeSettings heightfield(
        terrain.heights().data(),
        toJolt(terrain.origin()),
        JPH::Vec3(terrain.spacing(), 1.0f, terrain.spacing()),
        terrain.samples());
    addStaticBody(createShape(heightfield), glm::vec3(0.0f));
    return meshes;
}

JPH::BodyID World::addStaticBody(JPH::Shape const *shape, glm::vec3 position, glm::quat rotation)
{
    JPH::BodyID const body = d_physics.addStatic(shape, position, rotation);
    if (d_recordBodies != nullptr)
        d_recordBodies->push_back(body);
    return body;
}

void World::addCourse(gfx::Renderer &renderer, CourseLayout const &layout, Level level)
{
    std::vector<MeshBuilder> zones(layout.zones);
    // Textured pieces: one mesh per texture set (a mesh is textured throughout or not at all).
    std::map<std::string, MeshBuilder> textured;
    std::map<std::string, std::optional<uint32_t>> materials;
    for (CoursePiece const &piece : layout.pieces)
    {
        MeshBuilder *builder = &zones[piece.zone];
        if (char const *name = piece.texture.name)
        {
            auto [found, added] = materials.try_emplace(name);
            if (added)
            {
                found->second = loadTextureSet(
                    paths::assetDirectory() / "downloaded" / "polyhaven" / name, renderer);
                if (not found->second)
                    log::warn("Missing texture {}: run tools/fetch_assets.py", name);
            }
            if (found->second)
            {
                builder = &textured[name];
                // Each piece starts somewhere else in the texture, so neighbours don't repeat.
                glm::vec3 const c = piece.center;
                glm::vec2 const offset = glm::fract(
                    glm::vec2(
                        std::sin(glm::dot(c, glm::vec3(12.9898f, 78.233f, 37.719f))) * 43758.5453f,
                        std::sin(glm::dot(c, glm::vec3(39.346f, 11.135f, 83.155f))) * 24634.6345f));
                builder->setTexture(TextureMapping{*found->second, piece.texture.tile, offset});
            }
        }
        MeshBuilder &b = *builder;
        b.setMaterial(piece.material);
        size_t const first = b.vertexCount();
        glm::vec3 const half = piece.halfSize;
        switch (piece.shape)
        {
            case PieceShape::Box:
                if (piece.chamfer > 0.0f)
                    b.chamferedBox({0.0f, 0.0f, 0.0f}, half, piece.chamfer, piece.color);
                else
                    b.box({0.0f, 0.0f, 0.0f}, half, piece.color);
                break;
            case PieceShape::Cylinder:
                b.cylinder({0.0f, -half.y, 0.0f}, half.x, 2.0f * half.y, 20, piece.color);
                break;
            case PieceShape::Column:
                b.column({0.0f, -half.y, 0.0f}, half.x, half.z, 2.0f * half.y, 20, piece.color);
                break;
        }
        b.place(
            first, glm::translate(glm::mat4(1.0f), piece.center) * glm::mat4_cast(piece.rotation));
        if (not piece.solid)
            continue;
        JPH::ShapeRefC const shape = piece.shape == PieceShape::Box
            ? createShape(JPH::BoxShapeSettings(toJolt(half)))
            : createShape(JPH::CylinderShapeSettings(half.y, std::max(half.x, half.z)));
        addStaticBody(shape, piece.center, piece.rotation);
    }
    for (MeshBuilder const &zone : zones)
        if (zone.vertexCount() != 0)
            d_statics.push_back({renderer.uploadMesh(zone.data()), glm::mat4(1.0f), level});
    for (auto const &[name, builder] : textured)
        d_statics.push_back({renderer.uploadMesh(builder.data()), glm::mat4(1.0f), level});
    loadModels(renderer, layout);
    for (ModelPlacement const &placement : layout.models)
        addModel(placement, level);
    d_checkpoints[static_cast<size_t>(level)] = layout.checkpoints;
    if (layout.mirror.halfSize.x > 0.0f)
        addMirror(renderer, layout.mirror.center, layout.mirror.halfSize, level);
}

namespace
{

std::string modelKey(std::string_view name, std::string_view part)
{
    return std::format("{}/{}", name, part);
}

} // namespace

void World::loadModels(gfx::Renderer &renderer, CourseLayout const &layout)
{
    std::map<std::string, std::set<std::string>> parts; // per file, the parts placed
    for (ModelPlacement const &placement : layout.models)
        if (not d_models.contains(modelKey(placement.name, placement.part)))
            parts[placement.name].insert(placement.part);
    for (auto const &[name, wanted] : parts)
    {
        std::filesystem::path const file =
            paths::assetDirectory() / "downloaded" / "polyhaven" / name / (name + ".gltf");
        if (not std::filesystem::exists(file))
        {
            log::warn("Missing model {}: run tools/fetch_assets.py", name);
            continue;
        }
        auto models = loadStaticModels(file, renderer, wanted);
        if (not models)
        {
            log::warn("{}", models.error());
            continue;
        }
        for (auto &[part, model] : *models)
        {
            if (not model.solid) // foliage only: nothing to stand on
            {
                d_models.emplace(modelKey(name, part), LoadedModel{std::move(model), nullptr});
                continue;
            }
            JPH::VertexList vertices;
            for (glm::vec3 const &p : model.positions)
                vertices.push_back({p.x, p.y, p.z});
            JPH::IndexedTriangleList triangles;
            for (size_t idx = 0; idx + 2 < model.indices.size(); idx += 3)
                triangles.push_back(
                    {model.indices[idx], model.indices[idx + 1], model.indices[idx + 2]});
            JPH::ShapeRefC const shape =
                createShape(JPH::MeshShapeSettings(std::move(vertices), std::move(triangles)));
            d_models.emplace(modelKey(name, part), LoadedModel{std::move(model), shape});
        }
    }
}

void World::addModel(ModelPlacement const &placement, Level level)
{
    auto const found = d_models.find(modelKey(placement.name, placement.part));
    if (found == d_models.end())
        return;
    LoadedModel const &model = found->second;
    glm::quat const rotation = glm::angleAxis(placement.yaw, glm::vec3(0.0f, 1.0f, 0.0f));
    glm::mat4 const transform = glm::translate(glm::mat4(1.0f), placement.position) *
        glm::mat4_cast(rotation) * glm::scale(glm::mat4(1.0f), glm::vec3(placement.scale));
    if (model.model.solid)
        d_statics.push_back({model.model.mesh, transform, level});
    if (model.model.foliage) // leaves: drawn, but walked through
        d_statics.push_back({*model.model.foliage, transform, level});
    if (placement.solid and model.shape)
        addStaticBody(
            createShape(
                JPH::ScaledShapeSettings(model.shape, JPH::Vec3::sReplicate(placement.scale))),
            placement.position,
            rotation);
}

glm::vec3 World::spawnPoint() const
{
    switch (d_level)
    {
        case Level::Meadow:
            return d_spawn;
        case Level::Parkour:
            return d_arenaSpawn;
        case Level::Cloudbreak:
            return d_cloudbreak.layout.spawn;
        case Level::GoldenHour:
            return d_goldenHour.layout.spawn;
    }
    return d_spawn;
}

std::vector<CourseCheckpoint> const &World::checkpoints() const
{
    return d_checkpoints[static_cast<size_t>(d_level)];
}

glm::vec3 World::restartPoint() const
{
    if (d_checkpoint == 0)
        return spawnPoint();
    CourseCheckpoint const &checkpoint = checkpoints()[d_checkpoint - 1];
    return {
        0.5f * (checkpoint.min.x + checkpoint.max.x),
        checkpoint.min.y + 0.2f,
        0.5f * (checkpoint.min.z + checkpoint.max.z)};
}

float World::restartYaw() const
{
    return d_checkpoint == 0 ? 180.0f : checkpoints()[d_checkpoint - 1].yaw;
}

void World::setLevel(Level level, gfx::Renderer &renderer)
{
    if (d_level == Level::GoldenHour and level != Level::GoldenHour)
        unloadGoldenHour(renderer);
    d_level = level;
    d_checkpoint = 0;
    if (level == Level::GoldenHour and not d_goldenHourLoaded)
        loadGoldenHour(renderer);
}

void World::loadGoldenHour(gfx::Renderer &renderer)
{
    renderer.beginResourceScope();
    d_recordBodies = &d_streamedBodies;
    std::optional<uint32_t> ground;
    if (char const *texture = d_goldenHour.layout.groundTexture)
    {
        ground = loadTextureSet(
            paths::assetDirectory() / "downloaded" / "polyhaven" / texture, renderer);
        if (not ground)
            log::warn("Missing ground texture {}: run tools/fetch_assets.py", texture);
    }
    d_goldenHour.chunks =
        addTerrain(renderer, d_goldenHour.terrain, ground, d_goldenHour.layout.groundTile);
    addCourse(renderer, d_goldenHour.layout, Level::GoldenHour);
    d_recordBodies = nullptr;
    d_streamedResources = renderer.endResourceScope();
    d_physics.system().OptimizeBroadPhase();
    d_goldenHourLoaded = true;
}

void World::unloadGoldenHour(gfx::Renderer &renderer)
{
    std::erase_if(d_statics, [](StaticInstance const &s) { return s.level == Level::GoldenHour; });
    std::erase_if(d_mirrors, [](Mirror const &m) { return m.level == Level::GoldenHour; });
    d_models.clear(); // only Golden Hour places downloaded models
    d_goldenHour.chunks.clear();
    renderer.releaseResources(d_streamedResources);
    d_physics.removeBodies(d_streamedBodies);
    d_goldenHourLoaded = false;
}

std::optional<char const *> World::reachCheckpoint(glm::vec3 position)
{
    std::vector<CourseCheckpoint> const &course = checkpoints();
    for (size_t idx = course.size(); idx-- > d_checkpoint;)
    {
        CourseCheckpoint const &checkpoint = course[idx];
        if (glm::all(glm::greaterThanEqual(position, checkpoint.min)) and
            glm::all(glm::lessThanEqual(position, checkpoint.max)))
        {
            d_checkpoint = idx + 1;
            return checkpoint.name;
        }
    }
    return std::nullopt;
}

void World::reachCheckpoints(size_t count)
{
    d_checkpoint = std::min(count, checkpoints().size());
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

void World::addMirror(gfx::Renderer &renderer, glm::vec3 center, glm::vec2 halfSize, Level level)
{
    gfx::MeshData pane;
    for (glm::vec2 const uv : {glm::vec2{0, 0}, glm::vec2{1, 0}, glm::vec2{0, 1}, glm::vec2{1, 1}})
        pane.vertices.push_back(
            {{(2.0f * uv.x - 1.0f) * halfSize.x, (1.0f - 2.0f * uv.y) * halfSize.y, 0, 0},
             {0, 0, -1, 0},
             {uv, 0, 2}}); // alpha 2: mirror glass, its reflection UV in red and green
    pane.indices = {0, 1, 2, 2, 1, 3};
    gfx::MeshId const glass = renderer.uploadMesh(pane);
    d_statics.push_back({glass, placement(center, 0.0f, 1.0f), level});
    d_mirrors.push_back({glass, center, halfSize, level});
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
    addMirror(renderer, center, kHalfSize, Level::Meadow);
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

    // Glowing surfaces: white at rising brightness (from about sunlit white to well beyond it),
    // then neon colours that bloom.
    std::array<Sample, 7> const glowing{{
        {{1.0f, 1.0f, 1.0f}, {.emission = 10000.0f}},
        {{1.0f, 1.0f, 1.0f}, {.emission = 40000.0f}},
        {{1.0f, 1.0f, 1.0f}, {.emission = 160000.0f}},
        {{1.0f, 0.08f, 0.45f}, {.emission = 160000.0f}}, // pink
        {{0.05f, 0.75f, 1.0f}, {.emission = 160000.0f}}, // cyan
        {{0.35f, 1.0f, 0.08f}, {.emission = 160000.0f}}, // lime
        {{1.0f, 0.45f, 0.03f}, {.emission = 160000.0f}}, // amber
    }};
    for (size_t idx = 0; idx != glowing.size(); ++idx)
        addTestSphere(
            renderer,
            {(3.0f - static_cast<float>(idx)) * kTestBedSpacing,
             kTestBedZ + 3.0f * kTestBedRowStep},
            3,
            glowing[idx].color,
            glowing[idx].material);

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

// The parkour arena's course, floating in the sky: falling off means starting over. One station
// per move, each in its own colour. From the start platform:
//   steps 0.6 m higher each: plain jumps
//   platforms with gaps of 3, 5 and 7 m: running and sprinting jumps
//   a block 3 m higher: a double jump
//   an 18 m gap with a wall beside it: a wall run
//   a shaft between two walls, ending at a high block: wall jumps back and forth
//   a long ramp down: a slide that speeds up downhill
//   a finish arch
// Beside the course, from the start platform: pillars for precise hops, and a wall along a gap to
// practise wall runs on.
void World::buildArena(gfx::Renderer &renderer)
{
    glm::vec3 const start{0.25f, 0.92f, 0.55f};
    glm::vec3 const steps{0.92f, 0.68f, 0.20f};
    glm::vec3 const gaps{0.25f, 0.48f, 0.85f};
    glm::vec3 const tower{0.95f, 0.42f, 0.18f};
    glm::vec3 const wallRun{0.20f, 0.65f, 0.62f};
    glm::vec3 const shaft{0.50f, 0.35f, 0.75f};
    glm::vec3 const ramp{0.35f, 0.70f, 0.30f};
    glm::vec3 const pillar{0.85f, 0.35f, 0.35f};
    glm::vec3 const practice{0.82f, 0.82f, 0.80f};
    glm::vec3 const ledges{0.80f, 0.55f, 0.85f};

    auto const box = [&](glm::vec2 x, glm::vec2 z, float top, glm::vec3 color)
    { addColumn(renderer, x, z, top, color); };
    // The same, centred on the course.
    auto const column = [&](float z0, float z1, float top, glm::vec3 color, float halfWidth = 2.5f)
    { box({-halfWidth, halfWidth}, {z0, z1}, top, color); };

    box({-18.0f, 18.0f}, {-80.0f, -64.0f}, 0.0f, start);
    for (size_t idx = 0; idx != 5; ++idx)
    {
        float const z0 = -64.0f + 4.0f * static_cast<float>(idx);
        float const depth = idx == 4 ? 7.0f : 4.0f; // the top one is a run-up for the gaps
        column(z0, z0 + depth, 0.6f * static_cast<float>(idx + 1), steps);
    }
    column(-38.0f, -32.0f, 3.0f, gaps);
    column(-27.0f, -21.0f, 3.0f, gaps);
    column(-14.0f, -2.0f, 3.0f, gaps);
    column(-2.0f, 3.0f, 6.0f, tower);
    addBlock(renderer, {2.8f, 5.0f, 12.0f}, {0.3f, 5.0f, 10.0f}, wallRun);
    column(21.0f, 27.0f, 5.0f, wallRun);
    column(27.0f, 43.0f, 0.0f, shaft, 2.85f); // the shaft's floor, also caught after the wall run
    for (float const side : {-1.0f, 1.0f})
        addBlock(renderer, {side * 2.55f, 5.5f, 38.0f}, {0.3f, 5.5f, 5.0f}, shaft);
    column(43.0f, 49.0f, 8.5f, shaft, 2.85f);

    // The ramp's top surface runs from the shaft block's top edge down to the run-out.
    constexpr float kRampDrop = 8.5f;
    constexpr float kRampThickness = 0.5f;
    float const pitch = glm::radians(15.0f);
    float const run = kRampDrop / std::tan(pitch);
    glm::vec3 const top{0.0f, kRampDrop, 49.0f};
    glm::vec3 const bottom{0.0f, 0.0f, 49.0f + run};
    glm::vec3 const normal{0.0f, std::cos(pitch), std::sin(pitch)};
    float const length = glm::length(bottom - top) + 1.0f; // reaches into the run-out
    addBlock(
        renderer,
        0.5f * (top + bottom) - normal * kRampThickness,
        {2.5f, kRampThickness, 0.5f * length},
        ramp,
        pitch);

    // The run-out, which carries on into the rest of the course.
    column(bottom.z - 0.5f, 92.0f, 0.0f, ramp, 3.0f);
    addCheckpoint(renderer, {0.0f, 0.5f * (bottom.z + 92.0f)}, {3.0f, 2.0f}, 0.0f, "Checkpoint");
    addCheckpoint(renderer, {0.0f, 0.5f}, {2.5f, 2.5f}, 6.0f, "Checkpoint"); // on the tower
    buildArenaFinale(renderer);
    buildHardCourse(renderer);

    // Pillars to hop between, from the start platform: each a little higher, then down again.
    constexpr std::array<float, 8> kPillars{0.8f, 1.4f, 2.0f, 2.6f, 3.2f, 2.6f, 2.0f, 1.4f};
    for (size_t idx = 0; idx != kPillars.size(); ++idx)
    {
        float const z = -60.0f + 4.0f * static_cast<float>(idx);
        float const x = idx % 2 == 0 ? -14.0f : -16.0f;
        box({x - 0.6f, x + 0.6f}, {z - 0.6f, z + 0.6f}, kPillars[idx], pillar);
    }
    // A wall along a 16 m gap on the other side: jump beside it at a run to run along it.
    box({10.0f, 13.7f}, {-64.0f, -58.0f}, 0.0f, practice);
    addBlock(renderer, {14.0f, 2.0f, -48.0f}, {0.3f, 4.0f, 13.0f}, practice);
    box({10.0f, 13.7f}, {-42.0f, -34.0f}, 0.0f, practice);
    // A climbing wall beside the start: two tiers too high to jump onto. Jump, catch the ledge,
    // pull up (or shimmy along it), and again.
    box({-11.0f, -5.0f}, {-70.0f, -66.0f}, 4.0f, ledges);
    box({-11.0f, -5.0f}, {-66.0f, -64.0f}, 8.0f, ledges);

    d_arenaSpawn = kArenaOrigin + glm::vec3(0.0f, 0.2f, -72.0f);
    // Checkpoints were added where they lie; on the course they come in order along +z.
    std::ranges::sort(
        d_checkpoints[static_cast<size_t>(Level::Parkour)],
        {},
        [](CourseCheckpoint const &checkpoint) { return checkpoint.min.z; });
    // The surf course's own come after them, in the order they are ridden.
    buildSurfCourse(renderer);
}

void World::buildArenaFinale(gfx::Renderer &renderer)
{
    glm::vec3 const vaults{0.95f, 0.55f, 0.40f};
    glm::vec3 const pillars{0.85f, 0.35f, 0.35f};
    glm::vec3 const climb{0.80f, 0.55f, 0.85f};
    glm::vec3 const chain{0.20f, 0.65f, 0.62f};
    glm::vec3 const slide{0.35f, 0.70f, 0.30f};
    auto const box = [&](glm::vec2 x, glm::vec2 z, float top, glm::vec3 color)
    { addColumn(renderer, x, z, top, color); };

    // A lane with low boxes across it: jump them at speed, or vault onto them.
    box({-3.0f, 3.0f}, {92.0f, 120.0f}, 0.0f, vaults);
    for (float const z : {100.0f, 107.0f, 114.0f})
        box({-3.0f, 3.0f}, {z, z + 1.5f}, 1.0f, vaults);

    // Pillars over the void, zigzagging and each 0.6 m higher: 3.6 m gaps, so a running jump
    // lands a step or two in, while a sprinting one overshoots.
    for (size_t idx = 0; idx != 4; ++idx)
    {
        float const x = idx % 2 == 0 ? -1.0f : 1.0f;
        float const z = 123.6f + 6.6f * static_cast<float>(idx);
        box({x - 1.5f, x + 1.5f}, {z, z + 3.0f}, 1.0f + 0.6f * static_cast<float>(idx), pillars);
    }

    // A climbing wall: two tiers 4 m up each, caught by the ledge and pulled up onto.
    box({-2.5f, 2.5f}, {150.0f, 156.0f}, 3.4f, climb);
    addCheckpoint(renderer, {0.0f, 153.2f}, {2.5f, 2.0f}, 3.4f, "Checkpoint");
    box({-2.5f, 2.5f}, {156.0f, 160.0f}, 7.4f, climb);
    box({-2.5f, 2.5f}, {160.0f, 170.0f}, 11.4f, climb);

    // A wall-run chain over the void: along the left wall, jump across to the right one, run
    // along that, and jump to the landing.
    addBlock(renderer, {-2.8f, 12.0f, 174.0f}, {0.3f, 4.0f, 8.0f}, chain);
    addBlock(renderer, {2.8f, 14.0f, 188.0f}, {0.3f, 4.5f, 8.0f}, chain); // the wall jump rises
    box({-2.5f, 2.5f}, {198.0f, 206.0f}, 10.0f, chain);
    addCheckpoint(renderer, {0.0f, 202.0f}, {2.5f, 2.0f}, 10.0f, "Checkpoint");

    // A long slide down to the finish: a pad under an arch.
    constexpr float kDrop = 10.0f;
    constexpr float kThickness = 0.5f;
    float const pitch = glm::radians(15.0f);
    float const run = kDrop / std::tan(pitch);
    glm::vec3 const top{0.0f, kDrop, 206.0f};
    glm::vec3 const bottom{0.0f, 0.0f, 206.0f + run};
    glm::vec3 const normal{0.0f, std::cos(pitch), std::sin(pitch)};
    addBlock(
        renderer,
        0.5f * (top + bottom) - normal * kThickness,
        {2.5f, kThickness, 0.5f * (glm::length(bottom - top) + 1.0f)},
        slide,
        pitch);
    float const end = bottom.z + 24.0f;
    box({-3.0f, 3.0f}, {bottom.z - 0.5f, end}, 0.0f, slide);
    addCheckpoint(renderer, {0.0f, end - 4.0f}, {3.0f, 3.0f}, 0.0f, "Finish");
    for (float const side : {-1.0f, 1.0f})
        addBlock(renderer, {side * 3.3f, 2.25f, end - 4.0f}, {0.3f, 2.25f, 0.3f}, kGold);
    addBlock(renderer, {0.0f, 4.8f, end - 4.0f}, {3.6f, 0.3f, 0.3f}, kGold);
}

void World::buildHardCourse(gfx::Renderer &renderer)
{
    glm::vec3 const crimson{0.62f, 0.14f, 0.16f};
    glm::vec3 const charcoal{0.24f, 0.24f, 0.28f};
    // Along -x from the start platform's right edge (x = -18), centred on z = -72: `d` is the
    // distance along the course, `z` across it.
    auto const block = [&](glm::vec2 d, glm::vec2 z, float top, glm::vec3 color)
    { addColumn(renderer, {-18.0f - d[1], -18.0f - d[0]}, z, top, color); };
    auto const wall = [&](glm::vec2 d, float z, glm::vec2 y, glm::vec3 color)
    {
        addBlock(
            renderer,
            {-18.0f - 0.5f * (d[0] + d[1]), 0.5f * (y[0] + y[1]), z},
            {0.5f * (d[1] - d[0]), 0.5f * (y[1] - y[0]), 0.3f},
            color);
    };

    // The entrance: a dark arch at the platform's edge.
    for (float const z : {-73.6f, -70.4f})
        addBlock(renderer, {-18.3f, 1.5f, z}, {0.3f, 1.5f, 0.3f}, crimson);
    addBlock(renderer, {-18.3f, 3.2f, -72.0f}, {0.3f, 0.2f, 1.9f}, crimson);

    // Beams half a metre wide, each a sidestep across and a little higher than the last.
    block({0.0f, 12.0f}, {-72.25f, -71.75f}, 0.0f, charcoal);
    block({15.0f, 25.0f}, {-70.75f, -70.25f}, 0.6f, charcoal);
    block({28.0f, 38.0f}, {-72.25f, -71.75f}, 1.2f, charcoal);

    // Pillars a metre square, 3.5 m apart: a running jump overshoots, so jump from a standstill.
    constexpr std::array<float, 4> kPillarTops{1.2f, 1.8f, 1.2f, 2.0f};
    for (size_t idx = 0; idx != kPillarTops.size(); ++idx)
    {
        float const d = 42.5f + 4.5f * static_cast<float>(idx);
        float const z = idx % 2 == 0 ? -71.0f : -73.0f;
        block({d - 0.5f, d + 0.5f}, {z - 0.5f, z + 0.5f}, kPillarTops[idx], crimson);
    }

    // A run-up, then 15 m to the next block: a sprinting jump with a double jump near its top.
    block({60.0f, 70.0f}, {-73.0f, -71.0f}, 2.0f, charcoal);
    block({85.0f, 89.0f}, {-73.0f, -71.0f}, 3.0f, charcoal);

    // Wall runs: along the wall on the left, a wall jump across to the one on the right, and off
    // its end into a tower's ledge.
    wall({88.0f, 102.0f}, -73.3f, {3.0f, 10.0f}, crimson);
    wall({101.0f, 115.0f}, -68.7f, {4.0f, 12.0f}, crimson);
    block({119.0f, 123.0f}, {-73.0f, -69.0f}, 8.5f, charcoal);

    // A shaft 2.6 m wide: quick wall jumps up to the summit's ledge, 6.5 m above its floor.
    block({123.0f, 127.0f}, {-72.3f, -69.7f}, 8.5f, charcoal);
    wall({123.0f, 127.0f}, -72.6f, {8.5f, 17.0f}, crimson);
    wall({123.0f, 127.0f}, -69.4f, {8.5f, 17.0f}, crimson);
    block({127.0f, 133.0f}, {-73.0f, -69.0f}, 15.0f, charcoal);

    // A 10 m leap down to the finish.
    block({143.0f, 149.0f}, {-74.5f, -69.5f}, 12.0f, charcoal);
    addCheckpoint(renderer, {-18.0f - 146.0f, -72.0f}, {2.5f, 2.5f}, 12.0f, "Hard course done!");
    for (float const z : {-74.8f, -69.2f})
        addBlock(renderer, {-18.0f - 146.0f, 14.25f, z}, {0.3f, 2.25f, 0.3f}, kGold);
    addBlock(renderer, {-18.0f - 146.0f, 16.8f, -72.0f}, {0.3f, 0.3f, 3.1f}, kGold);
}

// From the start platform's left edge (x = 18) along +x, ridden at z = -72: hold the input into a
// ramp to stay on it and steer along it; gravity down the ridges and the drop-in build the speed.
//   a deck and an arch, then a steep drop-in ramp
//   a long, nearly level ramp across a gap: learn to stay on
//   two ramps off to either side: cross over in the air
//   a deck with a checkpoint, then a ramp curving round to the left
//   a long jump across to the final ramp, and the finish deck
void World::buildSurfCourse(gfx::Renderer &renderer)
{
    glm::vec3 const deck{0.92f, 0.90f, 0.86f};
    glm::vec3 const dropIn{0.20f, 0.72f, 0.80f};
    glm::vec3 const learn{0.30f, 0.55f, 0.92f};
    glm::vec3 const zigzag{0.62f, 0.38f, 0.90f};
    glm::vec3 const bend{0.95f, 0.45f, 0.62f};
    glm::vec3 const finale{0.98f, 0.66f, 0.22f};
    constexpr float kHalfWidth = 4.5f;

    // A flat deck, its top at `top`.
    auto const platform = [&](glm::vec2 x, glm::vec2 z, float top, glm::vec3 color)
    {
        addBlock(
            renderer,
            {0.5f * (x[0] + x[1]), top - 1.0f, 0.5f * (z[0] + z[1])},
            {0.5f * (x[1] - x[0]), 1.0f, 0.5f * (z[1] - z[0])},
            color);
    };
    // An arch across the course at `x`, standing on `top`.
    auto const arch = [&](float x, float top, glm::vec3 color)
    {
        for (float const z : {-74.6f, -69.4f})
            addBlock(renderer, {x, top + 1.5f, z}, {0.3f, 1.5f, 0.3f}, color);
        addBlock(renderer, {x, top + 3.2f, -72.0f}, {0.3f, 0.2f, 2.9f}, color);
    };

    platform({kSurfStart, 25.0f}, {-75.0f, -69.0f}, 0.0f, deck);
    arch(24.4f, 0.0f, dropIn);
    addRamp(renderer, {27.0f, -1.0f, -74.5f}, {67.0f, -9.5f, -74.5f}, kHalfWidth, dropIn);
    addRamp(renderer, {74.0f, -14.0f, -74.5f}, {110.0f, -15.8f, -74.5f}, kHalfWidth, learn);
    addRamp(renderer, {117.0f, -20.3f, -68.5f}, {147.0f, -21.8f, -68.5f}, kHalfWidth, zigzag);
    addRamp(renderer, {154.0f, -26.3f, -75.5f}, {184.0f, -27.8f, -75.5f}, kHalfWidth, zigzag);

    platform({190.0f, 202.0f}, {-78.0f, -66.0f}, -32.0f, deck);
    addCheckpoint(renderer, {196.0f, -72.0f}, {3.0f, 3.0f}, -32.0f, "Checkpoint");

    // The bend: short ridges, each turned 9 degrees further, ridden on the inside of the turn.
    glm::vec3 ridge{205.0f, -33.5f, -69.5f};
    float heading = 0.0f;
    for (size_t idx = 0; idx != 6; ++idx)
    {
        glm::vec3 const direction{std::cos(heading), -0.07f, -std::sin(heading)};
        glm::vec3 const next = ridge + direction * 7.0f;
        // Each overlaps the next a little, so the faces meet without a gap.
        addRamp(renderer, ridge - direction * 0.4f, next + direction * 0.4f, kHalfWidth, bend);
        ridge = next;
        heading += glm::radians(9.0f);
    }

    // Across a long gap to the final ramp, then the finish.
    glm::vec3 const along{std::cos(heading), 0.0f, -std::sin(heading)};
    glm::vec3 const side{std::sin(heading), 0.0f, std::cos(heading)}; // to the right of `along`
    // A little to the right: the rider, left of the bend's ridge, lands on the left face.
    glm::vec3 const start = ridge + along * 16.0f + glm::vec3(0.0f, -7.0f, 0.0f) + side * 1.0f;
    glm::vec3 const end = start + along * 44.0f + glm::vec3(0.0f, -4.0f, 0.0f);
    addRamp(renderer, start, end, kHalfWidth, finale);

    glm::vec3 const finish = end + along * 12.0f - side * 1.5f;
    float const top = end.y - 6.0f;
    platform({finish.x - 6.0f, finish.x + 6.0f}, {finish.z - 6.0f, finish.z + 6.0f}, top, deck);
    addCheckpoint(renderer, {finish.x, finish.z}, {3.0f, 3.0f}, top, "Surf course done!");
    for (float const offset : {-2.9f, 2.9f})
    {
        glm::vec3 const post = finish + side * offset;
        addBlock(renderer, {post.x, top + 2.25f, post.z}, {0.3f, 2.25f, 0.3f}, kGold);
    }
}

void World::addRamp(
    gfx::Renderer &renderer, glm::vec3 from, glm::vec3 to, float halfWidth, glm::vec3 color)
{
    glm::vec3 const flat = glm::normalize(glm::vec3(to.x - from.x, 0.0f, to.z - from.z));
    glm::vec3 const side = glm::cross(flat, glm::vec3(0.0f, 1.0f, 0.0f)) * halfWidth;
    glm::vec3 const drop{0.0f, halfWidth * std::tan(glm::radians(kRampSteepness)), 0.0f};
    std::array<glm::vec3, 6> corners{
        from, from - side - drop, from + side - drop, to, to - side - drop, to + side - drop};
    glm::vec3 center(0.0f);
    for (glm::vec3 const &corner : corners)
        center += corner / 6.0f;
    for (glm::vec3 &corner : corners)
        corner -= center;

    MeshBuilder b;
    b.setMaterial(kPainted);
    glm::vec3 const inside(0.0f);
    auto const quad = [&](size_t p0, size_t p1, size_t p2, size_t p3)
    {
        b.triangle(corners[p0], corners[p1], corners[p2], color, inside);
        b.triangle(corners[p0], corners[p2], corners[p3], color, inside);
    };
    quad(0, 3, 4, 1); // the faces
    quad(0, 2, 5, 3);
    quad(1, 4, 5, 2);                                              // the underside
    b.triangle(corners[0], corners[1], corners[2], color, inside); // the ends
    b.triangle(corners[3], corners[4], corners[5], color, inside);
    glm::vec3 const position = kArenaOrigin + center;
    d_statics.push_back(
        {renderer.uploadMesh(b.data()), glm::translate(glm::mat4(1.0f), position), Level::Parkour});

    JPH::Array<JPH::Vec3> points;
    for (glm::vec3 const &corner : corners)
        points.push_back(toJolt(corner));
    d_physics.addStatic(createShape(JPH::ConvexHullShapeSettings(points, 0.02f)), position);
}

void World::addColumn(gfx::Renderer &renderer, glm::vec2 x, glm::vec2 z, float top, glm::vec3 color)
{
    constexpr float kBottom = -kArenaBase;
    addBlock(
        renderer,
        {0.5f * (x[0] + x[1]), 0.5f * (top + kBottom), 0.5f * (z[0] + z[1])},
        {0.5f * (x[1] - x[0]), 0.5f * (top - kBottom), 0.5f * (z[1] - z[0])},
        color);
}

void World::addCheckpoint(
    gfx::Renderer &renderer, glm::vec2 center, glm::vec2 halfSize, float top, char const *name)
{
    // Barely above the top, so it shows without being a step to trip on.
    addBlock(renderer, {center.x, top - 0.04f, center.y}, {halfSize.x, 0.06f, halfSize.y}, kGold);
    glm::vec3 const low =
        kArenaOrigin + glm::vec3(center.x - halfSize.x, top - 0.5f, center.y - halfSize.y);
    glm::vec3 const high =
        kArenaOrigin + glm::vec3(center.x + halfSize.x, top + 3.0f, center.y + halfSize.y);
    d_checkpoints[static_cast<size_t>(Level::Parkour)].push_back({low, high, name});
}

bool World::fellOff(glm::vec3 position) const
{
    switch (d_level)
    {
        case Level::Meadow:
            return position.y < -60.0f;
        case Level::Parkour:
            // The surf course descends far below the rest of the arena.
            return position.y <
                kArenaOrigin.y - (position.x > kArenaOrigin.x + kSurfStart ? kSurfDepth : 40.0f);
        case Level::Cloudbreak:
        case Level::GoldenHour:
            break;
    }
    CourseLevel const &course = *currentCourse();
    if (position.y < course.terrain.waterLevel() - 25.0f)
        return true;
    // High up the course, the ground below is out of bounds.
    return d_checkpoint >= course.layout.groundIsOutFrom and
        position.y < course.terrain.heightAt(position.x, position.z) + 0.3f;
}

Terrain const *World::levelTerrain() const
{
    switch (d_level)
    {
        case Level::Meadow:
            return &d_terrain;
        case Level::Parkour:
            return nullptr;
        case Level::Cloudbreak:
        case Level::GoldenHour:
            return &currentCourse()->terrain;
    }
    return nullptr;
}

World::CourseLevel const *World::currentCourse() const
{
    switch (d_level)
    {
        case Level::Cloudbreak:
            return &d_cloudbreak;
        case Level::GoldenHour:
            return &d_goldenHour;
        case Level::Meadow:
        case Level::Parkour:
            break;
    }
    return nullptr;
}

void World::applyScenery(gfx::Renderer &renderer) const
{
    if (Terrain const *terrain = levelTerrain())
    {
        glm::vec3 const origin = terrain->origin();
        // A level without grass: the whole field is bare.
        CourseLevel const *course = currentCourse();
        bool const grass = course == nullptr or course->layout.grass;
        renderer.setGrassField(
            {terrain->heights(),
             terrain->samples(),
             terrain->spacing(),
             {origin.x, origin.z},
             {origin.x, origin.z},
             grass ? glm::vec2(0.0f) : glm::vec2(1e6f)});
        renderer.setLake(lake());
    }
    for (Mirror const &mirror : d_mirrors)
        if (mirror.level == d_level)
            renderer.setMirror(mirror.glass, mirror.center, mirror.halfSize);
}

std::optional<CloudLayer> World::clouds() const
{
    CourseLevel const *course = currentCourse();
    if (course == nullptr or course->layout.clouds.thickness <= 0.0f)
        return std::nullopt;
    return course->layout.clouds;
}

std::optional<float> World::fogDensity() const
{
    CourseLevel const *course = currentCourse();
    if (course == nullptr or course->layout.fogDensity < 0.0f)
        return std::nullopt;
    return course->layout.fogDensity;
}

std::optional<SunPosition> World::sun() const
{
    CourseLevel const *course = currentCourse();
    if (course == nullptr or course->layout.sunElevations.empty())
        return std::nullopt;
    CourseLayout const &layout = course->layout;
    size_t const stage = std::min(d_checkpoint, layout.sunElevations.size() - 1);
    return SunPosition{layout.sunAzimuth, layout.sunElevations[stage]};
}
void World::addBlock(
    gfx::Renderer &renderer, glm::vec3 center, glm::vec3 halfSize, glm::vec3 color, float pitch)
{
    MeshBuilder b;
    b.setMaterial(kPainted);
    b.box({0.0f, 0.0f, 0.0f}, halfSize, color);
    glm::vec3 const position = kArenaOrigin + center;
    glm::quat const rotation = glm::angleAxis(pitch, glm::vec3(1.0f, 0.0f, 0.0f));
    d_statics.push_back(
        {renderer.uploadMesh(b.data()),
         glm::translate(glm::mat4(1.0f), position) * glm::mat4_cast(rotation),
         Level::Parkour});
    d_physics.addStatic(createShape(JPH::BoxShapeSettings(toJolt(halfSize))), position, rotation);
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

gfx::Lake World::lake() const
{
    Terrain const *level = levelTerrain();
    Terrain const &terrain = level != nullptr ? *level : d_terrain;
    return {terrain.lakeCenter(), terrain.lakeHalfSize(), terrain.waterLevel()};
}

void World::collectWaterBodies(std::vector<gfx::WaterBody> &out) const
{
    auto const add = [&](JPH::BodyID body)
    {
        glm::vec3 const center(d_physics.bodyTransform(body)[3]);
        out.push_back(
            {center - glm::vec3(0.0f, kBallRadius, 0.0f), 2.0f * kBallRadius, kBallRadius});
    };
    if (d_level == Level::Meadow)
        for (DynamicInstance const &instance : d_dynamics)
            add(instance.body);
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
    gfx::Lake const water = lake();
    glm::vec2 const center = water.center;
    float const reach = water.halfSize;
    JPH::BodyInterface &bodies = d_physics.bodies();
    JPH::Vec3 const gravity = d_physics.system().GetGravity();
    auto const applyBuoyancy = [&](JPH::BodyID body)
    {
        JPH::RVec3 const position = bodies.GetCenterOfMassPosition(body);
        glm::vec2 const offset = glm::abs(glm::vec2(position.GetX(), position.GetZ()) - center);
        if (offset.x > reach or offset.y > reach)
            return;
        JPH::RVec3 const surface(position.GetX(), water.level, position.GetZ());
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
    };
    for (JPH::BodyID const body : d_shots)
        applyBuoyancy(body);
    for (DynamicInstance const &instance : d_dynamics)
        applyBuoyancy(instance.body);
}

void World::rememberBodyTransforms()
{
    d_previousBodies.clear();
    if (d_level == Level::Meadow)
        for (DynamicInstance const &instance : d_dynamics)
            d_previousBodies.push_back(d_physics.bodyTransform(instance.body));
    for (JPH::BodyID const body : d_shots)
        d_previousBodies.push_back(d_physics.bodyTransform(body));
}

void World::collectTerrain(std::vector<gfx::DrawItem> &out) const
{
    if (d_level == Level::Meadow)
        for (gfx::MeshId const chunk : d_terrainChunks)
            out.push_back({chunk, glm::mat4(1.0f), 0});
}

void World::collectDraws(std::vector<gfx::DrawItem> &out, float fraction) const
{
    bool const meadow = d_level == Level::Meadow;
    if (meadow)
        for (gfx::MeshId const chunk : d_terrainChunks)
            out.push_back({chunk, glm::mat4(1.0f), 0});
    if (CourseLevel const *course = currentCourse())
        for (gfx::MeshId const chunk : course->chunks)
            out.push_back({chunk, glm::mat4(1.0f), 0});
    for (auto const &s : d_statics)
        if (s.level == d_level)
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
    if (meadow)
        for (DynamicInstance const &instance : d_dynamics)
            out.push_back({instance.mesh, transform(instance.body), 0, false, key(instance.body)});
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
