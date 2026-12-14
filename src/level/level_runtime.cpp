#include "level/level_runtime.hpp"

#include "core/log.hpp"
#include "core/parallel.hpp"
#include "level/builtin_props.hpp"
#include "world/mesh_builder.hpp"

#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <set>
#include <tuple>
#include <utility>

namespace grphx
{

namespace
{

constexpr float kRegionSize = 64.0f; // primitives in one region share a mesh, culled together
constexpr float kBallRadius = 0.7f;
constexpr float kBallMass = 8.0f; // kg
constexpr Material kPlastic{.roughness = 0.35f};

JPH::ShapeRefC createShape(JPH::ShapeSettings const &settings)
{
    auto result = settings.Create();
    if (result.HasError())
        fatal(std::format("Failed to create physics shape: {}", result.GetError()));
    return result.Get();
}

glm::mat4 transformOf(LevelObject const &object)
{
    return glm::translate(glm::mat4(1.0f), object.position) * glm::mat4_cast(object.rotation) *
        glm::scale(glm::mat4(1.0f), glm::vec3(object.scale));
}

bool isPrimitive(ObjectType type)
{
    return type == ObjectType::Box or type == ObjectType::Cylinder or type == ObjectType::Column or
        type == ObjectType::Wedge;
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

// A wedge's six corners around its centre, and that centre: two faces at the object's steepness
// fall halfWidth out to each side of the ridge from -> to.
std::pair<std::array<glm::vec3, 6>, glm::vec3> wedgeCorners(LevelObject const &object)
{
    glm::vec3 const from = object.from;
    glm::vec3 const to = object.to;
    float const halfWidth = object.halfSize.x;
    glm::vec3 const flat = glm::normalize(glm::vec3(to.x - from.x, 0.0f, to.z - from.z));
    glm::vec3 const side = glm::cross(flat, glm::vec3(0.0f, 1.0f, 0.0f)) * halfWidth;
    glm::vec3 const drop{0.0f, halfWidth * std::tan(glm::radians(object.steepness)), 0.0f};
    std::array<glm::vec3, 6> corners{
        from, from - side - drop, from + side - drop, to, to - side - drop, to + side - drop};
    glm::vec3 center(0.0f);
    for (glm::vec3 const &corner : corners)
        center += corner / 6.0f;
    for (glm::vec3 &corner : corners)
        corner -= center;
    return {corners, center};
}

void addWedge(MeshBuilder &b, std::array<glm::vec3, 6> const &corners, glm::vec3 color)
{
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
}

// Each piece starts somewhere else in its texture, so neighbours don't repeat.
glm::vec2 textureOffset(glm::vec3 c)
{
    return glm::fract(
        glm::vec2(
            std::sin(glm::dot(c, glm::vec3(12.9898f, 78.233f, 37.719f))) * 43758.5453f,
            std::sin(glm::dot(c, glm::vec3(39.346f, 11.135f, 83.155f))) * 24634.6345f));
}

std::string modelKey(std::string const &asset, std::string const &part)
{
    return std::format("{}/{}", asset, part);
}

} // namespace

LevelRuntime::LevelRuntime(
    LevelDesc desc, AssetLibrary const &library, gfx::Renderer &renderer, Physics &physics) :
    d_renderer(renderer),
    d_physics(physics),
    d_desc(std::move(desc))
{
    for (LevelObject const &object : d_desc.objects)
        if (object.type == ObjectType::Checkpoint)
            d_checkpoints.push_back(&object);

    renderer.beginResourceScope();
    if (d_desc.environment.terrain)
        buildTerrain(*d_desc.environment.terrain, library);
    buildPrimitives(library);
    loadModels(library);
    for (LevelObject const &object : d_desc.objects)
        if (object.type == ObjectType::Model)
            addModel(object);
    addBuiltins();
    for (LevelObject const &object : d_desc.objects)
        if (object.type == ObjectType::Mirror)
            addMirror(object);
    addBalls();
    d_resources = renderer.endResourceScope();
    physics.system().OptimizeBroadPhase();
}

LevelRuntime::~LevelRuntime()
{
    d_physics.removeBodies(d_bodies);
    d_renderer.releaseResources(d_resources);
}

void LevelRuntime::buildTerrain(LevelTerrain const &settings, AssetLibrary const &library)
{
    Terrain const &terrain = d_terrain.emplace(settings.settings);
    std::optional<uint32_t> ground;
    if (not settings.ground.empty())
    {
        if (std::optional<std::filesystem::path> const folder = library.textureSet(settings.ground))
            ground = loadTextureSet(*folder, d_renderer);
        if (not ground)
            log::warn("Missing ground texture {}: run tools/fetch_assets.py", settings.ground);
    }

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
                if (ground)
                    addGroundTexture(chunkMeshes[idx], *ground, settings.groundTile);
            }
        });
    for (gfx::MeshData const &mesh : chunkMeshes)
        d_terrainChunks.push_back(d_renderer.uploadMesh(mesh));

    JPH::HeightFieldShapeSettings heightfield(
        terrain.heights().data(),
        toJolt(terrain.origin()),
        JPH::Vec3(terrain.spacing(), 1.0f, terrain.spacing()),
        terrain.samples());
    addStaticBody(createShape(heightfield), glm::vec3(0.0f));
}

void LevelRuntime::buildPrimitives(AssetLibrary const &library)
{
    // One mesh per region and texture set (a mesh is textured throughout or not at all).
    std::map<std::tuple<int, int, std::string>, MeshBuilder> meshes;
    std::map<std::string, std::optional<uint32_t>> textures;
    for (LevelObject const &object : d_desc.objects)
    {
        if (not isPrimitive(object.type))
            continue;
        std::optional<uint32_t> texture;
        if (not object.texture.empty())
        {
            auto [found, added] = textures.try_emplace(object.texture);
            if (added)
            {
                if (std::optional<std::filesystem::path> const folder =
                        library.textureSet(object.texture))
                    found->second = loadTextureSet(*folder, d_renderer);
                if (not found->second)
                    log::warn("Missing texture {}: run tools/fetch_assets.py", object.texture);
            }
            texture = found->second;
        }

        glm::vec3 center = object.position;
        std::array<glm::vec3, 6> corners{};
        if (object.type == ObjectType::Wedge)
            std::tie(corners, center) = wedgeCorners(object);
        auto const region = glm::ivec2(glm::floor(glm::vec2(center.x, center.z) / kRegionSize));
        MeshBuilder &b = meshes[{region.x, region.y, texture ? object.texture : std::string()}];
        if (texture)
            b.setTexture(TextureMapping{*texture, object.textureTile, textureOffset(center)});
        b.setMaterial(object.finish);
        size_t const first = b.vertexCount();
        glm::vec3 const half = object.halfSize;
        switch (object.type)
        {
            case ObjectType::Box:
                if (object.chamfer > 0.0f)
                    b.chamferedBox({0.0f, 0.0f, 0.0f}, half, object.chamfer, object.color);
                else
                    b.box({0.0f, 0.0f, 0.0f}, half, object.color);
                break;
            case ObjectType::Cylinder:
                b.cylinder({0.0f, -half.y, 0.0f}, half.x, 2.0f * half.y, 20, object.color);
                break;
            case ObjectType::Column:
                b.column({0.0f, -half.y, 0.0f}, half.x, half.z, 2.0f * half.y, 20, object.color);
                break;
            case ObjectType::Wedge:
                addWedge(b, corners, object.color);
                break;
            default:
                break;
        }
        glm::quat const rotation =
            object.type == ObjectType::Wedge ? glm::quat(1, 0, 0, 0) : object.rotation;
        b.place(first, glm::translate(glm::mat4(1.0f), center) * glm::mat4_cast(rotation));
        if (object.collision == Collision::None)
            continue;
        JPH::ShapeRefC shape;
        if (object.type == ObjectType::Box)
            shape = createShape(JPH::BoxShapeSettings(toJolt(half)));
        else if (object.type == ObjectType::Wedge)
        {
            JPH::Array<JPH::Vec3> points;
            for (glm::vec3 const &corner : corners)
                points.push_back(toJolt(corner));
            shape = createShape(JPH::ConvexHullShapeSettings(points, 0.02f));
        }
        else
            shape = createShape(JPH::CylinderShapeSettings(half.y, std::max(half.x, half.z)));
        addStaticBody(shape, center, rotation);
    }
    for (auto const &[key, builder] : meshes)
        if (builder.vertexCount() != 0)
            d_statics.push_back({d_renderer.uploadMesh(builder.data()), glm::mat4(1.0f)});
}

void LevelRuntime::loadModels(AssetLibrary const &library)
{
    std::map<std::string, std::set<std::string>> parts; // per asset, the parts placed
    for (LevelObject const &object : d_desc.objects)
        if (object.type == ObjectType::Model)
            parts[object.asset].insert(object.part);
    for (auto const &[asset, wanted] : parts)
    {
        std::optional<std::filesystem::path> const file = library.model(asset);
        if (not file or not std::filesystem::exists(*file))
        {
            log::warn("Missing model {}: run tools/fetch_assets.py", asset);
            continue;
        }
        auto models = loadStaticModels(*file, d_renderer, wanted);
        if (not models)
        {
            log::warn("{}", models.error());
            continue;
        }
        for (auto &[part, model] : *models)
        {
            JPH::ShapeRefC shape;
            if (model.solid) // foliage alone has nothing to stand on
            {
                JPH::VertexList vertices;
                for (glm::vec3 const &p : model.positions)
                    vertices.push_back({p.x, p.y, p.z});
                JPH::IndexedTriangleList triangles;
                for (size_t idx = 0; idx + 2 < model.indices.size(); idx += 3)
                    triangles.push_back(
                        {model.indices[idx], model.indices[idx + 1], model.indices[idx + 2]});
                shape =
                    createShape(JPH::MeshShapeSettings(std::move(vertices), std::move(triangles)));
            }
            d_models.emplace(modelKey(asset, part), LoadedModel{std::move(model), shape});
        }
    }
}

void LevelRuntime::addModel(LevelObject const &object)
{
    auto const found = d_models.find(modelKey(object.asset, object.part));
    if (found == d_models.end())
        return;
    LoadedModel const &model = found->second;
    glm::mat4 const transform = transformOf(object);
    if (model.model.solid)
        d_statics.push_back({model.model.mesh, transform});
    if (model.model.foliage) // leaves: drawn, but walked through
        d_statics.push_back({*model.model.foliage, transform});
    if (object.collision == Collision::Mesh and model.shape)
        addStaticBody(
            createShape(JPH::ScaledShapeSettings(model.shape, JPH::Vec3::sReplicate(object.scale))),
            object.position,
            object.rotation);
}

void LevelRuntime::addBuiltins()
{
    std::map<std::string, gfx::MeshId> shared; // props without parameters: one mesh each
    for (LevelObject const &object : d_desc.objects)
    {
        if (object.type != ObjectType::Builtin)
            continue;
        std::optional<BuiltinProp> const prop = buildBuiltin(object);
        if (not prop)
        {
            log::warn("Unknown builtin prop \"{}\"", object.asset);
            continue;
        }
        gfx::MeshId mesh = 0;
        auto const found = shared.find(object.asset);
        if (found != shared.end())
            mesh = found->second;
        else
        {
            mesh = d_renderer.uploadMesh(prop->mesh);
            if (not builtinTakesParameters(object.asset))
                shared.emplace(object.asset, mesh);
        }
        d_statics.push_back({mesh, transformOf(object)});

        if (object.collision == Collision::Shape and prop->shape)
        {
            JPH::ShapeRefC const shape = object.scale == 1.0f
                ? prop->shape
                : createShape(
                      JPH::ScaledShapeSettings(prop->shape, JPH::Vec3::sReplicate(object.scale)));
            addStaticBody(shape, object.position, object.rotation);
        }
        else if (object.collision == Collision::Hull and not prop->hull.empty())
        {
            JPH::Array<JPH::Vec3> points;
            for (glm::vec3 const &point : prop->hull)
                points.push_back(toJolt(point * object.scale));
            addStaticBody(
                createShape(JPH::ConvexHullShapeSettings(points, 0.02f)),
                object.position,
                object.rotation);
        }
    }
}

void LevelRuntime::addMirror(LevelObject const &object)
{
    glm::vec2 const halfSize(object.halfSize);
    gfx::MeshData pane;
    for (glm::vec2 const uv : {glm::vec2{0, 0}, glm::vec2{1, 0}, glm::vec2{0, 1}, glm::vec2{1, 1}})
        pane.vertices.push_back(
            {{(2.0f * uv.x - 1.0f) * halfSize.x, (1.0f - 2.0f * uv.y) * halfSize.y, 0, 0},
             {0, 0, -1, 0},
             {uv, 0, 2}}); // alpha 2: mirror glass, its reflection UV in red and green
    pane.indices = {0, 1, 2, 2, 1, 3};
    gfx::MeshId const glass = d_renderer.uploadMesh(pane);
    d_statics.push_back({glass, glm::translate(glm::mat4(1.0f), object.position)});
    if (d_mirror)
        log::warn("A level shows only one mirror; the others are plain glass");
    else
        d_mirror = Mirror{glass, object.position, halfSize};
}

void LevelRuntime::addBalls()
{
    JPH::ShapeRefC const shape = createShape(JPH::SphereShapeSettings(kBallRadius));
    for (LevelObject const &object : d_desc.objects)
    {
        if (object.type != ObjectType::Ball)
            continue;
        MeshBuilder b;
        b.setMaterial(kPlastic);
        b.blob({0, 0, 0}, kBallRadius, 2, object.color);
        JPH::BodyID const body =
            d_physics.addDynamic(shape, object.position, glm::quat(1, 0, 0, 0), kBallMass, 0.8f);
        d_bodies.push_back(body);
        d_balls.push_back({d_renderer.uploadMesh(b.data()), body, object.position});
    }
}

JPH::BodyID
LevelRuntime::addStaticBody(JPH::Shape const *shape, glm::vec3 position, glm::quat rotation)
{
    JPH::BodyID const body = d_physics.addStatic(shape, position, rotation);
    d_bodies.push_back(body);
    return body;
}

glm::vec3 LevelRuntime::restartPoint() const
{
    if (d_checkpoint == 0)
        return d_desc.spawn;
    LevelObject const &checkpoint = *d_checkpoints[d_checkpoint - 1];
    return {
        0.5f * (checkpoint.min.x + checkpoint.max.x),
        checkpoint.min.y + 0.2f,
        0.5f * (checkpoint.min.z + checkpoint.max.z)};
}

float LevelRuntime::restartYaw() const
{
    return d_checkpoint == 0 ? d_desc.spawnYaw : d_checkpoints[d_checkpoint - 1]->yaw;
}

std::optional<std::string> LevelRuntime::reachCheckpoint(glm::vec3 position)
{
    for (size_t idx = d_checkpoints.size(); idx-- > d_checkpoint;)
    {
        LevelObject const &checkpoint = *d_checkpoints[idx];
        if (glm::all(glm::greaterThanEqual(position, checkpoint.min)) and
            glm::all(glm::lessThanEqual(position, checkpoint.max)))
        {
            d_checkpoint = idx + 1;
            return checkpoint.name;
        }
    }
    return std::nullopt;
}

void LevelRuntime::reachCheckpoints(size_t count)
{
    d_checkpoint = std::min(count, d_checkpoints.size());
}

bool LevelRuntime::fellOff(glm::vec3 position) const
{
    LevelRules const &rules = d_desc.rules;
    if (position.y < rules.killHeight)
        return true;
    for (KillVolume const &volume : rules.killVolumes)
        if (glm::all(glm::greaterThanEqual(position, volume.min)) and
            glm::all(glm::lessThanEqual(position, volume.max)))
            return true;
    // High up a course, the ground below is out of bounds.
    return d_terrain and rules.groundIsOutFrom and d_checkpoint >= *rules.groundIsOutFrom and
        position.y < d_terrain->heightAt(position.x, position.z) + 0.3f;
}

std::optional<SunPosition> LevelRuntime::sun() const
{
    std::optional<LevelSun> const &sun = d_desc.environment.sun;
    if (not sun or sun->elevations.empty())
        return std::nullopt;
    size_t const stage = std::min(d_checkpoint, sun->elevations.size() - 1);
    return SunPosition{sun->azimuth, sun->elevations[stage]};
}

std::optional<gfx::Lake> LevelRuntime::lake() const
{
    if (not d_terrain)
        return std::nullopt;
    return gfx::Lake{d_terrain->lakeCenter(), d_terrain->lakeHalfSize(), d_terrain->waterLevel()};
}

std::optional<glm::vec3> LevelRuntime::marker(std::string const &name) const
{
    for (LevelObject const &object : d_desc.objects)
        if (object.type == ObjectType::Marker and object.name == name)
            return object.position;
    return std::nullopt;
}

void LevelRuntime::applyScenery(gfx::Renderer &renderer) const
{
    std::optional<LevelTerrain> const &settings = d_desc.environment.terrain;
    if (d_terrain and settings)
    {
        glm::vec3 const origin = d_terrain->origin();
        bool const grass = settings->grass; // without: the whole field is bare
        renderer.setGrassField(
            {d_terrain->heights(),
             d_terrain->samples(),
             d_terrain->spacing(),
             {origin.x, origin.z},
             {origin.x, origin.z},
             grass ? glm::vec2(0.0f) : glm::vec2(1e6f)});
        renderer.setLake(
            {d_terrain->lakeCenter(), d_terrain->lakeHalfSize(), d_terrain->waterLevel()});
    }
    if (d_mirror)
        renderer.setMirror(d_mirror->glass, d_mirror->center, d_mirror->halfSize);
    else
        renderer.clearMirror();
}

void LevelRuntime::collectTerrain(std::vector<gfx::DrawItem> &out) const
{
    for (gfx::MeshId const chunk : d_terrainChunks)
        out.push_back({chunk, glm::mat4(1.0f), 0});
}

void LevelRuntime::collectStatics(std::vector<gfx::DrawItem> &out) const
{
    collectTerrain(out);
    for (StaticInstance const &instance : d_statics)
        out.push_back({instance.mesh, instance.model, 0});
}

void LevelRuntime::resetBalls()
{
    JPH::BodyInterface &bodies = d_physics.bodies();
    for (Ball const &ball : d_balls)
    {
        bodies.SetPositionRotationAndVelocity(
            ball.body,
            JPH::RVec3(toJolt(ball.spawnPosition)),
            JPH::Quat::sIdentity(),
            JPH::Vec3::sZero(),
            JPH::Vec3::sZero());
        bodies.ActivateBody(ball.body);
    }
}

} // namespace grphx
