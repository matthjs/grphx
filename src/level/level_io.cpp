#include "level/level_io.hpp"

#include "core/log.hpp"
#include "level/json_reader.hpp"
#include "level/json_writer.hpp"

#include <simdjson.h>

#include <array>
#include <format>
#include <fstream>
#include <optional>
#include <string_view>
#include <utility>

namespace grphx
{

namespace
{

constexpr std::array<std::pair<ObjectType, std::string_view>, 10> kTypeNames{{
    {ObjectType::Box, "box"},
    {ObjectType::Cylinder, "cylinder"},
    {ObjectType::Column, "column"},
    {ObjectType::Wedge, "wedge"},
    {ObjectType::Model, "model"},
    {ObjectType::Builtin, "builtin"},
    {ObjectType::Checkpoint, "checkpoint"},
    {ObjectType::Mirror, "mirror"},
    {ObjectType::Ball, "ball"},
    {ObjectType::Marker, "marker"},
}};

constexpr std::array<std::pair<Collision, std::string_view>, 4> kCollisionNames{{
    {Collision::None, "none"},
    {Collision::Shape, "shape"},
    {Collision::Mesh, "mesh"},
    {Collision::Hull, "hull"},
}};

template <typename Enum, size_t Count>
std::string_view nameOf(std::array<std::pair<Enum, std::string_view>, Count> const &names, Enum e)
{
    for (auto const &[value, name] : names)
        if (value == e)
            return name;
    return {};
}

template <typename Enum, size_t Count>
std::optional<Enum>
valueOf(std::array<std::pair<Enum, std::string_view>, Count> const &names, std::string_view name)
{
    for (auto const &[value, text] : names)
        if (text == name)
            return value;
    return std::nullopt;
}

// What an object collides as when its file doesn't say.
Collision defaultCollision(ObjectType type)
{
    switch (type)
    {
        case ObjectType::Model:
            return Collision::Mesh;
        case ObjectType::Checkpoint:
        case ObjectType::Mirror:
        case ObjectType::Marker:
            return Collision::None;
        case ObjectType::Box:
        case ObjectType::Cylinder:
        case ObjectType::Column:
        case ObjectType::Wedge:
        case ObjectType::Builtin:
        case ObjectType::Ball:
            break;
    }
    return Collision::Shape;
}

bool usesSurface(ObjectType type)
{
    return type == ObjectType::Box or type == ObjectType::Cylinder or type == ObjectType::Column or
        type == ObjectType::Wedge;
}

// --- Reading ---

void readFinish(JsonReader const &reader, Material &out)
{
    reader.read("roughness", out.roughness);
    reader.read("metallic", out.metallic);
    reader.read("clearcoat", out.clearcoat);
    reader.read("clearcoatRoughness", out.clearcoatRoughness);
    reader.read("sheen", out.sheen);
    reader.read("sheenRoughness", out.sheenRoughness);
    reader.read("emission", out.emission);
}

void readSize(JsonReader const &reader, LevelObject &object)
{
    switch (object.type)
    {
        case ObjectType::Box:
        {
            glm::vec3 size = 2.0f * object.halfSize;
            reader.read("size", size);
            object.halfSize = 0.5f * size;
            break;
        }
        case ObjectType::Cylinder:
        case ObjectType::Column:
        {
            float height = 2.0f * object.halfSize.y;
            reader.read("radius", object.halfSize.x);
            reader.read("height", height);
            object.halfSize.y = 0.5f * height;
            reader.read("topRadius", object.halfSize.z);
            break;
        }
        case ObjectType::Mirror:
        {
            glm::vec2 size = 2.0f * glm::vec2(object.halfSize);
            reader.read("size", size);
            object.halfSize = glm::vec3(0.5f * size, 0.0f);
            break;
        }
        default:
            break;
    }
}

std::string readObject(simdjson::dom::element element, LevelObject &object)
{
    std::string error;
    JsonReader const reader(element, error);
    std::string type;
    reader.read("type", type);
    std::optional<ObjectType> const found = valueOf(kTypeNames, type);
    if (not found)
        return error.empty() ? std::format("unknown type \"{}\"", type) : error;
    object.type = *found;
    object.collision = defaultCollision(object.type);

    reader.read("id", object.id);
    reader.read("position", object.position);
    reader.read("rotation", object.rotation);
    reader.read("scale", object.scale);
    readSize(reader, object);
    reader.read("color", object.color);
    simdjson::dom::element finish;
    if (reader.object("finish", finish))
        readFinish(JsonReader(finish, error), object.finish);
    reader.read("texture", object.texture);
    reader.read("textureTile", object.textureTile);
    reader.read("chamfer", object.chamfer);
    std::string collision(nameOf(kCollisionNames, object.collision));
    reader.read("collision", collision);
    std::optional<Collision> const collides = valueOf(kCollisionNames, collision);
    if (not collides)
        return std::format("unknown collision \"{}\"", collision);
    object.collision = *collides;
    reader.read("asset", object.asset);
    reader.read("part", object.part);
    reader.read("height", object.height);
    reader.read("name", object.name);
    reader.read("yaw", object.yaw);
    reader.read("min", object.min);
    reader.read("max", object.max);
    reader.read("from", object.from);
    reader.read("to", object.to);
    reader.read("halfWidth", object.halfSize.x);
    reader.read("steepness", object.steepness);
    return error;
}

std::string readTerrain(simdjson::dom::element element, LevelTerrain &out)
{
    std::string error;
    JsonReader const reader(element, error);
    TerrainSettings &t = out.settings;
    reader.read("samples", t.samples);
    reader.read("spacing", t.spacing);
    reader.read("hillHeight", t.hillHeight);
    reader.read("hillScale", t.hillScale);
    reader.read("rimHeight", t.rimHeight);
    reader.read("rimRidges", t.rimRidges);
    reader.read("teaHillHeight", t.teaHillHeight);
    reader.read("teaHillRadius", t.teaHillRadius);
    reader.read("teaHillPlateau", t.teaHillPlateau);
    reader.read("lakeCenter", t.lakeCenter);
    reader.read("lakeRadius", t.lakeRadius);
    reader.read("lakeDepth", t.lakeDepth);
    reader.read("seed", t.seed);
    reader.read("ground", out.ground);
    reader.read("groundTile", out.groundTile);
    reader.read("grass", out.grass);
    return error;
}

std::string readEnvironment(simdjson::dom::element element, LevelEnvironment &out)
{
    std::string error;
    JsonReader const reader(element, error);
    simdjson::dom::element member;
    if (reader.object("terrain", member))
    {
        out.terrain.emplace();
        if (std::string const terrainError = readTerrain(member, *out.terrain);
            not terrainError.empty())
            return "terrain: " + terrainError;
    }
    if (reader.object("sun", member))
    {
        JsonReader const sun(member, error);
        out.sun.emplace();
        sun.read("azimuth", out.sun->azimuth);
        sun.read("elevations", out.sun->elevations);
    }
    if (reader.object("clouds", member))
    {
        JsonReader const clouds(member, error);
        out.clouds.emplace();
        clouds.read("altitude", out.clouds->altitude);
        clouds.read("thickness", out.clouds->thickness);
        clouds.read("scale", out.clouds->scale);
        clouds.read("coverage", out.clouds->coverage);
        clouds.read("density", out.clouds->density);
    }
    if (reader.has("fog"))
    {
        float fog = 0.0f;
        reader.read("fog", fog);
        out.fog = fog;
    }
    return error;
}

std::string readRules(simdjson::dom::element element, LevelRules &out)
{
    std::string error;
    JsonReader const reader(element, error);
    reader.read("killHeight", out.killHeight);
    for (simdjson::dom::element const item : reader.array("killVolumes"))
    {
        JsonReader const volume(item, error);
        KillVolume &added = out.killVolumes.emplace_back();
        volume.read("min", added.min);
        volume.read("max", added.max);
    }
    if (reader.has("groundIsOutFromCheckpoint"))
    {
        size_t count = 0;
        reader.read("groundIsOutFromCheckpoint", count);
        out.groundIsOutFrom = count;
    }
    return error;
}

// --- Writing ---

void writeFinish(JsonWriter &out, Material const &finish)
{
    Material const plain;
    if (finish.roughness == plain.roughness and finish.metallic == plain.metallic and
        finish.clearcoat == plain.clearcoat and
        finish.clearcoatRoughness == plain.clearcoatRoughness and finish.sheen == plain.sheen and
        finish.sheenRoughness == plain.sheenRoughness and finish.emission == plain.emission)
        return;
    out.beginObject("finish");
    auto const write = [&](char const *key, float value, float fallback)
    {
        if (value != fallback)
            out.value(key, value);
    };
    write("roughness", finish.roughness, plain.roughness);
    write("metallic", finish.metallic, plain.metallic);
    write("clearcoat", finish.clearcoat, plain.clearcoat);
    write("clearcoatRoughness", finish.clearcoatRoughness, plain.clearcoatRoughness);
    write("sheen", finish.sheen, plain.sheen);
    write("sheenRoughness", finish.sheenRoughness, plain.sheenRoughness);
    write("emission", finish.emission, plain.emission);
    out.endObject();
}

void writeSize(JsonWriter &out, LevelObject const &object)
{
    switch (object.type)
    {
        case ObjectType::Box:
            out.value("size", 2.0f * object.halfSize);
            break;
        case ObjectType::Cylinder:
            out.value("radius", object.halfSize.x);
            out.value("height", 2.0f * object.halfSize.y);
            break;
        case ObjectType::Column:
            out.value("radius", object.halfSize.x);
            out.value("height", 2.0f * object.halfSize.y);
            out.value("topRadius", object.halfSize.z);
            break;
        case ObjectType::Mirror:
            out.value("size", 2.0f * glm::vec2(object.halfSize));
            break;
        default:
            break;
    }
}

void writeObject(JsonWriter &out, LevelObject const &object)
{
    out.beginObject();
    out.value("id", static_cast<size_t>(object.id));
    out.value("type", nameOf(kTypeNames, object.type));
    LevelObject const plain;
    ObjectType const type = object.type;
    if (not object.name.empty())
        out.value("name", object.name);
    if (not object.asset.empty())
        out.value("asset", object.asset);
    if (not object.part.empty())
        out.value("part", object.part);
    if (type == ObjectType::Checkpoint)
    {
        out.value("min", object.min);
        out.value("max", object.max);
        out.value("yaw", object.yaw);
        out.endObject();
        return;
    }
    if (type == ObjectType::Wedge)
    {
        out.value("from", object.from);
        out.value("to", object.to);
        out.value("halfWidth", object.halfSize.x);
        out.value("steepness", object.steepness);
    }
    else
        out.value("position", object.position);
    if (object.rotation != plain.rotation)
        out.value(
            "rotation",
            glm::vec4(object.rotation.x, object.rotation.y, object.rotation.z, object.rotation.w));
    if (object.scale != plain.scale)
        out.value("scale", object.scale);
    writeSize(out, object);
    bool const coloured =
        usesSurface(type) or type == ObjectType::Builtin or type == ObjectType::Ball;
    if (coloured and object.color != plain.color)
        out.value("color", object.color);
    if (usesSurface(type) or type == ObjectType::Builtin)
        writeFinish(out, object.finish);
    if (not object.texture.empty())
    {
        out.value("texture", object.texture);
        out.value("textureTile", object.textureTile);
    }
    if (object.chamfer != plain.chamfer)
        out.value("chamfer", object.chamfer);
    if (object.height != plain.height)
        out.value("height", object.height);
    if (object.collision != defaultCollision(type))
        out.value("collision", nameOf(kCollisionNames, object.collision));
    out.endObject();
}

void writeTerrain(JsonWriter &out, LevelTerrain const &terrain)
{
    TerrainSettings const &t = terrain.settings;
    out.beginObject("terrain");
    out.value("samples", static_cast<size_t>(t.samples));
    out.value("spacing", t.spacing);
    out.value("hillHeight", t.hillHeight);
    out.value("hillScale", t.hillScale);
    out.value("rimHeight", t.rimHeight);
    out.value("rimRidges", t.rimRidges);
    out.value("teaHillHeight", t.teaHillHeight);
    out.value("teaHillRadius", t.teaHillRadius);
    out.value("teaHillPlateau", t.teaHillPlateau);
    out.value("lakeCenter", t.lakeCenter);
    out.value("lakeRadius", t.lakeRadius);
    out.value("lakeDepth", t.lakeDepth);
    out.value("seed", static_cast<size_t>(t.seed));
    if (not terrain.ground.empty())
    {
        out.value("ground", terrain.ground);
        out.value("groundTile", terrain.groundTile);
    }
    out.value("grass", terrain.grass);
    out.endObject();
}

void writeEnvironment(JsonWriter &out, LevelEnvironment const &environment)
{
    out.beginObject("environment");
    if (environment.terrain)
        writeTerrain(out, *environment.terrain);
    if (environment.sun)
    {
        out.beginObject("sun");
        out.value("azimuth", environment.sun->azimuth);
        out.value("elevations", environment.sun->elevations);
        out.endObject();
    }
    if (environment.clouds)
    {
        LevelClouds const &clouds = *environment.clouds;
        out.beginObject("clouds");
        out.value("altitude", clouds.altitude);
        out.value("thickness", clouds.thickness);
        out.value("scale", clouds.scale);
        out.value("coverage", clouds.coverage);
        out.value("density", clouds.density);
        out.endObject();
    }
    if (environment.fog)
        out.value("fog", *environment.fog);
    out.endObject();
}

void writeRules(JsonWriter &out, LevelRules const &rules)
{
    out.beginObject("rules");
    out.value("killHeight", rules.killHeight);
    if (not rules.killVolumes.empty())
    {
        out.beginArray("killVolumes");
        for (KillVolume const &volume : rules.killVolumes)
        {
            out.beginObject();
            out.value("min", volume.min);
            out.value("max", volume.max);
            out.endObject();
        }
        out.endArray();
    }
    if (rules.groundIsOutFrom)
        out.value("groundIsOutFromCheckpoint", *rules.groundIsOutFrom);
    out.endObject();
}

// Parses `file` and checks its version; the document, or an error.
std::expected<simdjson::dom::element, std::string>
parseVersioned(simdjson::dom::parser &parser, std::filesystem::path const &file)
{
    simdjson::dom::element document;
    if (auto const error = parser.load(file.string()).get(document))
        return std::unexpected(simdjson::error_message(error));
    std::string error;
    size_t version = 0;
    JsonReader(document, error).read("version", version);
    if (not error.empty())
        return std::unexpected(error);
    if (version == 0 or version > kLevelFormatVersion)
        return std::unexpected(std::format("unsupported version {}", version));
    return document;
}

} // namespace

std::expected<LevelDesc, std::string> readLevel(std::filesystem::path const &file)
{
    simdjson::dom::parser parser;
    std::expected<simdjson::dom::element, std::string> const document =
        parseVersioned(parser, file);
    if (not document)
        return std::unexpected(std::format("{}: {}", file.string(), document.error()));

    LevelDesc level;
    std::string error;
    JsonReader const reader(*document, error);
    simdjson::dom::element member;
    if (reader.object("environment", member))
        error = readEnvironment(member, level.environment);
    if (reader.object("spawn", member))
    {
        JsonReader const spawn(member, error);
        spawn.read("position", level.spawn);
        spawn.read("yaw", level.spawnYaw);
    }
    if (error.empty() and reader.object("rules", member))
        error = readRules(member, level.rules);
    size_t number = 0;
    for (simdjson::dom::element const item : reader.array("objects"))
    {
        if (not error.empty())
            break;
        LevelObject &object = level.objects.emplace_back();
        if (std::string const objectError = readObject(item, object); not objectError.empty())
            error = std::format("object {}: {}", number, objectError);
        ++number;
    }
    if (not error.empty())
        return std::unexpected(std::format("{}: {}", file.string(), error));
    return level;
}

std::string writeLevel(LevelDesc const &level)
{
    JsonWriter out;
    out.beginObject();
    out.value("version", kLevelFormatVersion);
    writeEnvironment(out, level.environment);
    out.beginObject("spawn");
    out.value("position", level.spawn);
    out.value("yaw", level.spawnYaw);
    out.endObject();
    writeRules(out, level.rules);
    out.beginArray("objects");
    for (LevelObject const &object : level.objects)
        writeObject(out, object);
    out.endArray();
    out.endObject();
    return out.text();
}

std::expected<LevelIndex, std::string> readLevelIndex(std::filesystem::path const &file)
{
    simdjson::dom::parser parser;
    std::expected<simdjson::dom::element, std::string> const document =
        parseVersioned(parser, file);
    if (not document)
        return std::unexpected(std::format("{}: {}", file.string(), document.error()));
    LevelIndex index;
    std::string error;
    JsonReader const reader(*document, error);
    reader.read("start", index.start);
    for (simdjson::dom::element const item : reader.array("levels"))
    {
        JsonReader const entry(item, error);
        LevelEntry &added = index.levels.emplace_back();
        entry.read("id", added.id);
        entry.read("name", added.name);
        entry.read("description", added.description);
    }
    if (error.empty() and index.levels.empty())
        error = "no levels";
    if (not error.empty())
        return std::unexpected(std::format("{}: {}", file.string(), error));
    return index;
}

std::string writeLevelIndex(LevelIndex const &index)
{
    JsonWriter out;
    out.beginObject();
    out.value("version", kLevelFormatVersion);
    out.value("start", index.start);
    out.beginArray("levels");
    for (LevelEntry const &entry : index.levels)
    {
        out.beginObject();
        out.value("id", entry.id);
        out.value("name", entry.name);
        out.value("description", entry.description);
        out.endObject();
    }
    out.endArray();
    out.endObject();
    return out.text();
}

bool saveText(std::filesystem::path const &file, std::string const &text)
{
    std::error_code error;
    std::filesystem::create_directories(file.parent_path(), error);
    std::ofstream stream(file, std::ios::binary | std::ios::trunc);
    stream << text;
    if (not stream)
    {
        log::error("Could not write {}", file.string());
        return false;
    }
    return true;
}

} // namespace grphx
