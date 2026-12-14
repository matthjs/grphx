#include "level/asset_library.hpp"

#include "core/paths.hpp"
#include "level/json_reader.hpp"
#include "level/json_writer.hpp"
#include "level/level_io.hpp"

#include <simdjson.h>

#include <format>
#include <string_view>

namespace grphx
{

namespace
{

// Reads an object of id -> path members into `out`.
void readPaths(
    JsonReader const &reader,
    std::string_view key,
    std::map<std::string, std::string> &out,
    std::string &error)
{
    simdjson::dom::element member;
    if (not reader.object(key, member))
        return;
    simdjson::dom::object object;
    if (member.get_object().get(object))
        return;
    for (auto const field : object)
    {
        std::string_view path;
        if (field.value.get_string().get(path))
        {
            if (error.empty())
                error = std::format("{}: \"{}\": expected a path", key, field.key);
            return;
        }
        out.emplace(field.key, path);
    }
}

void writePaths(
    JsonWriter &out, std::string_view key, std::map<std::string, std::string> const &paths)
{
    out.beginObject(key);
    for (auto const &[id, path] : paths)
        out.value(id, path);
    out.endObject();
}

} // namespace

std::expected<AssetLibrary, std::string> AssetLibrary::read(std::filesystem::path const &file)
{
    simdjson::dom::parser parser;
    simdjson::dom::element document;
    if (auto const error = parser.load(file.string()).get(document))
        return std::unexpected(
            std::format("{}: {}", file.string(), simdjson::error_message(error)));
    AssetLibrary library;
    std::string error;
    JsonReader const reader(document, error);
    size_t version = 0;
    reader.read("version", version);
    if (error.empty() and (version == 0 or version > kLevelFormatVersion))
        error = std::format("unsupported version {}", version);
    readPaths(reader, "textureSets", library.d_textureSets, error);
    readPaths(reader, "models", library.d_models, error);
    if (not error.empty())
        return std::unexpected(std::format("{}: {}", file.string(), error));
    return library;
}

std::string AssetLibrary::write() const
{
    JsonWriter out;
    out.beginObject();
    out.value("version", kLevelFormatVersion);
    writePaths(out, "textureSets", d_textureSets);
    writePaths(out, "models", d_models);
    out.endObject();
    return out.text();
}

void AssetLibrary::addTextureSet(std::string const &id, std::string const &folder)
{
    d_textureSets[id] = folder;
}

void AssetLibrary::addModel(std::string const &id, std::string const &file)
{
    d_models[id] = file;
}

std::optional<std::filesystem::path> AssetLibrary::textureSet(std::string const &id) const
{
    auto const found = d_textureSets.find(id);
    if (found == d_textureSets.end())
        return std::nullopt;
    return paths::assetDirectory() / found->second;
}

std::optional<std::filesystem::path> AssetLibrary::model(std::string const &id) const
{
    auto const found = d_models.find(id);
    if (found == d_models.end())
        return std::nullopt;
    return paths::assetDirectory() / found->second;
}

} // namespace grphx
