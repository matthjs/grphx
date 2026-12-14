#pragma once

#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <string>

namespace grphx
{

// The assets levels refer to by id (assets/library.json): texture sets and glTF models. Levels
// name ids, never files, so assets can move without touching levels.
class AssetLibrary
{
    std::map<std::string, std::string> d_textureSets; // id -> folder, relative to assets/
    std::map<std::string, std::string> d_models;      // id -> glTF file, relative to assets/

    public:
        static std::expected<AssetLibrary, std::string> read(std::filesystem::path const &file);
        // The library as the text of its file.
        std::string write() const;

        void addTextureSet(std::string const &id, std::string const &folder);
        void addModel(std::string const &id, std::string const &file);
        // The absolute path of an asset, if the library has it.
        std::optional<std::filesystem::path> textureSet(std::string const &id) const;
        std::optional<std::filesystem::path> model(std::string const &id) const;
};

} // namespace grphx
