#pragma once

#include "gfx/mesh.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace grphx
{

namespace gfx
{
class Renderer;
}

// A static glTF model (a photoscanned rock, a building) on the GPU: one mesh whose vertices carry
// their material, plus its triangles for collision. Placed any number of times.
struct StaticModel
{
    gfx::MeshId                mesh = 0;  // its solid surfaces, if `solid`
    bool                       solid = false;
    std::optional<gfx::MeshId> foliage;   // its cut-out surfaces (leaves), drawn alpha tested
    std::vector<glm::vec3>     positions; // model space, as in the mesh
    std::vector<uint32_t>      indices;
    glm::vec3                  boundsMin{0.0f};
    glm::vec3                  boundsMax{0.0f};
};

// Loads a glTF file and uploads its textures and materials once, and a mesh for each of `parts`:
// "" is the whole scene as laid out, any other name that node alone around its own origin (one
// piece of a modular kit).
std::expected<std::map<std::string, StaticModel>, std::string> loadStaticModels(
    std::filesystem::path const &file, gfx::Renderer &renderer, std::set<std::string> const &parts);

// A tiling texture set (diff.jpg, nor_gl.jpg and arm.jpg in `folder`, see tools/fetch_assets.py)
// as a material; none when it is missing.
std::optional<uint32_t>
loadTextureSet(std::filesystem::path const &folder, gfx::Renderer &renderer);

} // namespace grphx
